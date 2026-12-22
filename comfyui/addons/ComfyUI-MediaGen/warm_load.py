"""5.62.6: read model weights from disk on several threads before ComfyUI copies them.

Without dynamic VRAM, ComfyUI loads a .safetensors file through mmap and copies each tensor out of it on one thread
(Module.load_state_dict). On this box's ZFS model drive that path reads at 0.84 GB/s; a plain read of the same files
gets 2.2-2.5 GB/s (load_test.py, 2026-12-21). Touching the same pages from 4 threads first reads them at about
2.0 GB/s, and the copy then runs from memory at about 7 GB/s (load_test2.py; 8 threads gave 1.1 GB/s, 16 gave 0.8).

So Module.load_state_dict is wrapped: before the real call, the tensors this module is about to take from the state
dict are touched, one byte per page, on MEDIAGEN_WARM_THREADS threads (default 4). Only memory that is slow to reach
is warmed (a quick sample decides), only for loads of MEDIAGEN_WARM_MIN_GB or more (default 0.25), and nothing is
written or changed: a failure here is logged and the load goes on as before. MEDIAGEN_WARM_LOAD=0 turns it off.
It stays out of the way when dynamic VRAM is on, because that loader reads the file itself.
"""
from __future__ import annotations

import ctypes
import logging
import os
import threading
import time

import numpy as np
import torch

log = logging.getLogger("ComfyUI-MediaGen")

PAGE = 4096
ENABLED = os.environ.get("MEDIAGEN_WARM_LOAD", "1") != "0"
THREADS = max(1, int(os.environ.get("MEDIAGEN_WARM_THREADS", "4")))
MIN_BYTES = int(float(os.environ.get("MEDIAGEN_WARM_MIN_GB", "0.25")) * 2**30)
SAMPLES = 64
COLD_SECONDS = 20e-6            # mean time to reach a sampled byte; memory answers in about a microsecond
_busy = threading.local()


class _Mem:
    """Read-only view of [addr, addr + n) for numpy, without a ctypes array type per size."""

    def __init__(self, addr: int, n: int):
        self.__array_interface__ = {"data": (addr, True), "shape": (n,), "typestr": "|u1", "version": 3}


def tensor_ranges(tensors) -> list:
    """[(address, bytes)] of the data of plain CPU tensors, in address order; touching or overlapping ones merged.
    Only whole, contiguous tensors: for those, every byte in the range belongs to the tensor."""
    spans = []
    for t in tensors:
        if not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.layout != torch.strided:
            continue
        if not t.is_contiguous():
            continue
        n = t.numel() * t.element_size()
        addr = t.data_ptr()
        if n > 0 and addr:
            spans.append((addr, n))
    spans.sort()
    out = []
    for addr, n in spans:
        if out and addr <= out[-1][0] + out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], addr + n - out[-1][0]))
        else:
            out.append((addr, n))
    return out


def split(ranges: list, parts: int) -> list:
    """The ranges cut into `parts` lists of about the same size, each one stretch of the address order (the layout
    that read fastest in the test). Together the lists cover the ranges exactly."""
    total = sum(n for _, n in ranges)
    share = max(PAGE, -(-total // parts))
    out, cur, room = [], [], share
    for addr, n in ranges:
        while n > 0:
            take = min(n, room)
            cur.append((addr, take))
            addr, n, room = addr + take, n - take, room - take
            if room == 0:
                out.append(cur)
                cur, room = [], share
    if cur:
        out.append(cur)
    return out


def sample_seconds(ranges: list) -> float:
    """Mean time to reach one byte, over a sample spread across the ranges."""
    total = sum(n for _, n in ranges)
    wanted = [total * (2 * k + 1) // (2 * SAMPLES) for k in range(SAMPLES)]
    addrs, base, i = [], 0, 0
    for addr, n in ranges:
        while i < len(wanted) and wanted[i] < base + n:
            addrs.append(addr + wanted[i] - base)
            i += 1
        base += n
    t = time.perf_counter()
    for a in addrs:
        ctypes.c_ubyte.from_address(a).value
    return (time.perf_counter() - t) / max(1, len(addrs))


def is_cold(ranges: list) -> bool:
    """True when a sample of the bytes is slow to reach, that is, not in memory yet."""
    return sample_seconds(ranges) > COLD_SECONDS


def _touch(chunks: list) -> None:
    for addr, n in chunks:
        a = np.asarray(_Mem(addr, n))
        int(a[0])
        int(a[(-addr) % PAGE::PAGE].sum())      # one byte per page; numpy releases the GIL for the sum


def warm(ranges: list, threads: int = THREADS) -> float:
    """Touch every page of the ranges on `threads` threads; returns the seconds it took."""
    t = time.perf_counter()
    workers = [threading.Thread(target=_touch, args=(part,), daemon=True) for part in split(ranges, threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    return time.perf_counter() - t


def _dynamic_vram() -> bool:
    try:
        import comfy.memory_management as mm
        return bool(mm.aimdo_enabled)
    except Exception:  # noqa: BLE001
        return False


def warm_state_dict(module, state_dict) -> float:
    """Warm what `module` will take from `state_dict`; returns the GB read from disk (0.0 when nothing was done)."""
    if not hasattr(state_dict, "items") or _dynamic_vram():
        return 0.0
    names = None
    used = []
    size = 0
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor) or v.device.type != "cpu":
            continue
        if names is None:
            names = {name for name, _ in module.named_modules()}
        if isinstance(k, str) and k.rpartition(".")[0] in names:      # a key of this module or of one of its layers
            used.append(v)
            size += v.numel() * v.element_size()
    if size < MIN_BYTES:
        return 0.0
    ranges = tensor_ranges(used)
    total = sum(n for _, n in ranges)
    if total < MIN_BYTES:
        return 0.0
    probe = sample_seconds(ranges)
    if probe <= COLD_SECONDS:
        if total >= 2**30:          # says how fast "in memory" was, to check the threshold against real loads
            log.info("MediaGen: %.1f GB of weights for %s already in memory (%.1f us a sample)",
                     total / 1e9, type(module).__name__, probe * 1e6)
        return 0.0
    seconds = warm(ranges)
    gb = total / 1e9
    log.info("MediaGen: read %.1f GB of model weights from disk in %.1f s (%.2f GB/s, %d threads) for %s",
             gb, seconds, gb / max(seconds, 1e-6), THREADS, type(module).__name__)
    return gb


def install() -> bool:
    """Wrap torch.nn.Module.load_state_dict once. Returns True when the wrapper is in place."""
    current = torch.nn.Module.load_state_dict
    if getattr(current, "_mediagen_warm", False):
        return True
    if not ENABLED:
        return False

    def load_state_dict(self, state_dict, *args, **kwargs):
        if not getattr(_busy, "on", False):
            _busy.on = True
            try:
                warm_state_dict(self, state_dict)
            except Exception as exc:  # noqa: BLE001
                log.warning("MediaGen: warming the model weights failed (%s); loading as usual", exc)
            finally:
                _busy.on = False
        return current(self, state_dict, *args, **kwargs)

    load_state_dict._mediagen_warm = True
    load_state_dict._mediagen_original = current
    load_state_dict.__doc__ = current.__doc__
    torch.nn.Module.load_state_dict = load_state_dict
    log.info("MediaGen: model weights are read from disk on %d threads before loading", THREADS)
    return True
