"""Small results stay in ComfyUI's cache when RAM is short (5.63.6).

With --cache-ram, ComfyUI 0.49 checks free RAM after every node. When less than the headroom is free it first drops the
large results of the running prompt (512 MB and up), then, if that was not enough, calls
RAMPressureCache.ram_release(headroom, free_active=True): EVERY cached result of the running prompt is dropped,
biggest first, "until enough RAM is free". Nothing is collected inside that loop and the RAM is held by the model that
is sampling, so free RAM does not move and the loop runs to the end: latents, conditionings and masks of a few MB go
too. The next node that needs one of them makes ComfyUI run its nodes again.

Live (2026-12-22, 125 GB host, about 73 GB of it taken by the LLM server, --cache-ram 14): a best-level LTX-2.5 video
(three passes) had 6-9 GB free while it sampled, lost the first pass's latent and its conditioning after the second
pass, and loaded the 13 GB text encoder again, read the 21.5 GB model again and sampled the first pass again:
784-894 s for a job that takes 464-552 s when RAM is free.

Dropping a result of a few MB frees nothing that matters, and it is what costs the minutes. So for that one call the
results that hold nothing but numbers, text and tensors of under KEEP_BELOW together are taken out of the cache's view
and put back afterwards. Models, text encoders, VAEs and large tensors are dropped exactly as before, so the RAM that
ComfyUI could free it still frees. ComfyUI's own code is not changed; the method is wrapped, and when ComfyUI's cache
does not look as expected the wrapper is not installed.

MEDIAGEN_KEEP_SMALL_RESULTS=0 turns it off; MEDIAGEN_KEEP_SMALL_MB sets the limit (default 256, under ComfyUI's own
512 MB line for a "large" result).
"""
from __future__ import annotations

import inspect
import logging
import os
import time
from collections.abc import Mapping

log = logging.getLogger("ComfyUI-MediaGen")

KEEP_BELOW = int(float(os.environ.get("MEDIAGEN_KEEP_SMALL_MB", "256") or 256) * 2 ** 20)
MAX_ITEMS = 20000                  # a result with more parts than this is not looked through, and not kept
_PLAIN = (str, bytes, int, float, complex, bool, type(None))
_said = {"t": 0.0, "kept": 0, "calls": 0}


def _is_tensor(o) -> bool:
    return hasattr(o, "untyped_storage") and hasattr(o, "device") and hasattr(o, "nbytes")


def small_plain(outputs, limit: int = KEEP_BELOW) -> bool:
    """True when a cached result holds nothing but numbers, text and tensors or arrays of under `limit` bytes of RAM
    together (tensors on the GPU take no RAM): a latent, a conditioning, a mask, a number. Any other object (a model,
    a text encoder, a VAE, a mesh) makes it False, so such a result is dropped as ComfyUI decides."""
    total, seen, stack, n = 0, set(), [outputs], 0
    while stack:
        o = stack.pop()
        n += 1
        if n > MAX_ITEMS:
            return False
        if isinstance(o, _PLAIN):
            continue
        if isinstance(o, Mapping):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set, frozenset)):
            stack.extend(o)
        elif _is_tensor(o):
            if getattr(o.device, "type", "cpu") == "cpu":
                st = o.untyped_storage()
                key = (st.data_ptr(), st.nbytes())
                if key not in seen:               # views of one storage count once, as in ComfyUI's own sizing
                    seen.add(key)
                    total += int(st.nbytes())
        elif getattr(o, "is_nested", False) and isinstance(getattr(o, "tensors", None), (list, tuple)):
            stack.extend(o.tensors)               # comfy.nested_tensor.NestedTensor: an audio+video latent
        elif type(o).__module__ == "numpy" and hasattr(o, "nbytes"):
            total += int(o.nbytes)
        else:
            return False
        if total >= limit:
            return False
    return True


def _say(kept: int, available: float, target: float) -> None:
    _said["kept"] += kept
    _said["calls"] += 1
    if time.time() - _said["t"] < 60:
        return
    log.info("MediaGen: RAM is short (%.1f GB free, ComfyUI wants %.1f): its cache of the running prompt was cleared "
             "%d time(s), and %d small result(s) were kept, so their nodes are not run again", available / 2 ** 30,
             target / 2 ** 30, _said["calls"], _said["kept"])
    _said.update(t=time.time(), kept=0, calls=0)


def wrap(orig, available):
    """The wrapper around RAMPressureCache.ram_release. `available` -> free RAM in bytes."""
    def ram_release(self, target, free_active=False, min_entry_size=0):
        if not free_active or min_entry_size:
            return orig(self, target, free_active=free_active, min_entry_size=min_entry_size)
        kept = {}
        try:
            try:
                free = available()
                if free < target:
                    for key, entry in list(self.cache.items()):
                        if small_plain(getattr(entry, "outputs", None)):
                            kept[key] = entry
                    for key in kept:
                        del self.cache[key]
            except Exception:  # noqa: BLE001     anything unexpected: ComfyUI's own behaviour, unchanged
                log.warning("MediaGen: could not look through ComfyUI's cache; nothing is kept back", exc_info=True)
                for key, entry in kept.items():
                    self.cache.setdefault(key, entry)
                kept = {}
            return orig(self, target, free_active=True, min_entry_size=0)
        finally:
            if kept:
                for key, entry in kept.items():
                    self.cache.setdefault(key, entry)
                _say(len(kept), free, target)
    ram_release._mediagen = True
    return ram_release


def install() -> bool:
    """Wrap ComfyUI's RAMPressureCache.ram_release. -> True when installed."""
    if os.environ.get("MEDIAGEN_KEEP_SMALL_RESULTS", "1").strip() == "0":
        log.info("MediaGen: keeping small results under RAM pressure is off (MEDIAGEN_KEEP_SMALL_RESULTS=0)")
        return False
    try:
        from comfy_execution import caching
        cls = caching.RAMPressureCache
        orig = cls.ram_release
        available = caching.virtual_memory_available
        params = inspect.signature(orig).parameters
    except Exception as exc:  # noqa: BLE001
        log.warning("MediaGen: this ComfyUI has no RAMPressureCache.ram_release (%s); small results are not kept", exc)
        return False
    if getattr(orig, "_mediagen", False):
        return True
    if not {"target", "free_active", "min_entry_size"} <= set(params):
        log.warning("MediaGen: RAMPressureCache.ram_release takes %s here, not what 0.49 takes; small results are "
                    "not kept", list(params))
        return False
    cls.ram_release = wrap(orig, available)
    log.info("MediaGen: small results (under %d MB) stay in the cache when RAM is short", KEEP_BELOW // 2 ** 20)
    return True
