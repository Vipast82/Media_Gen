"""Small helper nodes for media-gen's ComfyUI graphs (installed by comfyui/addons/install.sh).

MediaGenFitMeshBounds: a refiner such as Direct3D-V3 returns its mesh in its own normalised frame (centred, scaled to
its grid). The texture bake and the game version expect the frame of the TRELLIS.2 / Pixal3D mesh it was refined
from, so the refined mesh is centred and scaled uniformly onto the reference mesh's bounding box (what Hi3D does
inside its own decoder). Axes are not changed: both meshes are glTF Y-up with the front on +Z.

MediaGenFreeVRAM: passes its input on unchanged after unloading every model from VRAM. media-mcp puts it on the
latent link into each big decode (FREE_BEFORE_DECODE), because ComfyUI's legacy memory path (--disable-dynamic-vram)
keeps the sampler's model on the card while the decode runs. It is never cached, so it runs on every prompt.

MediaGenD3DGuidance (5.47.0): frequency-decoupled guidance for ComfyUI's Direct3D-V3 (Sadat et al., arXiv 2506.19713,
as MostAadTech's Direct3D-V3 nodes apply it). The guidance difference of each 8x8x8 SDF patch is split into a low-pass
part (3x3x3 box filter inside the patch) and the rest; the low part gets the KSampler's CFG, the fine relief
high_scale. On x0 predictions, like the original sampler. "apg" (adaptive projected guidance) is the gentler option.

POST /mediagen/release_ram (5.62.2): what /free does (unload every model, clear the node cache) and then hand the system
RAM back: the CUDA pinned-host cache PyTorch keeps for weight transfers is emptied and glibc trims its heap, which
/free leaves in place (media-comfyui still held 27 GB after a /free, 2026-12-21). Refuses while a prompt runs.
Answers {"ok", "rss_before_gb", "rss_after_gb", "cgroup_after_gb", "steps": [...]}.

warm_load.py (5.62.6): before a model's weights are copied out of its memory-mapped file, the pages are read from disk
on 4 threads (the mmap path alone reads this box's model drive at 0.84 GB/s). MEDIAGEN_WARM_LOAD=0 turns it off.

keep_small.py (5.63.6): when RAM is short ComfyUI drops every cached result of the running prompt, the few-MB latents
and conditionings too, and then runs their nodes again; the small ones are kept. MEDIAGEN_KEEP_SMALL_RESULTS=0 turns
it off.
"""
from __future__ import annotations

import logging

import torch
from comfy_api.latest import IO, ComfyExtension, Types
from typing_extensions import override

log = logging.getLogger("ComfyUI-MediaGen")


def _rss_gb() -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 2**20, 2)
    except OSError:
        pass
    return -1.0


def _cgroup_gb() -> float:
    for f in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            return round(int(open(f).read().strip()) / 2**30, 2)
        except (OSError, ValueError):
            continue
    return -1.0


class Busy(RuntimeError):
    """5.63.0: a prompt is running (HTTP 409). Its own class, so that another RuntimeError (a CUDA error) is no
    longer reported as 'a prompt is running'."""


def release_ram(wait_s: float = 20.0) -> dict:
    """Unload, clear the cache (through the prompt worker's own flags, as /free does), then empty the pinned-host
    cache and trim the heap. -> the report (see the module text). Raises Busy (a RuntimeError) while a prompt runs."""
    import ctypes
    import gc
    import time

    import comfy.model_management as mm
    from server import PromptServer
    q = PromptServer.instance.prompt_queue
    running, _pending = q.get_current_queue()
    if running:
        raise Busy("a prompt is running")
    before = _rss_gb()
    steps = []
    q.set_flag("unload_models", True)
    q.set_flag("free_memory", True)
    t0 = time.time()
    while getattr(q, "flags", {}) and time.time() - t0 < wait_s:     # the worker takes the flags within a second idle
        time.sleep(0.25)
    # 5.63.0: asked again. A prompt that started during the wait keeps the worker busy, so the flags are still set,
    # and unloading here (from this thread) would pull the models out from under it. The flags stay: the worker
    # frees when that prompt ends. Nothing else below is done either while a prompt runs.
    running, _pending = q.get_current_queue()
    if running:
        raise Busy("a prompt started while waiting; the prompt worker frees the models when it ends")
    steps.append("models unloaded and node cache cleared" if not getattr(q, "flags", {}) else
                 "the prompt worker did not take the free flags in time (unloaded here instead)")
    if getattr(q, "flags", {}):
        mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache(True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        host_empty = getattr(torch._C, "_host_emptyCache", None)
        if host_empty is not None:
            try:
                host_empty()
                steps.append("CUDA pinned-host cache emptied")
            except Exception as exc:  # noqa: BLE001
                steps.append(f"pinned-host cache: {exc}")
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        steps.append("heap trimmed")
    except (OSError, AttributeError) as exc:
        steps.append(f"malloc_trim: {exc}")
    after = _rss_gb()
    rep = {"ok": True, "rss_before_gb": before, "rss_after_gb": after, "cgroup_after_gb": _cgroup_gb(), "steps": steps}
    log.info("MediaGen release_ram: RSS %.1f -> %.1f GB (%s)", before, after, "; ".join(steps))
    return rep


def _add_routes() -> None:
    try:
        from aiohttp import web
        from server import PromptServer
        routes = PromptServer.instance.routes
    except Exception as exc:  # noqa: BLE001
        log.warning("MediaGen: no /mediagen/release_ram route (%s)", exc)
        return

    @routes.post("/mediagen/release_ram")
    async def _release(request):
        import asyncio
        try:
            rep = await asyncio.get_running_loop().run_in_executor(None, release_ram)
        except Busy as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=409)
        except Exception as exc:  # noqa: BLE001      5.63.0: any other error is said as it is, not as "busy"
            log.exception("MediaGen release_ram failed")
            return web.json_response({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}, status=500)
        return web.json_response(rep)


_add_routes()


def _warm_loads() -> None:
    """5.62.6: model weights are read from disk on several threads before ComfyUI copies them (warm_load.py)."""
    try:
        try:
            from . import warm_load
        except ImportError:                      # loaded as a plain file, not as a package
            import importlib.util
            import os
            spec = importlib.util.spec_from_file_location(
                "mediagen_warm_load", os.path.join(os.path.dirname(os.path.abspath(__file__)), "warm_load.py"))
            warm_load = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(warm_load)
        warm_load.install()
    except Exception as exc:  # noqa: BLE001
        log.warning("MediaGen: warm model loading is off (%s)", exc)


_warm_loads()


def _keep_small_results() -> None:
    """5.63.6: small results stay in the cache when RAM is short, so their nodes are not run again (keep_small.py)."""
    try:
        try:
            from . import keep_small
        except ImportError:                      # loaded as a plain file, not as a package
            import importlib.util
            import os
            spec = importlib.util.spec_from_file_location(
                "mediagen_keep_small", os.path.join(os.path.dirname(os.path.abspath(__file__)), "keep_small.py"))
            keep_small = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(keep_small)
        keep_small.install()
    except Exception as exc:  # noqa: BLE001
        log.warning("MediaGen: small results are not kept under RAM pressure (%s)", exc)


_keep_small_results()


def _item(mesh, index: int = 0):
    """(vertices [N, 3], faces [M, 3]) of one batch item, cut to its real length in a padded batch."""
    vertices, faces = mesh.vertices, mesh.faces
    if vertices.dim() == 2:
        return vertices, faces
    i = index if vertices.shape[0] > index else 0
    if getattr(mesh, "vertex_counts", None) is not None:
        return vertices[i, :int(mesh.vertex_counts[i])], faces[i, :int(mesh.face_counts[i])]
    return vertices[i], faces[i]


def fit_bounds(vertices: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    lo, hi = vertices.min(dim=0).values, vertices.max(dim=0).values
    rlo, rhi = reference.min(dim=0).values, reference.max(dim=0).values
    extent = (hi - lo).max()
    if not torch.isfinite(extent) or extent <= 0:
        raise ValueError("MediaGenFitMeshBounds: the mesh has no extent")
    scale = (rhi - rlo).max() / extent
    return (vertices - (lo + hi) / 2) * scale + (rlo + rhi) / 2


class MediaGenFitMeshBounds(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MediaGenFitMeshBounds",
            display_name="Fit Mesh to Reference Bounds (media-gen)",
            category="3d/media-gen",
            description="Centre and scale a mesh uniformly onto another mesh's bounding box (no rotation).",
            inputs=[IO.Mesh.Input("mesh"), IO.Mesh.Input("reference")],
            outputs=[IO.Mesh.Output(display_name="mesh")],
        )

    @classmethod
    def execute(cls, mesh, reference) -> IO.NodeOutput:
        v, f = _item(mesh)
        rv, _ = _item(reference)
        out = fit_bounds(v.float(), rv.to(v.device).float())
        log.info("fitted %d vertices onto the reference bounds", out.shape[0])
        return IO.NodeOutput(Types.MESH(vertices=out[None].contiguous(), faces=f[None].contiguous()))


class MediaGenFreeVRAM(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MediaGenFreeVRAM",
            display_name="Free VRAM (media-gen)",
            category="MediaGen",
            description="Unload every model from VRAM, then pass the value on unchanged (put it before a big decode).",
            inputs=[IO.AnyType.Input("value"), IO.AnyType.Input("extra", optional=True)],
            outputs=[IO.AnyType.Output(display_name="value"), IO.AnyType.Output(display_name="extra")],
            not_idempotent=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")          # never equal to itself: the node runs on every prompt

    @classmethod
    def execute(cls, value, extra=None) -> IO.NodeOutput:
        import gc

        import comfy.model_management as mm
        dev = mm.get_torch_device()
        before = mm.get_free_memory(dev)
        mm.unload_all_models()
        mm.soft_empty_cache(True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        after = mm.get_free_memory(dev)
        log.info("MediaGenFreeVRAM: freed %.0f MB of VRAM before the decode (%.0f MB free now)",
                 (after - before) / 2**20, after / 2**20)
        return IO.NodeOutput(value, extra)


PATCH = 8                     # Direct3D-V3 latents: [batch, 8^3 SDF samples, patches, 1]


def _lowpass(x: torch.Tensor) -> torch.Tensor:
    b, c, n = x.shape[0], x.shape[1], x.shape[2]
    if c != PATCH ** 3:
        raise ValueError(f"MediaGenD3DGuidance expects Direct3D-V3 latents ({PATCH ** 3} channels), got {c}")
    v = x.float().reshape(b, c, -1).permute(0, 2, 1).reshape(-1, 1, PATCH, PATCH, PATCH)
    low = torch.nn.functional.avg_pool3d(v, 3, stride=1, padding=1, count_include_pad=False)
    return low.reshape(b, -1, c).permute(0, 2, 1).reshape(x.shape)


def guided(cond: torch.Tensor, uncond: torch.Tensor, scale: float, mode: str, high_scale: float,
           apg_eta: float = 0.0) -> torch.Tensor:
    """Guided x0 from the conditional and unconditional x0 predictions."""
    if mode == "cfg" or scale == 1.0:
        return uncond + scale * (cond - uncond)
    c = cond.float()
    diff = c - uncond.float()
    if mode == "fdg":
        low = _lowpass(diff)
        return (c + (scale - 1.0) * low + (high_scale - 1.0) * (diff - low)).to(cond.dtype)
    if mode == "apg":                 # per patch: drop the part of the difference parallel to the prediction
        unit = c / c.norm(dim=1, keepdim=True).clamp_min(1e-8)
        par = (diff * unit).sum(1, keepdim=True) * unit
        return (c + (scale - 1.0) * ((diff - par) + apg_eta * par)).to(cond.dtype)
    raise ValueError(f"unknown guidance mode {mode}")


class MediaGenD3DGuidance(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MediaGenD3DGuidance",
            display_name="Direct3D-V3 Guidance (media-gen)",
            category="3d/media-gen",
            description="Frequency-decoupled (fdg) or adaptive projected (apg) guidance for Direct3D-V3: more guidance on "
                        "the fine surface relief than on the overall shape. The KSampler's cfg is the low-frequency scale.",
            inputs=[IO.Model.Input("model"),
                    IO.Combo.Input("mode", options=["fdg", "apg", "cfg"], default="fdg"),
                    IO.Float.Input("high_scale", default=9.0, min=1.0, max=20.0, step=0.1,
                                   tooltip="fdg: guidance on the fine relief (the KSampler's cfg guides the rest)")],
            outputs=[IO.Model.Output()],
        )

    @classmethod
    def execute(cls, model, mode, high_scale) -> IO.NodeOutput:
        m = model.clone()
        if mode == "cfg":
            return IO.NodeOutput(m)

        def cfg_fn(args):
            x = args["input"]
            out = guided(args["cond_denoised"], args["uncond_denoised"], float(args["cond_scale"]), mode,
                         float(high_scale))
            return x - out
        m.set_model_sampler_cfg_function(cfg_fn, disable_cfg1_optimization=False)
        return IO.NodeOutput(m)


class MediaGenExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [MediaGenFitMeshBounds, MediaGenFreeVRAM, MediaGenD3DGuidance]


async def comfy_entrypoint() -> MediaGenExtension:
    return MediaGenExtension()
