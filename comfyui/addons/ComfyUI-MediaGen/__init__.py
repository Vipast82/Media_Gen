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
"""
from __future__ import annotations

import logging

import torch
from comfy_api.latest import IO, ComfyExtension, Types
from typing_extensions import override

log = logging.getLogger("ComfyUI-MediaGen")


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
