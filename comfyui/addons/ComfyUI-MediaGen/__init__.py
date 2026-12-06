"""Small helper nodes for media-gen's ComfyUI graphs (installed by comfyui/addons/install.sh).

MediaGenFitMeshBounds: a refiner such as Direct3D-V3 returns its mesh in its own normalised frame (centred, scaled to
its grid). The texture bake and the game version expect the frame of the TRELLIS.2 / Pixal3D mesh it was refined
from, so the refined mesh is centred and scaled uniformly onto the reference mesh's bounding box (what Hi3D does
inside its own decoder). Axes are not changed: both meshes are glTF Y-up with the front on +Z.

MediaGenFreeVRAM: passes its input on unchanged after unloading every model from VRAM. media-mcp puts it on the
latent link into each big decode (FREE_BEFORE_DECODE), because ComfyUI's legacy memory path (--disable-dynamic-vram)
keeps the sampler's model on the card while the decode runs. It is never cached, so it runs on every prompt.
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


class MediaGenExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [MediaGenFitMeshBounds, MediaGenFreeVRAM]


async def comfy_entrypoint() -> MediaGenExtension:
    return MediaGenExtension()
