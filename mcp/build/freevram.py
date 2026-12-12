"""Unload every model from VRAM right before the big decodes of a graph.

ComfyUI's legacy memory path (--disable-dynamic-vram, needed on driver 590.44) leaves the sampler's model in VRAM when
the decode starts: the 14 GB LTX transformer at VAEDecodeTiled, the TRELLIS.2 model at VaeDecodeShapeTrellis. The
decode then runs out of VRAM. The MediaGenFreeVRAM node (ComfyUI-MediaGen pack) passes its input on unchanged after
unloading every model, so putting it on the latent link into each decode frees the card first.

add_free_vram(graph) rewrites a graph in place: for every decode (and every heavy custom step that loads its own model
outside ComfyUI's memory manager) the latent/mesh link is routed through one MediaGenFreeVRAM node. Decodes that read
the same output share one node. The graph is otherwise unchanged; nodes that read the original output still do.
"""
from __future__ import annotations

import os

NODE = "MediaGenFreeVRAM"

# class -> the input that carries what the heavy model produced
DECODE_INPUTS = {
    "VAEDecode": "samples",
    "VAEDecodeTiled": "samples",
    "VAEDecodeAudio": "samples",
    "VAEDecodeAudioTiled": "samples",
    "LTXVAudioVAEDecode": "samples",
    "VSRDecode": "samples",
    "VaeDecodeStructureTrellis2": "samples",
    "VaeDecodeShapeTrellis": "samples",
    "VaeDecodeTextureTrellis": "samples",
    "VAEDecodeHi3D": "samples",
    # custom 3D refiners load their own weights outside ComfyUI's memory manager: free the TRELLIS.2 model first
    "Direct3DV3RefineMesh": "coarse_mesh",
    "Direct3DV3RefineMeshMultiview": "coarse_mesh",
    "Hi3DRefineStage": "mesh",
    # the built-in Direct3D-V3 chain voxelises and runs its SDF on the GPU outside ComfyUI's accounting (5.45.2)
    "Direct3DV3UpsampleStage": "samples",
    "Direct3DV3Decode": "samples",
    # HunyuanVideo-Foley moves its own models onto the GPU: unload the previous job's models first (5.45.2)
    "HunyuanFoleySampler": "hunyuan_model",
}
# a Hi3D pass that refines the previous pass's mesh needs no unload of its own (the decode before it did that)
_SKIP_FROM = {"Hi3DRefineStage": {"VAEDecodeHi3D", NODE},
              # Ming's audio decode is tiny; freeing before each line reloaded the 8 GB model for every line
              "VAEDecodeAudio": {"MingTTS"}}


def enabled() -> bool:
    return os.environ.get("FREE_BEFORE_DECODE", "1").strip().lower() not in ("0", "false", "no", "off", "")


def _new_id(graph: dict, used: set) -> str:
    nums = [int(k) for k in list(graph) + list(used) if str(k).isdigit()]
    i = max(nums, default=0) + 1
    while str(i) in graph or str(i) in used:
        i += 1
    used.add(str(i))
    return str(i)


def add_free_vram(graph: dict) -> int:
    """Route each decode's input through a MediaGenFreeVRAM node. Returns how many nodes were added."""
    if not isinstance(graph, dict) or any(isinstance(n, dict) and n.get("class_type") == NODE for n in graph.values()):
        return 0
    shared: dict[tuple, str] = {}
    used: set = set()
    for nid in list(graph):
        node = graph[nid]
        if not isinstance(node, dict):
            continue
        cls = node.get("class_type")
        name = DECODE_INPUTS.get(cls)
        inputs = node.get("inputs") or {}
        link = inputs.get(name) if name else None
        if not (isinstance(link, list) and len(link) == 2 and str(link[0]) in graph):
            continue
        src_cls = (graph.get(str(link[0])) or {}).get("class_type")
        if src_cls in _SKIP_FROM.get(cls, ()):
            continue
        key = (str(link[0]), int(link[1]))
        if key not in shared:
            fid = _new_id(graph, used)
            graph[fid] = {"class_type": NODE, "inputs": {"value": [key[0], key[1]]},
                          "_meta": {"title": f"Free VRAM before {cls}"}}
            shared[key] = fid
        inputs[name] = [shared[key], 0]
    return len(shared)
