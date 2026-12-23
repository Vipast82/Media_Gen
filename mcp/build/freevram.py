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


# ------------------------------------------------------------------ 5.65.1: before sampling, for models larger than the card
# Seen on the server (Wan Dancer, 16 GB card, 2026-12-23): ComfyUI loaded the 18 GB model with the text encoder
# (6.4 GB), CLIP vision and the VAE still on the card: "loaded partially; 5148 MB usable, 4946 MB loaded, 12546 MB
# offloaded". A model that cannot fit whole is given what is free at that moment, and nothing is unloaded to make
# room for more of it. The encoders left the card later, and 8.6 GB then sat unused for the whole of the sampling
# (135-150 s a step). With every model unloaded just before the sampler asks for its own, the model gets the card.
SAMPLER_INPUTS = {"SamplerCustom": "latent_image", "SamplerCustomAdvanced": "latent_image", "KSampler": "latent_image",
                  "KSamplerAdvanced": "latent_image"}
# UNET files (lower case, by how the name starts) too large to sit on a 16 GB card beside their text encoder
BIG_UNETS = ("wan2.2_dancer_14b", "wan2.1_14b_scail_2", "wan_animate_2", "wan2.2_s2v_14b")


def sampling_enabled() -> bool:
    """5.65.2: off unless FREE_BEFORE_SAMPLING=1. Measured on the server with the step on: Wan Animate 2 took 499 s
    and 467 s for a 77-frame window against 454 s without it, and SCAIL-2 335 s for an 81-frame chunk both ways.
    After freeing 9 GB the model still got 7.6 GB of the card: ComfyUI keeps the rest for the sampling itself, so
    how much of the model sits on the card was never what set the speed."""
    return os.environ.get("FREE_BEFORE_SAMPLING", "0").strip().lower() in ("1", "true", "yes", "on")


def big_model(graph: dict) -> bool:
    extra = tuple(x.strip().lower() for x in os.environ.get("FREE_BEFORE_SAMPLING_MODELS", "").split(",") if x.strip())
    for node in graph.values():
        if isinstance(node, dict) and node.get("class_type") == "UNETLoader":
            name = str((node.get("inputs") or {}).get("unet_name") or "").lower()
            if name.startswith(BIG_UNETS + extra):
                return True
    return False


def add_free_before_sampling(graph: dict) -> int:
    """In a graph that loads one of BIG_UNETS: route each sampler's latent through a MediaGenFreeVRAM node. The
    latent comes from the node that built the conditioning (the ...ToVideo node), so every encoder has finished by
    then. Samplers that read the same latent share one node. Returns how many were added."""
    if not isinstance(graph, dict) or not big_model(graph):
        return 0
    shared: dict[tuple, str] = {}
    used: set = set()
    for nid in list(graph):
        node = graph[nid]
        if not isinstance(node, dict):
            continue
        name = SAMPLER_INPUTS.get(node.get("class_type"))
        inputs = node.get("inputs") or {}
        link = inputs.get(name) if name else None
        if not (isinstance(link, list) and len(link) == 2 and str(link[0]) in graph):
            continue
        if (graph.get(str(link[0])) or {}).get("class_type") == NODE:
            continue                                   # already there (a graph is prepared once, but be safe)
        key = (str(link[0]), int(link[1]))
        if key not in shared:
            fid = _new_id(graph, used)
            graph[fid] = {"class_type": NODE, "inputs": {"value": [key[0], key[1]]},
                          "_meta": {"title": "Free VRAM before sampling"}}
            shared[key] = fid
        inputs[name] = [shared[key], 0]
    return len(shared)
