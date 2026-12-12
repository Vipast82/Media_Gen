"""Quality settings applied to every ComfyUI graph just before it is queued (5.44.0).

One place for the per-model settings the research pass found, so every builder (built-in, engines26, private presets,
3D) gets them without each one repeating the logic:

* Video VAEs decode in bf16 (VAE_VIDEO_DTYPE, default "bf16"). The global --fp32-vae flag stays on for the picture
  VAEs (FLUX.2 / Qwen / Krea colours are cleaner in fp32), but the LTX and Wan video VAEs were trained and released in
  bf16: in fp32 their tiled decodes take about twice the VRAM and time on a 16 GB card for no visible gain. The pass
  routes each video VAE through ComfyUI's VAEComputeDtype node, so only that branch changes.
* SeedVR2 colour correction (SEEDVR2_COLOR, default "lab"): the upscaler drifts colours a little; CIELAB transfer from
  the resized original keeps them and keeps the new detail. The templates had it off.
* Empty prompt guard (PROMPT_GUARD, default on): the in-graph prompt enhancers (Klein's, Krea's, Stable Audio's,
  LTX-2.3's Gemma) can return an empty or one-word answer when they run out of budget, and the model then renders an
  empty prompt. Each enhancer that feeds an on/off switch gets a check: under 20 characters of text, the switch takes
  the prompt as written instead.

polish(graph, have) rewrites a graph in place and returns a list of what it changed. `have(class_name)` says whether
ComfyUI has a node, so a graph never fails on an older ComfyUI.
"""
from __future__ import annotations

import os
from typing import Callable, Optional

DTYPE_NODE = "VAEComputeDtype"
# file-name pieces of the video VAEs (lower case); the LTX-2.3 checkpoint carries its VAE as output 2
VIDEO_VAE_KEYS = ("ltx-2.5-video-vae", "ltx-2.3", "ltx-2-", "ltxv", "wan_2.1_vae", "wan2_1_vae", "wan2.1_vae",
                  "wan_2.2_vae", "wan2_2_vae")
AUDIO_HINTS = ("audio",)               # an LTX audio VAE stays as it is
SEEDVR2_POST = "SeedVR2PostProcessing"
SEEDVR2_METHODS = ("lab", "wavelet", "adain", "none")


def video_vae_dtype() -> str:
    v = os.environ.get("VAE_VIDEO_DTYPE", "bf16").strip().lower()
    return v if v in ("fp32", "fp16", "bf16") else ""        # "default", "off", "" = leave the VAE alone


def seedvr2_color() -> str:
    v = os.environ.get("SEEDVR2_COLOR", "lab").strip().lower()
    return v if v in SEEDVR2_METHODS else "lab"


def _is_video_vae(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in VIDEO_VAE_KEYS) and not any(h in low for h in AUDIO_HINTS)


def _new_id(graph: dict, used: set) -> str:
    nums = [int(k) for k in list(graph) + list(used) if str(k).isdigit()]
    i = max(nums, default=0) + 1
    while str(i) in graph or str(i) in used:
        i += 1
    used.add(str(i))
    return str(i)


def video_vae_sources(graph: dict) -> list[tuple[str, int]]:
    """(node id, output index) of every video VAE a graph loads."""
    out = []
    for nid, node in graph.items():
        if not isinstance(node, dict):
            continue
        cls, inp = node.get("class_type"), node.get("inputs") or {}
        if cls == "VAELoader" and isinstance(inp.get("vae_name"), str) and _is_video_vae(inp["vae_name"]):
            out.append((str(nid), 0))
        elif cls == "VAELoaderKJ" and isinstance(inp.get("vae_name"), str) and _is_video_vae(inp["vae_name"]):
            out.append((str(nid), 0))
        elif cls == "CheckpointLoaderSimple" and isinstance(inp.get("ckpt_name"), str) \
                and inp["ckpt_name"].lower().startswith(("ltx-2.3", "ltx-2-", "ltxv")):
            out.append((str(nid), 2))
    return out


def add_vae_dtype(graph: dict, dtype: str) -> int:
    """Route every reader of a video VAE through one VAEComputeDtype node per VAE. Returns how many were added."""
    if not dtype or any(isinstance(n, dict) and n.get("class_type") == DTYPE_NODE for n in graph.values()):
        return 0
    used: set = set()
    added = 0
    for src, idx in video_vae_sources(graph):
        readers = []
        for nid, node in graph.items():
            if not isinstance(node, dict):
                continue
            for key, val in (node.get("inputs") or {}).items():
                if isinstance(val, list) and len(val) == 2 and str(val[0]) == src and int(val[1]) == idx:
                    readers.append((nid, key))
        if not readers:
            continue
        new = _new_id(graph, used)
        graph[new] = {"class_type": DTYPE_NODE, "inputs": {"vae": [src, idx], "dtype": dtype},
                      "_meta": {"title": f"Video VAE in {dtype} (media-gen)"}}
        for nid, key in readers:
            graph[nid]["inputs"][key] = [new, 0]
        added += 1
    return added


def set_seedvr2_color(graph: dict, method: str) -> int:
    n = 0
    for node in graph.values():
        if isinstance(node, dict) and node.get("class_type") == SEEDVR2_POST:
            inp = node.setdefault("inputs", {})
            if inp.get("color_correction_method") != method:
                inp["color_correction_method"] = method
                n += 1
    return n


GUARD_PATTERN = r"\w[\s\S]{18,}\w"          # at least 20 characters, starting and ending in a word character


def guard_enabled() -> bool:
    return os.environ.get("PROMPT_GUARD", "1").strip().lower() not in ("0", "false", "no", "off", "")


def add_prompt_guards(graph: dict) -> int:
    """For every TextGenerate* node that a ComfySwitchNode takes as on_true (the enhancer branch), put a second
    switch in between that falls back to the switch's on_false (the prompt as written) when the generated text is
    empty. Lazy switches: nothing extra runs when the enhancer is off."""
    used: set = set()
    added = 0
    for sid in list(graph):
        sw = graph[sid]
        if not isinstance(sw, dict) or sw.get("class_type") != "ComfySwitchNode":
            continue
        inp = sw.get("inputs") or {}
        on_true, on_false = inp.get("on_true"), inp.get("on_false")
        if not (isinstance(on_true, list) and isinstance(on_false, list)):
            continue
        src = graph.get(str(on_true[0])) or {}
        if not str(src.get("class_type", "")).startswith("TextGenerate"):
            continue
        if (sw.get("_meta") or {}).get("guard"):
            continue
        m = _new_id(graph, used)
        graph[m] = {"class_type": "RegexMatch", "inputs": {"string": list(on_true), "regex_pattern": GUARD_PATTERN,
                                                          "case_insensitive": True, "multiline": False, "dotall": False},
                    "_meta": {"title": "Enhanced prompt not empty? (media-gen)"}}
        g = _new_id(graph, used)
        graph[g] = {"class_type": "ComfySwitchNode", "inputs": {"switch": [m, 0], "on_true": list(on_true),
                                                                "on_false": list(on_false)},
                    "_meta": {"title": "Enhanced prompt or the prompt as written (media-gen)", "guard": True}}
        inp["on_true"] = [g, 0]
        added += 1
    return added


# ------------------------------------------------------------------ fast attention for long video models (5.45.8)
ATTN_NODE = "ModelAttentionBackend"
ATTN_KITCHEN = "comfy kitchen attention"
# file-name pieces of the big video diffusion models where attention is most of the time (lower case)
ATTN_MODEL_KEYS = ("wan2", "wan_2", "infinitetalk", "ltx-2", "ltxv")


def attn_mode() -> str:
    """ATTN_BACKEND: "auto" (default) = Comfy Kitchen INT8 attention on the big video models when ComfyUI offers it;
    "off" = leave PyTorch attention; "all" = every diffusion model loader."""
    v = os.environ.get("ATTN_BACKEND", "auto").strip().lower()
    return v if v in ("auto", "off", "all") else "auto"


def attn_sources(graph: dict, every: bool = False) -> list[tuple[str, int]]:
    """(node id, output index) of the MODEL outputs to patch: UNETLoader / CheckpointLoaderSimple of a video model."""
    out = []
    for nid, node in graph.items():
        if not isinstance(node, dict):
            continue
        cls, inp = node.get("class_type"), node.get("inputs") or {}
        name = str(inp.get("unet_name") or inp.get("ckpt_name") or "").lower()
        if cls not in ("UNETLoader", "CheckpointLoaderSimple", "UnetLoaderGGUF") or not name:
            continue
        if every or any(k in name for k in ATTN_MODEL_KEYS):
            out.append((str(nid), 0))
    return out


def add_attention(graph: dict, choice: str, every: bool = False) -> int:
    """Put one ModelAttentionBackend node after each video model loader and move its readers onto it."""
    if any(isinstance(n, dict) and n.get("class_type") == ATTN_NODE for n in graph.values()):
        return 0
    used: set = set()
    added = 0
    for src, idx in attn_sources(graph, every):
        readers = []
        for nid, node in graph.items():
            if not isinstance(node, dict):
                continue
            for key, val in (node.get("inputs") or {}).items():
                if isinstance(val, list) and len(val) == 2 and str(val[0]) == src and int(val[1]) == idx:
                    readers.append((nid, key))
        if not readers:
            continue
        new = _new_id(graph, used)
        graph[new] = {"class_type": ATTN_NODE, "inputs": {"model": [src, idx], "attention": choice},
                      "_meta": {"title": "Fast attention (media-gen)"}}
        for nid, key in readers:
            graph[nid]["inputs"][key] = [new, 0]
        added += 1
    return added


def polish(graph: dict, have: Callable[[str], bool], options: Optional[Callable[[str, str], list]] = None) -> list[str]:
    """Apply the quality settings to one graph in place; returns short notes of what changed. `options(cls, input)`
    lists a node input's choices (for the attention backend, whose fast choice only shows when it is installed)."""
    notes: list[str] = []
    if not isinstance(graph, dict):
        return notes
    mode = attn_mode()
    if mode != "off" and options is not None and attn_sources(graph, mode == "all") and have(ATTN_NODE):
        try:
            ok = ATTN_KITCHEN in [str(o).lower() for o in (options(ATTN_NODE, "attention") or [])]
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            k = add_attention(graph, ATTN_KITCHEN, mode == "all")
            if k:
                notes.append(f"{k} model(s) on INT8 attention")
    dtype = video_vae_dtype()
    if dtype and video_vae_sources(graph) and have(DTYPE_NODE):
        k = add_vae_dtype(graph, dtype)
        if k:
            notes.append(f"{k} video VAE(s) in {dtype}")
    if any(isinstance(n, dict) and n.get("class_type") == SEEDVR2_POST for n in graph.values()):
        k = set_seedvr2_color(graph, seedvr2_color())
        if k:
            notes.append(f"SeedVR2 colour correction {seedvr2_color()}")
    if guard_enabled() and have("RegexMatch") and have("ComfySwitchNode"):
        k = add_prompt_guards(graph)
        if k:
            notes.append(f"{k} empty-prompt guard(s)")
    return notes
