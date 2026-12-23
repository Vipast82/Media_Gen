"""Game-asset tools (v5.25): seamless PBR textures, icon sets, sprite sheets, character turnaround sheets and video
upscaling. Each is one job on the GPU lane that runs several ComfyUI prompts in a row (each step is remembered, so a
restart of media-mcp resumes where it was) plus CPU work in between.

generate_texture       FLUX 3 Klein draws the texture; the offset-and-cut method (texture_ops) makes it tile; Klein
                       repaints just the two cut lines (masked, differential diffusion); PBR maps follow on the CPU.
generate_icon_set      one Klein picture per item with one shared style (and seed), BiRefNet cut-outs, packed into
                       1024 px atlases with a JSON map and a Luau module for ImageRectOffset.
generate_sprite_sheet  a character (given, or drawn first) redrawn in each pose with Klein edit, cut out, scaled
                       alike and standing on one baseline, laid out as a grid, a strip or a Roblox flipbook.
create_character_sheet the same character from several angles: Qwen-Image-Edit 2511 with the Multiple-Angles LoRA
                       (Apache-2.0) when installed, else Klein edit; a labelled sheet plus each view.
upscale_video          SeedVR2 3B (Apache-2.0) in segments, each split into temporal chunks that fit the card; the
                       original sound is put back."""
from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Literal, Optional

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import texture_ops as T

S = None
log = logging.getLogger("media-mcp")

QWEN_ANGLE_FILES = {
    "unet": "qwen_image_edit_2511_int8_convrot.safetensors",
    "clip": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
    "vae": "qwen_image_vae.safetensors",
    "lightning": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
    "angles": "qwen-image-edit-2511-multiple-angles-lora.safetensors",
}
# the LoRA's own camera vocabulary: <sks> [azimuth] [elevation] [distance]
VIEWS = {
    "front": (0, "front view", "Front"), "front-right": (45, "front-right quarter view", "Front right"),
    "right": (90, "right side view", "Right"), "back-right": (135, "back-right quarter view", "Back right"),
    "back": (180, "back view", "Back"), "back-left": (225, "back-left quarter view", "Back left"),
    "left": (270, "left side view", "Left"), "front-left": (315, "front-left quarter view", "Front left"),
}
ATLAS = 1024            # Roblox shows uploaded images at up to 1024 x 1024
SEEDVR2_3B = "seedvr2_3b_int8_convrot.safetensors"
SEEDVR2_VAE = "seedvr2_ema_vae_fp16.safetensors"
# RelayVSR (ComfyUI core nodes RelayVSRConditioning + VSRDecode): the factor is fixed by the checkpoint pair
RELAYVSR = {2: ("relayvsr_x2_lightx2v_int8_convrot.safetensors", "relayvsr_flash_vae_x2_fp32.safetensors"),
            4: ("relayvsr_x4_int8_convrot.safetensors", "relayvsr_flash_vae_x4_fp32.safetensors")}
RELAYVSR_NODES = ("RelayVSRConditioning", "VSRDecode")
_NODE_CACHE: dict = {}
# pixels x frames one upscale segment may hold in system RAM (decoded frames are float tensors in ComfyUI)
SEGMENT_PIXEL_FRAMES = 240 * 1920 * 1080


def _studio():
    import studio
    return studio


# ================================================================== graphs
def build_klein_inpaint(p: dict, prefix: str, names: dict) -> dict:
    """FLUX 3 Klein repaints only the white part of a mask (differential diffusion: grey = partly). Built on the
    captured Klein text-to-image graph, with its empty latent swapped for the encoded picture."""
    g = S.load_workflow("klein_t2i.json")
    g["18:17"]["inputs"]["value"] = p["prompt"]
    g["18:16"]["inputs"]["switch"] = False                         # the prompt as written
    g["18:7"]["inputs"]["seed"] = int(p["seed"])
    g["18:7"]["inputs"]["denoise"] = float(p["denoise"])
    g["700"] = {"class_type": "LoadImage", "inputs": {"image": names["image"]}}
    g["701"] = {"class_type": "LoadImage", "inputs": {"image": names["mask"]}}
    g["702"] = {"class_type": "ImageToMask", "inputs": {"image": ["701", 0], "channel": "red"}}
    g["703"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["700", 0], "vae": ["18:3", 0]}}
    g["704"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["703", 0], "mask": ["702", 0]}}
    g["705"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": ["18:1", 0], "strength": 1.0}}
    g["18:7"]["inputs"]["latent_image"] = ["704", 0]
    g["18:7"]["inputs"]["model"] = ["705", 0]
    for nid in ("18:6", "19"):                                    # the empty latent and its size picker
        g.pop(nid, None)
    g["9"]["inputs"]["images"] = ["18:8", 0]
    g["9"]["inputs"]["filename_prefix"] = prefix
    return g


def build_qwen_angle(p: dict, prefix: str, names: dict) -> dict:
    """Qwen-Image-Edit 2511 + Multiple-Angles LoRA + Lightning 4-step LoRA (ComfyUI's template_qwen_multiangle)."""
    f = QWEN_ANGLE_FILES
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": names["image"]}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": f["unet"], "weight_dtype": "default"}},
        "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": f["angles"], "strength_model": 1.0, "model": ["2", 0]}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"shift": 3.1, "sampling": "flow", "model": ["3", 0]}},
        "5": {"class_type": "CFGNorm", "inputs": {"strength": 1.0, "pre_cfg": False, "model": ["4", 0]}},
        "6": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": f["lightning"], "strength_model": 1.0, "model": ["5", 0]}},
        "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": f["clip"], "type": "qwen_image", "device": "default"}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": f["vae"]}},
        "9": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["1", 0]}},
        "10": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"prompt": "", "clip": ["7", 0], "vae": ["8", 0], "image1": ["9", 0]}},
        "11": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"prompt": p["prompt"], "clip": ["7", 0], "vae": ["8", 0], "image1": ["9", 0]}},
        "12": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"reference_latents_method": "index_timestep_zero", "conditioning": ["10", 0]}},
        "13": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"reference_latents_method": "index_timestep_zero", "conditioning": ["11", 0]}},
        "14": {"class_type": "VAEEncode", "inputs": {"pixels": ["9", 0], "vae": ["8", 0]}},
        "15": {"class_type": "KSampler", "inputs": {"seed": int(p["seed"]), "steps": 4, "cfg": 1.0, "sampler_name": "euler",
                                                    "scheduler": "simple", "denoise": 1.0, "model": ["6", 0], "positive": ["13", 0],
                                                    "negative": ["12", 0], "latent_image": ["14", 0]}},
        "16": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["8", 0]}},
        "17": {"class_type": "SaveImage", "inputs": {"images": ["16", 0], "filename_prefix": prefix}},
    }


QWEN_BATCH_MAX = 8          # pictures per ComfyUI prompt in a character sheet (4 views x 2 takes)


def build_qwen_angles(p: dict, prefix: str, names: dict) -> dict:
    """5.62.5: several views and takes in one prompt. p["shots"] = [(view prompt, seed), ...]; one SaveImage gives the
    pictures in that order. One prompt per picture swapped the 7.9 GB text encoder and the 19.5 GB model in and out
    of a 16 GB card every time (773 s for 8 pictures); this order encodes every view first, then samples everything,
    then decodes (325 s, the same pictures to the pixel, 2026-12-21).

    ComfyUI has no "run this first" link, so every positive also carries the other views' prompts limited to the
    range 1.0-1.0, where they are never sampled: the sampler then needs all of them encoded before it starts. It must
    be 1.0: a flow model treats 0.0 as sigma 1.0, which IS the first step, and the views bleed into each other."""
    shots = [(str(t), int(seed)) for t, seed in p["shots"]]
    g = build_qwen_angle({"prompt": shots[0][0], "seed": shots[0][1]}, prefix, names)
    ref = g["13"]["inputs"]
    sampler = g["15"]
    for k in ("11", "13", "15", "16", "17"):
        g.pop(k)
    texts = list(dict.fromkeys(t for t, _ in shots))
    for i, t in enumerate(texts):
        g[f"e{i}"] = {"class_type": "TextEncodeQwenImageEditPlus",
                      "inputs": dict(g["10"]["inputs"], prompt=t)}
        g[f"r{i}"] = {"class_type": "FluxKontextMultiReferenceLatentMethod",
                      "inputs": dict(ref, conditioning=[f"e{i}", 0])}
    pos = {t: [f"r{i}", 0] for i, t in enumerate(texts)}
    if len(texts) > 1:
        rest = None
        for i in range(len(texts)):
            g[f"z{i}"] = {"class_type": "ConditioningSetTimestepRange",
                          "inputs": {"conditioning": [f"r{i}", 0], "start": 1.0, "end": 1.0}}
            if rest is None:
                rest = [f"z{i}", 0]
            else:
                g[f"c{i}"] = {"class_type": "ConditioningCombine",
                              "inputs": {"conditioning_1": rest, "conditioning_2": [f"z{i}", 0]}}
                rest = [f"c{i}", 0]
        for i, t in enumerate(texts):
            g[f"p{i}"] = {"class_type": "ConditioningCombine",
                          "inputs": {"conditioning_1": [f"r{i}", 0], "conditioning_2": rest}}
            pos[t] = [f"p{i}", 0]
    latent = None
    for i, (t, seed) in enumerate(shots):
        g[f"s{i}"] = {"class_type": "KSampler", "inputs": dict(sampler["inputs"], seed=seed, positive=pos[t])}
        if latent is None:
            latent = [f"s{i}", 0]
        else:
            g[f"b{i}"] = {"class_type": "LatentBatch", "inputs": {"samples1": latent, "samples2": [f"s{i}", 0]}}
            latent = [f"b{i}", 0]
    g["16"] = {"class_type": "VAEDecode", "inputs": {"samples": latent, "vae": ["8", 0]}}
    g["17"] = {"class_type": "SaveImage", "inputs": {"images": ["16", 0], "filename_prefix": prefix}}
    return g


def _draw_sheet_views(client, jid: str, shots: list, image: str) -> None:
    """Draw the sheet's pictures that are not there yet, QWEN_BATCH_MAX per prompt, and remember each as its own step
    (so the per-view loop finds them done). shots: [(step key, view prompt, seed)]. Raises JobCancelled only; on any
    other failure the per-view loop draws what is missing one by one."""
    todo = [x for x in shots if not (_steps(jid).get(x[0]) and Path(_steps(jid)[x[0]]).is_file())]
    if len(todo) < 2:
        return
    work = _studio()._work(jid)
    for n in range(0, len(todo), QWEN_BATCH_MAX):
        part = todo[n:n + QWEN_BATCH_MAX]
        if _studio()._cancelled(jid):
            raise S.JobCancelled()
        _progress(jid, f"drawing {len(part)} pictures in one go (Qwen-Image-Edit 2511 + Multiple Angles)")
        key = f"views_{part[0][0]}"

        def make(part=part, key=key):
            name = S._comfy_upload(client, image, f"mcp_{jid}_{key}{Path(image).suffix.lower()}")
            return build_qwen_angles({"shots": [(t, seed) for _, t, seed in part]}, f"mcp/{jid}/{key}", {"image": name})
        try:
            items = S._outputs(S._comfy_exec(client, jid, key, make), "images")
            if len(items) != len(part):
                raise RuntimeError(f"ComfyUI saved {len(items)} of {len(part)} pictures")
            for (step, _, _), item in zip(part, items):
                dest = work / f"{step}.png"
                S._take(item, dest)
                _remember(jid, step, dest)
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: drawing the views in one go failed (%s); drawing them one by one", jid, exc)
            S._update(jid, pending=None)
            return


def build_seedvr2_video(p: dict, prefix: str, names: dict) -> dict:
    """SeedVR2 3B video upscale (ComfyUI's utility_seedvr2_3b_int8_upscale_video) with temporal chunking on, so a
    segment of any length fits the card; no sound (media-mcp puts the original sound back)."""
    tile = {"tile_size": 512, "overlap": 128, "temporal_size": 64, "temporal_overlap": 8}
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": names["video"]}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "ResizeImageMaskNode", "inputs": {"resize_type": "scale by multiplier",
                                                              "resize_type.multiplier": float(p["multiplier"]),
                                                              "scale_method": "lanczos", "input": ["2", 0]}},
        "4": {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["3", 0]}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": SEEDVR2_VAE}},
        "6": {"class_type": "UNETLoader", "inputs": {"unet_name": SEEDVR2_3B, "weight_dtype": "default"}},
        "7": {"class_type": "VAEEncodeTiled", "inputs": dict(tile, pixels=["4", 0], vae=["5", 0])},
        "8": {"class_type": "SeedVR2TemporalChunk", "inputs": {"latent": ["7", 0], "temporal_overlap": 2, "chunking_mode": "auto"}},
        "9": {"class_type": "SeedVR2Conditioning", "inputs": {"model": ["6", 0], "vae_conditioning": ["8", 0]}},
        "10": {"class_type": "KSampler", "inputs": {"seed": int(p["seed"]), "steps": 1, "cfg": 1.0, "sampler_name": "euler",
                                                    "scheduler": "simple", "denoise": 1.0, "model": ["6", 0], "positive": ["9", 0],
                                                    "negative": ["9", 1], "latent_image": ["8", 0]}},
        "11": {"class_type": "SeedVR2TemporalMerge", "inputs": {"latents": ["10", 0], "temporal_overlap": ["8", 1]}},
        "12": {"class_type": "VAEDecodeTiled", "inputs": dict(tile, samples=["11", 0], vae=["5", 0])},
        "13": {"class_type": "SeedVR2PostProcessing", "inputs": {"images": ["12", 0], "original_resized_images": ["3", 0],
                                                                 "color_correction_method": "none"}},
        "14": {"class_type": "CreateVideo", "inputs": {"images": ["13", 0], "fps": ["2", 2], "bit_depth": ["2", 3],
                                                       "color_space": "sRGB", "codec": "none"}},
        "15": {"class_type": "SaveVideo", "inputs": {"video": ["14", 0], "filename_prefix": prefix, "format": "auto",
                                                     "format.codec": "auto", "codec": "auto"}},
    }


def build_relayvsr_video(p: dict, prefix: str, names: dict) -> dict:
    """RelayVSR video upscale (ComfyUI's utility_relayvsr_video_x2/x4_upscale): one step; the big model paints every
    15th frame and the Flash decoder carries it to all frames. The factor (2 or 4) comes from the checkpoint pair."""
    unet, vae = RELAYVSR[int(p["scale"])]
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": names["video"]}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "4": {"class_type": "RelayVSRConditioning", "inputs": {"model": ["3", 0], "images": ["2", 0]}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "6": {"class_type": "KSampler", "inputs": {"seed": int(p["seed"]), "steps": 1, "cfg": 1.0, "sampler_name": "euler",
                                                   "scheduler": "simple", "denoise": 1.0, "model": ["3", 0],
                                                   "positive": ["4", 0], "negative": ["4", 0], "latent_image": ["4", 1]}},
        "7": {"class_type": "VSRDecode", "inputs": {"vae": ["5", 0], "samples": ["6", 0], "images": ["2", 0],
                                                    "detail": float(p.get("detail", 1.0))}},
        "8": {"class_type": "CreateVideo", "inputs": {"images": ["7", 0], "fps": ["2", 2], "bit_depth": ["2", 3],
                                                      "color_space": "sRGB", "codec": "none"}},
        "9": {"class_type": "SaveVideo", "inputs": {"video": ["8", 0], "filename_prefix": prefix, "format": "auto",
                                                    "format.codec": "auto", "codec": "auto"}},
    }


def relayvsr_missing_nodes() -> list[str]:
    """RelayVSR's nodes this ComfyUI lacks (it needs a newer ComfyUI than 0.42); cached for a minute."""
    hit = _NODE_CACHE.get("relayvsr")
    if hit and time.monotonic() - hit[0] < 60:
        return list(hit[1])
    out = []
    try:
        with httpx.Client(base_url=S.COMFY_URL, timeout=8) as c:
            for cls in RELAYVSR_NODES:
                r = c.get(f"/object_info/{cls}")
                if r.status_code != 200 or cls not in (r.json() or {}):
                    out.append(cls)
    except Exception:  # noqa: BLE001
        return list(RELAYVSR_NODES)           # ComfyUI not answering: don't pick RelayVSR blind (not cached)
    _NODE_CACHE["relayvsr"] = (time.monotonic(), out)
    return out


def relayvsr_ready(scale: int) -> bool:
    unet, vae = RELAYVSR[scale]
    return (not relayvsr_missing_nodes() and unet in S._available_models("diffusion_models")
            and vae in S._available_models("vae"))


# ================================================================== step runner
def _steps(jid: str) -> dict:
    return dict((S._get(jid) or {}).get("steps") or {})


def _remember(jid: str, key: str, path: Path) -> None:
    st = _steps(jid)
    st[key] = str(path)
    S._update(jid, steps=st)


def _comfy_step(client, jid: str, key: str, builder, params: dict, inputs: dict, kind: str = "images",
                suffix: str = ".png") -> Path:
    """One ComfyUI prompt of a pipeline job. Its output is moved into the job's work folder and remembered, so a
    resumed job skips it."""
    done = _steps(jid).get(key)
    if done and Path(done).is_file():
        return Path(done)
    if _studio()._cancelled(jid):
        raise S.JobCancelled()
    work = _studio()._work(jid)

    def make():
        names = {k: S._comfy_upload(client, v, f"mcp_{jid}_{key}_{k}{Path(v).suffix.lower()}") for k, v in inputs.items()}
        return builder(params, f"mcp/{jid}/{key}", names)
    entry = S._comfy_exec(client, jid, key, make)
    items = S._outputs(entry, kind)
    if not items:
        raise RuntimeError(f"step {key}: ComfyUI saved no output")
    dest = work / f"{key}{suffix}"
    S._take(items[0], dest)
    _remember(jid, key, dest)
    return dest


def _klein_t2i(client, jid: str, key: str, prompt: str, seed: int, cutout: bool = False, aspect: str = "1:1",
               enhance: bool = False, seamless: bool = False) -> Path:
    p = {"prompt": prompt, "enhance": enhance, "aspect": aspect, "megapixels": 1.0, "seed": seed, "cutout": cutout,
         "seamless": seamless}
    return _comfy_step(client, jid, key, S.build_klein_t2i, p, {})


def _klein_edit(client, jid: str, key: str, prompt: str, refs: list, seed: int, cutout: bool = False,
                aspect: Optional[str] = None, enhance: bool = False) -> Path:
    p = {"prompt": prompt, "enhance": enhance, "aspect": aspect, "megapixels": 1.0, "seed": seed, "cutout": cutout}
    return _comfy_step(client, jid, key, S.build_klein_edit, p, {f"image{i}": r for i, r in enumerate(refs)})


def _base(job: dict, jid: str) -> str:
    return f"{job['name']}_{jid[:8]}"


def _records(job: dict, files: dict, **extra) -> None:
    seen = set()
    for key, url in files.items():
        path = S._url_to_path(url)
        if not path or path.suffix.lower() in (".json", ".lua") or path.stem in seen:   # maps and code: no record
            continue
        seen.add(path.stem)
        S._sidecar(path, job, part=key, **extra)


def _zip(dest: Path, paths: list[Path]) -> Path:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, p.name)
    return dest


def _progress(jid: str, msg: str) -> None:
    S._update(jid, progress=msg[:300])


def _font(size: int):
    try:
        return ImageFont.truetype(str(_studio().FONT_DIR / "Inter[opsz,wght].ttf"), size)
    except OSError:
        return ImageFont.load_default()


def _alpha_box(im: Image.Image) -> Optional[tuple]:
    if im.mode != "RGBA":
        return None
    a = np.asarray(im.getchannel("A"))
    ys, xs = np.nonzero(a > 24)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# ================================================================== generate_texture
SEAMLESS_OK = 1.5        # a natively tiled picture whose wrap is within 1.5x its own pixel-to-pixel change is kept as is
_seam_cache = {"at": 0.0, "ok": False}


def _seamless_nodes(client) -> bool:
    """ComfyUI 0.49's SeamlessTiling and SeamlessTilingVAE nodes are there (checked once every 10 minutes)."""
    import time as _t
    if _t.time() - _seam_cache["at"] < 600:
        return _seam_cache["ok"]
    ok = False
    try:
        info = client.get("/object_info/SeamlessTiling", timeout=10).json()
        ok = "SeamlessTiling" in info
    except Exception:  # noqa: BLE001
        ok = False
    _seam_cache.update(at=_t.time(), ok=ok)
    return ok


TEXTURE_PROMPT = ("Seamless tileable texture: {p}. Flat top-down orthographic view straight onto the surface, the "
                  "pattern fills the whole square evenly to every edge, even soft diffuse lighting with no cast shadows, "
                  "no light falloff or vignette, no perspective, no horizon, no objects, no text, no border.")


# ------------------------------------------------------------------ learned PBR maps (Comfy Tatami, 5.64.0)
# One LoRA per map on Qwen-Image-Edit 2509 (int8), run as ONE deterministic Euler step with no noise, no CFG and no
# prompt: the conditioning is a precomputed tensor (Marigold V2's), loaded by ConditioningLoader, so no text encoder
# is needed. The graph is ComfyUI's own template image_tatami_i2mat (ComfyUI 0.49.0, core nodes only); the node inputs
# were read from the running server's /object_info. Tatami predicts no metalness: that map stays the material's rule.
TATAMI_UNET = "qwen_image_edit_2509_int8_convrot.safetensors"
# map: (LoRA, conditioning + VAE family, MarigoldV2PostProcess prediction or None)
TATAMI_MAPS = {"basecolor": ("comfy_tatami_basecolor.safetensors", "albedo", "albedo"),
               "roughness": ("comfy_tatami_roughness.safetensors", "albedo", None),
               "ao": ("comfy_tatami_ao.safetensors", "depth", None),
               "height": ("comfy_tatami_height.safetensors", "depth", "depth"),
               "normal": ("comfy_tatami_normal.safetensors", "normals", "normals")}
TATAMI_FAMILY = {"albedo": ("marigold_v2_albedo_conditioning.safetensors", "marigold_v2_albedo_vae.safetensors"),
                 "depth": ("marigold_v2_depth_conditioning.safetensors", "marigold_v2_depth_log_stage2_vae.safetensors"),
                 "normals": ("marigold_v2_normals_conditioning.safetensors", "marigold_v2_normals_vae.safetensors")}


def build_tatami(p: dict, prefix: str, names: dict) -> dict:
    """The five maps of one picture in one prompt. p: tile (bool: the picture already wraps; False for one that does
    not, or its opposite edges are blended into each other), maps (optional subset of TATAMI_MAPS). Each map is saved
    under <prefix>_<map>."""
    tile = bool(p.get("tile", True))
    maps = [m for m in TATAMI_MAPS if m in (p.get("maps") or TATAMI_MAPS)]
    g = {"1": {"class_type": "LoadImage", "inputs": {"image": names["image"]}},
         "2": {"class_type": "UNETLoader", "inputs": {"unet_name": TATAMI_UNET, "weight_dtype": "default"}},
         "3": {"class_type": "SeamlessTiling", "inputs": {"model": ["2", 0], "tile_x": tile, "tile_y": tile}},
         "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["3", 0], "shift": 1.73,
                                                                 "sampling": "img_to_img_velocity"}},
         "5": {"class_type": "DisableNoise", "inputs": {}},
         "6": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
         "7": {"class_type": "ManualSigmas", "inputs": {"sigmas": "0.5, 0"}}}
    for fam in dict.fromkeys(TATAMI_MAPS[m][1] for m in maps):
        cond, vae = TATAMI_FAMILY[fam]
        g[f"v_{fam}"] = {"class_type": "VAELoader", "inputs": {"vae_name": vae}}
        g[f"t_{fam}"] = {"class_type": "SeamlessTilingVAE", "inputs": {"vae": [f"v_{fam}", 0], "tile_x": tile, "tile_y": tile}}
        g[f"e_{fam}"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0], "vae": [f"t_{fam}", 0]}}
        g[f"c_{fam}"] = {"class_type": "ConditioningLoader", "inputs": {"conditioning_name": cond}}
    for m in maps:
        lora, fam, post = TATAMI_MAPS[m]
        g[f"l_{m}"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["4", 0], "lora_name": lora, "strength_model": 1.0}}
        g[f"g_{m}"] = {"class_type": "BasicGuider", "inputs": {"model": [f"l_{m}", 0], "conditioning": [f"c_{fam}", 0]}}
        g[f"s_{m}"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["5", 0], "guider": [f"g_{m}", 0], "sampler": ["6", 0], "sigmas": ["7", 0], "latent_image": [f"e_{fam}", 0]}}
        g[f"d_{m}"] = {"class_type": "VAEDecode", "inputs": {"samples": [f"s_{m}", 0], "vae": [f"t_{fam}", 0]}}
        last = f"d_{m}"
        if post:
            g[f"p_{m}"] = {"class_type": "MarigoldV2PostProcess", "inputs": {"image": [last, 0], "prediction": post}}
            last = f"p_{m}"
        g[f"o_{m}"] = {"class_type": "SaveImage", "inputs": {"images": [last, 0], "filename_prefix": f"{prefix}_{m}"}}
    return g


def tatami_installed() -> bool:
    rq = __import__("sys").modules.get("requirements")
    if rq is None or rq.M is None:
        return False
    try:
        st = rq.status("generate_texture", {"maps": "learned"})
        return bool(st.get("ready"))
    except Exception:  # noqa: BLE001
        return False


def tatami_maps(client, jid: str, tile_png: Path, work: Path, tile: bool = True) -> dict:
    """-> {"basecolor": path, "roughness": ..., "ao": ..., "height": ..., "normal": ...} for one picture. A resumed job
    reuses what it already has."""
    have = {m: work / f"tatami_{m}.png" for m in TATAMI_MAPS}
    if all(f.is_file() for f in have.values()):
        return have

    def make():
        name = S._comfy_upload(client, tile_png, f"mcp_{jid}_tatami{Path(tile_png).suffix.lower()}")
        return build_tatami({"tile": tile}, f"mcp/{jid}/tatami", {"image": name})
    entry = S._comfy_exec(client, jid, "tatami", make)
    for it in S._outputs(entry, "images"):
        for m in TATAMI_MAPS:
            if f"tatami_{m}_" in it.get("filename", "") and not have[m].is_file():
                S._take(it, have[m])
    lost = [m for m, f in have.items() if not f.is_file()]
    if lost:
        raise RuntimeError("Comfy Tatami returned no " + ", ".join(lost) + " map")
    return have


def learned_maps(found: dict, derived: dict, normal_strength: float = 1.0) -> dict:
    """Tatami's five maps as this tool's float maps. Tatami's normal map is DirectX (green points down); this tool,
    Roblox and glTF use OpenGL, so green is turned over. Metalness is not predicted: the derived one is kept."""
    col = T.load_rgb(found["basecolor"])
    gray = lambda k: np.asarray(Image.open(found[k]).convert("L"), dtype=np.float64) / 255.0   # noqa: E731
    n = T.load_rgb(found["normal"]) * 2.0 - 1.0
    n[..., 1] *= -1.0
    if abs(normal_strength - 1.0) > 1e-6:
        n[..., :2] *= float(normal_strength)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    out = {"color": col, "roughness": gray("roughness"), "ao": gray("ao"), "height": gray("height"),
           "normal": n * 0.5 + 0.5, "metalness": derived["metalness"]}
    for k, v in out.items():                       # every map at the tile's own size
        want = derived[k].shape[:2]
        if v.shape[:2] != want:
            im = Image.fromarray((np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((want[1], want[0]), Image.LANCZOS)
            out[k] = np.asarray(im, dtype=np.float64) / 255.0
    return out


def run_texture(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    prompt = TEXTURE_PROMPT.format(p=p["prompt"])
    work = _studio()._work(jid)
    _progress(jid, "step 1 of 4: drawing the texture (FLUX 3 Klein, seamless tiling)")
    native = _seamless_nodes(client)
    src = _klein_t2i(client, jid, "base", prompt, p["seed"], enhance=False, seamless=native)
    img = T.load_rgb(src)
    before = T.wrap_seam_score(img)
    notes = []
    if native and before <= SEAMLESS_OK:
        # 5.51: drawn tileable by the model itself: no offset-and-cut, so no cut lines to repaint
        tile, seam = img, None
        notes.append("drawn seamless by FLUX 3 Klein with ComfyUI's Seamless Tiling (no cut or repaint needed)")
    else:
        _progress(jid, "step 2 of 4: making it tile (offset and cut)")
        tile, seam = T.make_seamless(img)
    tile0 = work / "tile0.png"
    T.to_png(tile, tile0)
    if seam is not None and p.get("repair", True):
        mask = T.repaint_mask(seam)
        mpath = work / "mask.png"
        T.to_png(mask, mpath)
        _progress(jid, "step 3 of 4: repainting the cut lines (FLUX 3 Klein, masked)")
        rep = _comfy_step(client, jid, "repair", build_klein_inpaint,
                          {"prompt": prompt, "seed": p["seed"] + 1, "denoise": float(p.get("repair_strength", 0.55))},
                          {"image": tile0, "mask": mpath})
        r = T.load_rgb(rep)
        if r.shape != tile.shape:
            r = np.asarray(Image.open(rep).convert("RGB").resize((tile.shape[1], tile.shape[0]), Image.LANCZOS),
                           dtype=np.float64) / 255.0
        # match the repaint's colour to the picture around it, then blend it in only where the mask is: outside the
        # mask (and at the edges, where the mask fades out) the tile is untouched, so it still wraps exactly
        w = mask[..., None]
        sw = w.sum() + 1e-6
        for c in range(3):
            mo = (tile[..., c] * mask).sum() / sw
            mr = (r[..., c] * mask).sum() / sw
            so = math.sqrt(((tile[..., c] - mo) ** 2 * mask).sum() / sw) + 1e-6
            sr = math.sqrt(((r[..., c] - mr) ** 2 * mask).sum() / sw) + 1e-6
            r[..., c] = (r[..., c] - mr) * (so / sr) + mo
        tile = np.clip(tile * (1 - w) + np.clip(r, 0, 1) * w, 0, 1)
    after = T.wrap_seam_score(tile)
    notes.append(f"seam check: the edges now join at {after:.2f}x the texture's own pixel-to-pixel change (1.0 is "
                 f"invisible; the drawn picture was {before:.1f}x)")
    _progress(jid, "step 4 of 4: PBR maps and previews")
    maps = T.pbr_maps(tile, p["material"], float(p.get("normal_strength", 1.0)))
    how = p.get("maps") or "derived"
    if how == "learned" or (how == "auto" and tatami_installed()):
        # 5.64.0: the maps from a model that learned them (Comfy Tatami), in place of the ones worked out from the
        # picture's brightness. A failure falls back to those, and says so.
        try:
            _progress(jid, "step 4 of 4: PBR maps (Comfy Tatami: base colour, normal, height, roughness, occlusion)")
            tfinal = work / "tile_final.png"
            T.to_png(tile, tfinal, 1024)
            maps = learned_maps(tatami_maps(client, jid, tfinal, work, tile=True), maps, float(p.get("normal_strength", 1.0)))
            notes.append("PBR maps by Comfy Tatami (learned: base colour with the baked light removed, normal, height, "
                         "roughness, ambient occlusion); metalness from the material")
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            if how == "learned":
                raise
            log.warning("job %s: Comfy Tatami failed (%s); the maps are derived from the picture", jid, exc)
            notes.append(f"Comfy Tatami did not run ({str(exc)[:160]}); the maps are derived from the picture's own "
                         "light and dark instead")
    folder = S._dest(job["library"], "image")
    base = _base(job, jid)
    size = int(p["size"])
    out = {}
    for key, fname in (("color", "color"), ("normal", "normal"), ("roughness", "roughness"), ("metalness", "metalness"),
                       ("height", "height"), ("ao", "ao")):
        path = folder / f"{base}_{fname}.png"
        T.to_png(maps[key], path, size)
        out[key] = path
    tiled = folder / f"{base}_tiled.png"
    T.tiled_preview(maps["color"], tiled, 3, 1024)
    files = {"color_png": S._url(out["color"]), "normal_png": S._url(out["normal"]),
             "roughness_png": S._url(out["roughness"]), "metalness_png": S._url(out["metalness"]),
             "height_png": S._url(out["height"]), "ao_png": S._url(out["ao"]), "tiled_png": S._url(tiled)}
    try:
        glb = folder / f"{base}_material.glb"
        material_ball(out, glb)
        files["material_glb"] = S._url(glb)
        mt = getattr(S, "mesh_tools", None)
        if mt is not None:
            th = mt.thumbnail(glb, work / "ball", folder / f"{base}_preview.png", size=768, bg="#20242b")
            if th:
                files["preview_png"] = S._url(th)
    except Exception as exc:  # noqa: BLE001        the maps are the result; a preview must never fail the job
        log.warning("job %s: material preview failed: %s", jid, exc)
    files["maps_zip"] = S._url(_zip(folder / f"{base}_maps.zip", list(out.values())))
    notes.append(f"{size}x{size} maps, material \"{p['material']}\"; the normal map is OpenGL style (green up), as "
                 "Roblox, Blender, Unity and glTF expect")
    notes.append("For Roblox: in the Material Manager make a MaterialVariant (ColorMap, NormalMap, RoughnessMap, "
                 "MetalnessMap; StudsPerTile sets the size), or put the four maps on a SurfaceAppearance. Height and AO "
                 "are for Blender or other engines.")
    _records(job, files)
    _studio()._done(jid, job, files, out["color"], notes=notes, seam_score=round(after, 3))
    shutil.rmtree(work, ignore_errors=True)


def material_ball(maps: dict, dest: Path, repeat: float = 2.0) -> Path:
    """A UV sphere with the texture tiled twice round it (glTF PBR: colour, normal, roughness/metal, AO)."""
    import trimesh
    lat, lon = 64, 128
    th = np.linspace(0, math.pi, lat + 1)
    ph = np.linspace(0, 2 * math.pi, lon + 1)
    tt, pp = np.meshgrid(th, ph, indexing="ij")
    verts = np.stack((np.sin(tt) * np.cos(pp), np.cos(tt), -np.sin(tt) * np.sin(pp)), axis=-1).reshape(-1, 3) * 0.5
    uv = np.stack((pp / (2 * math.pi) * repeat * 2, 1 - tt / math.pi * repeat), axis=-1).reshape(-1, 2)
    faces = []
    for i in range(lat):
        for j in range(lon):
            a, b, c, d = i * (lon + 1) + j, i * (lon + 1) + j + 1, (i + 1) * (lon + 1) + j, (i + 1) * (lon + 1) + j + 1
            faces += [[a, c, b], [b, c, d]]
    rough = Image.open(maps["roughness"]).convert("L")
    metal = Image.open(maps["metalness"]).convert("L").resize(rough.size)
    mr = Image.merge("RGB", (Image.new("L", rough.size, 255), rough, metal))
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.open(maps["color"]).convert("RGB"), normalTexture=Image.open(maps["normal"]).convert("RGB"),
        metallicRoughnessTexture=mr, occlusionTexture=Image.open(maps["ao"]).convert("RGB"),
        metallicFactor=1.0, roughnessFactor=1.0)
    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=mat))
    mesh.export(str(dest))
    return dest


# ================================================================== icon sets
ICON_PROMPT = ("{style}. A single game icon of {item}: one object, centred and large in the frame, seen from a clear "
               "three-quarter angle, crisp silhouette, plain flat light grey background, no text, no letters, no frame, "
               "no border, no shadow on the background.")
ICON_PROMPT_REF = ("Create a single game icon of {item} in exactly the art style, colour palette, line work and "
                   "rendering of the first image (copy the style only, not its subject). One object, centred and large in "
                   "the frame, crisp silhouette, plain flat light grey background, no text, no frame, no border.")


def _fit_cell(im: Image.Image, cell: int, margin: float = 0.06) -> Image.Image:
    """Crop to the subject (alpha), then fit it centred into a transparent cell x cell square."""
    box = _alpha_box(im)
    if box:
        im = im.crop(box)
    im = im.convert("RGBA")
    inner = max(1, int(cell * (1 - 2 * margin)))
    k = inner / max(im.width, im.height)
    im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    out = Image.new("RGBA", (cell, cell), (0, 0, 0, 0))
    out.paste(im, ((cell - im.width) // 2, (cell - im.height) // 2))     # a plain copy: im as its own mask squared the alpha
    return out


def pack_atlas(cells: list[tuple[str, Image.Image]], cell: int, sheet: int = ATLAS) -> tuple[list[Image.Image], list[dict]]:
    """Square cells into as few sheet x sheet atlases as needed (row by row). Returns (sheets, map entries)."""
    per_row = max(1, sheet // cell)
    per_sheet = per_row * per_row
    sheets, entries = [], []
    for i, (name, im) in enumerate(cells):
        s, k = divmod(i, per_sheet)
        if s == len(sheets):
            n_here = min(per_sheet, len(cells) - s * per_sheet)
            rows = math.ceil(n_here / per_row)
            cols = per_row if n_here > per_row else n_here
            sheets.append(Image.new("RGBA", (cols * cell, rows * cell), (0, 0, 0, 0)))
        r, c = divmod(k, per_row)
        sheets[s].paste(im, (c * cell, r * cell))           # cells don't overlap: copy RGBA as it is
        entries.append({"name": name, "sheet": s + 1, "x": c * cell, "y": r * cell, "w": cell, "h": cell})
    return sheets, entries


def luau_module(entries: list[dict], n_sheets: int, title: str) -> str:
    lines = [f"-- {title}: icon atlas map (made by Media_Gen). Upload each atlas PNG to Roblox (Asset Manager or the",
             "-- Creator Dashboard) and paste its asset id into sheets below, in order.",
             "local Atlas = {}", "Atlas.sheets = {"]
    lines += [f"\t\"rbxassetid://0\", -- {title}_atlas{i + 1}.png" for i in range(n_sheets)]
    lines += ["}", "Atlas.icons = {"]
    for e in entries:
        key = e["name"].replace("\\", "").replace('"', "'")
        lines.append(f"\t[\"{key}\"] = {{ sheet = {e['sheet']}, offset = Vector2.new({e['x']}, {e['y']}), "
                     f"size = Vector2.new({e['w']}, {e['h']}) }},")
    lines += ["}", "", "-- Show one icon on an ImageLabel or ImageButton.",
              "function Atlas.apply(gui: ImageLabel | ImageButton, name: string)",
              "\tlocal icon = Atlas.icons[name]", "\tassert(icon, \"no icon named \" .. name)",
              "\tgui.Image = Atlas.sheets[icon.sheet]", "\tgui.ImageRectOffset = icon.offset",
              "\tgui.ImageRectSize = icon.size", "end", "", "return Atlas", ""]
    return "\n".join(lines)


def run_icon_set(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    items = p["items"]
    style_ref = (p.get("inputs") or {}).get("style_image")
    shots = []
    for i, item in enumerate(items):
        _progress(jid, f"icon {i + 1} of {len(items)}: {item[:60]}")
        if style_ref:
            path = _klein_edit(client, jid, f"icon{i}", ICON_PROMPT_REF.format(item=item), [style_ref], p["seed"],
                               cutout=p["transparent"], aspect="1:1")
        else:
            path = _klein_t2i(client, jid, f"icon{i}", ICON_PROMPT.format(style=p["style"], item=item), p["seed"],
                              cutout=p["transparent"])
        shots.append(path)
    _progress(jid, "packing the atlas")
    folder = S._dest(job["library"], "image")
    base = _base(job, jid)
    cell = int(p["size"])
    cells, singles, used = [], [], set()
    for item, path in zip(items, shots):
        with Image.open(path) as im:
            c = _fit_cell(im.convert("RGBA"), cell) if p["transparent"] else im.convert("RGBA").resize((cell, cell), Image.LANCZOS)
        nm = S.slug(item, "icon")
        while nm in used:
            nm += "_2"
        used.add(nm)
        one = folder / f"{base}_{nm}.png"
        c.save(one, optimize=True)
        singles.append(one)
        cells.append((nm, c))
    sheets, entries = pack_atlas(cells, cell)
    files = {}
    sheet_paths = []
    for i, sh in enumerate(sheets):
        sp = folder / f"{base}_atlas{i + 1}.png"
        sh.save(sp, optimize=True)
        sheet_paths.append(sp)
        files[f"atlas{i + 1}_png" if len(sheets) > 1 else "atlas_png"] = S._url(sp)
    for e, item in zip(entries, items):
        e["label"] = item
    mp = folder / f"{base}_atlas_map.json"
    mp.write_text(json.dumps({"cell": cell, "sheets": [s.name for s in sheet_paths], "icons": entries}, indent=1))
    lua = folder / f"{base}_atlas_map.lua"
    lua.write_text(luau_module(entries, len(sheets), base))
    files.update(atlas_json=S._url(mp), atlas_lua=S._url(lua),
                 icons_zip=S._url(_zip(folder / f"{base}_icons.zip", singles)))
    notes = [f"{len(items)} icons at {cell}x{cell} px in {len(sheets)} atlas sheet(s) of at most {ATLAS} px "
             f"({ATLAS // cell} per row)" + ("; transparent backgrounds (BiRefNet)" if p["transparent"] else ""),
             "For Roblox: upload the atlas PNG(s), paste the asset ids into the .lua module (a ModuleScript), then "
             "Atlas.apply(imageLabel, \"name\") sets Image, ImageRectOffset and ImageRectSize. One atlas means one "
             "download for the whole set.",
             "Same style and seed for every icon keep the set consistent; give style_image (an existing icon) to match "
             "a set you already have."]
    _records(job, files)
    _studio()._done(jid, job, files, sheet_paths[0], notes=notes, atlas=entries)
    shutil.rmtree(_studio()._work(jid), ignore_errors=True)


# ================================================================== sprite sheets
SPRITE_BASE = ("{p}. One full-body character for a 2D game sprite, the whole character in frame from head to feet, "
               "seen from the side, standing, clear silhouette, plain flat light grey background, no text, no shadow.")
SPRITE_POSE = ("Change the character's pose to: {pose}. Keep the same character as in the first image, with exactly "
               "the same design, colours, proportions, outfit and art style; only the pose and the limbs change. Full "
               "body, the whole character in frame from head to feet, side view, plain flat light grey background, "
               "nothing else in the picture, no text.")
SPRITE_POSE_AGAIN = ("Redraw the character in a clearly different pose: {pose}. The arms, legs and body must be visibly "
                     "posed for this action, not standing still. Same character design, colours, outfit and art style "
                     "as the first image. Full body, side view, plain flat light grey background, no text.")
# one-word poses are too vague for an edit model, which then keeps the reference pose (5.45.3 test: idle, walk, jump
# and wave all came back as the same standing drawing)
POSE_WORDS = {
    "idle": "standing relaxed, weight on one leg, arms loose at the sides",
    "walk": "mid-stride walking, one leg forward and one back, arms swinging opposite to the legs",
    "run": "running fast, body leaning forward, one knee high, arms pumping",
    "jump": "jumping in the air, both feet off the ground, knees tucked up, arms raised",
    "fall": "falling, arms flailing up, legs apart",
    "wave": "waving hello with one arm raised high above the head, hand open",
    "attack": "attacking, lunging forward with one arm swung out in a strike",
    "hurt": "hurt, recoiling backwards, eyes squeezed shut, arms up defensively",
    "crouch": "crouching low, knees deeply bent, body close to the ground",
    "climb": "climbing, both arms reaching up, one knee raised",
    "sit": "sitting on the ground, legs out in front",
    "sleep": "lying down asleep, curled up, eyes closed",
    "celebrate": "celebrating, both arms thrown up in the air, mouth open in a cheer",
    "dance": "dancing, one leg kicked out, arms out to the sides",
    "shoot": "aiming forward with both arms stretched out in front",
    "block": "blocking, both arms raised in front of the face",
    "death": "knocked out, lying flat on the back, eyes as crosses",
    "talk": "talking, one hand raised as if explaining, mouth open",
}


def pose_text(pose: str) -> str:
    key = pose.strip().lower().rstrip(".")
    return POSE_WORDS.get(key) or POSE_WORDS.get(key.rstrip("s")) or POSE_WORDS.get(key.removesuffix("ing")) or pose


def _silhouette_iou(a: Image.Image, b: Image.Image, size: int = 128) -> float:
    """How much two cut-out frames overlap once each is fitted to the same box (1.0 = the same silhouette)."""
    def norm(im):
        al = im.getchannel("A") if im.mode == "RGBA" else im.convert("L")
        bb = al.getbbox() or (0, 0, im.width, im.height)
        c = al.crop(bb)
        k = size / max(c.size)
        c = c.resize((max(1, int(c.width * k)), max(1, int(c.height * k))))
        out = Image.new("L", (size, size), 0)
        out.paste(c, ((size - c.width) // 2, size - c.height))
        return np.asarray(out) > 127
    x, y = norm(a), norm(b)
    union = (x | y).sum()
    return float((x & y).sum() / union) if union else 1.0
FLIPBOOK = {4: 2, 16: 4, 64: 8}
SPRITE_SAME_POSE = 0.9


def lay_out_frames(frames: list[Image.Image], cell: int, layout: str, margin: float = 0.05
                   ) -> tuple[Image.Image, list[dict], int, int]:
    """Cut-out frames -> one sheet. Every frame gets the same scale (the tallest/widest pose fills the cell) and
    stands on the same baseline, centred, so the animation doesn't jump. Returns (sheet, frame rects, cols, rows)."""
    boxes = [(_alpha_box(f) or (0, 0, f.width, f.height)) for f in frames]
    crops = [f.crop(b) for f, b in zip(frames, boxes)]
    inner = cell * (1 - 2 * margin)
    k = inner / max(max(c.width for c in crops), max(c.height for c in crops))
    n = len(crops)
    if layout == "flipbook":
        side = next(s for count, s in sorted(FLIPBOOK.items()) if n <= count)
        cols = rows = side
    elif layout == "strip":
        cols, rows = n, 1
    else:
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
    sheet = Image.new("RGBA", (cols * cell, rows * cell), (0, 0, 0, 0))
    rects = []
    total = cols * rows if layout == "flipbook" else n
    for i in range(total):                 # a flipbook plays every cell: the frames loop to fill it
        c = crops[i % n]
        im = c.resize((max(1, round(c.width * k)), max(1, round(c.height * k))), Image.LANCZOS)
        r, col = divmod(i, cols)
        x = col * cell + (cell - im.width) // 2
        y = r * cell + cell - round(cell * margin) - im.height          # feet on the baseline
        sheet.paste(im, (x, y))                    # a plain copy keeps soft edges (5.45.2)
        rects.append({"frame": i + 1, "pose": i % n + 1, "x": col * cell, "y": r * cell, "w": cell, "h": cell})
    return sheet, rects, cols, rows


def run_sprite_sheet(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    poses = p["poses"]
    ref = (p.get("inputs") or {}).get("character")
    steps = len(poses) + (0 if ref else 1)
    k = 0
    if not ref:
        k += 1
        _progress(jid, f"step {k} of {steps}: drawing the character (FLUX 3 Klein)")
        ref = str(_klein_t2i(client, jid, "base", SPRITE_BASE.format(p=p["prompt"]), p["seed"]))
    shots = []
    redone = []
    first = None
    for i, pose in enumerate(poses):
        k += 1
        _progress(jid, f"step {k} of {steps}: pose {i + 1} of {len(poses)}: {pose[:60]}")
        shot = _klein_edit(client, jid, f"pose{i}", SPRITE_POSE.format(pose=pose_text(pose)), [ref], p["seed"] + i,
                           cutout=True, aspect="1:1")
        if first is None:
            first = shot
        elif not str(pose).strip().lower().startswith(("idle", "stand")):
            try:      # the same silhouette as the first pose: the edit kept the reference pose; draw it once more
                iou = _silhouette_iou(Image.open(first).convert("RGBA"), Image.open(shot).convert("RGBA"))
            except Exception:  # noqa: BLE001
                iou = 0.0
            if iou > SPRITE_SAME_POSE:
                _progress(jid, f"pose {i + 1} came out like the first one; drawing it again")
                again = _klein_edit(client, jid, f"pose{i}b", SPRITE_POSE_AGAIN.format(pose=pose_text(pose)), [ref],
                                    p["seed"] + 100 + i, cutout=True, aspect="1:1")
                try:
                    iou2 = _silhouette_iou(Image.open(first).convert("RGBA"), Image.open(again).convert("RGBA"))
                except Exception:  # noqa: BLE001
                    iou2 = 1.0
                if iou2 < iou:
                    shot = again
                redone.append(f"{pose} ({iou:.2f} -> {min(iou, iou2):.2f})")
        shots.append(shot)
    _progress(jid, "laying out the sheet")
    frames = [Image.open(s).convert("RGBA") for s in shots]
    cell = int(p["cell"])
    sheet, rects, cols, rows = lay_out_frames(frames, cell, p["layout"])
    folder = S._dest(job["library"], "image")
    base = _base(job, jid)
    sp = folder / f"{base}_sheet.png"
    if max(sheet.size) > 4096:
        raise RuntimeError("the sheet would be wider than 4096 px; use a smaller cell or the grid layout")
    sheet.save(sp, optimize=True)
    for r, pose in zip(rects, poses * (len(rects) // len(poses) + 1)):
        r["label"] = pose
    mp = folder / f"{base}_sheet_map.json"
    mp.write_text(json.dumps({"cell": cell, "columns": cols, "rows": rows, "layout": p["layout"], "fps": p["fps"],
                              "frames": rects}, indent=1))
    # a preview of the animation (frames in order, on a dark background)
    work = _studio()._work(jid)
    for i in range(len(poses)):
        fr = Image.new("RGBA", (cell, cell), (32, 36, 43, 255))
        tile = sheet.crop((rects[i]["x"], rects[i]["y"], rects[i]["x"] + cell, rects[i]["y"] + cell))
        fr.alpha_composite(tile)
        fr.convert("RGB").save(work / f"f{i:03d}.png")
    gif = folder / f"{base}_preview.gif"
    loops = max(1, round(3 * p["fps"] / len(poses)))
    S._ffmpeg_ok("-framerate", str(p["fps"]), "-stream_loop", str(loops - 1), "-i", str(work / "f%03d.png"),
                 "-vf", "split[a][b];[a]palettegen=reserve_transparent=0[p];[b][p]paletteuse", "-loop", "0", str(gif),
                 what="sprite preview")
    files = {"sheet_png": S._url(sp), "sheet_json": S._url(mp), "preview_gif": S._url(gif),
             "frames_zip": S._url(_zip(folder / f"{base}_frames.zip", list(shots)))}
    if not (p.get("inputs") or {}).get("character"):
        cp = folder / f"{base}_character.png"
        shutil.copyfile(ref, cp)
        files["character_png"] = S._url(cp)
    notes = [f"{len(poses)} poses, {cell}x{cell} px cells, {cols} x {rows} {p['layout']} ({sheet.width}x{sheet.height} px); "
             "every frame has the same scale and stands on one baseline"]
    if p["layout"] == "flipbook":
        lay = {2: "Grid2x2", 4: "Grid4x4", 8: "Grid8x8"}[cols]
        notes.append(f"For a Roblox ParticleEmitter: Texture = this sheet, FlipbookLayout = {lay}, FlipbookFramerate = "
                     f"{min(30, p['fps'])} (max 30)" + (" ; the poses loop to fill every cell" if cols * rows > len(poses) else ""))
    else:
        notes.append("For a Roblox ImageLabel: Image = this sheet, ImageRectSize = (cell, cell), and step "
                     "ImageRectOffset through the frames in sheet_map.json (a small script at the frame rate).")
    if sheet.width > ATLAS or sheet.height > ATLAS:
        notes.append(f"WARNING: the sheet is larger than {ATLAS} px, so Roblox scales it down on upload; use a smaller "
                     "cell size or fewer frames per sheet.")
    if redone:
        notes.append("redrawn because they matched the first pose's outline (outline overlap before -> after): "
                     + ", ".join(redone))
    notes.append("Each pose is drawn separately, so details can vary a little between frames; it suits pose sets "
                 "(idle, jump, attack) better than smooth walk cycles.")
    _records(job, files)
    _studio()._done(jid, job, files, sp, notes=notes, frames=rects)
    shutil.rmtree(work, ignore_errors=True)


# ================================================================== character sheets
KLEIN_VIEW = ("Show the same character as in the first image, seen from the {desc} (camera turned around the "
              "character, eye level), with exactly the same design, face, colours, outfit, proportions and art style, "
              "and the same number of tails, ears, horns, wings, arms and legs (a single tail stays one tail). "
              "Full body from head to feet, neutral standing pose with the arms slightly away from the body, plain "
              "white background, even studio light, nothing else in the picture.")
KLEIN_DESC = {"front": "front, facing the camera", "front-right": "front right, a three-quarter view",
              "right": "right side, a profile view", "back-right": "back right, a three-quarter back view",
              "back": "back", "back-left": "back left, a three-quarter back view",
              "left": "left side, a profile view", "front-left": "front left, a three-quarter view"}


def qwen_angles_installed() -> bool:
    rq = __import__("sys").modules.get("requirements")
    if rq is None or rq.M is None:
        return False
    try:
        st = rq.status("create_character_sheet", {"engine": "qwen"})
        return bool(st.get("ready"))
    except Exception:  # noqa: BLE001
        return False


def compose_sheet(views: list[tuple[str, Image.Image]], height: int = 768, title: Optional[str] = None) -> Image.Image:
    pad, label_h = 24, 76
    ims = [im.convert("RGB").resize((max(1, round(im.width * height / im.height)), height), Image.LANCZOS) for _, im in views]
    W = sum(i.width for i in ims) + pad * (len(ims) + 1)
    top = 84 if title else 0
    sheet = Image.new("RGB", (W, height + label_h + pad * 2 + top), "white")
    d = ImageDraw.Draw(sheet)
    if title:
        d.text((pad, 16), title, fill=(30, 30, 30), font=_font(44))
    x = pad
    f = _font(40)
    for (label, _), im in zip(views, ims):
        sheet.paste(im, (x, top + pad))
        tw = d.textlength(label, font=f)
        d.text((x + (im.width - tw) / 2, top + pad + height + 12), label, fill=(60, 60, 60), font=f)
        x += im.width + pad
    return sheet


def run_char_sheet(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    src = p["inputs"]["image"]
    views = p["views"]
    eng = p["engine"]
    shots = []
    import quality as _q
    level = p.get("quality_level") or S.quality_for()
    if job.get("parent") and not p.get("quality_asked"):
        level = "standard"           # inside a pipeline: one take per view unless the pipeline asked for best
    n_cand = _q.candidate_count("create_character_sheet", level)
    picks, runners_up = [], {}
    if eng == "qwen":               # 5.62.5: every view and take in one prompt; the loop below finds them drawn
        _draw_sheet_views(client, jid, [
            (f"view_{v}" if k == 0 else f"view_{v}_c{k}", f"<sks> {VIEWS[v][1]} eye-level shot {p['distance']}",
             (int(p["seed"]) + 7919 * k) % (2 ** 63)) for v in views for k in range(n_cand)], src)
    for i, v in enumerate(views):
        deg, term, label = VIEWS[v]
        cands = []
        for k in range(n_cand):         # 5.52: at the best level, two takes per view; the judge keeps the truer one
            seed_k = (int(p["seed"]) + 7919 * k) % (2 ** 63)
            key = f"view_{v}" if k == 0 else f"view_{v}_c{k}"
            _progress(jid, f"view {i + 1} of {len(views)}: {label.lower()}"
                           + (f", take {k + 1} of {n_cand}" if n_cand > 1 else "")
                           + f" ({'Qwen-Image-Edit 2511 + Multiple Angles' if eng == 'qwen' else 'FLUX 3 Klein'})")
            try:
                if eng == "qwen":
                    cands.append(_comfy_step(client, jid, key, build_qwen_angle,
                                             {"prompt": f"<sks> {term} eye-level shot {p['distance']}", "seed": seed_k},
                                             {"image": src}))
                else:
                    cands.append(_klein_edit(client, jid, key, KLEIN_VIEW.format(desc=KLEIN_DESC[v]), [src], seed_k))
            except S.JobCancelled:
                raise
            except Exception:  # noqa: BLE001
                if k == 0 or not cands:
                    raise
                log.warning("job %s: view %s take %d failed", jid, v, k + 1)
        path = cands[0]
        if len(cands) > 1:
            front = next((sp for sv, _, sp in shots if sv == "front"), None)
            refs = [src] + ([front] if front and v != "front" else [])
            rep = _q.judge_pictures(cands, f"The same character as the reference, seen from the {label.lower()} "
                                    f"({term}), {p['distance']}, same face, outfit, colours and proportions, "
                                    "plain background, nothing added or missing.", ask=S._vision_ask(), refs=refs,
                                    ref_note="the character's original picture"
                                    + (" and its finished front view" if len(refs) > 1 else ""))
            path = cands[rep["order"][0]]
            runners_up[v] = cands[rep["order"][1]]
            d = rep["details"][rep["order"][0]]
            picks.append(f"{label.lower()}: take {rep['order'][0] + 1} of {len(cands)}"
                         + (f" (match {d['match']:g}/10)" if "match" in d else ""))
        shots.append((v, label, path))
    folder = S._dest(job["library"], "image")
    base = _base(job, jid)
    files, singles = {}, []
    for v, label, path in shots:
        out = folder / f"{base}_{v}.png"
        shutil.copyfile(path, out)
        singles.append(out)
        files[f"{v.replace('-', '_')}_png"] = S._url(out)
    alts = {}
    for v, path in runners_up.items():          # 5.52.1: each view's other take, to swap in by hand
        out = folder / f"{base}_{v}_alt.png"
        shutil.copyfile(path, out)
        alts[f"{v.replace('-', '_')}_alt_png"] = S._url(out)
    sheet = compose_sheet([(label, Image.open(path)) for _, label, path in shots], title=p.get("title"))
    sp = folder / f"{base}_sheet.png"
    sheet.save(sp, optimize=True)
    files = {"sheet_png": S._url(sp), **files, "views_zip": S._url(_zip(folder / f"{base}_views.zip", singles)), **alts}
    notes = [f"{len(views)} views ({', '.join(VIEWS[v][2].lower() for v in views)}) with "
             + ("Qwen-Image-Edit 2511 and the Multiple-Angles LoRA" if eng == "qwen" else "FLUX 3 Klein edit")]
    if eng == "klein":
        notes.append("FLUX 3 Klein turns characters less reliably than the Multiple-Angles model: if a view comes out "
                     "wrong, run again with another seed, or install Qwen-Image-Edit 2511 (about 31 GB) and use "
                     "engine \"qwen\".")
    if picks:
        notes.append(f"Best of {n_cand} per view ({'vision judge' if S._vision_ask() else 'sharpness'}): "
                     + "; ".join(picks) + ".")
    if "front" in views:
        notes.append(f"The front view is a clean input for generate_3d_model (pass job_id '{jid}#"
                     f"{list(files).index('front_png')}' or the front_png link).")
    _records(job, files)
    _studio()._done(jid, job, files, sp, notes=notes)
    shutil.rmtree(_studio()._work(jid), ignore_errors=True)


# ================================================================== upscale_video
def plan_segments(duration: float, fps: float, out_w: int, out_h: int) -> list[tuple[float, float]]:
    per = max(1.0, SEGMENT_PIXEL_FRAMES / max(1, out_w * out_h) / max(fps, 1.0))
    n = max(1, math.ceil(duration / per - 1e-6))
    step = duration / n
    return [(i * step, step if i < n - 1 else duration - i * step) for i in range(n)]


# 5.46.1: the video is upscaled in parts (each its own ComfyUI run, resumable), so the old 120 s limit only cost
# whole music videos a split and a re-join by hand (Sherry & Rodney, 150 s)
UPSCALE_VIDEO_MAX_SECONDS = float(os.environ.get("UPSCALE_VIDEO_MAX_SECONDS", "600"))


def run_upscale_video(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    src = Path(p["inputs"]["video"])
    info = S._probe(src)
    fps = float(info.get("fps") or 24)
    dur = float(p.get("seconds") or info.get("duration") or 0)
    m = float(p["multiplier"])
    engine = p.get("engine") or "seedvr2"
    ckpt = int(p.get("ckpt") or 2)
    label = f"RelayVSR {ckpt}x" if engine == "relayvsr" else "SeedVR2 3B"
    out_w, out_h = int(info["width"] * m) // 2 * 2, int(info["height"] * m) // 2 * 2
    pre = ""
    plan_w, plan_h = out_w, out_h
    if engine == "relayvsr" and abs(m - ckpt) > 0.01:
        if ckpt == 2:
            # 5.63.0: the 2x model reads the source at its full size and the join resizes its result to the asked
            # size (down for a factor under 2, up by at most 1.25 for 2-2.5). The source used to be shrunk first so
            # that 2 x part = the asked size, which threw detail away for the model to invent again.
            plan_w, plan_h = max(out_w, info["width"] * 2), max(out_h, info["height"] * 2)
        else:
            # the checkpoint's factor is fixed: size each part so factor x part = the asked size
            pre = f"scale={max(2, round(out_w / ckpt / 2) * 2)}:{max(2, round(out_h / ckpt / 2) * 2)}:flags=lanczos,"
    segs = plan_segments(dur, fps, plan_w, plan_h)
    work = _studio()._work(jid)
    outs = []
    for i, (start, length) in enumerate(segs):
        key = f"seg{i}"
        piece = work / f"in{i}.mp4"
        if not (_steps(jid).get(key) and Path(_steps(jid)[key]).is_file()):
            # exact frames, near-lossless, no sound (the original sound is laid back over the joined result)
            # 5.63.0: the part carries the source's colour tags (ffmpeg 5.1 drops them; ComfyUI reads an untagged
            # copy of a BT.709 clip as BT.601). CRF 10 stays: a lossless part can pass ComfyUI's upload size limit.
            S._ffmpeg_ok("-ss", f"{start:.3f}", "-i", str(src), "-t", f"{length:.3f}", "-an", "-vf", pre + "setsar=1",
                         "-c:v", "libx264", "-crf", "10", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                         *_studio().keep_tags(src), str(piece), what="cutting a segment")
        _progress(jid, f"upscaling part {i + 1} of {len(segs)} ({start:.0f}-{start + length:.0f} s) with {label}")
        if engine == "relayvsr":
            outs.append(_comfy_step(client, jid, key, build_relayvsr_video, {"scale": ckpt, "seed": p["seed"]},
                                    {"video": piece}, suffix=".mp4"))
        else:
            outs.append(_comfy_step(client, jid, key, build_seedvr2_video, {"multiplier": m, "seed": p["seed"]},
                                    {"video": piece}, suffix=".mp4"))
    _progress(jid, "joining the parts and putting the sound back")
    lst = work / "parts.txt"
    lst.write_text("".join(f"file '{o}'\n" for o in outs))
    folder = S._dest(job["library"], "video")
    base = _base(job, jid)
    dest = folder / f"{base}.mp4"
    args = ["-f", "concat", "-safe", "0", "-i", str(lst)]
    if info.get("has_audio"):
        # 5.63.0: the original sound is copied when it already is AAC (it was encoded again at 192k)
        import subprocess
        acodec = subprocess.run([S.FFPROBE, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name",
                                 "-of", "csv=p=0", str(src)], capture_output=True, text=True).stdout.strip()
        args += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0",
                 *(["-c:a", "copy"] if acodec == "aac" else ["-c:a", "aac", "-b:a", "256k"])]
    args += ["-t", f"{dur:.3f}"]
    st = _studio()
    first = S._probe(outs[0])
    ci = st.color_info(outs[0])
    joined = False
    if ((first.get("width"), first.get("height")) == (out_w, out_h) and ci["codec"] == "h264"
            and ci["pix_fmt"] == "yuv420p"):
        # 5.63.0: the parts already are the asked size, so they are joined as they are (the join encoded them again
        # at CRF 16 through a scale that changed nothing); colours tagged if the parts do not say them
        try:
            S._ffmpeg_ok(*args, "-c:v", "copy", *st.copy_tags(outs[0]), "-movflags", "+faststart", str(dest),
                         what="joining the upscaled video")
            joined = True
        except RuntimeError as exc:
            log.warning("job %s: the parts could not be joined by copying (%s); encoding the join", jid, str(exc)[-200:])
    if not joined:
        cpre, tags = st.to709(outs[0])
        S._ffmpeg_ok(*args, "-vf", f"{cpre}scale={out_w}:{out_h}:flags=lanczos,setsar=1", "-c:v", "libx264", "-crf", "16",
                     "-preset", "veryfast", "-pix_fmt", "yuv420p", *tags, "-movflags", "+faststart", str(dest),
                     what="joining the upscaled video")
    notes = [f"{info['width']}x{info['height']} -> {out_w}x{out_h} ({m:g}x) with {label}, {dur:.1f} s at {fps:g} fps"
             + (f", in {len(segs)} parts" if len(segs) > 1 else "") + ("; original sound kept" if info.get("has_audio") else "")]
    files = {"mp4": S._url(dest)}
    _records(job, files)
    _studio()._done(jid, job, files, dest, notes=notes)
    shutil.rmtree(work, ignore_errors=True)


# ================================================================== tools
DOC_TEXTURE = """Make a seamless, tileable PBR texture (material) for games and 3D: FLUX 3 Klein draws it, it is made to
tile (offset and cut, then the cut lines are repainted), and colour, normal (OpenGL), roughness, metalness, height and
ambient-occlusion maps are made from it. Also a 3x3 tiled preview and a lit material ball (.glb and a picture).
prompt: the surface, e.g. "mossy cobblestone path", "weathered oak planks", "rusty corrugated metal", "lava rock".
material: sets roughness and metalness: "auto" (from the prompt, default), "stone", "brick", "wood", "metal",
  "fabric", "ground", "grass", "organic", "plastic", "tiles", "ice", "other".
size: 512 or 1024 px (default 1024; Roblox uses maps at up to 1024).
normal_strength: 0.2-3 (default 1): how deep the bumps look.
repair: repaint the cut lines with the image model (default true); false keeps the plain cut (faster).
maps: "auto" (default: Comfy Tatami when its files are installed, else derived), "learned" (Comfy Tatami: a model
    predicts base colour with the baked light removed, normal, height, roughness and ambient occlusion) or "derived"
    (worked out from the picture's light and dark, no extra model).
For Roblox: a MaterialVariant (Material Manager) or a SurfaceAppearance takes the colour, normal, roughness and
metalness maps. Takes about 2-3 minutes."""

DOC_ICONS = """Make a matching set of game icons (inventory items, abilities, UI) and pack them into atlas sheets for
Roblox: one picture per item in one shared style, cut out on transparent backgrounds, fitted into equal square cells,
plus a JSON map and a Luau ModuleScript that sets ImageRectOffset / ImageRectSize.
items: 1-24 short names, e.g. ["iron sword", "health potion", "wooden shield"].
style: the shared look, e.g. "hand-painted fantasy game icon, bold outlines, warm lighting" (default: a clean
  stylised game-icon look). style_image: optional existing icon to copy the style from (then style is ignored).
size: cell size 64, 128, 256 or 512 px (default 256; 16 per 1024 px atlas).
transparent: cut out each icon (default true). Takes about 1 minute per icon."""

DOC_SPRITES = """Make a 2D sprite sheet of one character in several poses: each pose is redrawn from the character
picture with FLUX 3 Klein, cut out, scaled alike and stood on one baseline, then laid out as a sheet with a JSON
frame map and an animated GIF preview.
poses: 2-16 poses or frames, e.g. ["standing idle", "mid-jump, knees tucked", "swinging a sword overhead",
  "hurt, leaning back"]. Separate drawings suit pose sets better than smooth walk cycles.
character: picture of the character (a job_id, upload: or link); without it, prompt describes one to draw first.
prompt: what the character is, when no picture is given, e.g. "a cartoon fox knight in blue armour".
layout: "grid" (default), "strip" (one row) or "flipbook" (2x2, 4x4 or 8x8, the poses loop to fill it: a Roblox
  ParticleEmitter flipbook). cell: 64-512 px per frame (default 256). fps: preview speed 1-30 (default 8).
Takes about 1 minute per pose."""

DOC_CHARSHEET = """Make a character turnaround sheet: the same character from several angles, labelled, on white, plus
each view as its own picture. Uses Qwen-Image-Edit 2511 with the Multiple-Angles LoRA (best at keeping the character
while turning the camera; Apache-2.0) when installed, otherwise FLUX 3 Klein edit.
image: the character (a job_id, upload: or link); a clear full-body front or three-quarter view works best.
views: any of "front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"
  (default ["front", "right", "back", "left"]).
engine: "auto" (default: Qwen when installed), "qwen" or "klein".
framing: "full" (whole body, default) or "close" (head and shoulders).
title: optional heading on the sheet. The front view makes a clean picture for generate_3d_model.
Takes about 1-2 minutes per view."""

DOC_UPSCALE_VIDEO = """Upscale and restore a video (sharper detail, less noise and compression blockiness, steady from
frame to frame). Long videos are done in parts that fit the card; the original sound is kept.
video: a job_id, upload: or link. scale: 2 (default) or 4, or target: "1080p", "1440p" or "2160p" (the shorter side
becomes 1080/1440/2160 px). The result may be at most 3840 px on its longest side.
engine: "auto" (default: RelayVSR when its nodes and files are installed, else SeedVR2 3B), "seedvr2" or "relayvsr".
  RelayVSR is one step and much quicker; its factor is 2x or 4x by checkpoint, and a target in between is reached by
  sizing the video first. It needs a newer ComfyUI than 0.42.
max_seconds: only the first N seconds (default: all, up to 600; longer videos are done in parts).
SeedVR2 takes roughly 1-3 minutes per second of 1080p output on a 16 GB card; RelayVSR a fraction of that."""


def register(server) -> None:
    global S
    S = server
    S.BUILDERS.update({"klein_inpaint": build_klein_inpaint, "qwen_angle": build_qwen_angle,
                       "seedvr2_video": build_seedvr2_video, "relayvsr_video": build_relayvsr_video})
    S.LOCAL_RUNNERS.update({"texture": run_texture, "icon_set": run_icon_set, "sprite_sheet": run_sprite_sheet,
                            "char_sheet": run_char_sheet, "upscale_video": run_upscale_video})
    for wf in ("texture", "icon_set", "sprite_sheet", "char_sheet"):
        S.RUN_TIMEOUTS[wf] = max(S.JOB_TIMEOUT, 3600)
    S.RUN_TIMEOUTS["upscale_video"] = max(S.JOB_TIMEOUT, 4 * 3600)
    S.RUN_TIMEOUTS["seedvr2_video"] = max(S.JOB_TIMEOUT, 4 * 3600)
    S.MODEL_LICENSES.update({"Qwen-Image-Edit 2511": "Apache-2.0 (with the Multiple-Angles and Lightning LoRAs, also "
                                                     "Apache-2.0)"})
    mcp = S.mcp
    lib_note = "\n" + S.LIBRARY_NOTE + "\nseed, name: optional."

    @mcp.tool(description=DOC_TEXTURE + lib_note)
    def generate_texture(prompt: str, library: str,
                         material: Literal["auto", "stone", "brick", "wood", "metal", "fabric", "ground", "grass",
                                           "organic", "plastic", "tiles", "ice", "other"] = "auto",
                         size: Literal[512, 1024] = 1024, normal_strength: float = 1.0, repair: bool = True,
                         maps: Literal["auto", "learned", "derived"] = "auto",
                         seed: Optional[int] = None, name: Optional[str] = None) -> str:
        prompt = S._check_text("prompt", prompt, 600)
        mat = T.guess_material(prompt) if material == "auto" else material
        if mat not in T.MATERIALS:
            raise ValueError("material must be one of: auto, " + ", ".join(T.MATERIALS))
        if int(size) not in (512, 1024):
            raise ValueError("size must be 512 or 1024")
        if maps == "learned" and not tatami_installed():
            raise ValueError('maps="learned" needs the Comfy Tatami files (Models page: "Comfy Tatami", about 30 GB). '
                             'Use maps="derived", or "auto" to use Tatami once it is installed.')
        params = {"prompt": prompt, "material": mat, "size": int(size), "repair": bool(repair),
                  "normal_strength": round(S._check_range("normal_strength", normal_strength, 0.2, 3.0), 2),
                  "maps": maps, "seed": S._seed(seed)}
        return S.submit(tool="generate_texture", workflow="texture", kind="image", library=S._check_library(library),
                        name=S.slug(name or prompt, "texture"), params=params,
                        model_label="FLUX 3 Klein (+ masked repaint)" if repair else "FLUX 3 Klein",
                        eta="about 2-3 minutes" if repair else "about 1-2 minutes")

    @mcp.tool(description=DOC_ICONS + lib_note)
    def generate_icon_set(items: list[str], library: str, style: Optional[str] = None,
                          style_image: Optional[str] = None, size: Literal[64, 128, 256, 512] = 256,
                          transparent: bool = True, seed: Optional[int] = None, name: Optional[str] = None) -> str:
        if isinstance(items, str):
            items = [x.strip() for x in items.replace("\n", ",").split(",")]
        items = [S._check_text("items", str(x), 120) for x in (items or []) if str(x).strip()]
        if not 1 <= len(items) <= 24:
            raise ValueError("items must hold 1 to 24 names")
        if int(size) not in (64, 128, 256, 512):
            raise ValueError("size must be 64, 128, 256 or 512")
        style = S._check_text("style", style or "Clean stylised game icon, soft shading, bold readable shapes, "
                                                  "saturated colours", 400)
        params = {"items": items, "style": style, "size": int(size), "transparent": bool(transparent),
                  "seed": S._seed(seed)}
        if style_image:
            params["inputs"] = {"style_image": S._media(style_image, "image", "style_image")}
        label = ("FLUX 3 Klein Edit" if style_image else "FLUX 3 Klein") + (" + BiRefNet" if transparent else "")
        return S.submit(tool="generate_icon_set", workflow="icon_set", kind="image", library=S._check_library(library),
                        name=S.slug(name or "_".join(items[:3]), "icons"), params=params, model_label=label,
                        eta=f"about {max(1, round(len(items) * 0.8))}-{len(items) * 1.5:g} minutes")

    @mcp.tool(description=DOC_SPRITES + lib_note)
    def generate_sprite_sheet(poses: list[str], library: str, character: Optional[str] = None,
                              prompt: Optional[str] = None, layout: Literal["grid", "strip", "flipbook"] = "grid",
                              cell: int = 256, fps: int = 8, seed: Optional[int] = None,
                              name: Optional[str] = None) -> str:
        if isinstance(poses, str):
            poses = [x.strip() for x in poses.replace("\n", ",").split(",")]
        poses = [S._check_text("poses", str(x), 200) for x in (poses or []) if str(x).strip()]
        if not 2 <= len(poses) <= 16:
            raise ValueError("poses must hold 2 to 16 poses")
        if layout == "flipbook" and len(poses) > 16:
            raise ValueError("a flipbook holds at most 16 poses here (4x4)")
        cell = int(S._check_range("cell", cell, 64, 512))
        params = {"poses": poses, "layout": layout, "cell": cell, "fps": int(S._check_range("fps", fps, 1, 30)),
                  "seed": S._seed(seed)}
        if character:
            params["inputs"] = {"character": S._media(character, "image", "character")}
        else:
            params["prompt"] = S._check_text("prompt (or a character picture)", prompt or "", 1000)
        return S.submit(tool="generate_sprite_sheet", workflow="sprite_sheet", kind="image",
                        library=S._check_library(library), name=S.slug(name or prompt or "sprites", "sprites"),
                        params=params, model_label="FLUX 3 Klein Edit + BiRefNet",
                        eta=f"about {len(poses) + (0 if character else 1)}-{2 * len(poses) + 1} minutes")

    @mcp.tool(description=DOC_CHARSHEET + lib_note)
    def create_character_sheet(image: str, library: str,
                               views: Optional[list[Literal["front", "front-right", "right", "back-right", "back",
                                                            "back-left", "left", "front-left"]]] = None,
                               engine: Literal["auto", "qwen", "klein"] = "auto",
                               framing: Literal["full", "close"] = "full", title: Optional[str] = None,
                               quality_level: Optional[Literal["best", "standard", "fast"]] = None,
                               seed: Optional[int] = None, name: Optional[str] = None) -> str:
        vs = [str(v).strip().lower().replace(" ", "-").replace("_", "-") for v in (views or ["front", "right", "back", "left"])]
        vs = list(dict.fromkeys(vs))
        bad = [v for v in vs if v not in VIEWS]
        if bad or not 1 <= len(vs) <= 8:
            raise ValueError("views must list 1-8 of: " + ", ".join(VIEWS))
        eng = engine
        if eng == "auto":
            eng = "qwen" if qwen_angles_installed() else "klein"
        params = {"inputs": {"image": S._media(image, "image", "image")}, "views": vs, "engine": eng,
                  "distance": "medium shot" if framing == "full" else "close-up", "seed": S._seed(seed),
                  "title": S._check_text("title", title or "", 80, required=False) or None,
                  "quality_level": S.quality_for(quality_level), "quality_asked": quality_level}
        label = "Qwen-Image-Edit 2511 + Multiple-Angles LoRA" if eng == "qwen" else "FLUX 3 Klein Edit"
        return S.submit(tool="create_character_sheet", workflow="char_sheet", kind="image",
                        library=S._check_library(library), name=S.slug(name or title or "character_sheet", "sheet"),
                        params=params, model_label=label,
                        eta=f"about {len(vs)}-{2 * len(vs)} minutes" + (" (the first view also loads the 20 GB model)"
                                                                         if eng == "qwen" else ""))

    @mcp.tool(description=DOC_UPSCALE_VIDEO + lib_note)
    def upscale_video(video: str, library: str, scale: Literal[2, 4] = 2,
                      target: Optional[Literal["1080p", "1440p", "2160p"]] = None, max_seconds: Optional[float] = None,
                      engine: Literal["auto", "seedvr2", "relayvsr"] = "auto",
                      seed: Optional[int] = None, name: Optional[str] = None) -> str:
        local = S._media(video, "video", "video")
        info = S._probe(local)
        if not info.get("has_video") or not info.get("width"):
            raise ValueError("video: that file has no video stream")
        dur = float(info.get("duration") or 0)
        cap = UPSCALE_VIDEO_MAX_SECONDS
        if max_seconds is not None:
            dur = min(dur, float(S._check_range("max_seconds", max_seconds, 1, cap)))
        if dur > cap:
            raise ValueError(f"video: {dur:.0f} s is longer than {cap:g} s; pass max_seconds, or cut it with edit_video "
                             "first. Nothing was queued.")
        short = min(info["width"], info["height"])
        m = (int(target[:-1]) / short) if target else float(scale)
        if m < 1.05:
            raise ValueError(f"video: it is already {info['width']}x{info['height']}; {target} would not make it bigger")
        long_out = max(info["width"], info["height"]) * m
        if long_out > 3840:
            raise ValueError(f"video: {info['width']}x{info['height']} x{m:.2f} would be {long_out:.0f} px wide; the "
                             "limit is 3840. Use a smaller scale or target. Nothing was queued.")
        # 5.63.0: up to 2.5x the 2x model runs on the full-size source and the result is resized (480p to 1080p,
        # 2.25x, took the 4x model on a source shrunk to 56 % first)
        ckpt = 2 if m <= 2.5 + 1e-6 else 4
        if engine not in ("auto", "seedvr2", "relayvsr"):
            raise ValueError('engine must be "auto", "seedvr2" or "relayvsr"')
        if engine == "relayvsr" and not S.install_check_off():
            miss = relayvsr_missing_nodes()
            if miss:
                raise ValueError("engine='relayvsr': this ComfyUI has no RelayVSR nodes (" + ", ".join(miss) + "); it "
                                 "needs a newer ComfyUI (see Health > Graph check before updating). Use engine='seedvr2' "
                                 "or 'auto'. Nothing was queued.")
        if engine == "auto":
            engine = "relayvsr" if relayvsr_ready(ckpt) else "seedvr2"
        params = {"inputs": {"video": local}, "multiplier": round(m, 4), "seconds": round(dur, 3), "seed": S._seed(seed),
                  "engine": engine}
        if engine == "relayvsr":
            params["ckpt"] = ckpt
        mins = dur * (long_out * long_out * 9 / 16) / (1920 * 1080) * 1.5 * (0.15 if engine == "relayvsr" else 1)
        return S.submit(tool="upscale_video", workflow="upscale_video", kind="video", library=S._check_library(library),
                        name=S.slug(name or Path(local).stem + "_upscaled", "upscaled"), params=params,
                        model_label=f"RelayVSR {ckpt}x" if engine == "relayvsr" else "SeedVR2 3B",
                        eta=f"roughly {max(1, round(mins * 0.6))}-{max(2, round(mins * 1.6))} minutes")
