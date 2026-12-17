"""5.49.0 engines (ComfyUI 0.49): ACE-Music V1 Flash songs, RMBG 3.0 soft-alpha cut-outs, WeVisOne-VL text-prompted
masks, and object removal from video (LTX-2.3 + the Obscura Remova IC-LoRA).

Every graph follows the official ComfyUI template of the same model (Comfy-Org/workflow_templates, December 2026):
  audio_ace_music_flash.json, utility_rmbg3_remove_background.json, utility_image_segment_wevisone_vl.json,
  template_ltx2_3_obscura_remova_lora_remove_object_from_video.json (rebuilt on core nodes: the template's
  LTXAddVideoICLoRAGuide is a KJNodes node; core LTXVAddGuide takes the IC-LoRA's parameters since 0.49, as in
  video_ltx2_3_ic_lora.json).

  ACE-Music V1 Flash: a 2B looped LM writes an ABC score and a plan (bpm/key/metre), then the music tokens, which a
    2B DiT renders: songs up to 600 s, 48 kHz stereo, 30 languages. One int8 checkpoint (about 9.3 GB in all).
  RMBG 3.0: a FIBO-2-based matting model that draws a soft grayscale alpha (hair, fur, glass, veils keep partial
    transparency), unlike BiRefNet's harder mask. 4 steps.
  WeVisOne-VL 2B: finds what a query names and returns masks (and boxes); one mask per picture of a batch.
  Obscura Remova: an IC-LoRA for LTX-2.3 that repaints a clip without the named object. Prompt shape (its card):
    "Remove the {object} from the foreground."
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Literal, Optional

log = logging.getLogger("media-mcp.engines28")
S = None                                       # the server module, set by register()

MIN_COMFY = (0, 49, 0)

ACE_FLASH = "ace_music_v1_flash_int8_convrot.safetensors"
ACE_FLASH_MAX_SECONDS = 600
RMBG3 = "rmbg3_int8_convrot.safetensors"
RMBG3_TE = "qwen3vl_4b_int8_convrot.safetensors"          # the same Qwen3-VL 4B int8 file FLUX 3 Klein uses
FLUX2_VAE = "flux2-vae.safetensors"
WEVIS = "wevisone_vl_2b_int8_convrot.safetensors"
SAM31 = "sam3.1_multiplex_fp16.safetensors"                 # 5.51: SAM 3.1 (Comfy-Org/sam3.1), segment_image engine
OBSCURA = "ltx23-obscura_remova.safetensors"
OBSCURA_URL = "https://civitai.com/api/download/models/2909707"
LTX23_CKPT = "ltx-2.3-22b-dev-fp8.safetensors"
LTX23_TE = "gemma_3_12B_it_fp4_mixed.safetensors"
LTX23_DISTILL = "ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors"

SOURCES = {
    ACE_FLASH: ("checkpoints", "Comfy-Org/ACE-Music-V1-Flash", f"checkpoints/{ACE_FLASH}"),
    RMBG3: ("diffusion_models", "briaai/RMBG-3.0-Comfy", f"diffusion_models/{RMBG3}"),
    WEVIS: ("text_encoders", "Comfy-Org/WeVisOne-VL", f"text_encoders/{WEVIS}"),
    SAM31: ("checkpoints", "Comfy-Org/sam3.1", f"checkpoints/{SAM31}"),
    OBSCURA: ("loras", OBSCURA_URL, OBSCURA),
}
SETS = {
    "ace_flash": [ACE_FLASH],
    "rmbg3": [RMBG3, RMBG3_TE, FLUX2_VAE],
    "wevisone": [WEVIS],
    "sam3": [SAM31],
    "obscura": [LTX23_CKPT, LTX23_TE, LTX23_DISTILL, OBSCURA],
}
LABELS = {"ace_flash": "ACE-Music V1 Flash", "rmbg3": "RMBG 3.0 (soft cut-outs)", "wevisone": "WeVisOne-VL (masks)", "sam3": "SAM 3.1 (masks)",
          "obscura": "LTX-2.3 Obscura Remova (object removal)"}
LICENSES = {
    "ACE-Music V1 Flash": "ACE-Music Community License (open weights; private use here)",
    "RMBG 3.0": "Bria RMBG 3.0 licence (open weights; private use here)",
    "WeVisOne-VL": "WeVisOne-VL licence (open weights; private use here)",
    "SAM 3.1": "SAM License (Meta; open weights; private use here)",
    "Obscura Remova": "Civitai LoRA (its page's terms; private use here)",
}

# RMBG 3.0's fixed matte instruction (the template's "no prompt writer" branch)
RMBG3_PROMPT = json.dumps({"edit_instruction": "Generate a detailed grayscale alpha matte. Map the opaque foreground to "
                           "white and the background to black. Produce soft, anti-aliased grayscale gradients at the "
                           "edges of the subject to represent fine details and transparency."})

REMOVE_FPS = 25
REMOVE_MAX_FRAMES = 121                        # the template's length (8n+1); about 4.8 s at 25 fps
REMOVE_SIZES = {"landscape": (960, 544), "vertical": (544, 960), "square": (736, 736)}
REMOVE_NEGATIVE = ("blurry, low resolution, ugly, garbled mess, compression artifacts, glitch, stop motion, still "
                   "image, pixelated, oversaturated")


class _G(dict):
    def n(self, nid: str, cls: str, **inputs) -> list:
        self[nid] = {"class_type": cls, "inputs": inputs}
        return [nid, 0]


def ready() -> bool:
    """ComfyUI 0.49 or newer (every graph here needs it)."""
    try:
        import engines26
        return engines26.comfy_at_least(MIN_COMFY)
    except Exception:  # noqa: BLE001
        return False


def _need_comfy(what: str) -> None:
    if S is not None and S.install_check_off():
        return
    if not ready():
        raise ValueError(f"{what} needs ComfyUI 0.49 or newer on the media server (set COMFYUI_REF=v0.49.0 and restart "
                         "ComfyUI; see docs/COMFYUI_UPGRADE_0490.md). Nothing was queued.")


# ------------------------------------------------------------------ ACE-Music V1 Flash
def ace_flash_caption(caption: str, bpm: Optional[int], key: Optional[str], sung: bool) -> str:
    """The caption the way the template writes it: style, then tempo, metre and key as plain words."""
    out = (caption or "").strip().rstrip(".")
    extra = []
    if bpm and f"{bpm} bpm" not in out.lower():
        extra.append(f"{int(bpm)} BPM")
    if key and key.lower() not in out.lower():
        extra.append(key)
    if not sung and "instrumental" not in out.lower():
        extra.append("instrumental, no vocals")
    return ", ".join([out] + extra) if out else ", ".join(extra)


def build_ace_flash(p: dict, prefix: str, names: dict) -> dict:
    g = _G()
    seed = int(p["seed"])
    caption = ace_flash_caption(p["caption"], p.get("bpm"), p.get("key"), p.get("sung", True))
    lyrics = p["lyrics"] if p.get("sung", True) else "[Instrumental]"
    dur = float(p["duration"])
    g.n("1", "CheckpointLoaderSimple", ckpt_name=ACE_FLASH)
    # the score and the plan (bpm / key / metre / language), then the music tokens that follow them
    g.n("2", "AceMusicFlashGenerateABC", clip=["1", 1], caption=caption, lyrics=lyrics, duration=dur, seed=seed,
        plan_mode="generate", max_abc_tokens=8192)
    g["3"] = {"class_type": "TextEncodeAceMusicFlash", "inputs": {
        "clip": ["1", 1], "caption": caption, "lyrics": lyrics, "duration": dur, "seed": seed, "use_abc": False,
        "plan_mode": "use supplied plan", "plan_mode.plan": ["2", 1], "abc": ["2", 0]}}
    g.n("4", "EmptyAceMusicFlashLatentAudio", seconds=["3", 1], batch_size=1)
    g.n("5", "ConditioningZeroOut", conditioning=["3", 0])
    g.n("6", "KSampler", model=["1", 0], positive=["3", 0], negative=["5", 0], latent_image=["4", 0], seed=seed,
        steps=15, cfg=1.0, sampler_name="ab3", scheduler="simple", denoise=1.0)
    g.n("7", "VAEDecodeAudio", samples=["6", 0], vae=["1", 2])
    g.n("8", "SaveAudioAdvanced", audio=["7", 0], filename_prefix=prefix, format="flac")
    S._set_save(g, "8", prefix)
    return dict(g)


# ------------------------------------------------------------------ RMBG 3.0
def build_rmbg3(p: dict, prefix: str, names: dict) -> dict:
    g = _G()
    g.n("1", "LoadImage", image=names["image"])
    g.n("2", "UNETLoader", unet_name=RMBG3, weight_dtype="default")
    g.n("3", "CLIPLoader", clip_name=RMBG3_TE, type="fibo2", device="default")
    g.n("4", "VAELoader", vae_name=FLUX2_VAE)
    g["5"] = {"class_type": "TextEncodeFibo2", "inputs": {
        "clip": ["3", 0], "prompt": RMBG3_PROMPT, "negative_prompt": "", "vae": ["4", 0], "images.image_1": ["1", 0],
        "width": 0, "height": 0, "batch_size": 1}}
    g.n("6", "KSampler", model=["2", 0], positive=["5", 0], negative=["5", 1], latent_image=["5", 2],
        seed=int(p.get("seed") or 42), steps=4, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0)
    g.n("7", "VAEDecode", samples=["6", 0], vae=["4", 0])
    g.n("8", "ImageToMask", image=["7", 0], channel="red")
    g.n("9", "GrowMask", mask=["8", 0], expand=int(p.get("grow", 1)), tapered_corners=True)
    g.n("10", "InvertMask", mask=["9", 0])
    g.n("11", "JoinImageWithAlpha", image=["1", 0], alpha=["10", 0])      # Join inverts: opaque where the matte is white
    g.n("12", "SaveImage", images=["11", 0], filename_prefix=prefix)
    return dict(g)


# ------------------------------------------------------------------ WeVisOne-VL masks
def wevis_nodes(g: "_G", image: list, queries: list, base: int = 20) -> list:
    """Detect nodes for each query over one image batch; -> [(query, [mask output])]. Shared by segment_image and the
    3D assembly's part naming (several views of the model in one batch, one mask per view)."""
    g.setdefault("w1", {"class_type": "CLIPLoader", "inputs": {"clip_name": WEVIS, "type": "stable_diffusion",
                                                               "device": "default"}})
    out = []
    for i, q in enumerate(queries):
        nid = f"w{base + i}"
        g[nid] = {"class_type": "WeVisOneDetect", "inputs": {"clip": ["w1", 0], "image": image, "task": "segmentation",
                                                             "query": q, "individual_masks": False, "max_length": 4096}}
        out.append((q, [nid, 0]))
    return out


def sam3_nodes(g: "_G", image: list, query: str, base: int = 40) -> list:
    """SAM 3.1 as the official template wires it: the checkpoint's own text encoder, SAM3_Detect (threshold 0.5, two
    refinement passes, one union mask). -> the MASK link."""
    g.setdefault(f"s{base}", {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SAM31}})
    g[f"s{base + 1}"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": [f"s{base}", 1], "text": query}}
    g[f"s{base + 2}"] = {"class_type": "SAM3_Detect", "inputs": {"model": [f"s{base}", 0], "image": image,
                                                               "conditioning": [f"s{base + 1}", 0], "threshold": 0.5,
                                                               "refine_iterations": 2, "individual_masks": False}}
    return [f"s{base + 2}", 0]


def build_wevis_segment(p: dict, prefix: str, names: dict) -> dict:
    g = _G()
    img = g.n("1", "LoadImage", image=names["image"])
    if p.get("engine") == "sam3":
        q, mask = p["query"], sam3_nodes(g, img, p["query"])
    else:
        (q, mask), = wevis_nodes(g, img, [p["query"]])
    g.n("2", "InvertMask", mask=mask)
    g.n("3", "JoinImageWithAlpha", image=img, alpha=["2", 0])           # the found thing, the rest transparent
    g.n("4", "SaveImage", images=["3", 0], filename_prefix=f"{prefix}_cutout")
    g.n("5", "MaskToImage", mask=mask)
    g.n("6", "SaveImage", images=["5", 0], filename_prefix=f"{prefix}_mask")
    return dict(g)


# ------------------------------------------------------------------ object removal (LTX-2.3 + Obscura Remova)
def removal_prompt(obj: str) -> str:
    o = obj.strip().rstrip(".")
    if o.lower().startswith("remove "):
        return o[0].upper() + o[1:] + "."
    import re
    o = re.sub(r"(?i)^(the|a|an)\s+", "", o)
    return f"Remove the {o} from the foreground."


def build_remove_object(p: dict, prefix: str, names: dict) -> dict:
    g = _G()
    w, h = REMOVE_SIZES[p["size"]]
    frames, fps, seed = int(p["frames"]), float(REMOVE_FPS), int(p["seed"])
    g.n("1", "LoadVideo", file=names["video"])
    g.n("2", "GetVideoComponents", video=["1", 0])                      # images, audio, fps
    g.n("3", "CheckpointLoaderSimple", ckpt_name=LTX23_CKPT)
    g.n("4", "LTXVAudioVAELoader", ckpt_name=LTX23_CKPT)
    g.n("5", "LTXAVTextEncoderLoader", text_encoder=LTX23_TE, ckpt_name=LTX23_CKPT, device="default")
    g.n("6", "LoraLoaderModelOnly", model=["3", 0], lora_name=LTX23_DISTILL, strength_model=0.4)
    g.n("7", "LoraLoaderModelOnly", model=["6", 0], lora_name=OBSCURA, strength_model=float(p.get("strength", 2.0)))
    g.n("8", "GetICLoRAParameters", iclora_model=["7", 0])
    g.n("9", "CLIPTextEncode", clip=["5", 0], text=removal_prompt(p["object"]))
    g.n("10", "CLIPTextEncode", clip=["5", 0], text=REMOVE_NEGATIVE)
    g.n("11", "LTXVConditioning", positive=["9", 0], negative=["10", 0], frame_rate=fps)
    g.n("12", "EmptyLTXVLatentVideo", width=w, height=h, length=frames, batch_size=1)
    g["13"] = {"class_type": "LTXVAddGuide", "inputs": {
        "positive": ["11", 0], "negative": ["11", 1], "vae": ["3", 2], "latent": ["12", 0], "image": ["2", 0],
        "frame_idx": 0, "strength": 1.0, "iclora_parameters": ["8", 0]}}
    g.n("14", "LTXVEmptyLatentAudio", audio_vae=["4", 0], frames_number=frames, frame_rate=fps, batch_size=1)
    g.n("15", "LTXVConcatAVLatent", video_latent=["13", 2], audio_latent=["14", 0])
    g.n("16", "KSampler", model=["7", 0], positive=["13", 0], negative=["13", 1], latent_image=["15", 0], seed=seed,
        steps=8, cfg=1.0, sampler_name="euler_ancestral_cfg_pp", scheduler="linear_quadratic", denoise=1.0)
    g.n("17", "LTXVSeparateAVLatent", av_latent=["16", 0])
    g.n("18", "LTXVCropGuides", positive=["13", 0], negative=["13", 1], latent=["17", 0])
    g.n("19", "VAEDecodeTiled", samples=["18", 2], vae=["3", 2], tile_size=768, overlap=64, temporal_size=4096,
        temporal_overlap=64)
    vid = {"images": ["19", 0], "fps": fps}
    if p.get("keep_audio", True) and p.get("has_audio"):
        vid["audio"] = ["2", 1]                                         # the clip's own sound, not a generated one
    g["20"] = {"class_type": "CreateVideo", "inputs": vid}
    g.n("21", "SaveVideo", video=["20", 0], filename_prefix=prefix, format="auto", **{"format.codec": "auto"},
        codec="auto")
    return dict(g)


def prepare_clip(src: Path, dest: Path, start: float, size: str) -> tuple[int, bool]:
    """The clip the remover reads: 25 fps, cropped and scaled to the size, at most 121 frames (8n+1). -> (frames,
    has audio)."""
    w, h = REMOVE_SIZES[size]
    info = S._probe(str(src))
    dur = float(info.get("duration") or 0) - start
    if dur <= 0.3:
        raise ValueError("start_seconds is past the end of the video")
    frames = min(REMOVE_MAX_FRAMES, int(dur * REMOVE_FPS))
    frames = max(9, (frames - 1) // 8 * 8 + 1)
    vf = (f"fps={REMOVE_FPS},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(src), "-frames:v", str(frames),
           "-vf", vf, "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    has_audio = bool(info.get("has_audio") or info.get("audio"))
    cmd += (["-c:a", "aac", "-b:a", "192k", "-t", f"{frames / REMOVE_FPS:.3f}"] if has_audio else ["-an"])
    subprocess.run(cmd + [str(dest)], check=True, timeout=600)
    return frames, has_audio


DOC_SEGMENT = """Cut out what a short text names: "the red car", "the dog's collar", "all the trees".
Gives a cut-out PNG (the named thing, the rest transparent) and a black-and-white mask PNG. Works on photos, art and
renders. Needs ComfyUI 0.49 on the media server.
image: one image reference. query: what to find, in a few words.
engine: "wevisone" (WeVisOne-VL, a vision-language model: understands longer descriptions and relations), "sam3"
(SAM 3.1: crisp object edges from a short noun phrase, e.g. "guitar", "red car") or "auto" (default: the server's
chosen default)."""

DOC_REMOVE_OBJECT = """Remove an object or a person from a short video clip (LTX-2.3 with the Obscura Remova IC-LoRA):
the clip is repainted without it, keeping the camera and the rest of the scene. About 4.8 s per clip (121 frames at
25 fps) from start_seconds; the clip's own sound is kept. Needs ComfyUI 0.49 on the media server.
video: one video reference. object: what to remove ("the crystal glass", "the man in the red shirt").
size: landscape (960x544, default), vertical (544x960) or square (736x736). strength: the LoRA strength (default 2.0,
as its card suggests; lower keeps more of the original)."""


BUILDERS = {"ace_flash": build_ace_flash, "rmbg3": build_rmbg3, "wevis_segment": build_wevis_segment,
            "remove_object": build_remove_object}


def register(server) -> None:
    global S
    S = server
    S.BUILDERS.update(BUILDERS)
    S.RUN_TIMEOUTS["remove_object"] = max(S.JOB_TIMEOUT, 3600)
    S.RUN_TIMEOUTS["ace_flash"] = max(S.JOB_TIMEOUT, 3600)
    S.MODEL_LICENSES.update(LICENSES)
    try:
        import requirements as rq
        rq.SOURCES.update(SOURCES)
        rq.SETS.update(SETS)
        getattr(rq, "SET_LABELS", {}).update(LABELS)
    except Exception as exc:  # noqa: BLE001
        log.warning("engines28: requirements not extended: %s", exc)

    @S.mcp.tool(description=DOC_SEGMENT + "\n" + S.LIBRARY_NOTE + "\nname: optional.\n\n" + S.MEDIA_NOTE)
    def segment_image(image: str, query: str, library: str, name: Optional[str] = None,
                      engine: Literal["auto", "wevisone", "sam3"] = "auto") -> str:
        _need_comfy("segment_image")
        if engine not in ("auto", "wevisone", "sam3"):
            raise ValueError('engine must be "auto", "wevisone" or "sam3"')
        eng = S.pref("segment_engine", "wevisone") if engine == "auto" else engine
        local = S._media(image, "image", "image")
        q = S._check_text("query", query, 200)
        return S.submit(tool="segment_image", workflow="wevis_segment", kind="image",
                        library=S._check_library(library), name=S.slug(name or f"{Path(local).stem}_{q}", "segment"),
                        params={"inputs": {"image": local}, "query": q, "seed": 0, "engine": eng},
                        model_label="SAM 3.1" if eng == "sam3" else "WeVisOne-VL", eta="10-40 seconds")

    @S.mcp.tool(description=DOC_REMOVE_OBJECT + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE)
    def remove_object_from_video(video: str, object: str, library: str, start_seconds: float = 0.0,
                                 size: Literal["landscape", "vertical", "square"] = "landscape",
                                 strength: float = 2.0, keep_audio: bool = True, seed: Optional[int] = None,
                                 name: Optional[str] = None) -> str:
        _need_comfy("remove_object_from_video")
        src = Path(S._media(video, "video", "video"))
        obj = S._check_text("object", object, 160)
        strength = float(S._check_range("strength", strength, 0.5, 3.0))
        start = float(S._check_range("start_seconds", start_seconds, 0, 36000))
        dest = S.UPLOAD_DIR / f"rmobj_{S.slug(src.stem, 'clip')}_{int(start * 1000)}_{size}.mp4"
        frames, has_audio = prepare_clip(src, dest, start, size)
        return S.submit(tool="remove_object_from_video", workflow="remove_object", kind="video",
                        library=S._check_library(library), name=S.slug(name or f"{src.stem}_no_{obj}", "removed"),
                        params={"inputs": {"video": str(dest)}, "object": obj, "size": size, "frames": frames,
                                "strength": strength, "keep_audio": bool(keep_audio), "has_audio": has_audio,
                                "seed": S._seed(seed)},
                        model_label="LTX-2.3 + Obscura Remova", eta="about 4-10 minutes")
