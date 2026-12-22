"""5.56.0 engines (quality design, batch 3): LongCat-Video-Avatar 1.6 talking videos and JoyLTX Retake.

  LongCat-Video-Avatar 1.6 (Meituan; ComfyUI-LongCat-Avatar by PedroMarinhoDev, GPL-3.0): one photo and a voice
    track become a lip-synced talking video that holds the face and body past 10 minutes. 8-step distilled path
    (DMD LoRA for the first steps, OPSD for the rest), 93-frame segments each continuing from the last 13 frames of the
    one before, Whisper large-v3 audio features, Wan 2.1's UMT5 text encoder and VAE. int8 DiT (14.9 GiB), the
    lowest-error quantised build, but 5.57.1 uses W6A8 (it fits without dynamic VRAM). Graph from the pack's
    example_workflows/longcat_avatar_video.json.
  JoyLTX Retake (ComfyUI-JoyLTX25, MIT): regenerate one time window of a finished LTX-2.5 clip, everything outside it
    frozen as latents, on the stock LTX-2.5 distilled model (ComfyUI's own Retake nodes call Lightricks' paid
    service, which this stack does not use). Modes: picture and sound, picture only (keeps the performance and voice),
    sound only (keeps the picture).
"""
from __future__ import annotations

import logging
import shutil
import math
from pathlib import Path
from typing import Literal, Optional

log = logging.getLogger("media-mcp.engines29")
S = None                                       # the server module, set by register()

LONGCAT_UNET = "longcat_video_avatar_1.6_int8_convrot.safetensors"
# 5.57.1: which DiT build. The pack fits big builds through ComfyUI's dynamic VRAM, which this server runs without
# (--disable-dynamic-vram, after the Xid faults), so the 14.9 GiB int8 file loads whole and runs out of memory on the
# 16 GB card (live, 5.56.0). W6A8 (12.3 GiB, 2.1 % error) is the best build that fits, W4A8 (8.8 GiB, 6.4 %) the
# fallback. LONGCAT_VARIANT=int8|w6a8|w4a8 forces one; auto picks the first installed of w6a8, w4a8, int8.
LONGCAT_VARIANTS = {"w6a8": "longcat_video_avatar_1.6_w6a8.safetensors",
                    "w4a8": "longcat_video_avatar_1.6_w4a8.safetensors",
                    "int8": LONGCAT_UNET}
LONGCAT_VARIANT = __import__("os").environ.get("LONGCAT_VARIANT", "auto").strip().lower()
LONGCAT_DMD = "longcat_video_avatar_1.6_dmd_lora_bf16.safetensors"
LONGCAT_OPSD = "longcat_video_avatar_1.6_opsd_lora_bf16.safetensors"
WHISPER_ENC = "whisper_large_v3_encoder_fp16.safetensors"
UMT5 = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
WAN_VAE = "wan_2.1_vae.safetensors"
LONGCAT_REPO = "PedroMarinhoDev/LongCat-Video-Avatar-1.6-ComfyUI"
LONGCAT_SIZES = {"480p": (832, 480), "480p_vertical": (480, 832), "square": (640, 640)}
LONGCAT_MAX_SECONDS = 600.0
LONGCAT_FPS = 25

LTX25_UNET = "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
LTX25_TE = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
LTX25_VVAE = "ltx-2.5-video-vae-bf16.safetensors"
LTX25_AVAE = "ltx-2.5-audio-vae-bf16.safetensors"
# 5.58: LTX-2.5 DFR image to video (Comfy-Org template video_ltx2_5_dfr_i2v): a half-size first pass, a x2 spatial
# pass guided by the pixel-upscaler IC-LoRA with the first pass as its detailing reference, then a x2 temporal pass
# (24 -> 48 fps). Live on the 4060 Ti (5.57.2): 5 s at 1280x704 in 12.8 min; against the best-of-2 standard path
# (7.6 min) it held the face and the waving hand where the standard takes drifted and smeared.
DFR_FILE = "ltx25_dfr_i2v.json"
DFR_LORA = "ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors"
DFR_LORA_REPO = "Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler"
DFR_SPATIAL = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
DFR_TEMPORAL = "ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors"
DFR_MAX_SECONDS = 10.0
DFR_SIZES = {"720p": (1280, 704), "720p_vertical": (704, 1280), "square": (960, 960), "480p": (832, 448),
             "480p_vertical": (448, 832)}
DFR_NODES = {"1": "LoadImage", "2": "SaveVideo", "5508": "PrimitiveStringMultiline", "5509": "PrimitiveStringMultiline",
             "5904": "ResizeImageMaskNode", "5917": "PrimitiveFloat", "5918": "PrimitiveFloat", "5808": "RandomNoise",
             "5843": "RandomNoise", "5878": "RandomNoise", "5767": "PrimitiveBoolean", "5742": "UNETLoader", "5745": "CLIPLoader",
             "5903": "LoraLoaderModelOnly", "5743": "LatentUpscaleModelLoader", "5747": "LatentUpscaleModelLoader"}
DFR_MINUTES_PER_5S = (12, 15)                # 720p, measured; 480p about half
RETAKE_MAX_SECONDS = 20.0                    # the whole clip is encoded; longer clips are cut to this
RETAKE_MAX_SIDE = 1280
RETAKE_MODES = {"video_and_audio": "video + audio (redo the moment)",
                "video_only": "video only (keep the performance)",
                "audio_only": "audio only (keep the picture)"}

SOURCES = {
    LONGCAT_UNET: ("diffusion_models", LONGCAT_REPO, f"diffusion_models/longcat-video-avatar/{LONGCAT_UNET}"),
    LONGCAT_VARIANTS["w6a8"]: ("diffusion_models", LONGCAT_REPO,
                               f"diffusion_models/longcat-video-avatar/{LONGCAT_VARIANTS['w6a8']}"),
    LONGCAT_VARIANTS["w4a8"]: ("diffusion_models", LONGCAT_REPO,
                               f"diffusion_models/longcat-video-avatar/{LONGCAT_VARIANTS['w4a8']}"),
    LONGCAT_DMD: ("loras", LONGCAT_REPO, f"loras/longcat-video-avatar/{LONGCAT_DMD}"),
    LONGCAT_OPSD: ("loras", LONGCAT_REPO, f"loras/longcat-video-avatar/{LONGCAT_OPSD}"),
    WHISPER_ENC: ("audio_encoders", LONGCAT_REPO, f"audio_encoders/{WHISPER_ENC}"),
}
SOURCES.update({
    DFR_LORA: ("loras", DFR_LORA_REPO, DFR_LORA),                       # gated: accept its licence on Hugging Face
    DFR_SPATIAL: ("latent_upscale_models", "Lightricks/LTX-2.5", f"latent_upscale_models/{DFR_SPATIAL}"),
    DFR_TEMPORAL: ("latent_upscale_models", "Lightricks/LTX-2.5", f"latent_upscale_models/{DFR_TEMPORAL}"),
})
SETS = {"longcat": [LONGCAT_VARIANTS["w6a8"], LONGCAT_DMD, LONGCAT_OPSD, WHISPER_ENC, UMT5, WAN_VAE],
        "retake": [LTX25_UNET, LTX25_TE, LTX25_VVAE, LTX25_AVAE],
        "ltx25_dfr": [LTX25_UNET, LTX25_TE, LTX25_VVAE, LTX25_AVAE, DFR_LORA, DFR_SPATIAL, DFR_TEMPORAL]}
LABELS = {"longcat": "LongCat-Video-Avatar 1.6 (talking video)", "retake": "LTX-2.5 + JoyLTX Retake",
          "ltx25_dfr": "LTX-2.5 DFR image to video (best level: 3 passes, 48 fps)"}
LICENSES = {"LongCat-Video-Avatar 1.6": "MIT (Meituan); ComfyUI node pack GPL-3.0 (private use here)",
            "JoyLTX Retake": "MIT node pack on the LTX-2 Community License model (private use here)",
            "LTX-2.5 pixel spatial upscaler IC-LoRA": "LTX-2 Community License (gated on Hugging Face; private use here)"}


class _G(dict):
    def n(self, nid: str, cls: str, **inputs) -> list:
        self[nid] = {"class_type": cls, "inputs": inputs}
        return [nid, 0]


def model_path(folder: str, name: str) -> str:
    """The name ComfyUI lists for a model file (it may sit in a subfolder, e.g. longcat-video-avatar/...)."""
    for n in (S._available_models(folder) if S is not None else []):
        if Path(n).name == name:
            return n
    return name


def nodes_ready(*names: str) -> list:
    """The node classes ComfyUI does not have (empty when all are there, or when ComfyUI cannot be asked)."""
    try:
        import httpx
        missing = []
        for n in names:
            r = httpx.get(f"{S.COMFY_URL}/object_info/{n}", timeout=10)
            if r.status_code == 200 and not r.json():
                missing.append(n)
        return missing
    except Exception:  # noqa: BLE001
        return []


def _need_nodes(what: str, *names: str) -> None:
    if S is not None and S.install_check_off():
        return
    missing = nodes_ready(*names)
    if missing:
        raise ValueError(f"{what} needs ComfyUI nodes that are not installed ({', '.join(missing)}): run the ComfyUI "
                         "add-ons installer (comfyui/addons/README.md) and restart ComfyUI. Nothing was queued.")


def longcat_unet() -> Optional[str]:
    """The DiT file to use (see LONGCAT_VARIANTS), or None when none is installed."""
    have = {Path(n).name for n in (S._available_models("diffusion_models") if S is not None else [])}
    if LONGCAT_VARIANT in LONGCAT_VARIANTS:
        return LONGCAT_VARIANTS[LONGCAT_VARIANT]
    for key in ("w6a8", "w4a8", "int8"):
        if LONGCAT_VARIANTS[key] in have:
            return LONGCAT_VARIANTS[key]
    return None


LONGCAT_SEG_FRAMES, LONGCAT_COND_FRAMES, LONGCAT_FPS = 93, 13, 25
LONGCAT_SEG_MINUTES = (5.0, 6.0)        # measured 5.57.1: W6A8, 480p, 8 steps at about 38-40 s, partly loaded


def longcat_segments(seconds: float) -> int:
    """93-frame segments that cover the speech, each continuing from the last 13 frames (the pack's segment_count)."""
    frames = max(1, int(round(float(seconds) * LONGCAT_FPS)))
    step = LONGCAT_SEG_FRAMES - LONGCAT_COND_FRAMES
    return 1 + max(0, -(-(frames - LONGCAT_SEG_FRAMES) // step))


def longcat_minutes(seconds: float) -> tuple:
    n = longcat_segments(seconds)
    return max(1, round(n * LONGCAT_SEG_MINUTES[0])), max(2, round(n * LONGCAT_SEG_MINUTES[1]))


def longcat_ready() -> bool:
    """LongCat's nodes and a model file are on the server (auto choices only pick it then)."""
    try:
        return longcat_unet() is not None and not nodes_ready("LongCatAvatarVideo")
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------ LTX-2.5 DFR image to video
def dfr_ready() -> bool:
    """The DFR graph, its IC-LoRA and both latent upscalers are on the server (the best level only uses it then)."""
    try:
        if not (S.WORKFLOW_DIR / DFR_FILE).is_file() or not S.ltx25_installed():
            return False
        loras = {Path(n).name for n in S._available_models("loras")}
        ups = {Path(n).name for n in S._available_models("latent_upscale_models")}
        return DFR_LORA in loras and DFR_SPATIAL in ups and DFR_TEMPORAL in ups
    except Exception:  # noqa: BLE001
        return False


def dfr_wanted(params: dict, level: str, long: bool) -> bool:
    """Image or (5.59) text to video on stock LTX-2.5 at the best level, one clip of up to 10 s."""
    return (params.get("mode") in ("i2v", "t2v") and params.get("engine") == "ltx2.5" and level == "best" and not long
            and not params.get("ltx_model") and float(params.get("duration") or 0) <= DFR_MAX_SECONDS and dfr_ready())


def dfr_eta(params: dict) -> str:
    lo, hi = DFR_MINUTES_PER_5S
    k = max(1.0, float(params.get("duration") or 5) / 5)
    if params.get("resolution", "720p") not in ("720p", "720p_vertical", "square"):
        k /= 2
    return (f"about {max(3, round(lo * k))}-{max(5, round(hi * k))} minutes (best level: LTX-2.5 DFR, three passes, "
            f"one take; a repair of one faulty stretch can add about 5)")


def build_ltx25_dfr(p: dict, prefix: str, names: dict) -> dict:
    g = S.load_workflow(DFR_FILE)
    w, h = DFR_SIZES[p.get("resolution") or "720p"]
    seed = int(p["seed"])
    t2v = not names.get("image")
    g["1"]["inputs"]["image"] = names.get("image") or names["blank"]   # text to video: the blank only sets the frame size
    g["5767"]["inputs"]["value"] = t2v                                 # bypasses the three picture-conditioning nodes
    g["5508"]["inputs"]["value"] = p["prompt"]
    g["5509"]["inputs"]["value"] = p.get("negative") or S.LTX_NEGATIVE
    g["5904"]["inputs"]["resize_type.width"] = w          # the picture is fitted (centre crop) to the frame
    g["5904"]["inputs"]["resize_type.height"] = h
    g["5918"]["inputs"]["value"] = float(p["duration"])
    g["5917"]["inputs"]["value"] = float(p["fps"])        # the result runs at twice this (temporal x2)
    for k, nid in enumerate(("5808", "5843", "5878")):      # one seed per pass
        g[nid]["inputs"]["noise_seed"] = (seed + k) % (2 ** 63)
    g["5742"]["inputs"]["unet_name"] = model_path("diffusion_models", LTX25_UNET)
    g["5745"]["inputs"]["clip_name"] = model_path("text_encoders", LTX25_TE)
    g["5903"]["inputs"]["lora_name"] = model_path("loras", DFR_LORA)
    g["5743"]["inputs"]["model_name"] = model_path("latent_upscale_models", DFR_SPATIAL)
    g["5747"]["inputs"]["model_name"] = model_path("latent_upscale_models", DFR_TEMPORAL)
    g["2"]["inputs"]["filename_prefix"] = prefix
    if t2v:
        _t2v_noise_masks(g)
    return g


DFR_REFINE_INPLACE = ("5832", "5872")      # the in-place picture nodes of passes 2 and 3


def _t2v_noise_masks(g: dict) -> None:
    """5.61.1: text to video bypasses the in-place picture nodes, so passes 2 and 3 got a latent with no noise mask,
    and ComfyUI's LTXVAddGeneratedKeyframes then counts every non-empty latent frame as taken ("Every candidate
    detailing-keyframe pixel already has an image keyframe or a guide"; live job da8d9a3d6625). Each of those latents
    gets an all-ones mask (nothing frozen, the same as no mask for the sampler) from core nodes: the in-place node at
    strength 0 makes the mask, LatentMultiply by 0 clears its samples, LatentAdd puts the real latent back under it."""
    for k, nid in enumerate(DFR_REFINE_INPLACE):
        node = g[nid]["inputs"]
        src = node["latent"]
        a, z, m = f"97{k}1", f"97{k}2", f"97{k}3"
        g[a] = {"class_type": "LTXVImgToVideoInplace", "inputs": {"vae": node["vae"], "image": node["image"],
                                                                   "latent": src, "strength": 0.0, "bypass": False}}
        g[z] = {"class_type": "LatentMultiply", "inputs": {"samples": [a, 0], "multiplier": 0.0}}
        g[m] = {"class_type": "LatentAdd", "inputs": {"samples1": [z, 0], "samples2": src}}
        node["latent"] = [m, 0]


# ------------------------------------------------------------------ LongCat talking video
def build_longcat(p: dict, prefix: str, names: dict) -> dict:
    w, h = LONGCAT_SIZES[p.get("resolution") or "480p"]
    g = _G()
    model = g.n("2", "LongCatAvatarModelLoader",
                unet_name=model_path("diffusion_models", p.get("longcat_unet") or longcat_unet() or LONGCAT_UNET))
    clip = g.n("3", "CLIPLoader", clip_name=UMT5, type="wan", device="default")
    pos = g.n("4", "CLIPTextEncode", clip=clip, text=p.get("prompt") or "A person talking to the camera.")
    vae = g.n("5", "VAELoader", vae_name=WAN_VAE)
    img = g.n("6", "LoadImage", image=names["image"])
    aud = g.n("7", "LoadAudio", audio=names["audio"])
    enc = g.n("8", "AudioEncoderLoader", audio_encoder_name=WHISPER_ENC)
    feats = g.n("9", "LongCatAvatarAudioEncode", audio_encoder=enc, audio=aud)
    video = g.n("10", "LongCatAvatarVideo", model=model, positive=pos, vae=vae, audio_features=feats, audio=aud,
                dmd_lora=model_path("loras", LONGCAT_DMD), opsd_lora=model_path("loras", LONGCAT_OPSD),
                seed=int(p.get("seed") or 0) % (2 ** 63), width=w, height=h, max_segments=0, sampler_name="euler",
                mix_steps=4, mix_alpha=1.0, ref_img_index=10, encoder="auto", start_image=img)
    g.n("11", "SaveVideo", video=video, filename_prefix=prefix, format="auto", codec="auto",
        **{"format.codec": "auto"})
    return dict(g)


def longcat_submit(prompt: str, library: str, image: Optional[str], audio: Optional[str], audio_start_seconds: float,
                   duration_seconds: Optional[float], resolution: str, seed: Optional[int], name: Optional[str]) -> str:
    """generate_video engine="longcat": a talking video as long as the speech (up to 10 minutes)."""
    if not (image and audio):
        raise ValueError('engine="longcat" needs an image (the speaker) and audio (the speech)')
    _need_nodes('engine "longcat"', "LongCatAvatarVideo", "LongCatAvatarAudioEncode")
    resolution = {"720p": "480p", "720p_vertical": "480p_vertical"}.get(resolution, resolution)
    if resolution not in LONGCAT_SIZES:
        raise ValueError("LongCat renders at 480p: resolution must be 480p, 480p_vertical or square")
    img = S._media(image, "image", "image")
    src = S._media(audio, "audio", "audio")
    alen = float(S._probe(src).get("duration") or 0)
    start = round(S._check_range("audio_start_seconds", audio_start_seconds, 0, max(0.0, alen - 1.0)), 3)
    most = min(LONGCAT_MAX_SECONDS, max(2.0, alen - start))
    dur = most if not duration_seconds else min(most, float(duration_seconds))
    dur = round(S._check_range("duration_seconds", dur, 2.0, most + 0.05), 2)
    cut = S.UPLOAD_DIR / f"longcat_{S.slug(Path(src).stem, 'speech')}_{int(start * 1000)}_{int(dur * 1000)}.wav"
    if not cut.is_file():
        S._ffmpeg_ok("-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", src, "-ac", "1", "-ar", "16000",
                     str(cut), what="speech cut")
    unet = longcat_unet()
    if unet is None and not S.install_check_off():
        raise ValueError("LongCat's model is not installed: download the W6A8 build (longcat_video_avatar_1.6_w6a8) "
                         "from the Models page. Nothing was queued.")
    # 5.63.0: the 16 kHz mono cut is only the lip-sync drive. LongCat's node also writes it as the clip's sound track,
    # so every talking video shipped band-limited to 8 kHz in mono; finish_video now lays the original (audio_source,
    # from audio_start, for the clip's length) back over the picture, as it does for LTX image+audio clips.
    params = {"prompt": prompt, "duration": dur, "audio_start": start, "resolution": resolution,
              "seed": S._seed(seed), "engine": "longcat", "longcat_unet": unet,
              "restore_audio": True, "audio_source": src,
              "inputs": {"image": img, "audio": str(cut)}}
    lo, hi = longcat_minutes(dur)
    build = next((k for k, v in LONGCAT_VARIANTS.items() if v == unet), "int8").upper()
    return S.submit(tool="generate_video", workflow="longcat", kind="video", library=S._check_library(library),
                    name=S.slug(name or prompt, "talking"), params=params,
                    model_label=f"LongCat-Video-Avatar 1.6 ({build}, 480p)",
                    eta=f"about {lo}-{hi} minutes ({longcat_segments(dur)} segment(s) of 3.7 s, about 5-6 minutes each "
                        f"on the 4060 Ti)")


# ------------------------------------------------------------------ Retake
def prepare_retake(src: Path, dest: Path, max_s: float = RETAKE_MAX_SECONDS) -> dict:
    """A copy LTX can encode whole: sides cut to multiples of 32 (longest side at most 1280), 8k+1 frames, a sound
    track (silence when the clip has none). Returns {fps, frames, seconds, width, height, had_audio}."""
    info = S._probe(src)
    fps = float(info.get("fps") or 24) or 24.0
    fps = min(60.0, max(12.0, fps))
    w, h = int(info.get("width") or 1280), int(info.get("height") or 720)
    scale = min(1.0, RETAKE_MAX_SIDE / max(w, h))
    tw, th = max(64, int(w * scale) // 32 * 32), max(64, int(h * scale) // 32 * 32)
    dur = min(float(info.get("duration") or 0), max_s)
    frames = max(9, 8 * int((int(dur * fps) - 1) // 8) + 1)
    had_audio = bool(info.get("has_audio"))
    secs = frames / fps
    args = ["-y", "-i", str(src)]
    if not had_audio:
        args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    args += ["-map", "0:v:0", "-map", "0:a:0" if had_audio else "1:a:0", "-t", f"{secs:.4f}", "-frames:v", str(frames),
             "-vf", f"fps={fps:g},scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th}",
             # 5.63.0: a work copy for the model: visually lossless (it was CRF 12 veryfast), and it carries the
             # clip's colour tags, which ffmpeg 5.1 drops and ComfyUI needs to read a BT.709 clip as one
             "-c:v", "libx264", "-preset", "fast", "-crf", "8", "-pix_fmt", "yuv420p",
             *__import__("studio").keep_tags(src),
             "-c:a", "aac", "-b:a", "256k", "-ar", "48000", str(dest)]
    S._ffmpeg_ok(*args, what="retake source")
    return {"fps": fps, "frames": frames, "seconds": round(frames / fps, 3), "width": tw, "height": th,
            "had_audio": had_audio}


SPLICE_FADE = 3            # frames of crossfade at each edge of a spliced repair
SPLICE_GUARD = 8           # frames kept from the Retake render beyond the window on each side (one latent step)


def splice_retake(orig: Path, fixed: Path, start: float, end: float, out: Path) -> Optional[dict]:
    """5.63.0: a kept repair changes only the repaired stretch. The Retake render passes the whole clip through the
    LTX VAE and two more encodes, so replacing the clip with it softened every frame, and at the best level swapped
    a three-pass 48 fps clip for a single-pass one, for a judge that had only looked inside the window. Here the
    frames of `fixed` from one latent step before the window to one after it (LTX works in steps of 8 frames; in
    that margin the render shows the frozen original, so the joins are seamless) are laid over `orig` with a
    3-frame crossfade at each edge, and the result is encoded once from the original; its sound is copied.
    Only when both clips have the same size and frame rate (frame-accurate); otherwise None and nothing is written.
    Returns {"frames": [first, last + 1], "fps"}."""
    import studio
    a, b = S._probe(orig), S._probe(fixed)
    fps = float(a.get("fps") or 0)
    if (not fps or abs(fps - float(b.get("fps") or 0)) > 0.01
            or (a.get("width"), a.get("height")) != (b.get("width"), b.get("height"))):
        return None

    def count(path) -> int:
        r = S._ffmpeg("-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-stats", "-")
        import re
        m = re.findall(r"frame=\s*(\d+)", r.stderr or "")
        return int(m[-1]) if m else int(round(float(S._probe(path).get("duration") or 0) * fps))
    n_fixed, n_orig = count(fixed), count(orig)
    x = SPLICE_FADE
    f0 = max(0, int(start * fps) // 8 * 8 - SPLICE_GUARD)
    f1 = min(n_fixed, -(-math.ceil(end * fps) // 8) * 8 + SPLICE_GUARD + 1)
    if f1 + x > n_fixed and n_fixed < n_orig:      # the render is shorter than the clip: leave room to fade back
        f1 = n_fixed - x
    if f1 - f0 < 2 * x:
        return None
    pre0, tags = studio.to709(orig)
    pre1, _ = studio.to709(fixed)
    grid = f"fps={fps:g},setpts=N/({fps:g}*TB)"
    fades = ((f"fade=t=in:s={f0 - x}:n={x}:alpha=1," if f0 - x > 0 else "")
             + (f"fade=t=out:s={f1}:n={x}:alpha=1," if f1 + x <= n_orig else ""))
    fc = (f"[0:v]{pre0}{grid},format=yuv420p[o];"
          f"[1:v]{pre1}{grid},format=yuva420p,{fades}trim=start_frame={max(0, f0 - x)}:end_frame={min(n_fixed, f1 + x)}[f];"
          f"[o][f]overlay=eof_action=pass:format=yuv420,format=yuv420p[v]")
    S._ffmpeg_ok("-y", "-i", str(orig), "-i", str(fixed), "-filter_complex", fc, "-map", "[v]", "-map", "0:a?",
                 "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", *(tags or studio.TAG709),
                 "-c:a", "copy", "-movflags", "+faststart", str(out), what="splicing the repair")
    return {"frames": [f0, f1], "fps": fps}


SOUND_FADE = 0.03        # seconds of crossfade where the redone sound joins the original


def splice_retake_tool(orig: Path, fixed: Path, start: float, end: float, mode: str, out: Path) -> Optional[dict]:
    """5.63.1: retake_video keeps everything outside the stretch exactly as it was. Live on 5.63.0 its result was
    still the whole Retake render (frames outside the stretch 36 dB from the source: one VAE pass and two encodes
    softer), because only the automatic repair was spliced. Picture: as splice_retake (or copied untouched when only
    the sound was redone). Sound: the original outside the stretch, the redone sound inside, 30 ms crossfades; the
    original's sound alone when only the picture was redone. None when it cannot be done frame-accurately."""
    mode = mode or "video_and_audio"
    work = out.with_name(out.stem + "_v.mp4")
    try:
        if mode == "audio_only":
            cut = {"frames": None, "fps": float(S._probe(orig).get("fps") or 0)}
            pic = orig
        else:
            cut = splice_retake(orig, fixed, start, end, work)
            if not cut:
                return None
            pic = work
        if mode == "video_only" or not (S._probe(orig).get("has_audio") and S._probe(fixed).get("has_audio")):
            if pic is orig:
                return None
            shutil.copyfile(pic, out)
            return dict(cut, sound="original")
        d = SOUND_FADE
        dur = float(S._probe(orig).get("duration") or 0)
        t0, t1 = max(0.0, float(start)), min(float(end), dur)
        if t1 - t0 < 4 * d:
            return None
        A = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        parts, chain = [], []
        if t0 > d:                                       # the original up to the stretch (+ the fade's overlap)
            parts.append(f"[0:a]{A}atrim=0:{t0 + d:.4f},asetpts=N/SR/TB[a0]")
            chain.append("a0")
        parts.append(f"[1:a]{A}atrim={(t0 if t0 > d else 0):.4f}:{min(t1 + d, dur):.4f},asetpts=N/SR/TB[a1]")
        chain.append("a1")
        if dur - t1 > 2 * d:                             # the original after it
            parts.append(f"[0:a]{A}atrim={t1:.4f},asetpts=N/SR/TB[a2]")
            chain.append("a2")
        cur = chain[0]
        for i, nxt in enumerate(chain[1:]):
            parts.append(f"[{cur}][{nxt}]acrossfade=d={d}:c1=tri:c2=tri[x{i}]")
            cur = f"x{i}"
        S._ffmpeg_ok("-y", "-i", str(orig), "-i", str(fixed), "-i", str(pic), "-filter_complex", ";".join(parts),
                     "-map", "2:v:0", "-map", f"[{cur}]", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                     "-movflags", "+faststart", str(out), what="joining the redone sound")
        return dict(cut, sound="redone inside the stretch")
    finally:
        work.unlink(missing_ok=True)


def build_retake(p: dict, prefix: str, names: dict) -> dict:
    g = _G()
    model = g.n("1", "UNETLoader", unet_name=LTX25_UNET, weight_dtype="default")
    clip = g.n("2", "CLIPLoader", clip_name=LTX25_TE, type="ltxv", device="default")
    vvae = g.n("3", "VAELoader", vae_name=LTX25_VVAE)
    avae = g.n("4", "VAELoader", vae_name=LTX25_AVAE)
    vid = g.n("5", "LoadVideo", file=names["video"])
    g.n("6", "GetVideoComponents", video=vid)
    g.n("7", "JoyLTX_Retake", model=model, clip=clip, video_vae=vvae, audio_vae=avae, images=["6", 0], audio=["6", 1],
        prompt=p["prompt"], negative=p.get("negative") or S.LTX_NEGATIVE,
        start_seconds=float(p["start"]), end_seconds=float(p["end"]), mode=RETAKE_MODES[p.get("mode") or "video_and_audio"],
        seed=int(p.get("seed") or 0) % (2 ** 63), sampler_name="euler_ancestral",
        sigmas="1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0", video_cfg=1.0, audio_cfg=1.0,
        frame_rate=float(p["fps"]))
    out = g.n("8", "CreateVideo", images=["7", 0], audio=["7", 1], fps=float(p["fps"]))
    g.n("9", "SaveVideo", video=out, filename_prefix=prefix, format="auto", codec="auto", **{"format.codec": "auto"})
    return dict(g)


def retake_submit(video: str, start_seconds: float, end_seconds: float, prompt: str, library: str,
                  mode: str = "video_and_audio", seed: Optional[int] = None, name: Optional[str] = None,
                  parent_note: Optional[str] = None) -> str:
    _need_nodes("retake_video", "JoyLTX_Retake")
    if mode not in RETAKE_MODES:
        raise ValueError('mode must be "video_and_audio", "video_only" or "audio_only"')
    src = Path(S._media(video, "video", "video"))
    text = S._check_text("prompt", prompt, 2000)
    start = float(S._check_range("start_seconds", start_seconds, 0, RETAKE_MAX_SECONDS - 0.5))
    end = float(S._check_range("end_seconds", end_seconds, 0.3, RETAKE_MAX_SECONDS))
    if end <= start + 0.25:
        raise ValueError("end_seconds must be at least 0.25 s after start_seconds")
    dest = S.UPLOAD_DIR / f"retake_{S.slug(src.stem, 'clip')}_{src.stat().st_mtime_ns % 10 ** 9}.mp4"
    info = prepare_retake(src, dest)
    if start >= info["seconds"] - 0.2:
        raise ValueError(f"start_seconds is past the clip's end ({info['seconds']:g} s, after cutting to "
                         f"{RETAKE_MAX_SECONDS:g} s at most)")
    end = min(end, info["seconds"])
    params = {"prompt": text, "start": round(start, 3), "end": round(end, 3), "mode": mode, "fps": info["fps"],
              "seed": S._seed(seed), "clip": info, "inputs": {"video": str(dest)}}
    return S.submit(tool="retake_video", workflow="retake", kind="video", library=S._check_library(library),
                    name=S.slug(name or f"{src.stem}_retake", "retake"), params=params,
                    model_label="LTX-2.5 + JoyLTX Retake", eta="about 2-6 minutes")


DOC_RETAKE = """Redo one stretch of a finished video clip and keep the rest exactly as it is (LTX-2.5 + JoyLTX Retake,
all local). Use it when most of a clip is good but a moment is wrong: a hand melts, a face changes, someone walks off,
a line is fluffed.
video: the clip (a job_id, link or upload). Clips longer than 20 s are cut to their first 20 s.
start_seconds, end_seconds: the stretch to redo (at least 0.25 s; LTX works in steps of 8 frames, so the edges round
  to the nearest step). prompt: what should happen in that stretch, written as a shot description; the model also
  sees the frozen frames on either side.
mode: "video_and_audio" (default: redo the moment), "video_only" (keep the sound and the performance's timing,
  change the picture), "audio_only" (keep the picture, change the sound; lips stay as rendered, so keep a new line
  close in length; the voice may come back different).
Works best on LTX clips (generate_video); other videos are re-encoded at up to 1280 px on the long side, sides in
multiples of 32."""


def register(server) -> None:
    global S
    S = server
    S.BUILDERS.update({"longcat": build_longcat, "retake": build_retake})
    S.RUN_TIMEOUTS["longcat"] = max(S.JOB_TIMEOUT, 4 * 3600)
    S.RUN_TIMEOUTS["retake"] = max(S.JOB_TIMEOUT, 3600)
    S.MODEL_LICENSES.update(LICENSES)
    S.EXPECTED_NODES[DFR_FILE] = DFR_NODES
    try:
        import requirements as rq
        rq.SOURCES.update(SOURCES)
        rq.SETS.update(SETS)
        getattr(rq, "SET_LABELS", {}).update(LABELS)
    except Exception as exc:  # noqa: BLE001
        log.warning("engines29: requirements not extended: %s", exc)

    @S.mcp.tool(description=DOC_RETAKE + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE)
    def retake_video(video: str, start_seconds: float, end_seconds: float, prompt: str, library: str,
                     mode: Literal["video_and_audio", "video_only", "audio_only"] = "video_and_audio",
                     seed: Optional[int] = None, name: Optional[str] = None) -> str:
        return retake_submit(video, start_seconds, end_seconds, prompt, library, mode, seed, name)
