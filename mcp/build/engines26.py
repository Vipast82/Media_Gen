"""
The December 2026 model refresh (5.43.0): new engines built straight from ComfyUI's own templates.

  images  Qwen-Image 2.1 (text-to-image and edit, base and Turbo; up to 10 reference pictures; native alpha)
          Ideogram 4.6 Dev (text-to-image and edit; readable lettering; needs ComfyUI 0.48)
          BiRefNet v2 (cut-outs; used by itself on ComfyUI 0.48+ once installed, BiRefNet v1 otherwise)
  music   MiniMax Music 3 (songs with vocals, the "hero" engine), YuE2 3B (songs, and Music Cover: a new song on the
          melody of a given one)
  video   InfiniteTalk (Wan 2.1 14B 480p + the InfiniteTalk patch): audio-driven performances of any length, one
          window of 81 frames at a time, each continuing from the last 9 frames of the one before

Each builder makes the graph the template makes (same nodes, samplers, steps and files), written out in API form.
Everything here is private use: the server's COMMERCIAL_LIMITS is off, so every engine works in every library.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

log = logging.getLogger("media-mcp.engines26")
S = None                                   # server module, set by register()

# ------------------------------------------------------------------ files
QWEN21 = {"base": "qwen_image_2.1_int8_convrot.safetensors", "turbo": "qwen_image_2.1_turbo_int8_convrot.safetensors"}
QWEN21_CLIP = "qwen3vl_8b_int8_convrot.safetensors"
QWEN21_VAE = "qwen_image_2.1_vae_bf16.safetensors"
QWEN21_TURBO_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"
QWEN21_BASE_STEPS = 25
QWEN21_MAX_REFS = 10

IDEOGRAM46 = "ideogram_4.6_int8_convrot.safetensors"
IDEOGRAM46_LORA = "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
FLUX2_VAE = "flux2-vae.safetensors"
IDEOGRAM_STEPS = 12
IDEOGRAM_MAX_REFS = 4

BIREFNET_V1 = "birefnet.safetensors"
BIREFNET_V2 = "birefnet_v2_dis5k_bf16.safetensors"

MINIMAX_DIT = "minimax_music3_dit_fp16.safetensors"
MINIMAX_TE = "minimax_music3_text_encoder_pruned_int8_convrot.safetensors"
MINIMAX_VAE = "minimax_music3_dav.safetensors"
MINIMAX_MAX_SECONDS = 240

YUE2_CKPT = "yue2_3b_int8_convrot.safetensors"
SHEETSAGE2 = "sheetsage2_bf16.safetensors"
YUE2_MAX_SECONDS = 360

IT_UNET = "Wan2_1-I2V-14B-480p_fp8_e4m3fn_scaled_KJ.safetensors"
IT_PATCH = "wan2.1_infiniteTalk_multi_fp16.safetensors"
IT_AUDIO_ENC = "wav2vec2-chinese-base_fp16.safetensors"
IT_LORA = "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
IT_CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
IT_VAE = "Wan2_1_VAE_bf16.safetensors"
IT_FPS = 25
IT_WINDOW = 81                              # frames per window (the template's length)
IT_MOTION = 9                               # frames carried over from the window before
IT_STEPS = 6                                # with the lightx2v step-distill LoRA, cfg 1
IT_SIZES = {"480p": (832, 480), "480p_vertical": (480, 832), "square": (624, 624)}

# file name -> (folder, repo, path in repo): merged into requirements.SOURCES
SOURCES = {
    QWEN21["base"]: ("diffusion_models", "Comfy-Org/Qwen-Image-2.1", f"diffusion_models/{QWEN21['base']}"),
    QWEN21["turbo"]: ("diffusion_models", "Comfy-Org/Qwen-Image-2.1", f"diffusion_models/{QWEN21['turbo']}"),
    QWEN21_CLIP: ("text_encoders", "Comfy-Org/Qwen-Image-2.1", f"text_encoders/{QWEN21_CLIP}"),
    QWEN21_VAE: ("vae", "Comfy-Org/Qwen-Image-2.1", f"vae/{QWEN21_VAE}"),
    IDEOGRAM46: ("diffusion_models", "ideogram-ai/Ideogram-4.6-dev-Comfy", f"diffusion_models/{IDEOGRAM46}"),
    IDEOGRAM46_LORA: ("loras", "ideogram-ai/Ideogram-4.6-dev-Comfy", f"loras/{IDEOGRAM46_LORA}"),
    BIREFNET_V2: ("background_removal", "Comfy-Org/BiRefNet-v2", f"background_removal/{BIREFNET_V2}"),
    MINIMAX_DIT: ("diffusion_models", "Comfy-Org/MiniMax-Music-3", f"diffusion_models/{MINIMAX_DIT}"),
    MINIMAX_TE: ("text_encoders", "Comfy-Org/MiniMax-Music-3", f"text_encoders/{MINIMAX_TE}"),
    MINIMAX_VAE: ("vae", "Comfy-Org/MiniMax-Music-3", f"vae/{MINIMAX_VAE}"),
    YUE2_CKPT: ("checkpoints", "Comfy-Org/YuE2", f"checkpoints/{YUE2_CKPT}"),
    SHEETSAGE2: ("audio_encoders", "Comfy-Org/YuE2", f"audio_encoders/{SHEETSAGE2}"),
    IT_UNET: ("diffusion_models", "Kijai/WanVideo_comfy_fp8_scaled", f"I2V/{IT_UNET}"),
    IT_PATCH: ("model_patches", "Comfy-Org/Wan_2.1_ComfyUI_repackaged", f"split_files/model_patches/{IT_PATCH}"),
    IT_AUDIO_ENC: ("audio_encoders", "Kijai/wav2vec2_safetensors", IT_AUDIO_ENC),
    IT_LORA: ("loras", "Kijai/WanVideo_comfy", f"Lightx2v/{IT_LORA}"),
    IT_VAE: ("vae", "Kijai/WanVideo_comfy", IT_VAE),
}
SETS = {
    "qwen21": [QWEN21["base"], QWEN21_CLIP, QWEN21_VAE],
    "qwen21_turbo": [QWEN21["turbo"], QWEN21_CLIP, QWEN21_VAE],
    "ideogram46": [IDEOGRAM46, IDEOGRAM46_LORA, QWEN21_CLIP, FLUX2_VAE],
    "birefnet2": [BIREFNET_V2],
    "minimax_music3": [MINIMAX_DIT, MINIMAX_TE, MINIMAX_VAE],
    "yue2": [YUE2_CKPT],
    "yue2_cover": [YUE2_CKPT, SHEETSAGE2],
    "infinitetalk": [IT_UNET, IT_PATCH, IT_AUDIO_ENC, IT_LORA, IT_CLIP, IT_VAE],
}
LABELS = {"qwen21": "Qwen-Image 2.1", "qwen21_turbo": "Qwen-Image 2.1 Turbo", "ideogram46": "Ideogram 4.6 Dev",
          "birefnet2": "BiRefNet v2", "minimax_music3": "MiniMax Music 3", "yue2": "YuE2",
          "yue2_cover": "YuE2 Music Cover", "infinitetalk": "InfiniteTalk (Wan 2.1 14B)"}
LICENSES = {
    "Qwen-Image 2.1": "Qwen-Image 2.1 licence (open weights; private use here)",
    "Ideogram 4.6": "Ideogram 4.6 Dev licence (gated on Hugging Face; private use here)",
    "BiRefNet v2": "MIT",
    "MiniMax Music 3": "MiniMax-Music3 Community License (no territory exclusion; private use here)",
    "YuE2": "YuE2 licence (open weights; private use here)",
    "InfiniteTalk": "Apache-2.0 (InfiniteTalk, Wan 2.1)",
}
MIN_COMFY = {"ideogram46": (0, 48, 0), "birefnet2": (0, 48, 0)}


# ------------------------------------------------------------------ helpers
def _ver(text: Optional[str]) -> tuple:
    try:
        return tuple(int(x) for x in str(text or "").lstrip("v").split(".")[:3])
    except ValueError:
        return ()


def comfy_at_least(need: tuple) -> bool:
    """True when the running ComfyUI is at least `need` (unknown version: False)."""
    try:
        import insight
        v = _ver((insight.comfy_versions() or {}).get("running"))
    except Exception:  # noqa: BLE001
        v = ()
    return bool(v) and v >= need


def installed(name: str, folder: str) -> bool:
    return name in (S._available_models(folder) if S else [])


def birefnet_file() -> str:
    """BiRefNet v2 once it is installed and ComfyUI is 0.48 or newer (its normalisation landed there), else v1."""
    if installed(BIREFNET_V2, "background_removal") and comfy_at_least(MIN_COMFY["birefnet2"]):
        return BIREFNET_V2
    return BIREFNET_V1


class _G(dict):
    """A graph under construction: n(id, class, **inputs)."""
    def n(self, nid: str, cls: str, **inputs) -> list:
        self[nid] = {"class_type": cls, "inputs": inputs}
        return [nid, 0]


def _size(g: _G, nid: str, p: dict) -> tuple[list, list]:
    g.n(nid, "ResolutionSelector", aspect_ratio=S.ASPECTS[p.get("aspect") or "1:1"],
        megapixels=float(p.get("megapixels") or 1.0), multiple=16)
    return [nid, 0], [nid, 1]


def _refs(names: dict) -> list[str]:
    return [names[k] for k in sorted(names, key=lambda k: int(k[5:]) if k[5:].isdigit() else 0) if k.startswith("image")]


# ------------------------------------------------------------------ Qwen-Image 2.1
def _qwen_models(g: _G, variant: str) -> tuple[list, list, list]:
    g.n("1", "UNETLoader", unet_name=QWEN21[variant], weight_dtype="default")
    g.n("2", "CLIPLoader", clip_name=QWEN21_CLIP, type="qwen_image", device="default")
    g.n("3", "VAELoader", vae_name=QWEN21_VAE)
    g.n("4", "QwenImage21Cache", model=["1", 0], device="auto", dtype="default")
    return ["4", 0], ["2", 0], ["3", 0]


def _qwen_sample(g: _G, variant: str, model: list, pos: list, neg: list, latent: list, seed: int) -> list:
    if variant == "turbo":
        g.n("20", "ManualSigmas", sigmas=QWEN21_TURBO_SIGMAS)
        g.n("21", "KSamplerSelect", sampler_name="euler")
        g.n("22", "RandomNoise", noise_seed=int(seed))
        g.n("23", "CFGGuider", model=model, positive=pos, negative=neg, cfg=1.0)
        g.n("24", "SamplerCustomAdvanced", noise=["22", 0], guider=["23", 0], sampler=["21", 0], sigmas=["20", 0],
            latent_image=latent)
        return ["24", 0]
    g.n("24", "KSampler", model=model, positive=pos, negative=neg, latent_image=latent, seed=int(seed),
        steps=QWEN21_BASE_STEPS, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0)
    return ["24", 0]


def build_qwen21_t2i(p: dict, prefix: str, names: dict) -> dict:
    g = _G()
    variant = p.get("variant") or "turbo"
    model, clip, vae = _qwen_models(g, variant)
    g.n("5", "TextEncodeQwenImage21", clip=clip, prompt=p["prompt"], negative_prompt=p.get("negative") or "",
        resolution=1024)
    w, h = _size(g, "6", p)
    g.n("7", "EmptyLatentImage", width=w, height=h, batch_size=1)
    out = _qwen_sample(g, variant, model, ["5", 0], ["5", 1], ["7", 0], p["seed"])
    g.n("30", "VAEDecode", samples=out, vae=vae)
    g.n("9", "SaveImage", images=["30", 0], filename_prefix=prefix)
    S._save_image(g, "9", ["30", 0], prefix, p.get("cutout", False))
    return dict(g)


def build_qwen21_edit(p: dict, prefix: str, names: dict) -> dict:
    """Instruction edit with 1-10 reference pictures. Without an aspect ratio the result follows the first picture
    (the template's resolution 0 and the encoder's own latent); with one, an empty latent of that shape."""
    g = _G()
    variant = p.get("variant") or "turbo"
    model, clip, vae = _qwen_models(g, variant)
    imgs = {}
    for i, ref in enumerate(_refs(names)[:QWEN21_MAX_REFS], start=1):
        g.n(f"4{i:02d}", "LoadImage", image=ref)
        imgs[f"images.image_{i}"] = [f"4{i:02d}", 0]
    g.n("5", "TextEncodeQwenImage21", clip=clip, vae=vae, prompt=p["prompt"], negative_prompt=p.get("negative") or "",
        resolution=0, **imgs)
    if p.get("aspect"):
        w, h = _size(g, "6", p)
        latent = g.n("7", "EmptyLatentImage", width=w, height=h, batch_size=1)
    else:
        latent = ["5", 2]
    out = _qwen_sample(g, variant, model, ["5", 0], ["5", 1], latent, p["seed"])
    g.n("30", "VAEDecode", samples=out, vae=vae)
    g.n("9", "SaveImage", images=["30", 0], filename_prefix=prefix)
    S._save_image(g, "9", ["30", 0], prefix, p.get("cutout", False))
    return dict(g)


# ------------------------------------------------------------------ Ideogram 4.6 Dev
def build_ideogram(p: dict, prefix: str, names: dict) -> dict:
    """Text-to-image, or an edit with 1-4 reference pictures (then the result keeps the first picture's size and
    Ideogram46Snapback puts back what the instruction did not change). Magic Prompt rewrites the prompt when
    enhance is on, as in the template."""
    g = _G()
    g.n("1", "UNETLoader", unet_name=IDEOGRAM46, weight_dtype="default")
    g.n("2", "CLIPLoader", clip_name=QWEN21_CLIP, type="ideogram4", device="default")
    g.n("3", "VAELoader", vae_name=FLUX2_VAE)
    refs = _refs(names)[:IDEOGRAM_MAX_REFS]
    imgs = {}
    for i, ref in enumerate(refs):
        g.n(f"5{i}", "LoadImage", image=ref)
        imgs[f"images.image{i}"] = [f"5{i}", 0]
    if refs:
        g.n("60", "GetImageSize", image=["50", 0])
        w, h = ["60", 0], ["60", 1]
    else:
        w, h = _size(g, "16", p)
    text = p["prompt"]
    if p.get("enhance", True):
        g.n("4", "LoraLoader", model=["1", 0], clip=["2", 0], lora_name=IDEOGRAM46_LORA, strength_model=0.0,
            strength_clip=1.0)
        mp = dict(clip=["4", 1], prompt=p["prompt"], seed=int(p["seed"]), max_length=8192, temperature=0.7, top_k=20,
                  top_p=0.8, width=w, height=h)
        if refs:
            mp["images.image1"] = ["50", 0]
        text = g.n("7", "Ideogram46MagicPrompt", **mp)
    g.n("9", "CLIPTextEncode", text=text, clip=["2", 0])
    g.n("15", "Ideogram4Scheduler", steps=IDEOGRAM_STEPS, width=w, height=h, mu=1.25, std=2.25, alpha=0.25)
    if refs:
        g.n("59", "ReferenceMultiLatent", positive=["9", 0], vae=["3", 0], resolution="keep resolution", **imgs)
        cond, latent = ["59", 0], ["59", 2]
    else:
        latent = g.n("17", "EmptyFlux2LatentImage", width=w, height=h, batch_size=1)
        cond = ["9", 0]
    g.n("10", "KSamplerSelect", sampler_name="euler")
    g.n("11", "RandomNoise", noise_seed=int(p["seed"]))
    g.n("12", "BasicGuider", model=["1", 0], conditioning=cond)
    g.n("13", "SamplerCustomAdvanced", noise=["11", 0], guider=["12", 0], sampler=["10", 0], sigmas=["15", 0],
        latent_image=latent)
    img = g.n("14", "VAEDecode", samples=["13", 0], vae=["3", 0])
    if refs:
        img = g.n("61", "Ideogram46Snapback", image=img, reference=["50", 0], change_threshold=15.0, blur=8.0,
                  feather=60.0, shade_match=True)
    g.n("18", "SaveImage", images=img, filename_prefix=prefix)
    S._save_image(g, "18", img, prefix, p.get("cutout", False))
    return dict(g)


# ------------------------------------------------------------------ MiniMax Music 3
def build_minimax_music(p: dict, prefix: str, names: dict) -> dict:
    g = _G()
    seed = int(p["seed"])
    g.n("3", "CLIPLoader", clip_name=MINIMAX_TE, type="minimax", device="default")
    g.n("6", "UNETLoader", unet_name=MINIMAX_DIT, weight_dtype="default")
    g.n("7", "VAELoader", vae_name=MINIMAX_VAE)
    g.n("13", "MiniMaxMusic3TextEncode", clip=["3", 0], caption=p["caption"], lyrics=p["lyrics"], seed=seed,
        max_duration=float(p["duration"]), cfg_scale=1.7, top_k=50)
    g.n("10", "ConditioningZeroOut", conditioning=["13", 0])
    g.n("15", "EmptyMiniMaxMusic3LatentAudio", seconds=["13", 1], batch_size=1)
    g.n("9", "KSampler", model=["6", 0], positive=["13", 0], negative=["10", 0], latent_image=["15", 0], seed=seed,
        steps=30, cfg=1.7, sampler_name="euler", scheduler="simple", denoise=1.0)
    g.n("42", "VAEDecodeAudioTiled", samples=["9", 0], vae=["7", 0], tile_size=1536, overlap=64)
    g.n("35", "SaveAudioAdvanced", audio=["42", 0], filename_prefix=prefix, format="flac")
    S._set_save(g, "35", prefix)
    return dict(g)


# ------------------------------------------------------------------ YuE2
def build_yue2(p: dict, prefix: str, names: dict) -> dict:
    """Text to music (YuE2 writes an ABC score first, then sings it), or Music Cover when a reference song is given
    (SheetSage2 reads its melody as ABC and YuE2 sings the new words and style on it)."""
    g = _G()
    seed = int(p["seed"])
    g.n("15", "CheckpointLoaderSimple", ckpt_name=YUE2_CKPT)
    if names.get("cover"):
        g.n("45", "LoadAudio", audio=names["cover"])
        g.n("43", "AudioEncoderLoader", audio_encoder_name=SHEETSAGE2)
        abc = g.n("41", "SheetSage2AudioToABC", audio_encoder=["43", 0], audio=["45", 0], mode="melody")
        mode = "melody"
    else:
        mode = "full"
        abc = g.n("24", "YuE2GenerateABC", clip=["15", 1], style=p["style"], lyrics=p["lyrics"], seed=seed, mode=mode,
                  max_abc_tokens=8192, temperature=0.7, top_p=0.9, top_k=30, repetition_penalty=1.005,
                  penalty_window=100)
    g.n("25", "YuE2GenerateMusic", clip=["15", 1], style=p["style"], lyrics=p["lyrics"], abc=abc, seed=seed, mode=mode,
        max_duration=float(p["duration"]), temperature=1.0, top_p=0.95, top_k=100, repetition_penalty=1.2)
    g.n("18", "ConditioningZeroOut", conditioning=["25", 0])
    g.n("5", "EmptyYuE2LatentAudio", seconds=["25", 1], batch_size=1)
    g.n("8", "KSampler", model=["15", 0], positive=["25", 0], negative=["18", 0], latent_image=["5", 0], seed=seed,
        steps=32, cfg=1.0, sampler_name="dpm_2", scheduler="sgm_uniform", denoise=1.0)
    g.n("9", "VAEDecodeAudio", samples=["8", 0], vae=["15", 2])
    g.n("10", "SaveAudioAdvanced", audio=["9", 0], filename_prefix=prefix, format="flac")
    S._set_save(g, "10", prefix)
    return dict(g)


# ------------------------------------------------------------------ InfiniteTalk (one window)
def build_infinitetalk(p: dict, prefix: str, names: dict) -> dict:
    """One window: `length` frames driven by the audio clip names["audio"], which starts IT_MOTION frames before
    the new frames when there is a window before (its last IT_MOTION frames come in as names["prev0".."prev8"]).
    The node reads audio from the start of the clip it is given, so the caller cuts each window's clip."""
    g = _G()
    w, h = IT_SIZES[p.get("resolution") or "480p"]
    g.n("13", "UNETLoader", unet_name=IT_UNET, weight_dtype="default")
    g.n("179", "LoraLoaderModelOnly", model=["13", 0], lora_name=IT_LORA, strength_model=1.0)
    g.n("16", "CLIPLoader", clip_name=IT_CLIP, type="wan", device="default")
    g.n("14", "CLIPTextEncode", clip=["16", 0], text=p["prompt"])
    g.n("306", "ConditioningZeroOut", conditioning=["14", 0])
    g.n("29", "VAELoader", vae_name=IT_VAE)
    g.n("26", "AudioEncoderLoader", audio_encoder_name=IT_AUDIO_ENC)
    g.n("24", "LoadAudio", audio=names["audio"])
    g.n("25", "AudioEncoderEncode", audio_encoder=["26", 0], audio=["24", 0])
    g.n("112", "ModelPatchLoader", name=IT_PATCH)
    g.n("32", "LoadImage", image=names["image"])
    extra = {}
    prev = [names[k] for k in sorted((k for k in names if k.startswith("prev")), key=lambda k: int(k[4:]))]
    if prev:
        batch = {}
        for i, ref in enumerate(prev):
            g.n(f"7{i:02d}", "LoadImage", image=ref)
            batch[f"images.image{i}"] = [f"7{i:02d}", 0]
        extra["previous_frames"] = g.n("70", "BatchImagesNode", **batch)
    g.n("129", "WanInfiniteTalkToVideo", mode="single_speaker", model=["179", 0], model_patch=["112", 0],
        positive=["14", 0], negative=["306", 0], vae=["29", 0], width=w, height=h, length=int(p["length"]),
        audio_encoder_output_1=["25", 0], start_image=["32", 0], motion_frame_count=IT_MOTION,
        audio_scale=float(p.get("audio_scale") or 1.0), **extra)
    g.n("190", "KSamplerSelect", sampler_name="euler")
    g.n("192", "BasicScheduler", model=["129", 0], scheduler="normal", steps=IT_STEPS, denoise=1.0)
    g.n("193", "RandomNoise", noise_seed=int(p["seed"]))
    g.n("191", "CFGGuider", model=["129", 0], positive=["129", 1], negative=["129", 2], cfg=1.0)
    g.n("194", "SamplerCustomAdvanced", noise=["193", 0], guider=["191", 0], sampler=["190", 0], sigmas=["192", 0],
        latent_image=["129", 3])
    img = g.n("119", "VAEDecode", samples=["194", 0], vae=["29", 0])
    if prev:                                   # the first IT_MOTION frames repeat the window before: drop them
        img = g.n("120", "ImageFromBatch", image=img, batch_index=IT_MOTION, length=4096)
    g.n("9", "SaveImage", images=img, filename_prefix=prefix)
    return dict(g)


# ------------------------------------------------------------------ InfiniteTalk (the whole performance)
def it_windows(frames: int) -> list[int]:
    """Window lengths (4k+1 frames each, as the node wants) that cover `frames` new frames: the first window gives
    all its frames, each next one IT_MOTION fewer (they repeat the window before)."""
    out = [min(IT_WINDOW, max(5, 4 * ((frames - 1) // 4) + 1))]
    made = out[0]
    while made < frames:
        need = frames - made + IT_MOTION
        ln = min(IT_WINDOW, max(IT_MOTION + 4, 4 * ((need - 1 + 3) // 4) + 1))
        out.append(ln)
        made += ln - IT_MOTION
    return out


def finish_frames(jid: str, entry: dict) -> None:
    """A window's frames: their paths in ComfyUI's output folder, kept on the job for the parent to collect."""
    items = S._outputs(entry, "images")
    root = S.OUTPUT_ROOT / S.COMFY_OUTPUT_SUBDIR
    frames = [str(root / it.get("subfolder", "") / it["filename"]) for it in items]
    if not frames:
        raise RuntimeError("the InfiniteTalk window gave no frames")
    S._update(jid, status="done", finished=S.now(), frames=frames, progress=None)


def run_it_long(client, jid: str) -> None:
    """generate_video engine="infinitetalk": the performance is rendered in windows of up to 81 frames at 25 fps;
    each window after the first continues from the last 9 frames of the one before and is driven by its own cut of
    the audio (starting 9 frames early). Windows are child jobs, so a restart picks up after the last finished one."""
    import shutil
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    prod = dict(job.get("prod") or {})
    work = S.STATE_DIR / "work" / jid
    work.mkdir(parents=True, exist_ok=True)
    image = p["inputs"]["image"]
    audio = work / "audio.wav"
    if not audio.is_file():
        S._ffmpeg_ok("-ss", f"{float(p.get('audio_start') or 0):.3f}", "-t", f"{float(p['duration']):.3f}",
                     "-i", p["inputs"]["audio"], "-ac", "1", "-ar", "16000", str(audio), what="cutting the audio")
    total = max(5, round(float(p["duration"]) * IT_FPS))
    wins = it_windows(total)
    frames: list[str] = []
    for k, ln in enumerate(wins):
        if (S._get(jid) or {}).get("status") == "cancelled":
            raise S.JobCancelled()
        key = f"win{k}"
        start_frame = 0 if k == 0 else len(frames) - IT_MOTION
        if not prod.get(key):
            clip = work / f"a{k:03d}.wav"
            S._ffmpeg_ok("-ss", f"{start_frame / IT_FPS:.4f}", "-t", f"{ln / IT_FPS + 0.5:.4f}", "-i", str(audio),
                         "-af", "apad", "-t", f"{ln / IT_FPS + 0.5:.4f}", str(clip), what="cutting a window's audio")
            inputs = {"image": image, "audio": str(clip)}
            if k:
                for i, f in enumerate(frames[-IT_MOTION:]):
                    inputs[f"prev{i}"] = f
            params = {"prompt": p["prompt"], "length": ln, "resolution": p.get("resolution") or "480p",
                      "audio_scale": p.get("audio_scale") or 1.0, "seed": (int(p["seed"]) + k * 7919) % (2 ** 63),
                      "inputs": inputs}
            prod[key] = S.create_child(jid, {"tool": job["tool"], "workflow": "infinitetalk", "kind": "it_frames",
                                             "library": job["library"], "name": f"{job['name']}_w{k + 1}",
                                             "model_label": LABELS["infinitetalk"], "params": params})
            kids = list((S._get(jid) or {}).get("children") or [])
            S._update(jid, prod=prod, children=kids + [prod[key]])
        S._update(jid, progress=f"rendering window {k + 1} of {len(wins)} ({len(frames) / IT_FPS:.0f} s of "
                                f"{total / IT_FPS:.0f} s done)")
        cj = S.run_child(client, prod[key], f"window {k + 1}")
        got = list(cj.get("frames") or [])
        if not got or not all(Path(f).is_file() for f in got):
            raise RuntimeError(f"window {k + 1} left no frames")
        frames += got
    frames = frames[:total]
    S._update(jid, progress="joining the windows with the audio")
    seq = work / "seq"
    shutil.rmtree(seq, ignore_errors=True)
    seq.mkdir()
    for i, f in enumerate(frames):
        shutil.copyfile(f, seq / f"{i:06d}.png")
    out = S._dest(job["library"], "video") / f"{job['name']}_{jid[:8]}.mp4"
    S._ffmpeg_ok("-framerate", str(IT_FPS), "-i", str(seq / "%06d.png"), "-ss",
                 f"{float(p.get('audio_start') or 0):.3f}", "-t", f"{len(frames) / IT_FPS:.3f}",
                 "-i", p["inputs"]["audio"], "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out),
                 what="joining the windows")
    info = S._probe(out)
    notes = [f"InfiniteTalk: {len(wins)} window(s) at 25 fps, each continuing from the last {IT_MOTION} frames of the "
             f"one before; the original audio is the soundtrack"]
    S._sidecar(out, S._get(jid), video=info)
    for key, cid in prod.items():               # the windows' frames are in the video now
        if key.startswith("win") and isinstance(cid, str):
            for f in (S._get(cid) or {}).get("frames") or []:
                Path(f).unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    S._update(jid, status="done", finished=S.now(), files={"mp4": S._url(out)}, video=info,
              duration=info.get("duration"), notes=notes, progress=None, prod=prod)
    log.info("job %s done: %s (%d windows)", jid, out.name, len(wins))


BUILDERS = {"qwen21_t2i": build_qwen21_t2i, "qwen21_edit": build_qwen21_edit, "ideogram": build_ideogram,
            "minimax_music": build_minimax_music, "yue2": build_yue2, "infinitetalk": build_infinitetalk}


def register(server) -> None:
    global S
    S = server
    S.BUILDERS.update(BUILDERS)
    S.FINISHERS["it_frames"] = finish_frames
    S.LOCAL_RUNNERS["it_long"] = run_it_long
    S.RUN_TIMEOUTS["it_long"] = max(S.JOB_TIMEOUT, 12 * 3600)
    S.RUN_TIMEOUTS["infinitetalk"] = max(S.JOB_TIMEOUT, 3600)
    S.MODEL_LICENSES.update(LICENSES)
    try:
        import requirements as rq
        rq.SOURCES.update(SOURCES)
        rq.SETS.update(SETS)
        getattr(rq, "SET_LABELS", {}).update(LABELS)
    except Exception as exc:  # noqa: BLE001
        log.warning("engines26: requirements not extended: %s", exc)
