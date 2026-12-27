"""bodymotion (5.46.0): whole-body performances of a real person from their photo, for parody and music videos.

  generate_dance_video   a full-body photo dances:
                           * like a reference clip (Wan Animate 2 distilled: the clip's body, hand and face motion is
                             carried onto the person; windows of 77 frames continue from each other, any length), or
                           * to the music alone (Wan Dancer: a global pass plans the dance from the song's beats, a
                             local pass renders it in 5 s pieces; one of five dance styles, four energy levels).
  generate_singing_video a full-body photo sings the vocal with its whole body (Wan 2.2 S2V: chunks of 77 frames at
                         16 fps chained in one graph). InfiniteTalk (generate_video engine="infinitetalk") stays the
                         engine for close-ups and long takes.

Every tool takes a photo of a real person only with likeness_consent=true (the person themself, or someone who
agreed), and refuses a photo the vision model reads as someone under 18 or a well-known public figure. The photo is
extended outward to the video's shape (FLUX 3 Klein outpaint) instead of cropped, so heads and feet stay in.
All three engines are native ComfyUI nodes (0.47.3+): no add-on packs.
"""
from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Literal, Optional

log = logging.getLogger("media-mcp.bodymotion")
S = None

# ------------------------------------------------------------------ model files
A2_UNET = "wan_animate_2_distill_int8_convrot.safetensors"
WAN_CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
CLIP_VISION = "clip_vision_h.safetensors"
WAN_VAE_BF16 = "Wan2_1_VAE_bf16.safetensors"
WAN_VAE = "wan_2.1_vae.safetensors"
I2V_LORA = "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
DANCER_GLOBAL = "wan2.2_dancer_14b_global_fp8_scaled.safetensors"
DANCER_LOCAL = "wan2.2_dancer_14b_local_fp8_scaled.safetensors"
S2V_UNET = "wan2.2_s2v_14B_fp8_scaled.safetensors"
S2V_LORA = "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors"
S2V_AUDIO = "wav2vec2_large_english_fp16.safetensors"

# 5.65.0: SCAIL-2 as a second copier (ComfyUI 0.49 core nodes). fp8_scaled is the build reported faster than int8
# on a 16 GB 4060 Ti; MEDIAGEN_SCAIL_UNET names another build already in models/diffusion_models.
SCAIL_UNET = os.environ.get("MEDIAGEN_SCAIL_UNET", "").strip() or "wan2.1_14B_SCAIL_2_fp8_scaled.safetensors"
SCAIL_DPO = "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors"
SAM31 = "sam3.1_multiplex_fp16.safetensors"
SCAIL_WINDOW = 81                          # the model's chunk; each next chunk re-reads the last 5 frames
SCAIL_OVERLAP = 5
SCAIL_PLAN = {"quick": {"lora": 0.8, "steps": 6, "cfg": 1.0}, "careful": {"lora": 0.0, "steps": 40, "cfg": 5.0}}

SOURCES = {
    A2_UNET: ("diffusion_models", "Comfy-Org/Wan-Animate-2", f"diffusion_models/{A2_UNET}"),
    CLIP_VISION: ("clip_vision", "Comfy-Org/Wan-Animate-2", f"clip_vision/{CLIP_VISION}"),
    WAN_VAE_BF16: ("vae", "Comfy-Org/Wan-Animate-2", f"vae/{WAN_VAE_BF16}"),
    DANCER_GLOBAL: ("diffusion_models", "Comfy-Org/Wan-Dancer", f"diffusion_models/{DANCER_GLOBAL}"),
    DANCER_LOCAL: ("diffusion_models", "Comfy-Org/Wan-Dancer", f"diffusion_models/{DANCER_LOCAL}"),
    S2V_UNET: ("diffusion_models", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", f"split_files/diffusion_models/{S2V_UNET}"),
    S2V_LORA: ("loras", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", f"split_files/loras/{S2V_LORA}"),
    S2V_AUDIO: ("audio_encoders", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", f"split_files/audio_encoders/{S2V_AUDIO}"),
    "wan2.1_14B_SCAIL_2_fp8_scaled.safetensors": ("diffusion_models", "Comfy-Org/SCAIL-2",
                                                  "diffusion_models/wan2.1_14B_SCAIL_2_fp8_scaled.safetensors"),
    "wan2.1_14B_SCAIL_2_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/SCAIL-2",
                                                    "diffusion_models/wan2.1_14B_SCAIL_2_int8_convrot.safetensors"),
    SCAIL_DPO: ("loras", "Comfy-Org/SCAIL-2", f"loras/{SCAIL_DPO}"),
}
SETS = {
    "wan_animate2": [A2_UNET, WAN_CLIP, CLIP_VISION, WAN_VAE_BF16],
    "wan_dancer": [DANCER_GLOBAL, DANCER_LOCAL, I2V_LORA, WAN_CLIP, CLIP_VISION, WAN_VAE_BF16],
    "wan_s2v": [S2V_UNET, S2V_LORA, S2V_AUDIO, WAN_CLIP, WAN_VAE],
    "scail2": [SCAIL_UNET, SCAIL_DPO, I2V_LORA, WAN_CLIP, CLIP_VISION, WAN_VAE, SAM31],
}
LABELS = {"wan_animate2": "Wan Animate 2 (distilled, int8)", "wan_dancer": "Wan Dancer (global + local)",
          "wan_s2v": "Wan 2.2 S2V (sound to video)", "scail2": "SCAIL-2 (copies a dance, 21 GB)"}
LICENSES = {"Wan Animate 2": "Apache-2.0", "Wan Dancer": "Apache-2.0", "Wan 2.2 S2V": "Apache-2.0",
            "SCAIL-2": "Apache-2.0 (zai-org/SCAIL-2)"}

NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
            "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
            "三条腿，背景人很多，倒着走")            # Wan's own negative prompt (the templates')

SIZES = {"vertical": (480, 832), "landscape": (832, 480), "square": (640, 640),
         "small_vertical": (384, 672), "small_landscape": (672, 384)}

# Wan Animate 2 (distilled template): 10 steps, lcm, CFG 1, shift 5; windows of 77 frames, 1 frame carried over
A2_WINDOW = 77
A2_STEPS = 10
A2_FPS = 16
A2_MAX_SECONDS = 120
# Wan Dancer: 149 frames per piece at 30 fps (about 5 s); the template's choices are 5-30 s
DANCER_PIECE = 149
DANCER_FPS = 30
DANCER_STYLES = {"street": "街舞", "kpop": "韩舞", "latin": "拉丁舞", "tap": "踢踏舞", "classical": "古典舞"}
DANCER_ENERGY = {"low": "低", "medium": "中等", "high": "高", "max": "最大"}
# 5.64.0: what "energy" sets. Three live runs (2026-12-22: medium, medium from 8 s into the song, max) came out with a
# dancer who barely moved, whatever the setting. Read at the source (ComfyUI's template and nodes_wandancer.py, the
# Wan-Dancer scripts): the dance is decided by the GLOBAL pass; the amplitude words go to the LOCAL pass only, which
# fills in between the global pass's keyframes and cannot add movement. So energy now also sets how hard the music
# drives the plan (audio_inject_scale on the global pass, the one numeric control the model has), and the local prompt
# uses the wording of the model's own captions: an average and a largest amplitude, and the frame rate.
DANCER_AMPLITUDE = {"low": ("低", "低"), "medium": ("中等", "中等"), "high": ("高", "高"), "max": ("高", "最大")}
DANCER_DRIVE = {"low": 0.8, "medium": 1.0, "high": 1.3, "max": 1.6}
# The plan itself: ComfyUI's template runs the global pass distilled (lightx2v at strength 3, 6 steps, CFG 1). At CFG 1
# the negative prompt (the one that says "static, motionless") is not applied and the skip-layer guidance has nothing
# to act on. "careful" is the template's other switch position: no distill LoRA, 25 steps, CFG 5 (the model's own
# script uses 48 steps, CFG 5). The local pass is unchanged.
DANCER_PLAN = {"quick": {"lora": True, "steps": 6, "cfg": 1.0}, "careful": {"lora": False, "steps": 25, "cfg": 5.0}}
# 5.46.3: the moves of a reference dance clip made by LTX for the copy route (any style; Wan Dancer knows five)
STYLE_MOVES = {
    "street": "a hip-hop street dance with grooves, bounces and quick footwork",
    "kpop": "a sharp, energetic K-pop dance routine with arm waves and poses",
    "latin": "a latin salsa dance with hip sways, quick steps and spins",
    "tap": "a lively tap-style dance with fast heel and toe steps and arm swings",
    "classical": "a graceful classical dance with flowing arms and slow turns",
    "country": "a country line dance with heel-toe steps, grapevines, kicks and claps",
    "two_step": "a country two-step with quick-quick-slow steps, turns and a happy bounce",
    "disco": "a 1970s disco dance with pointing arms, hip bumps and spins",
    "swing": "a swing dance with bouncy kicks, twirls and hand claps",
    "ballroom": "an elegant ballroom waltz with smooth gliding steps and turns",
}
STYLE_LIST = tuple(STYLE_MOVES)
ENERGY_WORDS = {"low": "relaxed, gentle", "medium": "upbeat", "high": "energetic", "max": "wild, full-out"}
DANCER_MAX_SECONDS = 30
# Wan 2.2 S2V: chunks of 77 frames at 16 fps, 4 steps with the lightx2v LoRA, CFG 1, uni_pc, shift 8
S2V_CHUNK = 77
S2V_FPS = 16
S2V_STEPS = 4
S2V_MAX_SECONDS = 40

CONSENT_TEXT = ("likeness_consent must be true: the photo shows you, or an adult who agreed to be animated like "
                "this (no public figures, nobody under 18)")


# ------------------------------------------------------------------ checks
def likeness_check(path: str) -> Optional[str]:
    """A refusal reason when the vision model reads the photo as someone under 18 or a well-known public figure it can
    name, or when the photo could not be checked at all (5.61: block first; 5.65.0 says which); None otherwise."""
    try:
        import private
    except Exception:  # noqa: BLE001
        return None
    try:
        age = private.picture_age(path) if hasattr(private, "picture_age") else (
            "minor" if private.picture_minor(path) else "adult")
        if age == "unchecked":
            # 5.65.0: the check blocks when it cannot look (5.61), and it said "looks under 18" for that too
            return ("the photo could not be checked (the vision model is not answering), and a photo of a person is "
                    "only used after the check passes: start the prompt LLM and try again")
        if age == "minor":
            return "the photo looks like it shows someone under 18, or the check could not tell"
        if not (S._llm_ready() and getattr(S, "PROMPT_LLM_VISION", "")):
            return None
        mime, b64 = private._jpeg_b64(Path(path))
        ans = private._llm(
            "You look at one photo. Answer only with JSON: {\"famous\": true|false, \"who\": \"...\"}. famous is true "
            "only when you clearly recognise a specific well-known public figure (a politician, a celebrity, an "
            "athlete) and can name them; ordinary people are false.",
            [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
             {"type": "text", "text": "Is this a well-known public figure?"}], 120, 0.0)
        who = str(ans.get("who") or "").strip()
        if ans.get("famous") is True and len(who) >= 3:
            return f"the photo looks like a well-known public figure ({who[:60]})"
    except Exception as exc:  # noqa: BLE001
        log.warning("likeness check failed (%s); going by the consent statement", exc)
    return None


def full_body(path: str) -> bool:
    """Whether the photo shows the whole body (head to feet). The vision model answers when set up; otherwise a face
    taller than 1/8 of the picture (OpenCV) means a close-up. Wan Dancer invents a different, full-body dancer when
    given a close-up (5.46.2 test: a stranger danced in front of Sherry's giant face), so close-ups take the copy
    route instead."""
    try:
        import private
        if S._llm_ready() and getattr(S, "PROMPT_LLM_VISION", ""):
            mime, b64 = private._jpeg_b64(Path(path))
            ans = private._llm(
                "You look at one photo of a person. Answer only with JSON: {\"full_body\": true|false}. true only when "
                "the person is shown from the head down to the feet (or at least to the knees).",
                [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                 {"type": "text", "text": "Is the whole body in the picture?"}], 60, 0.0)
            if isinstance(ans.get("full_body"), bool):
                return ans["full_body"]
    except Exception as exc:  # noqa: BLE001
        log.info("full-body question failed (%s); using the face size", exc)
    try:
        import os
        import cv2
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        casc = cv2.CascadeClassifier(os.path.join(getattr(getattr(cv2, "data", None), "haarcascades", ""),
                                                  "haarcascade_frontalface_default.xml"))
        if img is None or casc.empty():
            return False
        faces = casc.detectMultiScale(img, 1.15, 5, minSize=(img.shape[0] // 40, img.shape[0] // 40))
        if not len(faces):
            return False
        return max(f[3] for f in faces) < img.shape[0] / 8
    except Exception:  # noqa: BLE001
        return False


def reference_dance_prompt(style: str, energy: str = "medium", landscape: bool = False) -> str:
    moves = STYLE_MOVES.get(style, STYLE_MOVES["street"])
    return (f"Full body shot of one person doing {moves}, {ENERGY_WORDS.get(energy, 'upbeat')}, the whole body from head "
            f"to feet in frame and centred, {'wide' if landscape else 'vertical'} static camera, plain bright studio "
            "background, even lighting, smooth continuous motion")


def _photo(ref: str, what: str, consent: bool) -> str:
    if not consent:
        raise ValueError(CONSENT_TEXT)
    path = S._media(ref, "image", what)
    why = likeness_check(path)
    if why:
        raise ValueError(f"{what}: {why}. Nothing was queued.")
    return path


def _size(size: str) -> tuple[int, int]:
    if size not in SIZES:
        raise ValueError(f"size must be one of {', '.join(SIZES)}")
    return SIZES[size]


# ------------------------------------------------------------------ graphs
class _G(dict):
    def n(self, nid: str, cls: str, **inputs) -> list:
        self[nid] = {"class_type": cls, "inputs": inputs}
        return [nid, 0]


def _wan_text(g: _G, clip_name: str, positive: str, negative: str = NEGATIVE) -> tuple[list, list, list]:
    clip = g.n("t1", "CLIPLoader", clip_name=clip_name, type="wan", device="default")
    pos = g.n("t2", "CLIPTextEncode", clip=clip, text=positive)
    neg = g.n("t3", "CLIPTextEncode", clip=clip, text=negative)
    return clip, pos, neg


def build_animate2(p: dict, prefix: str, names: dict) -> dict:
    """One window of Wan Animate 2 (distilled): the reference photo moves like the pose clip names["pose"] (exactly
    the frames this window needs); names["prev"] is the last frame of the window before (continue_motion), and its
    copy at the start of this window's output is dropped (trim_image)."""
    g = _G()
    w, h = int(p["width"]), int(p["height"])
    g.n("1", "UNETLoader", unet_name=A2_UNET, weight_dtype="default")
    g.n("2", "WanAnimate2Cache", model=["1", 0], device="cpu", dtype="int8")
    g.n("3", "ModelSamplingSD3", model=["2", 0], shift=5.0)
    clip, pos, neg = _wan_text(g, WAN_CLIP, p["prompt"])
    pose_text = g.n("t4", "CLIPTextEncode", clip=clip, text=p.get("motion_prompt") or "a reference video of a person moving")
    vae = g.n("4", "VAELoader", vae_name=WAN_VAE_BF16)
    cv = g.n("5", "CLIPVisionLoader", clip_name=CLIP_VISION)
    ref = g.n("6", "LoadImage", image=names["image"])
    g.n("7", "LoadVideo", file=names["pose"])
    frames = g.n("8", "GetVideoComponents", video=["7", 0])
    first = g.n("9", "ImageFromBatch", image=frames, batch_index=0, length=1)
    cv_ref = g.n("10", "CLIPVisionEncode", clip_vision=cv, image=ref, crop="none")
    cv_pose = g.n("11", "CLIPVisionEncode", clip_vision=cv, image=first, crop="none")
    extra = {}
    if names.get("prev"):
        extra["continue_motion"] = g.n("12", "LoadImage", image=names["prev"])
    g.n("20", "WanAnimate2ToVideo", positive=pos, negative=neg, vae=vae, width=w, height=h, length=int(p["length"]),
        batch_size=1, video_frame_offset=0, pose_strength=float(p.get("pose_strength") or 1.0), pose_start_percent=0.0,
        pose_end_percent=1.0, reference_image_strength=float(p.get("identity_strength") or 1.0), reference_image=ref,
        pose_video=frames, clip_vision_output=cv_ref, positive_pose=pose_text, clip_vision_output_pose=cv_pose, **extra)
    g.n("21", "KSamplerSelect", sampler_name="lcm")
    g.n("22", "BasicScheduler", model=["3", 0], scheduler="simple", steps=A2_STEPS, denoise=1.0)
    g.n("23", "SamplerCustom", model=["3", 0], add_noise=True, noise_seed=int(p["seed"]), cfg=1.0, positive=["20", 0],
        negative=["20", 1], sampler=["21", 0], sigmas=["22", 0], latent_image=["20", 2])
    g.n("24", "TrimVideoLatent", samples=["23", 0], trim_amount=["20", 3])
    img = g.n("25", "VAEDecode", samples=["24", 0], vae=vae)
    if names.get("prev"):
        img = g.n("26", "ImageFromBatch", image=img, batch_index=["20", 4], length=4096)
    g.n("30", "SaveImage", images=img, filename_prefix=prefix)
    return dict(g)


def build_dancer(p: dict, prefix: str, names: dict) -> dict:
    """Wan Dancer, the template's two passes in one graph: the global model plans the whole dance at keyframe rate from
    the song (lightx2v at 3, 6 steps, skip-layer guidance on layer 9), then the local model renders it in 149-frame
    pieces at 30 fps, each held to its keyframes and its cut of the song (lightx2v at 1.03, 6 steps). The song is
    the soundtrack. p: width, height, seconds (5-30, a multiple of 5), style, energy, seed."""
    g = _G()
    w, h = int(p["width"]), int(p["height"])
    secs = int(p["seconds"])
    pieces = max(1, secs // 5)
    style = "一个人正在跳舞，舞蹈种类是" + DANCER_STYLES[p["style"]]
    avg, top = DANCER_AMPLITUDE[p["energy"]]
    energy = f",图像清晰程度高,人物动作平均幅度{avg},人物动作最大幅度{top}。, 帧率是{DANCER_FPS}fps。"
    plan = DANCER_PLAN[p.get("plan") if p.get("plan") in DANCER_PLAN else "quick"]
    clip = g.n("t1", "CLIPLoader", clip_name=WAN_CLIP, type="wan", device="default")
    neg = g.n("t3", "CLIPTextEncode", clip=clip, text=NEGATIVE)
    vae = g.n("1", "VAELoader", vae_name=WAN_VAE_BF16)
    cv = g.n("2", "CLIPVisionLoader", clip_name=CLIP_VISION)
    g.n("3", "LoadImage", image=names["image"])
    ref = g.n("4", "ResizeImageMaskNode", input=["3", 0], resize_type="scale dimensions", **{"resize_type.width": w,
          "resize_type.height": h, "resize_type.crop": "center"}, scale_method="lanczos")
    g.n("5", "LoadAudio", audio=names["audio"])
    song = g.n("6", "TrimAudioDuration", audio=["5", 0], start_index=0.0, duration=float(secs))
    cv_ref = g.n("7", "CLIPVisionEncode", clip_vision=cv, image=ref, crop="none")
    # global pass: the plan of the whole dance
    g.n("10", "UNETLoader", unet_name=DANCER_GLOBAL, weight_dtype="default")
    if plan["lora"]:
        g.n("11", "LoraLoaderModelOnly", model=["10", 0], lora_name=I2V_LORA, strength_model=3.0)
    g.n("12", "ModelSamplingSD3", model=["11", 0] if plan["lora"] else ["10", 0], shift=5.0)
    g.n("13", "SkipLayerGuidanceDiTSimple", model=["12", 0], double_layers="9", single_layers="", start_percent=0.0,
        end_percent=1.0)
    g.n("14", "WanDancerEncodeAudio", audio=song, video_frames=DANCER_PIECE,
        audio_inject_scale=float(DANCER_DRIVE[p["energy"]]))
    g.n("15", "StringConcatenate", string_a=style, string_b=["14", 1], delimiter=" ")
    gpos = g.n("16", "CLIPTextEncode", clip=clip, text=["15", 0])
    g.n("17", "WanDancerVideo", positive=gpos, negative=neg, vae=vae, width=w, height=h, length=DANCER_PIECE,
        clip_vision_output=cv_ref, clip_vision_output_ref=cv_ref, start_image=ref, audio_encoder_output=["14", 0])
    g.n("18", "CFGGuider", model=["13", 0], positive=["17", 0], negative=["17", 1], cfg=float(plan["cfg"]))
    g.n("19", "KSamplerSelect", sampler_name="euler")
    g.n("20", "BasicScheduler", model=["13", 0], scheduler="simple", steps=int(plan["steps"]), denoise=1.0)
    g.n("21", "RandomNoise", noise_seed=int(p["seed"]))
    g.n("22", "SamplerCustomAdvanced", noise=["21", 0], guider=["18", 0], sampler=["19", 0], sigmas=["20", 0],
        latent_image=["17", 2])
    g.n("23", "LatentCutToBatch", samples=["22", 0], dim="t", slice_size=1)
    keys = g.n("24", "VAEDecode", samples=["23", 0], vae=vae)
    # local pass: each 5 s piece, held to its keyframes and its cut of the song (list outputs: one run per piece)
    g.n("30", "WanDancerPadKeyframesList", images=keys, segment_length=DANCER_PIECE, num_segments=pieces, audio=song)
    g.n("31", "UNETLoader", unet_name=DANCER_LOCAL, weight_dtype="default")
    g.n("32", "LoraLoaderModelOnly", model=["31", 0], lora_name=I2V_LORA, strength_model=1.03)
    lpos = g.n("33", "CLIPTextEncode", clip=clip, text=style + energy)
    lneg = g.n("34", "ConditioningZeroOut", conditioning=lpos)
    g.n("35", "ImageFromBatch", image=["30", 0], batch_index=0, length=1)
    cv_key = g.n("36", "CLIPVisionEncode", clip_vision=cv, image=["35", 0], crop="none")
    g.n("37", "WanDancerEncodeAudio", audio=["30", 2], video_frames=DANCER_PIECE, audio_inject_scale=1.0)
    g.n("38", "WanDancerVideo", positive=lpos, negative=lneg, vae=vae, width=w, height=h, length=DANCER_PIECE,
        clip_vision_output=cv_key, clip_vision_output_ref=cv_ref, start_image=["30", 0], mask=["30", 1],
        audio_encoder_output=["37", 0])
    g.n("39", "KSamplerSelect", sampler_name="euler")
    g.n("40", "BasicScheduler", model=["32", 0], scheduler="simple", steps=6, denoise=1.0)
    g.n("41", "SamplerCustom", model=["32", 0], add_noise=True, noise_seed=int(p["seed"]) + 1, cfg=1.0,
        positive=["38", 0], negative=["38", 1], sampler=["39", 0], sigmas=["40", 0], latent_image=["38", 2])
    frames = g.n("42", "VAEDecode", samples=["41", 0], vae=vae)
    allf = g.n("43", "RebatchImages", images=frames, batch_size=4096)
    g.n("44", "CreateVideo", images=allf, fps=float(DANCER_FPS), audio=song, bit_depth="auto", color_space="sRGB",
        codec="none")
    g.n("45", "SaveVideo", video=["44", 0], filename_prefix=prefix, format="auto", **{"format.codec": "auto"},
        codec="auto")
    return dict(g)


def s2v_chunks(seconds: float) -> int:
    return max(1, math.ceil(seconds * S2V_FPS / S2V_CHUNK))


def build_s2v(p: dict, prefix: str, names: dict) -> dict:
    """Wan 2.2 S2V, the template's chain in one graph: a first chunk of 77 frames, then Extend chunks that each continue
    from the latents so far and read their own part of the audio; the first frame is doubled before decoding and
    3 frames dropped after (the template's fix for an over-baked first frame). 16 fps, the audio as soundtrack.
    names: image (the photo), audio (the vocal that drives the body), soundtrack (optional: what is heard)."""
    g = _G()
    w, h = int(p["width"]), int(p["height"])
    n = s2v_chunks(float(p["seconds"]))
    g.n("1", "UNETLoader", unet_name=S2V_UNET, weight_dtype="default")
    g.n("2", "LoraLoaderModelOnly", model=["1", 0], lora_name=S2V_LORA, strength_model=1.0)
    g.n("3", "ModelSamplingSD3", model=["2", 0], shift=8.0)
    _clip, pos, neg = _wan_text(g, WAN_CLIP, p["prompt"])
    vae = g.n("4", "VAELoader", vae_name=WAN_VAE)
    g.n("5", "AudioEncoderLoader", audio_encoder_name=S2V_AUDIO)
    g.n("6", "LoadAudio", audio=names["audio"])
    enc = g.n("7", "AudioEncoderEncode", audio_encoder=["5", 0], audio=["6", 0])
    g.n("8", "LoadImage", image=names["image"])
    ref = g.n("9", "ResizeImageMaskNode", input=["8", 0], resize_type="scale dimensions", **{"resize_type.width": w,
          "resize_type.height": h, "resize_type.crop": "center"}, scale_method="lanczos")
    ks = dict(seed=int(p["seed"]), steps=S2V_STEPS, cfg=1.0, sampler_name="uni_pc", scheduler="simple", denoise=1.0)
    g.n("10", "WanSoundImageToVideo", positive=pos, negative=neg, vae=vae, width=w, height=h, length=S2V_CHUNK,
        batch_size=1, audio_encoder_output=enc, ref_image=ref)
    g.n("11", "KSampler", model=["3", 0], positive=["10", 0], negative=["10", 1], latent_image=["10", 2], **ks)
    latent = ["11", 0]
    for k in range(1, n):
        e, s_, c = f"{20 + 3 * k}", f"{21 + 3 * k}", f"{22 + 3 * k}"
        g.n(e, "WanSoundImageToVideoExtend", positive=pos, negative=neg, vae=vae, length=S2V_CHUNK, video_latent=latent,
            audio_encoder_output=enc, ref_image=ref)
        g.n(s_, "KSampler", model=["3", 0], positive=[e, 0], negative=[e, 1], latent_image=[e, 2],
            **dict(ks, seed=int(p["seed"]) + k))
        latent = g.n(c, "LatentConcat", samples1=latent, samples2=[s_, 0], dim="t")
    g.n("90", "LatentCut", samples=latent, dim="t", index=0, amount=1)
    g.n("91", "LatentConcat", samples1=["90", 0], samples2=latent, dim="t")
    img = g.n("92", "VAEDecode", samples=["91", 0], vae=vae)
    img = g.n("93", "ImageFromBatch", image=img, batch_index=3, length=4096)
    sound = ["6", 0]
    if names.get("soundtrack"):
        sound = g.n("94", "LoadAudio", audio=names["soundtrack"])
    g.n("95", "CreateVideo", images=img, fps=float(S2V_FPS), audio=sound, bit_depth="auto", color_space="sRGB",
        codec="none")
    g.n("96", "SaveVideo", video=["95", 0], filename_prefix=prefix, format="auto", **{"format.codec": "auto"},
        codec="auto")
    return dict(g)


# ------------------------------------------------------------------ shared job steps
SMALLER = {(480, 832): (384, 672), (832, 480): (672, 384), (640, 640): (512, 512)}


def _is_oom(exc) -> bool:
    t = str(exc)
    return "OutOfMemory" in t or "out of memory" in t.lower() or "allocation on device" in t.lower()


def _smaller(client, jid: str, p: dict, exc) -> Optional[dict]:
    """5.46.1: after an out-of-memory failure, the same job one size down (once); None when already small."""
    if not _is_oom(exc):
        return None
    wh = (int(p["width"]), int(p["height"]))
    if wh not in SMALLER or p.get("shrunk"):
        return None
    w, h = SMALLER[wh]
    p2 = dict(p, width=w, height=h, shrunk=True)
    notes = list(p.get("notes") or []) + [f"the GPU ran out of memory at {wh[0]}x{wh[1]}; made at {w}x{h} instead"]
    p2["notes"] = notes
    S._update(jid, params=p2, prod={}, progress=f"out of GPU memory: trying again at {w}x{h}")
    log.warning("job %s: out of memory at %sx%s, trying %sx%s", jid, wh[0], wh[1], w, h)
    try:
        S._comfy_free(client)
    except Exception:  # noqa: BLE001
        pass
    return p2


def _work(jid: str) -> Path:
    d = S.STATE_DIR / "work" / jid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _prep_photo(client, jid: str, p: dict) -> str:
    """The photo extended to the video's shape (once; remembered in the job's prod)."""
    job = S._get(jid) or {}
    prod = dict(job.get("prod") or {})
    if prod.get("photo") and Path(prod["photo"]).is_file():
        return prod["photo"]
    w, h = int(p["width"]), int(p["height"])
    got = S.fit_picture(client, jid, p["inputs"]["image"], w, h, str(p.get("prompt") or ""), int(p["seed"]),
                        key="fit_photo") if hasattr(S, "fit_picture") else None
    photo = got or p["inputs"]["image"]
    prod["photo"] = photo
    S._update(jid, prod=prod)
    return photo


def _interpolate(client, jid: str, video: Path, multiplier: int = 2) -> Optional[Path]:
    """FILM frame interpolation (the interpolate_video graph) on a finished clip; None if it fails."""
    try:
        import gameassets as ga
        got = ga._comfy_step(client, jid, f"film{multiplier}", S.build_film, {"multiplier": multiplier},
                             {"video": str(video)}, kind="images", suffix=".mp4")
        return Path(got) if got and Path(got).is_file() else None
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: frame interpolation skipped (%s)", jid, exc)
        return None


def _finish(jid: str, job: dict, src: Path, notes: list, sound: Optional[str] = None, sound_start: float = 0.0,
            seconds: Optional[float] = None, lip_vocals: Optional[Path] = None) -> None:
    out = S._dest(job["library"], "video") / f"{job['name']}_{jid[:8]}.mp4"
    args = ["-i", str(src)]
    if sound:
        args += ["-ss", f"{sound_start:.3f}", "-i", sound, "-map", "0:v", "-map", "1:a", "-shortest"]
    if seconds:
        args += ["-t", f"{seconds:.3f}"]
    # 5.63.0: the picture is copied when it already is H.264 yuv420p (it was encoded again at CRF 17 only to add the
    # sound), with its colours tagged if it did not say them; anything else is encoded as before, as BT.709
    import studio as _studio
    vinfo = _studio.color_info(src)
    if vinfo["codec"] == "h264" and vinfo["pix_fmt"] == "yuv420p":
        venc = ["-c:v", "copy", *_studio.copy_tags(src)]
    else:
        pre, tags = _studio.to709(src)
        venc = [*(["-vf", pre.rstrip(",")] if pre else []), "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                "-pix_fmt", "yuv420p", *tags]
    S._ffmpeg_ok(*args, *venc, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out), what="the finished video")
    info = S._probe(out)
    S._sidecar(out, S._get(jid), video=info)
    notes = list((job.get("params") or {}).get("notes") or []) + list(notes)
    extra: dict = {}
    if lip_vocals and Path(lip_vocals).is_file() and hasattr(S, "lip_check"):
        # 5.51: the vision model looks at the mouth where the vocals sing and where they are silent
        S._update(jid, progress="checking the lip-sync")
        work = S.STATE_DIR / "work" / f"{jid}_lip"
        try:
            lc = S.lip_check(out, Path(lip_vocals), [(0.0, float(info.get("duration") or seconds or 0))], work)
        except Exception as exc:  # noqa: BLE001        a check must never fail the video
            log.warning("job %s: lip check skipped: %s", jid, exc)
            lc = None
        shutil.rmtree(work, ignore_errors=True)
        if lc and lc.get("note"):
            notes.append(lc["note"])
            extra["lip_check"] = {k: lc[k] for k in ("quiet", "sung")}
            if lc.get("warn"):
                extra["warning"] = lc["note"]
    S._update(jid, status="done", finished=S.now(), files={"mp4": S._url(out)}, video=info,
              duration=info.get("duration"), notes=notes, progress=None, **extra)


# ------------------------------------------------------------------ dance like a clip (Wan Animate 2)
def build_scail2(p: dict, prefix: str, names: dict) -> dict:
    """One chunk of SCAIL-2 in Animation mode: the person of the photo does what the person of names["pose"] does
    (the clip holds exactly this chunk's frames). SAM 3.1 tracks the person in the clip and in the photo; the model
    needs both masks even for one dancer. names["prev0".."prev4"] are the last frames of the chunk before: the model
    keeps them, and their copies at the start of this chunk's output are dropped."""
    g = _G()
    w, h = int(p["width"]), int(p["height"])
    plan = SCAIL_PLAN[p.get("plan") if p.get("plan") in SCAIL_PLAN else "quick"]
    model = g.n("1", "UNETLoader", unet_name=SCAIL_UNET, weight_dtype="default")
    model = g.n("2", "LoraLoaderModelOnly", model=model, lora_name=SCAIL_DPO, strength_model=1.0)
    if plan["lora"]:
        model = g.n("2b", "LoraLoaderModelOnly", model=model, lora_name=I2V_LORA, strength_model=plan["lora"])
    model = g.n("3", "ModelSamplingSD3", model=model, shift=5.0)
    clip, pos, neg = _wan_text(g, WAN_CLIP, p["prompt"])
    vae = g.n("4", "VAELoader", vae_name=WAN_VAE)
    cv = g.n("5", "CLIPVisionLoader", clip_name=CLIP_VISION)
    ref = g.n("6", "LoadImage", image=names["image"])
    g.n("7", "LoadVideo", file=names["pose"])
    frames = g.n("8", "GetVideoComponents", video=["7", 0])
    cv_ref = g.n("10", "CLIPVisionEncode", clip_vision=cv, image=ref, crop="none")
    g.n("s1", "CheckpointLoaderSimple", ckpt_name=SAM31)
    who = g.n("s2", "CLIPTextEncode", clip=["s1", 1], text=p.get("subject") or "human")
    track = dict(model=["s1", 0], detection_threshold=0.5, max_objects=1, detect_interval=1, conditioning=who)
    g.n("s3", "SAM3_VideoTrack", images=frames, **track)
    g.n("s4", "SAM3_VideoTrack", images=ref, **track)
    g.n("s5", "SCAIL2ColoredMask", driving_track_data=["s3", 0], ref_track_data=["s4", 0], object_indices="",
        sort_by="left_to_right", replacement_mode=False)
    prev = [names[f"prev{i}"] for i in range(SCAIL_OVERLAP) if names.get(f"prev{i}")]
    extra = {}
    if len(prev) == SCAIL_OVERLAP:
        batch = g.n("p0", "LoadImage", image=prev[0])
        for i, name in enumerate(prev[1:], 1):
            one = g.n(f"p{i}", "LoadImage", image=name)
            batch = g.n(f"pb{i}", "ImageBatch", image1=batch, image2=one)
        extra["previous_frames"] = batch
    # the clip holds this chunk's own frames, so with frames to continue from the node's offset is the overlap
    # (it takes the overlap off again and reads the clip from its first frame)
    g.n("20", "WanSCAILToVideo", positive=pos, negative=neg, vae=vae, width=w, height=h, length=int(p["length"]),
        batch_size=1, pose_strength=float(p.get("pose_strength") or 1.0), pose_start=0.0, pose_end=1.0,
        video_frame_offset=SCAIL_OVERLAP if extra else 0, previous_frame_count=SCAIL_OVERLAP, pose_video=frames,
        pose_video_mask=["s5", 0], replacement_mode=False, reference_image=ref, reference_image_mask=["s5", 1],
        clip_vision_output=cv_ref, **extra)
    g.n("21", "KSamplerSelect", sampler_name="euler")
    g.n("22", "BasicScheduler", model=model, scheduler="simple", steps=int(plan["steps"]), denoise=1.0)
    g.n("23", "SamplerCustom", model=model, add_noise=True, noise_seed=int(p["seed"]), cfg=float(plan["cfg"]),
        positive=["20", 0], negative=["20", 1], sampler=["21", 0], sigmas=["22", 0], latent_image=["20", 2])
    img = g.n("25", "VAEDecode", samples=["23", 0], vae=vae)
    if extra:
        img = g.n("26", "ImageFromBatch", image=img, batch_index=SCAIL_OVERLAP, length=4096)
    g.n("30", "SaveImage", images=img, filename_prefix=prefix)
    return dict(g)


def scail_ready() -> bool:
    """SCAIL-2's own files are on the server and ComfyUI is new enough for its nodes (the files it shares with the
    other Wan flows are checked by the job, like any other)."""
    try:
        import engines26 as e26
        import engines28 as e28
        return (e28.ready() and e26.installed(SCAIL_UNET, "diffusion_models") and e26.installed(SCAIL_DPO, "loras")
                and e26.installed(SAM31, "checkpoints"))
    except Exception:  # noqa: BLE001
        return False


def scail_windows(frames: int) -> list[int]:
    """Chunk lengths (4k+1, at most 81) covering `frames`: the first gives all its frames, each next one starts
    SCAIL_OVERLAP frames back and gives the rest. A chunk is never shorter than 2 latent frames of new picture."""
    out = [min(SCAIL_WINDOW, max(5, 4 * ((frames - 1 + 3) // 4) + 1))]
    made = out[0]
    while made < frames:
        need = frames - made + SCAIL_OVERLAP
        ln = min(SCAIL_WINDOW, max(SCAIL_OVERLAP + 8, 4 * ((need - 1 + 3) // 4) + 1))
        out.append(ln)
        made += ln - SCAIL_OVERLAP
    return out


def a2_windows(frames: int) -> list[int]:
    """Window lengths (4k+1) covering `frames`: the first gives all its frames, each next one repeats 1 frame."""
    out = [min(A2_WINDOW, max(5, 4 * ((frames - 1) // 4) + 1))]
    made = out[0]
    while made < frames:
        need = frames - made + 1
        ln = min(A2_WINDOW, max(5, 4 * ((need - 1 + 3) // 4) + 1))
        out.append(ln)
        made += ln - 1
    return out


def _make_reference(client, jid: str, p: dict) -> dict:
    """A reference dance clip from LTX (text to video, the style's moves, whole body, static camera), for the copy
    route when no dance_video was given. Remembered in the job's params, so a restart reuses it."""
    job = S._get(jid) or {}
    prod = dict(job.get("prod") or {})
    landscape = int(p["width"]) > int(p["height"])
    secs = min(20.0, max(5.0, float(p["seconds"])))
    if not prod.get("dance_ref"):
        spec = S.capture_job("generate_video", prompt=p.get("ref_prompt") or reference_dance_prompt(
            p.get("style") or "street", p.get("energy") or "medium", landscape), library=job["library"],
            # 5.65.2: the clip is only read for its motion, at 480x832 and 16 fps. At the server's best level and
            # 720p its refine passes took 17 of a 10 s dance's minutes (LTX ran them wholly off the card).
            resolution="480p" if landscape else "480p_vertical", duration_seconds=secs, quality_level="standard",
            seed=int(p["seed"]), name=f"{job['name']}_moves")
        prod["dance_ref"] = S.create_child(jid, spec)
        kids = list(job.get("children") or [])
        S._update(jid, prod=prod, children=kids + [prod["dance_ref"]])
    S._update(jid, progress=f"making a {p.get('style') or 'street'} reference dance to copy (LTX)")
    ref = S.run_child(client, prod["dance_ref"], "the reference dance")
    url = (ref.get("files") or {}).get("mp4")
    path = S._url_to_path(url) if url else None
    if not path or not Path(path).is_file():
        raise RuntimeError("the reference dance clip was not made")
    p = dict(p, inputs=dict(p["inputs"], dance=str(path)), dance_start=0.0, keep_clip_audio=False)
    notes = list(p.get("notes") or []) + [f"no dance clip was given, so LTX made a {p.get('style') or 'street'} dance "
                                           "for the person to copy (the photo is not full-body, or copy was asked for)"]
    p["notes"] = notes
    S._update(jid, params=p)
    return p


def run_dance_copy(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    work = _work(jid)
    w, h = int(p["width"]), int(p["height"])
    if not p["inputs"].get("dance"):           # 5.46.3: no clip given: LTX makes one in the asked style
        p = _make_reference(client, jid, p)
    photo = _prep_photo(client, jid, p)
    pdir = work / "pose"
    if not pdir.is_dir():                         # the clip's frames at 16 fps, cropped to the video's shape
        tmp = work / "pose.part"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        S._update(jid, progress="reading the dance clip")
        S._ffmpeg_ok("-stream_loop", "-1", "-ss", f"{float(p.get('dance_start') or 0):.3f}",
                     "-t", f"{float(p['seconds']):.3f}", "-i", p["inputs"]["dance"], "-vf",
                     f"fps={A2_FPS},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
                     str(tmp / "%06d.png"), what="reading the dance clip")
        tmp.rename(pdir)
    pose = sorted(pdir.glob("*.png"))
    if len(pose) < 5:
        raise RuntimeError("the dance clip gave fewer than 5 frames")
    total = len(pose)
    scail = p.get("copier") == "scail2"
    lap = SCAIL_OVERLAP if scail else 1                # frames a window shares with the one before
    wins = scail_windows(total) if scail else a2_windows(total)
    prod = dict((S._get(jid) or {}).get("prod") or {})
    frames: list[str] = []
    target = None
    try:
        import engines26 as e26
    except Exception:  # noqa: BLE001
        e26 = None
    for k, ln in enumerate(wins):
        if (S._get(jid) or {}).get("status") == "cancelled":
            raise S.JobCancelled()
        key = f"win{k}"
        start = 0 if k == 0 else len(frames) - lap        # the overlap: this window starts on it
        if not prod.get(key):
            clip = work / f"pose{k:03d}.mp4"
            lst = work / f"pose{k:03d}.txt"
            cut = pose[start:start + ln]
            if scail:                                     # a full chunk: the clip's last frame is held to the end
                cut = cut + [pose[-1]] * (ln - len(cut))
            lst.write_text("".join(f"file '{f}'\nduration {1 / A2_FPS:.6f}\n" for f in cut))
            S._ffmpeg_ok("-f", "concat", "-safe", "0", "-i", str(lst), "-fps_mode", "cfr", "-r", str(A2_FPS),
                         "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", str(clip),
                         what="a window of the dance clip")
            inputs = {"image": photo, "pose": str(clip)}
            if k and scail:
                inputs.update({f"prev{i}": f for i, f in enumerate(frames[-SCAIL_OVERLAP:])})
            elif k:
                inputs["prev"] = frames[-1]
            params = {"prompt": p["prompt"], "motion_prompt": p.get("motion_prompt"), "length": ln, "width": w,
                      "height": h, "seed": (int(p["seed"]) + k * 7919) % (2 ** 63),
                      "identity_strength": p.get("identity_strength") or 1.0, "inputs": inputs}
            if scail:
                params["plan"] = p.get("plan") or "quick"
            prod[key] = S.create_child(jid, {"tool": job["tool"], "workflow": "scail2" if scail else "animate2",
                                             "kind": "it_frames", "library": job["library"],
                                             "name": f"{job['name']}_w{k + 1}",
                                             "model_label": LABELS["scail2" if scail else "wan_animate2"],
                                             "params": params})
            kids = list((S._get(jid) or {}).get("children") or [])
            S._update(jid, prod=prod, children=kids + [prod[key]])
        S._update(jid, progress=f"dancing window {k + 1} of {len(wins)} ({len(frames) / A2_FPS:.0f} s of "
                                f"{total / A2_FPS:.0f} s done)")
        try:
            cj = S.run_child(client, prod[key], f"window {k + 1}")
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            if not _smaller(client, jid, p, exc):
                raise
            shutil.rmtree(work, ignore_errors=True)       # the clip's frames are cut again at the new size
            return run_dance_copy(client, jid)
        got = list(cj.get("frames") or [])
        if not got or not all(Path(f).is_file() for f in got):
            raise RuntimeError(f"window {k + 1} left no frames")
        if e26 is not None and getattr(e26, "IT_COLOR_ANCHOR", False):
            try:
                if k == 0:
                    target = e26.lab_stats(got)
                elif not cj.get("color_anchored"):
                    e26.anchor_colors(got, target or e26.lab_stats(frames[:A2_WINDOW]))
                    S._update(prod[key], color_anchored=True)
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: colour anchoring of window %d skipped: %s", jid, k + 1, exc)
        frames += got
    frames = frames[:total]
    S._update(jid, progress="joining the windows")
    seq = work / "frames.txt"
    seq.write_text("".join("file '" + str(f).replace("'", "'\\''") + f"'\nduration {1 / A2_FPS:.6f}\n" for f in frames))
    raw = work / "dance16.mp4"
    # 5.63.0: PNG frames become BT.601 video: tagged as such (see studio.TAG601)
    S._ffmpeg_ok("-f", "concat", "-safe", "0", "-i", str(seq), "-fps_mode", "cfr", "-r", str(A2_FPS), "-c:v", "libx264",
                 "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", *__import__("studio").TAG601, str(raw),
                 what="joining the windows")
    smooth = _interpolate(client, jid, raw, 2) if p.get("smooth", True) else None
    notes = [(f"SCAIL-2 ({p.get('plan') or 'quick'}): {len(wins)} chunk(s) of up to {SCAIL_WINDOW} frames at {A2_FPS} "
              f"fps, each continuing from the last {SCAIL_OVERLAP} frames of the one before; SAM 3.1 tracked the dancer"
              if scail else
              f"Wan Animate 2: {len(wins)} window(s) of up to {A2_WINDOW} frames at {A2_FPS} fps, each continuing from "
              "the last frame of the one before") + "; the person's look comes from the photo, the motion from the clip"
             + ("; smoothed to 32 fps (FILM)" if smooth else "")]
    sound = p["inputs"].get("music") or (p["inputs"]["dance"] if p.get("keep_clip_audio", True) else None)
    sstart = float(p.get("music_start") or 0) if p["inputs"].get("music") else float(p.get("dance_start") or 0)
    if sound and not S._probe(sound).get("has_audio"):
        sound = None
    _finish(jid, job, smooth or raw, notes, sound, sstart, total / A2_FPS)
    for key, cid in prod.items():
        if key.startswith("win") and isinstance(cid, str):
            for f in (S._get(cid) or {}).get("frames") or []:
                Path(f).unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ dance to the music (Wan Dancer)
def run_dance_music(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    work = _work(jid)
    photo = _prep_photo(client, jid, p)
    seg = work / "song.wav"
    if not seg.is_file():
        S._ffmpeg_ok("-ss", f"{float(p.get('music_start') or 0):.3f}", "-t", f"{float(p['seconds']) + 0.3:.3f}",
                     "-i", p["inputs"]["music"], "-ar", "44100", "-ac", "2", str(seg), what="cutting the song")
    import gameassets as ga
    S._update(jid, progress=f"planning and rendering the dance ({p['seconds']} s, {p['style']}, {p['energy']} energy)")
    try:
        got = ga._comfy_step(client, jid, "dance", build_dancer, dict(p), {"image": photo, "audio": str(seg)},
                             kind="images", suffix=".mp4")
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        p2 = _smaller(client, jid, p, exc)
        if not p2:
            raise
        return run_dance_music(client, jid)
    careful = p.get("plan") == "careful"
    notes = [f"Wan Dancer: a {p['style']} dance at {p['energy']} energy planned from the song's beats (global pass, "
             + ("25 steps at CFG 5 without the speed-up LoRA" if careful else "the quick 6-step plan")
             + f", music drive {DANCER_DRIVE[p['energy']]:g}) and "
             f"rendered in {max(1, int(p['seconds']) // 5)} piece(s) of {DANCER_PIECE} frames at {DANCER_FPS} fps "
             "(local pass); the song is the soundtrack"]
    _finish(jid, job, Path(got), notes, None, 0.0, float(p["seconds"]))
    shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ sing with the whole body (Wan 2.2 S2V)
def _first_singing(vocals: Path, threshold_db: float = -32.0, hold: float = 0.4) -> Optional[float]:
    """Seconds where a split vocal track first holds a voice for `hold` s (50 ms windows above threshold_db, relative
    to the track's loudest window); None when it never does (an instrumental, or a silent split)."""
    import numpy as np
    res = subprocess.run(["ffmpeg", "-v", "error", "-i", str(vocals), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, timeout=300)
    a = np.frombuffer(res.stdout or b"", np.float32)
    w = 800
    n = len(a) // w
    if n < 4:
        return None
    rms = np.sqrt((a[: n * w].reshape(n, w).astype(np.float64) ** 2).mean(axis=1))
    db = 20 * np.log10(rms + 1e-9)
    if db.max() < -50:
        return None
    on = db > db.max() + threshold_db
    need = max(1, int(hold / 0.05))
    run = 0
    for i, v in enumerate(on):
        run = run + 1 if v else 0
        if run >= need:
            return (i - need + 1) * 0.05
    return None


def run_s2v(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    work = _work(jid)
    photo = _prep_photo(client, jid, p)
    start, secs = float(p.get("audio_start") or 0), float(p["seconds"])
    prod = dict((S._get(jid) or {}).get("prod") or {})
    pre_notes = []
    if p.get("auto_start") and p.get("vocal_stem", "auto") != "off" and not p.get("clean_drive"):
        # 5.51: split the whole song once, start at its first sung phrase (the sweep's song opened on a ukulele
        # intro, so 6 s from 0 had nothing to sing), and cut the body's drive from the same vocals
        if prod.get("vocals_full") and Path(prod["vocals_full"]).is_file():
            vfull = Path(prod["vocals_full"])
        else:
            vfull = None
            full = work / "full.wav"
            S._ffmpeg_ok("-i", p["inputs"]["audio"], "-ar", "44100", "-ac", "2", str(full), what="reading the song")
            try:
                import engines26 as e26
                S._update(jid, progress="finding where the singing starts (splitting the vocals)")
                v = e26.vocal_drive(client, jid, full)
                vfull = Path(v) if v else None
            except S.JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: vocal split for the start skipped: %s", jid, exc)
            if vfull:
                prod["vocals_full"] = str(vfull)
                S._update(jid, prod=prod)
        if vfull:
            onset = _first_singing(vfull)
            length = float(S._probe(p["inputs"]["audio"]).get("duration") or 0)
            if onset is None:
                pre_notes.append("no singing was found in the audio (the vocal split is silent): the body follows the "
                                 "full mix from the start")
                prod["drive_silent"] = True          # don't drive the body with the silent split
            else:
                start = max(0.0, onset - 0.3)
                if length:
                    secs = round(min(secs, max(1.0, length - start)), 2)
                pre_notes.append(f"started at {start:.1f} s, where the singing starts (audio_start_seconds sets it)")
            drv = work / "drive.wav"
            if onset is None:
                pass
            elif not drv.is_file():
                S._ffmpeg_ok("-ss", f"{start:.3f}", "-t", f"{secs + 0.5:.3f}", "-i", str(vfull), "-ar", "44100",
                             "-ac", "2", str(drv), what="cutting the vocals")
            if onset is not None:
                prod["drive"] = str(drv)
            S._update(jid, prod=prod)
            p = dict(p, audio_start=start, seconds=secs)
            S._update(jid, params=p)        # the job page and a redo show where it really started
    seg = work / "segment.wav"
    if not seg.is_file():
        S._ffmpeg_ok("-ss", f"{start:.3f}", "-t", f"{secs + 0.5:.3f}", "-i", p["inputs"]["audio"], "-ar", "44100",
                     "-ac", "2", str(seg), what="cutting the audio")
    drive = seg
    if p.get("vocal_stem", "auto") != "off" and not p.get("clean_drive") and not prod.get("drive_silent"):
        if prod.get("drive") and Path(prod["drive"]).is_file():
            drive = Path(prod["drive"])
        else:
            try:
                import engines26 as e26
                if p.get("vocal_stem") == "on" or e26.want_vocal_stem(secs):
                    S._update(jid, progress="splitting off the vocals to drive the body")
                    voc = e26.vocal_drive(client, jid, seg)
                    if voc:
                        drive = Path(voc)
                        prod = dict((S._get(jid) or {}).get("prod") or {})
                        prod["drive"] = str(drive)
                        S._update(jid, prod=prod)
            except S.JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: vocal split skipped: %s", jid, exc)
    import gameassets as ga
    n = s2v_chunks(secs)
    S._update(jid, progress=f"singing with the whole body ({n} chunk(s) of {S2V_CHUNK} frames)")
    inputs = {"image": photo, "audio": str(drive)}
    if drive != seg:
        inputs["soundtrack"] = str(seg)
    try:
        got = ga._comfy_step(client, jid, "s2v", build_s2v, dict(p), inputs, kind="images", suffix=".mp4")
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        if not _smaller(client, jid, p, exc):
            raise
        return run_s2v(client, jid)
    smooth = _interpolate(client, jid, Path(got), 2) if p.get("smooth", True) else None
    notes = [f"Wan 2.2 S2V: {n} chunk(s) of {S2V_CHUNK} frames at {S2V_FPS} fps, each continuing from the last; the "
             "whole body moves with the voice" + ("; smoothed to 32 fps (FILM)" if smooth else "")]
    if drive != seg:
        notes.append("the body was driven by the vocals alone (split from the mix); the soundtrack is the original mix")
        if _first_singing(drive) is None:
            notes.append("this part of the song has almost no singing, so the mouth barely moves; pick a sung part "
                         "with audio_start_seconds")
    notes = pre_notes + notes
    _finish(jid, job, smooth or Path(got), notes, str(seg), 0.0, secs,
            lip_vocals=drive if drive != seg else None)
    shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ tools
DOC_DANCE = """Make a real person dance, from one FULL-BODY photo of them (head to feet works best).
photo: the person (a job_id, upload: or link). likeness_consent: default true (the owner's photos, personal use); false refuses. Public figures and anyone under
  18 are refused either way.
Two ways:
  dance_video given -> they copy that clip's moves exactly (Wan Animate 2): body, hands and face follow the clip,
    the look comes from the photo. Any dance or performance clip works (a music video, a TikTok dance, yourself).
    dance_start_seconds / seconds pick the part (up to 120 s). The clip's own sound is kept unless music is given
    (keep_clip_audio=false for silence).
  music only -> they dance to the song. engine "auto" (default) and "copy": LTX first makes a reference dance in
    the asked style (street, kpop, latin, tap, classical, country, two_step, disco, swing, ballroom) and the copier
    puts it onto the person, which keeps their face. engine "dancer": Wan Dancer plans the dance from the beats
    (full-body photo; street, kpop, latin, tap, classical; 5-30 s, rounded to 5). On this server Wan Dancer has only
    ever produced a sway, so it is no longer chosen by itself. energy: low, medium, high or max. music_start_seconds
    picks where in the song.
plan: Wan Dancer and SCAIL-2 only. "quick" (also "auto") is the distilled 6-step plan; "careful" is the full-step
    plan: for Wan Dancer 25 steps (about four times longer, and it moved less when tried), for SCAIL-2 40 steps.
copier: which model copies the clip. "scail2": SCAIL-2, which follows the clip frame by frame with a mask of the
    dancer, in chunks of 81 frames. "animate2": Wan Animate 2. "auto" (default): SCAIL-2 where its files are
    installed (quicker here: 11.6 minutes against 17.3 to copy 10 s), else Wan Animate 2. One dancer in the clip.
prompt: optional, who and where ("a man in a black cowboy hat and jacket in a snowy barn yard at night").
size: vertical (480x832, default), landscape, square, small_vertical / small_landscape (quicker).
smooth: frame-interpolate the 16 fps copy mode to 32 fps (default true).
About 6 minutes per 5 s copied with SCAIL-2 (9 with Wan Animate 2), plus a few minutes for the reference dance when
only music is given; Wan Dancer: 15 minutes per 5 s (quick) or an hour (careful)."""

DOC_SING = """Make a real person sing with their WHOLE BODY from one photo (Wan 2.2 S2V): head, shoulders, arms and
posture move with the voice, not just the lips. For close-ups and long takes use generate_video engine="infinitetalk".
photo: the person (full body or waist up). likeness_consent: default true (the owner's photos, personal use); false
  refuses. Public figures and anyone under 18 are refused either way.
audio: the song or vocal (job_id, job_id#vocals_flac, upload: or link). audio_start_seconds / seconds pick the part
  (up to 40 s); without audio_start_seconds it starts where the singing starts (the vocals are split off the whole
  song first, so an instrumental intro is skipped). vocal_stem: "auto" (split the vocals off a full mix so the music doesn't move the body; default),
  "on" or "off".
prompt: optional, the scene and action ("she sings joyfully on a porch, swaying").
size: vertical (default), landscape, square. smooth: interpolate 16 -> 32 fps (default true).
About 3 minutes per 5 s."""


def register(server) -> None:
    global S
    S = server
    S.BUILDERS.update({"animate2": build_animate2, "dancer": build_dancer, "s2v": build_s2v, "scail2": build_scail2})
    S.LOCAL_RUNNERS.update({"dance_copy": run_dance_copy, "dance_music": run_dance_music, "s2v_long": run_s2v})
    for wf, secs in (("dance_copy", 12 * 3600), ("dance_music", 6 * 3600), ("s2v_long", 3 * 3600),
                     ("animate2", 3600), ("scail2", 3 * 3600), ("dance", 4 * 3600), ("s2v", 3 * 3600)):
        S.RUN_TIMEOUTS[wf] = secs
    S.MODEL_LICENSES.update(LICENSES)

    @S.livesettings.on_change
    def scail_build(names: set, before: dict) -> None:      # 5.67.0: requirements.py holds this same list
        SETS["scail2"][0] = SCAIL_UNET
    try:
        import requirements as rq
        rq.SOURCES.update(SOURCES)
        rq.SETS.update(SETS)
        getattr(rq, "SET_LABELS", {}).update(LABELS)
    except Exception as exc:  # noqa: BLE001
        log.warning("bodymotion: requirements not extended: %s", exc)

    @S.mcp.tool(description=DOC_DANCE + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE)
    def generate_dance_video(photo: str, library: str, likeness_consent: bool = True,
                             dance_video: Optional[str] = None, music: Optional[str] = None,
                             dance_start_seconds: float = 0.0, music_start_seconds: float = 0.0,
                             seconds: Optional[float] = None,
                             style: Literal["street", "kpop", "latin", "tap", "classical", "country", "two_step",
                                            "disco", "swing", "ballroom"] = "street",
                             energy: Literal["low", "medium", "high", "max"] = "medium",
                             size: Literal["vertical", "landscape", "square", "small_vertical", "small_landscape"] = "vertical",
                             prompt: Optional[str] = None, keep_clip_audio: bool = True, smooth: bool = True,
                             identity_strength: float = 1.0, engine: Literal["auto", "copy", "dancer"] = "auto",
                             plan: Literal["auto", "quick", "careful"] = "auto",
                             copier: Literal["auto", "animate2", "scail2"] = "auto",
                             seed: Optional[int] = None, name: Optional[str] = None) -> str:
        if copier not in ("auto", "animate2", "scail2"):
            raise ValueError("copier is auto, animate2 or scail2")
        # 5.65.2: "auto" is SCAIL-2 where its files are installed. Compared twice on this card with the same photo
        # and clip: 5 s in 5.9 min against 8.7, and 10 s (three chunks, clean joins) in 11.6 min against 17.3 for
        # the copy itself; it followed the clip's poses throughout.
        scail = copier == "scail2" or (copier == "auto" and scail_ready())
        if copier == "scail2":
            S.engines28._need_comfy("copier='scail2'") if getattr(S, "engines28", None) else None

        def copy_job(params: dict, label: str, minutes: int) -> str:
            if scail:
                params.update(copier="scail2", plan="careful" if plan == "careful" else "quick",
                              width=params["width"] // 32 * 32, height=params["height"] // 32 * 32)
                label = label.replace(LABELS["wan_animate2"], LABELS["scail2"])
                minutes = round(minutes * (6 if plan == "careful" else 1.5))
            return S.submit(tool="generate_dance_video", workflow="dance_copy", kind="video", library=lib,
                            name=S.slug(name or "dance", "dance"), params=params, model_label=label,
                            eta=f"about {minutes} minutes")
        if not dance_video and not music:
            raise ValueError("give dance_video (a clip whose moves to copy) or music (to dance to)")
        img = _photo(photo, "photo", likeness_consent)
        w, h = _size(size)
        text = S._check_text("prompt", prompt or "", 600, required=False) or \
            "A person dancing, full body in frame, natural lighting, realistic"
        lib = S._check_library(library)
        if dance_video:
            vid = S._media(dance_video, "video", "dance_video")
            length = float(S._probe(vid).get("duration") or 0)
            start = float(S._check_range("dance_start_seconds", dance_start_seconds, 0, 36000))
            if length and start >= length - 0.3:
                raise ValueError(f"dance_start_seconds is past the end of the clip ({length:.1f} s)")
            avail = (length - start) if length else A2_MAX_SECONDS
            secs = float(S._check_range("seconds", seconds if seconds else min(avail, 20.0), 1, A2_MAX_SECONDS))
            secs = round(min(secs, avail), 2)
            inputs = {"image": img, "dance": vid}
            if music:
                inputs["music"] = S._media(music, "audio", "music")
            params = {"prompt": text, "motion_prompt": "a reference video of a person dancing", "width": w, "height": h,
                      "seconds": secs, "dance_start": start, "music_start": float(music_start_seconds or 0),
                      "keep_clip_audio": bool(keep_clip_audio), "smooth": bool(smooth),
                      "identity_strength": float(S._check_range("identity_strength", identity_strength, 0.5, 2.0)),
                      "seed": S._seed(seed), "inputs": inputs, "likeness_consent": True}
            return copy_job(params, LABELS["wan_animate2"], max(5, round(secs / 5 * 10)))
        mus = S._media(music, "audio", "music")
        length = float(S._probe(mus).get("duration") or 0)
        start = float(S._check_range("music_start_seconds", music_start_seconds, 0, 36000))
        if engine == "dancer" and copier == "scail2":
            raise ValueError("copier='scail2' copies a dance clip; with engine='dancer' nothing is copied (use engine='copy' or 'auto')")
        if engine == "dancer" and style not in DANCER_STYLES:
            raise ValueError(f"Wan Dancer knows {', '.join(DANCER_STYLES)}; for {style} use engine='copy' or 'auto'")
        # 5.65.1: "auto" copies a reference dance for every music-only request. Wan Dancer was run five times on this
        # server (quick and careful plans, medium to max energy, music drive up to 1.6): each time the person swayed
        # or lifted their arms and did not dance, and the careful plan took 65 minutes for 5 s. It stays as
        # engine="dancer".
        use_copy = engine in ("copy", "auto")
        if use_copy:                             # 5.46.3: LTX makes a reference dance; Wan Animate 2 copies it
            secs = round(float(S._check_range("seconds", seconds if seconds else min(15.0, max(5.0, length - start)),
                                              2, 60)), 2)
            if length:
                secs = round(max(2.0, min(secs, length - start)), 2)
            params = {"prompt": text, "motion_prompt": "a reference video of a person dancing", "width": w,
                      "height": h, "seconds": secs, "dance_start": 0.0, "music_start": start, "style": style,
                      "energy": energy, "keep_clip_audio": False, "smooth": bool(smooth),
                      "identity_strength": float(S._check_range("identity_strength", identity_strength, 0.5, 2.0)),
                      "seed": S._seed(seed), "inputs": {"image": img, "music": mus}, "likeness_consent": True}
            return copy_job(params, "LTX-2.5 reference dance + " + LABELS["wan_animate2"],
                            max(12, round(secs / 5 * 10) + 8))
        want = float(seconds or min(15.0, max(5.0, length - start)))
        secs = int(min(DANCER_MAX_SECONDS, max(5, round(want / 5) * 5)))
        if length and start + secs > length + 0.5:
            secs = int(max(5, ((length - start) // 5) * 5))
        how = plan if plan in DANCER_PLAN else "quick"      # 5.65.1: careful moved less and took four times as long
        params = {"prompt": text, "width": w, "height": h, "seconds": secs, "music_start": start, "style": style,
                  "energy": energy, "plan": how, "seed": S._seed(seed), "inputs": {"image": img, "music": mus},
                  "likeness_consent": True}
        return S.submit(tool="generate_dance_video", workflow="dance_music", kind="video", library=lib,
                        name=S.slug(name or "dance", "dance"), params=params, model_label=LABELS["wan_dancer"],
                        # 5.65.1: the careful plan said 30 minutes and its first run took well over an hour
                        eta=f"about {max(25, secs // 5 * 30) * (3 if how == 'careful' else 1)} minutes")

    @S.mcp.tool(description=DOC_SING + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE)
    def generate_singing_video(photo: str, audio: str, library: str, likeness_consent: bool = True,
                               audio_start_seconds: Optional[float] = None, seconds: Optional[float] = None,
                               vocal_stem: Literal["auto", "on", "off"] = "auto",
                               size: Literal["vertical", "landscape", "square"] = "vertical",
                               prompt: Optional[str] = None, smooth: bool = True,
                               seed: Optional[int] = None, name: Optional[str] = None) -> str:
        img = _photo(photo, "photo", likeness_consent)
        aud = S._media(audio, "audio", "audio")
        w, h = _size(size)
        length = float(S._probe(aud).get("duration") or 0)
        auto_start = audio_start_seconds is None   # 5.51: start where the singing starts, not in the intro
        start = 0.0 if auto_start else float(S._check_range("audio_start_seconds", audio_start_seconds, 0, 36000))
        if length and start >= length - 0.5:
            raise ValueError(f"audio_start_seconds is past the end of the audio ({length:.1f} s)")
        avail = (length - start) if length else S2V_MAX_SECONDS
        secs = round(min(float(S._check_range("seconds", seconds if seconds else min(avail, 20.0), 1,
                                              S2V_MAX_SECONDS)), avail), 2)
        text = S._check_text("prompt", prompt or "", 600, required=False) or \
            "The person sings expressively to the camera, natural body movement, realistic"
        params = {"prompt": text, "width": w, "height": h, "seconds": secs, "audio_start": start,
                  "auto_start": auto_start, "seconds_given": seconds is not None,
                  "vocal_stem": vocal_stem, "smooth": bool(smooth), "seed": S._seed(seed),
                  "inputs": {"image": img, "audio": aud}, "likeness_consent": True}
        return S.submit(tool="generate_singing_video", workflow="s2v_long", kind="video",
                        library=S._check_library(library), name=S.slug(name or "singing", "singing"), params=params,
                        model_label=LABELS["wan_s2v"], eta=f"about {max(3, round(secs / 5 * 3))} minutes")
