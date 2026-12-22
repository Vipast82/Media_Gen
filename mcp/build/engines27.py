"""
The tier-2 engines (5.45.0): new voices, sound from video, and ComfyUI's own Direct3D-V3.

  voices  Ming-3.0 TTS (inclusionAI; ComfyUI-Ming node pack on the stock loaders): cloning, voice design, emotion and
          free-form direction, inline sounds; "standard" = the 0.5B model, "high" = the 7.9B MoE "tiny" (int8)
          Fish Audio Drama 3 (35B MoE, experts kept in system RAM; ComfyUI-Drama3 node pack): the most expressive open
          voice model, free-form stage directions like [sighs] or <whisper>; slower than real time on a 16 GB card
          Qwen3-ASR 1.7B writes the transcript of a reference clip when a voice has none (Drama 3 cloning needs one)
  sound   HunyuanVideo-Foley XXL (fp8; phazei's node pack): 48 kHz sound effects that follow what happens in a video,
          in windows of up to 15 s crossfaded together (generate_foley)
  3D      Direct3D-V3 on ComfyUI's built-in nodes (0.48+): the 512 -> 1024 (-> 1536) cascade refines the coarse shape
          from the front picture and the drawn side and back views (generate_3d_model refiner="direct3d_native")

Everything here is private use (COMMERCIAL_LIMITS is off). Each builder writes the graph the node pack's own example
workflow makes, in API form.
"""
from __future__ import annotations

import logging
import math
import re
import shutil
from pathlib import Path
from typing import Optional

log = logging.getLogger("media-mcp.engines27")
S = None                                   # server module, set by register()

# ------------------------------------------------------------------ files
MING = {"standard": "ming-3.0-tts-0.5b_bf16.safetensors", "high": "ming-3.0-tts-tiny_int8_convrot.safetensors"}
MING_VAE = "ming-3.0_audio_vae.safetensors"
MING_STEPS = {"standard": 10, "high": 16}                 # flow steps per 80 ms latent (reference: 10)
MING_DEFAULT_VOICE = "US_Emma"
MING_REF_MAX = 12.0                                       # with a transcript the clip must be short and match it

DRAMA = "drama3_int8experts_bf16.safetensors"             # same quality as Fish Audio's FP8 experts, faster under 24 GB
DRAMA_CODEC = "drama3_codec.safetensors"
QWEN3_ASR = "qwen3_asr_1.7b_bf16.safetensors"
QWEN3_ALIGNER = "qwen3_forced_aligner_0.6b_bf16.safetensors"

HVF = "hunyuanvideo_foley_fp8_e4m3fn.safetensors"
HVF_SYNC = "synchformer_state_dict_fp16.safetensors"
HVF_VAE = "vae_128d_48k_fp16.safetensors"
FOLEY_WINDOW = 15.0                                       # seconds per pass (the node allows 60; long passes drift)
FOLEY_OVERLAP = 1.0
FOLEY_MAX_SECONDS = 300
FOLEY_STEPS = {"standard": 30, "high": 50}
FOLEY_CFG = 4.5
FOLEY_LUFS = -18.0

D3D_STAGES = {512: "direct3d_v3_512_fp16.safetensors", 1024: "direct3d_v3_1024_fp16.safetensors",
              1536: "direct3d_v3_1536_fp16.safetensors"}
# 5.51: Direct3D-V3 1.1 (2026-12-12; ComfyUI 0.49.0 runs it): all three stages retrained, 22 blocks instead of 17,
# finer relief and surface patterns (the authors' notes). bf16 only (its decoder overflows fp16). Official sampling
# is unchanged: 15 steps at cfg 4 per stage.
D3D_STAGES_11 = {r: f"direct3d_v3_1.1_{r}_bf16.safetensors" for r in (512, 1024, 1536)}
# 5.62.0: Comfy-Org's int8 (convrot) 1.1 stages, 1.58 GB each against 3.04: about 1.5 GB less per stage on the 16 GB
# card, and ComfyUI 0.49 dropped the redundant dequantization in quantized linears (PR #18415)
D3D_STAGES_11_INT8 = {r: f"direct3d_v3_1.1_{r}_int8_convrot.safetensors" for r in (512, 1024, 1536)}
D3D_SIZES_GB = {**{f: 2.49 for f in D3D_STAGES.values()}, **{f: 3.04 for f in D3D_STAGES_11.values()},
                **{f: 1.58 for f in D3D_STAGES_11_INT8.values()}}


def d3d_stages(version: str, precision: str = "bf16") -> dict:
    if str(version) == "1.1":
        return D3D_STAGES_11_INT8 if str(precision) == "int8" else D3D_STAGES_11
    return D3D_STAGES


def d3d_precision(have_file=None) -> str:
    """int8 or bf16 1.1 stages: the server's choice (prefs d3d_precision, int8 by default), falling back to whichever
    set has its 512 and 1024 stages installed."""
    want = S.pref("d3d_precision", "int8") if S is not None and hasattr(S, "pref") else "int8"
    if have_file is None:
        return want
    sets = {"int8": D3D_STAGES_11_INT8, "bf16": D3D_STAGES_11}
    ok = {k: all(have_file(v[r]) for r in (512, 1024)) for k, v in sets.items()}
    if ok.get(want):
        return want
    other = "bf16" if want == "int8" else "int8"
    return other if ok.get(other) else want


def d3d_version(have_file=None) -> str:
    """The stage files to use: the server's choice (prefs d3d_version, 1.1 by default), falling back to 1.0 while
    neither the int8 nor the bf16 1.1 set has its 512 and 1024 stages installed."""
    want = S.pref("d3d_version", "1.1") if S is not None and hasattr(S, "pref") else "1.1"
    if want == "1.1" and have_file is not None and not any(
            all(have_file(st[r]) for r in (512, 1024)) for st in (D3D_STAGES_11, D3D_STAGES_11_INT8)):
        return "1.0"
    return want
D3D_DINO = "dino_v3_vit_h_bf16.safetensors"
D3D_NATIVE_NODES = ["Direct3DV3Conditioning", "Direct3DV3UpsampleStage", "Direct3DV3Decode"]
D3D_STEPS = 16          # 5.47.0 (was 15): PixelArtistry's max-detail setting; 25 gave eye artefacts there
D3D_CFG = 4.0
D3D_HIGH_SCALE = 9.0    # fdg guidance on the fine relief (MediaGenD3DGuidance)
# 5.62.0: the 1.1 recipe of ComfyUI's own graph and PixelArtistry's 1.1 workflows 01/05 (16 Dec 2026): 15 steps,
# lcm / simple, KSampler cfg 1 with CFGOverride 4 over 10-90 % of each stage, every stage from 512 at full denoise
D3D11_STEPS = 15
D3D11_CFG = 4.0
D3D11_WINDOW = (0.1, 0.9)
D3D11_HIGH_SCALE = 5.5  # fdg on 1.1 (PixelArtistry's 1.1 values: guidance 4, fine detail 5.5)


def d3d_guidance_for(p: dict) -> str:
    """auto: "override" (the 1.1 recipe) on 1.1, "fdg" on 1.0."""
    g = str(p.get("d3d_guidance") or "auto")
    if g == "auto":
        g = "override" if str(p.get("d3d_version") or "1.0") == "1.1" else "fdg"
    if g == "fdg" and not p.get("d3d_guidance_node", True):
        g = "override" if str(p.get("d3d_version") or "1.0") == "1.1" else "cfg"   # the MediaGen pack is older
    return g

# file name -> (folder, repo, path in repo): merged into requirements.SOURCES
SOURCES = {
    MING["standard"]: ("diffusion_models", "nynxz/Ming-3.0", f"diffusion_models/{MING['standard']}"),
    MING["high"]: ("diffusion_models", "nynxz/Ming-3.0", f"diffusion_models/{MING['high']}"),
    MING_VAE: ("vae", "nynxz/Ming-3.0", f"vae/{MING_VAE}"),
    DRAMA: ("diffusion_models", "PedroMarinhoDev/Drama-3-ComfyUI", DRAMA),
    DRAMA_CODEC: ("vae", "PedroMarinhoDev/Drama-3-ComfyUI", DRAMA_CODEC),
    QWEN3_ASR: ("asr", "PedroMarinhoDev/Qwen3-ASR-ComfyUI", QWEN3_ASR),
    QWEN3_ALIGNER: ("asr", "PedroMarinhoDev/Qwen3-ASR-ComfyUI", QWEN3_ALIGNER),
    HVF: ("foley", "phazei/HunyuanVideo-Foley", HVF),
    HVF_SYNC: ("foley", "phazei/HunyuanVideo-Foley", HVF_SYNC),
    HVF_VAE: ("foley", "phazei/HunyuanVideo-Foley", HVF_VAE),
    **{f: ("diffusion_models", "Comfy-Org/Direct3D-v3", f"diffusion_models/{f}") for f in D3D_STAGES.values()},
    **{f: ("diffusion_models", "Comfy-Org/Direct3D-v3", f"diffusion_models/{f}") for f in D3D_STAGES_11.values()},
    **{f: ("diffusion_models", "Comfy-Org/Direct3D-v3", f"diffusion_models/{f}") for f in D3D_STAGES_11_INT8.values()},
    D3D_DINO: ("clip_vision", "Comfy-Org/Direct3D-v3", f"clip_vision/{D3D_DINO}"),
}
SETS = {
    "ming3": [MING["standard"], MING_VAE],
    "ming3_hq": [MING["high"], MING_VAE],
    "drama3": [DRAMA, DRAMA_CODEC, QWEN3_ASR],
    "qwen3_asr": [QWEN3_ASR, QWEN3_ALIGNER],
    "hvfoley": [HVF, HVF_SYNC, HVF_VAE],
    "d3d_native": [D3D_STAGES[512], D3D_STAGES[1024], D3D_DINO],
    "d3d_native_1536": [D3D_STAGES[1536]],
    "d3d_native_11": [D3D_STAGES_11[512], D3D_STAGES_11[1024], D3D_DINO],
    "d3d_native_11_1536": [D3D_STAGES_11[1536]],
    "d3d_native_11_int8": [D3D_STAGES_11_INT8[512], D3D_STAGES_11_INT8[1024], D3D_STAGES_11_INT8[1536], D3D_DINO],
}
LABELS = {"ming3": "Ming-3.0 TTS 0.5B", "ming3_hq": "Ming-3.0 TTS tiny (7.9B MoE)", "drama3": "Fish Audio Drama 3",
          "qwen3_asr": "Qwen3-ASR 1.7B + forced aligner", "hvfoley": "HunyuanVideo-Foley XXL",
          "d3d_native": "Direct3D-V3 (ComfyUI built-in)", "d3d_native_1536": "Direct3D-V3 1536 stage",
          "d3d_native_11": "Direct3D-V3 1.1 (ComfyUI built-in)", "d3d_native_11_1536": "Direct3D-V3 1.1 1536 stage",
          "d3d_native_11_int8": "Direct3D-V3 1.1 int8, all three stages (ComfyUI built-in)"}
LICENSES = {
    "Ming-3.0": "MIT",
    "Drama 3": "Fish Audio Research License (open weights; private use here)",
    "HunyuanVideo-Foley": "Tencent Hunyuan Community License (US use allowed; private use here)",
    "Qwen3-ASR": "Apache-2.0",
}
SPEECH_ENGINES = ("voxcpm", "breeze", "ming", "drama")
ENGINE_LABELS = {"voxcpm": "VoxCPM2", "breeze": "Breeze TTS 2", "ming": "Ming-3.0 TTS", "drama": "Fish Audio Drama 3"}

# Ming's emotion task takes these words; anything else in a style goes in as free-form direction
MING_EMOTIONS = {"happy": "happy", "cheerful": "happy", "joyful": "happy", "sad": "sad", "angry": "angry",
                 "furious": "angry", "fearful": "fearful", "scared": "fearful", "afraid": "fearful",
                 "disgusted": "disgusted", "surprised": "surprised", "neutral": "neutral"}


# ------------------------------------------------------------------ speech: one line, per engine
def split_style(text: str, style: Optional[str]) -> tuple[str, str]:
    """A leading "(whispering, scared)" in the text is a delivery note, never spoken: it joins the style."""
    m = re.match(r"^\s*\(([^)]{1,200})\)\s*(.+)$", text or "", re.S)
    if m:
        style = ", ".join(x for x in (style or "", m.group(1).strip()) if x)
        text = m.group(2)
    return text, (style or "").strip()


def ming_task(line: dict, has_ref: bool) -> dict:
    """The Ming TTS task inputs (a DynamicCombo: "task" plus "task.<control>") for one line."""
    style = (line.get("style") or "").strip()
    desc = (line.get("description") or "").strip()
    if has_ref:
        low = style.lower().strip(" .")
        if not style:
            return {"task": "speak"}
        if low in MING_EMOTIONS:
            return {"task": "emotion", "task.emotion": MING_EMOTIONS[low]}
        return {"task": "instruction", "task.instruction": style}
    if desc:
        return {"task": "voice design", "task.description": ". ".join(x for x in (desc, style) if x)}
    if style:
        return {"task": "instruction", "task.instruction": style}
    return {"task": "built-in voice", "task.voice": MING_DEFAULT_VOICE}


def ref_seconds(path: Optional[str]) -> float:
    try:
        return float(S._probe(path).get("duration") or 0) if path else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def ming_nodes(g: dict, p: dict, i: int, line: dict, ref: Optional[str], ref_path: Optional[str]) -> list:
    """Ming-3.0 nodes for line i; returns the AUDIO link. Shared loaders: 10 (model), 11 (VAE); voice per reference."""
    q = p.get("quality") if p.get("quality") in MING else "standard"
    g.setdefault("10", {"class_type": "UNETLoader", "inputs": {"unet_name": MING[q], "weight_dtype": "default"}})
    g.setdefault("11", {"class_type": "VAELoader", "inputs": {"vae_name": MING_VAE}})
    text, style = split_style(line["text"], line.get("style"))
    voice = {}
    if ref:
        vid = f"4{int(ref):02d}" if ref.isdigit() else f"4{i:02d}"
        if vid not in g:
            transcript = line.get("transcript") or ""
            if transcript and ref_seconds(ref_path) > MING_REF_MAX:
                transcript = ""                   # a long clip: its speaker embedding only (max_seconds below)
            g[vid] = {"class_type": "MingReferenceVoice", "inputs": {"vae": ["11", 0], "audio": [ref, 0],
                                                                      "transcript": transcript, "max_seconds": 20.0}}
        voice = {"voice": [vid, 0]}
    task = ming_task(dict(line, style=style), bool(ref))
    tts = f"5{i:02d}"
    g[tts] = {"class_type": "MingTTS", "inputs": dict(
        model=["10", 0], text=text, language="auto", vae=["11", 0], seed=int(p["seed"]) + i,
        cfg=round(float(p.get("cfg") or 2.0), 2), flow_steps=MING_STEPS[q], temperature=0.0, sigma=0.25,
        split_text=True, max_fragment_length=50, continuity=True, **task, **voice)}
    dec = f"6{i:02d}"
    g[dec] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": [tts, 0], "vae": ["11", 0]}}
    return [dec, 0]


def drama_text(text: str, style: str, description: str) -> str:
    """Drama 3's script form: one speaker, the delivery as a leading direction for the whole line. Free natural
    language works in the brackets, so a designed voice goes in as a direction too."""
    lead = []
    if description:
        lead.append(f"in the voice of {description.strip().rstrip('.')}")
    if style:
        lead.append(style.strip().rstrip("."))
    head = f"[{', '.join(lead)}] " if lead else ""
    return f"<|speaker:0|> {head}{text.strip()}"


def drama_nodes(g: dict, p: dict, i: int, line: dict, ref: Optional[str]) -> list:
    """Drama 3 nodes for line i; returns the AUDIO link. Loaders 20 (model, experts in RAM), 21 (codec)."""
    g.setdefault("20", {"class_type": "Drama3Loader", "inputs": {
        "model_name": DRAMA, "experts": "in RAM", "expert_cache_gb": 0.0, "second_gpu": "none", "split_layer": 0,
        # ComfyUI runs with --disable-pinned-memory (driver 590.44); the pack would pin its experts on its own
        "pin_experts": False}})
    g.setdefault("21", {"class_type": "Drama3CodecLoader", "inputs": {"codec_name": DRAMA_CODEC}})
    text, style = split_style(line["text"], line.get("style"))
    voices = {}
    if ref:
        vid = f"7{int(ref):02d}" if ref.isdigit() else f"7{i:02d}"
        if vid not in g:
            transcript = line.get("transcript") or ""
            if transcript:
                tr = transcript
            else:                                 # no transcript: Qwen3-ASR writes it
                g.setdefault("22", {"class_type": "Qwen3ASRLoader", "inputs": {"model_name": QWEN3_ASR}})
                g[f"8{i:02d}"] = {"class_type": "Qwen3ASRTranscribe", "inputs": {
                    "model": ["22", 0], "audio": [ref, 0], "language": "auto", "context": "", "max_new_tokens": 1024}}
                tr = [f"8{i:02d}", 0]
            g[vid] = {"class_type": "Drama3EncodeVoice", "inputs": {"codec": ["21", 0], "audio": [ref, 0],
                                                                     "transcript": tr}}
        voices = {"voices.voice0": [vid, 0]}
    gen = f"5{i:02d}"
    g[gen] = {"class_type": "Drama3Generate", "inputs": dict(
        model=["20", 0], text=drama_text(text, style, "" if ref else (line.get("description") or "")),
        seed=int(p["seed"]) + i, temperature=1.0, top_p=0.9, top_k=0, max_frames=0, split_long_text=True,
        speakers="one take per line", voice_guidance=0.0, **voices)}
    dec = f"6{i:02d}"
    g[dec] = {"class_type": "Drama3Decode", "inputs": {"codec": ["21", 0], "codes": [gen, 0],
                                                       "shorten_long_pauses": True}}
    return [dec, 0]


# ------------------------------------------------------------------ sound from video (HunyuanVideo-Foley)
def foley_windows(total: float, window: float = FOLEY_WINDOW, overlap: float = FOLEY_OVERLAP) -> list[tuple[float, float]]:
    """(start, length) of each pass: windows of at most `window` s, overlapping by `overlap` s, the last one no
    shorter than 3 s (it borrows from the one before)."""
    total = max(1.0, float(total))
    if total <= window:
        return [(0.0, round(total, 3))]
    n = math.ceil((total - overlap) / (window - overlap))
    step = (total - overlap) / n
    length = step + overlap
    fr = 0.04                                    # whole frames at 25 fps (and whole 50 Hz latents)
    out = []
    for k in range(n):
        a = round(round(k * step / fr) * fr, 3)
        b = total if k == n - 1 else min(total, round(round((k * step + length) / fr) * fr, 3))
        out.append((a, round(b - a, 3)))
    return out


def build_hvf(p: dict, prefix: str, names: dict) -> dict:
    """One foley pass: the video's frames (25 fps, small) -> HunyuanVideo-Foley -> 48 kHz FLAC."""
    q = p.get("quality") if p.get("quality") in FOLEY_STEPS else "standard"
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": names["video"]}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "HunyuanModelLoader", "inputs": {"model_name": HVF, "precision": "bf16",
                                                             "quantization": "fp8_e4m3fn"}},
        "4": {"class_type": "HunyuanDependenciesLoader", "inputs": {"vae_name": HVF_VAE, "synchformer_name": HVF_SYNC}},
        "5": {"class_type": "HunyuanFoleySampler", "inputs": {
            "hunyuan_model": ["3", 0], "hunyuan_deps": ["4", 0], "frame_rate": ["2", 2],
            "duration": round(float(p["length"]), 2), "prompt": p.get("prompt") or "",
            "negative_prompt": p.get("negative_prompt") or "noisy, harsh, distorted, music, speech",
            "cfg_scale": FOLEY_CFG, "steps": FOLEY_STEPS[q], "sampler": "euler", "batch_size": 1,
            "seed": int(p["seed"]) % (2 ** 63), "force_offload": True, "image": ["2", 0]}},
        "6": {"class_type": "SaveAudioAdvanced", "inputs": {"audio": ["5", 0], "filename_prefix": prefix,
                                                            "format": "flac"}},
    }


def finish_audio_part(jid: str, entry: dict) -> None:
    """A foley pass: the FLAC's path in ComfyUI's output folder, kept on the job for the parent."""
    items = S._outputs(entry, "audio")
    root = S.OUTPUT_ROOT / S.COMFY_OUTPUT_SUBDIR
    files = [str(root / it.get("subfolder", "") / it["filename"]) for it in items]
    if not files:
        raise RuntimeError("the foley pass gave no audio")
    S._update(jid, status="done", finished=S.now(), audio_file=files[0], progress=None)


def join_parts(parts: list[Path], wins: list[tuple[float, float]], out: Path) -> Path:
    """Crossfade the passes over their overlaps (equal power) into one 48 kHz stereo WAV."""
    # HVF returns each pass a little shorter than asked (whole latents); pad or trim every pass to its planned
    # length first, so the crossfades line up with the picture and the error can't add up over a long video
    fit = []
    for k, part in enumerate(parts):
        f = out.with_name(f"fit{k}.wav")
        # 5.63.0: float work files. They were 16-bit, before a gain of up to +32 dB (passes come out near -48 LUFS),
        # which lifted the quantisation floor with the sound
        S._ffmpeg_ok("-i", str(part), "-af", f"aresample=48000,aformat=channel_layouts=stereo,apad,"
                     f"atrim=0:{wins[k][1]:.3f}", "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le", str(f),
                     what="fitting a foley pass")
        fit.append(f)
    if len(fit) == 1:
        shutil.move(str(fit[0]), str(out))
        return out
    cur = fit[0]
    for k in range(1, len(fit)):
        ov = round(wins[k - 1][0] + wins[k - 1][1] - wins[k][0], 3)
        nxt = out.with_name(f"join{k}.wav")
        S._ffmpeg_ok("-i", str(cur), "-i", str(fit[k]), "-filter_complex",
                     f"[0:a][1:a]acrossfade=d={max(0.05, ov):.3f}:c1=qsin:c2=qsin[o]",
                     "-map", "[o]", "-c:a", "pcm_f32le", str(nxt), what="joining the foley passes")
        cur = nxt
    shutil.move(str(cur), str(out))
    return out


def level_gain(src: Path, lufs: float, ceiling: float = -1.0, max_boost: float = 20.0) -> float:
    """One gain for the whole clip (no compression): measured loudness to `lufs`, never past `ceiling` dBTP. loudnorm
    in its one-pass dynamic mode pumps short clips by 20 dB and more, so it is only used to measure; clips too short
    for an integrated reading are set by their peak."""
    probe = S._ffmpeg("-i", str(src), "-af", f"loudnorm=I={lufs:g}:TP={ceiling:g}:LRA=11:print_format=json",
                      "-f", "null", "-")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", probe.stderr or "")
    try:
        st = __import__("json").loads(m.group(0)) if m else {}
        measured, tp = float(st.get("input_i")), float(st.get("input_tp"))
    except (TypeError, ValueError):
        measured = tp = None
    if measured is None or measured < -70 or tp is None:
        peak = S._levels(Path(src)).get("max_volume")
        return round(max(-20.0, min(max_boost, ceiling - 2.0 - peak)), 2) if peak is not None and peak > -90 else 0.0
    return round(max(-20.0, min(max_boost, lufs - measured, ceiling - tp)), 2)


FOLEY_MAX_BOOST = 32.0                       # the true-peak ceiling still applies


def run_foley(client, jid: str) -> None:
    """generate_foley: the video in passes of up to FOLEY_WINDOW s (child jobs, so a restart resumes), crossfaded,
    levelled, and laid onto the video (replacing or under its own sound)."""
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    prod = dict(job.get("prod") or {})
    work = S.STATE_DIR / "work" / jid
    work.mkdir(parents=True, exist_ok=True)
    src = p["inputs"]["video"]
    total = float(p["duration"])
    wins = foley_windows(total)
    if not all(prod.get(f"part{k}") for k in range(len(wins))):
        S._comfy_free(client)                    # HVF moves its models onto the GPU itself: start from an empty card
    parts: list[Path] = []
    for k, (start, length) in enumerate(wins):
        if (S._get(jid) or {}).get("status") == "cancelled":
            raise S.JobCancelled()
        key = f"part{k}"
        if not prod.get(key):
            clip = work / f"v{k:03d}.mp4"
            # 25 fps (what Synchformer reads), short side 512 (SigLIP2 sees 512), no sound
            S._ffmpeg_ok("-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", src, "-an", "-vf",
                         "fps=25,scale='if(gt(iw,ih),-2,512)':'if(gt(iw,ih),512,-2)'", "-c:v", "libx264",
                         "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(clip), what="a foley window")
            params = {"prompt": p.get("prompt") or "", "negative_prompt": p.get("negative_prompt"),
                      "length": length, "quality": p.get("quality"), "seed": (int(p["seed"]) + k * 7919) % (2 ** 63),
                      "inputs": {"video": str(clip)}}
            prod[key] = S.create_child(jid, {"tool": job["tool"], "workflow": "hvf", "kind": "foley_part",
                                             "library": job["library"], "name": f"{job['name']}_p{k + 1}",
                                             "model_label": "HunyuanVideo-Foley XXL", "params": params})
            kids = list((S._get(jid) or {}).get("children") or [])
            S._update(jid, prod=prod, children=kids + [prod[key]])
        S._update(jid, progress=f"sound for part {k + 1} of {len(wins)} ({start:.0f}-{start + length:.0f} s)")
        cj = S.run_child(client, prod[key], f"foley part {k + 1}")
        f = Path(cj.get("audio_file") or "")
        if not f.is_file():
            raise RuntimeError(f"foley part {k + 1} left no audio")
        parts.append(f)
    S._update(jid, progress="joining and levelling the sound")
    raw = join_parts(parts, wins, work / "foley_raw.wav")
    level = work / "foley.wav"
    gain = level_gain(raw, FOLEY_LUFS, max_boost=FOLEY_MAX_BOOST)   # HVF often comes out near -48 LUFS (5.45.3)
    S._ffmpeg_ok("-i", str(raw), "-af", f"volume={gain}dB,apad,atrim=0:{total:.3f}", "-ar", "48000", "-ac", "2", str(level),
                 what="levelling the sound")
    base = f"{job['name']}_{jid[:8]}"
    adir = S._dest(job["library"], "sfx")
    flac = adir / f"{base}.flac"
    S._ffmpeg_ok("-i", str(level), "-c:a", "flac", str(flac), what="the foley FLAC")
    vdir = S._dest(job["library"], "video")
    out = vdir / f"{base}.mp4"
    info = S._probe(src)
    if p.get("mode") == "mix" and info.get("has_audio"):
        ov = float(p.get("original_volume", 1.0))
        fv = float(p.get("volume", 1.0))
        S._ffmpeg_ok("-i", src, "-i", str(level), "-filter_complex",
                     f"[0:a]aresample=48000,aformat=channel_layouts=stereo,volume={ov:g},apad[a];"
                     f"[1:a]volume={fv:g}[b];[a][b]amix=inputs=2:normalize=0:duration=shortest,{S.TP_LIMIT}[o]",
                     "-map", "0:v:0", "-map", "[o]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t",
                     f"{total:.3f}", "-movflags", "+faststart", str(out), what="mixing the sound onto the video")
        how = "mixed under the video's own sound"
    else:
        fv = float(p.get("volume", 1.0))
        # 5.63.0: a volume above 1 on sound levelled to -1 dBTP clipped (the mix path has had the limiter)
        S._ffmpeg_ok("-i", src, "-i", str(level), "-filter_complex",
                     f"[1:a]volume={fv:g}" + (f",{S.TP_LIMIT}" if fv > 1.0 else "") + "[b]", "-map", "0:v:0",
                     "-map", "[b]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.3f}",
                     "-movflags", "+faststart", str(out), what="putting the sound on the video")
        how = "as the video's soundtrack"
    ogg = adir / f"{base}.ogg"
    files = {"mp4": S._url(out), "flac": S._url(flac)}
    try:
        S._ffmpeg_ok("-i", str(level), "-c:a", "libvorbis", "-q:a", "6", str(ogg), what="the OGG copy")
        files["ogg"] = S._url(ogg)
    except Exception:  # noqa: BLE001
        pass
    vinfo = S._probe(out)
    notes = [f"HunyuanVideo-Foley XXL: {len(wins)} pass(es) of up to {FOLEY_WINDOW:g} s at 48 kHz, crossfaded over "
             f"{FOLEY_OVERLAP:g} s, levelled to about {FOLEY_LUFS:g} LUFS (one gain of {gain:+g} dB, no compression), {how}"]
    S._sidecar(out, S._get(jid), video=vinfo)
    S._sidecar(flac, S._get(jid))
    S._update(jid, status="done", finished=S.now(), files=files, video=vinfo, duration=vinfo.get("duration"),
              notes=notes, progress=None, prod=prod)
    for key, cid in prod.items():               # deleted only after "done", so a restart in between can't fail it
        if key.startswith("part") and isinstance(cid, str):
            af = (S._get(cid) or {}).get("audio_file")
            if af:
                Path(af).unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    log.info("job %s done: %s (%d foley passes)", jid, out.name, len(wins))


DOC_FOLEY = """Make sound effects for a video: HunyuanVideo-Foley watches the picture and generates 48 kHz sound that
follows it (footsteps, doors, splashes, engines, crowds, ambience), then puts it on the video.
video: one video reference (a job_id, upload: or link), up to 5 minutes; long videos are done in 15 s passes that are
  crossfaded together.
prompt: optional words to steer it, e.g. "heavy rain on a tin roof, distant thunder" (the picture leads either way).
negative_prompt: optional sounds to avoid (default: noisy, harsh, distorted, music, speech).
mode: "replace" (default: the new sound is the soundtrack) or "mix" (under the video's own sound).
volume: 0-2 for the new sound (default 1). original_volume: 0-2 for the video's own sound when mixing (default 1).
quality: "standard" (30 steps) or "high" (50 steps). Gives the video plus the sound on its own (FLAC, OGG).
It makes sound effects and ambience, not music or speech (use generate_music / generate_speech and add_audio_to_video).
About 1-2 minutes per 15 s of video."""


# ------------------------------------------------------------------ Direct3D-V3 on ComfyUI's own nodes
def d3d_native_installed(have_file, have_node) -> list[str]:
    """What the built-in Direct3D-V3 refiner still needs (empty = ready)."""
    st = d3d_stages(d3d_version(have_file), d3d_precision(have_file))
    miss = [f for f in (st[512], st[1024], D3D_DINO) if not have_file(f)]
    miss += [n for n in D3D_NATIVE_NODES if not have_node(n)]
    return miss


def d3d_native_graph(n, p: dict, names: dict, seed: int, coarse: list, image: list, mask: list) -> list:
    """The refiner chain on ComfyUI's Direct3D-V3 nodes: 512 -> 1024 (-> 1536), front picture plus the drawn left /
    back / right views (nodes 200+ as the third-party refiner uses them). The mesh comes back in the coarse mesh's
    own frame, so it needs no refit. Returns the MESH link."""
    detail = int(p.get("detail") or 1024)
    stages = [r for r in (512, 1024, 1536) if r <= max(512, detail)]
    n("93", "CLIPVisionLoader", clip_name=D3D_DINO)
    extra = {}
    for i, v in enumerate(("left", "back", "right")):
        if f"view_{v}" in names and p.get("model") == "pixal3d_mv":
            b = 200 + 10 * i
            extra[f"{v}_image"] = [str(b), 0]
            extra[f"{v}_mask"] = [str(b + 1), 0]
    n("94", "Direct3DV3Conditioning", clip_vision=["93", 0], resolution="512", mesh=coarse, front_image=image,
      front_mask=mask, **extra)
    version = str(p.get("d3d_version") or "1.0")
    v11 = version == "1.1"
    guidance = d3d_guidance_for(p)
    steps = int(p.get("d3d_steps") or (D3D11_STEPS if v11 else D3D_STEPS))
    strength = float(p.get("refine_strength") or 1.0)
    pos, neg, lat = ["94", 0], ["94", 1], ["94", 2]
    for k, res in enumerate(stages):
        u, ks = str(960 + 3 * k), str(961 + 3 * k)
        n(u, "UNETLoader", unet_name=d3d_stages(version, p.get("d3d_precision") or "bf16")[res], weight_dtype="default")
        if k:
            up = str(962 + 3 * (k - 1))
            n(up, "Direct3DV3UpsampleStage", positive=pos, samples=lat, resolution=str(res))
            pos, neg, lat = [up, 0], [up, 1], [up, 2]
        model = [u, 0]
        cfg, sampler = D3D_CFG, "euler"
        if guidance == "override":
            # 5.62.0: the 1.1 recipe: cfg 1 at the ends of each stage, 4 over the middle 80 %, lcm
            n(str(990 + k), "CFGOverride", model=model, cfg=D3D11_CFG, start_percent=D3D11_WINDOW[0],
              end_percent=D3D11_WINDOW[1])
            model, cfg, sampler = [str(990 + k), 0], 1.0, "lcm"
        elif guidance != "cfg":
            # 5.47.0: frequency-decoupled guidance (ComfyUI-MediaGen node): the KSampler's cfg guides the overall
            # shape, the high scale the fine relief (1.0: 9 as in PixelArtistry's 1.0 max-detail file; 1.1: 5.5)
            n(str(990 + k), "MediaGenD3DGuidance", model=model, mode=guidance,
              high_scale=D3D11_HIGH_SCALE if v11 else D3D_HIGH_SCALE)
            model = [str(990 + k), 0]
        elif v11:
            sampler = "lcm"
        # refine_strength < 1 starts from the coarse mesh's own SDF instead of noise (the first stage only: the
        # later stages start from the stage before), so the shape and its small parts stay and detail is added
        n(ks, "KSampler", model=model, positive=pos, negative=neg, latent_image=lat, seed=seed + k, steps=steps,
          cfg=cfg, sampler_name=sampler, scheduler="simple", denoise=strength if k == 0 else 1.0)
        lat = [ks, 0]
    n("99", "Direct3DV3Decode", samples=lat)
    return ["99", 0]


# ------------------------------------------------------------------ register
BUILDERS = {"hvf": build_hvf}


def register(server) -> None:
    global S
    S = server
    S.BUILDERS.update(BUILDERS)
    S.FINISHERS["foley_part"] = finish_audio_part
    S.LOCAL_RUNNERS["foley"] = run_foley
    S.RUN_TIMEOUTS["foley"] = max(S.JOB_TIMEOUT, 4 * 3600)
    S.MODEL_LICENSES.update(LICENSES)
    try:
        import requirements as rq
        rq.SOURCES.update(SOURCES)
        rq.SETS.update(SETS)
        getattr(rq, "SET_LABELS", {}).update(LABELS)
    except Exception as exc:  # noqa: BLE001
        log.warning("engines27: requirements not extended: %s", exc)
    try:
        import models as M
        for f in ("foley", "asr"):
            if f not in M.KNOWN_FOLDERS:
                M.KNOWN_FOLDERS.append(f)
    except Exception:  # noqa: BLE001
        pass
