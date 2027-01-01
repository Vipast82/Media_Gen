"""
media-mcp: one MCP server in front of the media-gen ComfyUI stack.

Audio:  generate_music (ACE-Step 1.5 XL), generate_bgm / generate_sfx (Stable Audio 3.0)
Image:  generate_image (FLUX 3 Klein / Krea 2 / Krea 2 style reference), edit_image (Klein, up to 4 references),
        remove_background (BiRefNet), upscale_image (SeedVR2)
Video:  generate_video (LTX-2.3 text/image/image+audio to video, with generated sound), interpolate_video (FILM),
        add_audio_to_video, stitch_videos (ffmpeg)
Songs:  generate_song_personal (LeVo 2 via the separate media-levo container; personal only)
Voice:  generate_speech, generate_dialogue (VoxCPM2 / Breeze TTS 2 node packs), register_voice, list_voices
Film:   create_music_video (song + singer photo + shot list -> keyframes -> lip-synced clips -> finished video)
Jobs:   media_check_job, media_list_jobs, media_cancel_job

Every tool validates its inputs, queues a job and returns a job_id right away. A single worker thread runs jobs
one at a time (the 4060 Ti is shared), sends workflows to ComfyUI, waits, then moves the results into the
game/ or personal/ library. Job state is kept on disk, so a restart of this container does not lose jobs;
a music video resumes from the last finished shot.
"""
from __future__ import annotations

import base64
import binascii
import contextvars
import html
import json
import logging
import math
import mimetypes
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
from collections import deque
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, Optional, Sequence
from urllib.parse import unquote, urlparse

import anyio
import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse

import livesettings   # 5.67.0: what was saved on the Settings page goes into the environment before anything reads it
livesettings.load()

try:
    import freevram  # unload VRAM before the big decodes (freevram.py)
except ImportError:  # pragma: no cover
    freevram = None
try:
    import polish  # per-model quality settings applied to every graph (polish.py)
except ImportError:  # pragma: no cover
    polish = None

# ---------------------------------------------------------------- settings
SERVER_VERSION = "5.74.0"
STARTED_AT = time.time()
COMFY_URL = os.environ.get("COMFY_URL", "http://comfyui:8188").rstrip("/")
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "http://localhost:8190").rstrip("/")
PORT = int(os.environ.get("PORT", "8190"))
WORKFLOW_DIR = Path(os.environ.get("WORKFLOW_DIR", "/workflows"))
STATE_DIR = Path(os.environ.get("STATE_DIR", "/state"))
UPLOAD_DIR = STATE_DIR / "uploads"
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", "/outputs"))
COMFY_OUTPUT_SUBDIR = os.environ.get("COMFY_OUTPUT_SUBDIR", "comfyui")  # where ComfyUI's /outputs is, under OUTPUT_ROOT
SFX_DEFAULT_MODEL = os.environ.get("SFX_DEFAULT_MODEL", "medium")


def pipeline_sfx_model() -> str:
    """Stable Audio model for sound effects inside pipelines (short film, comic): the SFX default when it is installed,
    else the other one, so a server with only Stable Audio Medium (the default install) can run them."""
    try:
        have = set(_available_models("checkpoints"))
    except Exception:  # noqa: BLE001
        return SFX_DEFAULT_MODEL
    first = SFX_DEFAULT_MODEL if SFX_DEFAULT_MODEL in SA3_MODELS else "medium"
    other = "small" if first == "medium" else "medium"
    return first if SA3_MODELS[first] in have or SA3_MODELS[other] not in have else other
JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT_SECONDS", "1800"))   # per ComfyUI run (a music video is many runs)
MAX_QUEUE = int(os.environ.get("MAX_QUEUE", "20"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "500"))
# a read-only folder of long recordings (OBS playthroughs, several GB), used in place without uploading:
# media="recordings:<path inside it>"
RECORDINGS_DIR = Path(os.environ["RECORDINGS_DIR"]) if os.environ.get("RECORDINGS_DIR") else None
FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE_BIN", "ffprobe")
LIBRARIES = ("game", "personal")                 # the two built-in libraries; more can be added (state/libraries.json)
LIB_RESERVED = {"comfyui", "files", "api", "mcp", "upload", "uploads", "state", "singer", "levo", "tmp", "trash",
                "thumbs", "voices", "jobs", "models", "all", "none"}
# Optional: your own local LLM (any OpenAI-compatible /v1 endpoint) writes LTX video prompts instead of LTX's
# Gemma 12B enhancer, which barely fits next to LTX on the 4060 Ti and takes ~10 minutes.
PROMPT_LLM_URL = os.environ.get("PROMPT_LLM_URL", "").rstrip("/")          # e.g. http://<llm-host>:8080/v1
PROMPT_LLM_MODEL = os.environ.get("PROMPT_LLM_MODEL", "")
# 5.67.0: a model of its own for looking at pictures (Foundry-Router: another persona); empty = the one above
PROMPT_LLM_VISION_MODEL = os.environ.get("PROMPT_LLM_VISION_MODEL", "").strip()
PROMPT_LLM_KEY = os.environ.get("PROMPT_LLM_KEY", "")
PROMPT_LLM_TIMEOUT = int(os.environ.get("PROMPT_LLM_TIMEOUT", "240"))
PROMPT_LLM_VISION = os.environ.get("PROMPT_LLM_VISION", "true").lower() in ("1", "true", "yes")
LEVO_URL = os.environ.get("LEVO_URL", "").rstrip("/")          # e.g. http://levo:8191 (LeVo 2 songs, personal only)
SINGER_URL = os.environ.get("SINGER_URL", "").rstrip("/")      # e.g. http://singer:8197 (SoulX-Singer: stems, parody, cover)
SINGER_DIR = Path(os.environ.get("SINGER_DIR", "/singer"))     # folder shared with the singer container (same path in both)
VOICE_FORCE_OFFLOAD = os.environ.get("VOICE_FORCE_OFFLOAD", "false").lower() in ("1", "true", "yes")
SPEECH_LUFS = float(os.environ.get("SPEECH_TARGET_LUFS", "-18"))
VOICE_DIR = STATE_DIR / "voices"
PROMPT_LLM_EXTRA = os.environ.get("PROMPT_LLM_EXTRA", '{"chat_template_kwargs": {"enable_thinking": false}}')


def llm_extra() -> dict:
    """PROMPT_LLM_EXTRA as extra request fields; anything but a JSON object is ignored (5.51: a list crashed the
    callers), and it can't replace the messages."""
    try:
        extra = json.loads(PROMPT_LLM_EXTRA or "{}")
    except json.JSONDecodeError:
        return {}
    return {k: v for k, v in extra.items() if k != "messages"} if isinstance(extra, dict) else {}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
# 5.63.1: one line per status poll (up to four a second) pushed everything else out of the 400 lines the console shows
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("media-mcp")
# the lines kept so far go along when the setting changes (livesettings runs this line again)
LOG_BUFFER: "deque[str]" = deque(list(globals().get("LOG_BUFFER") or ()), maxlen=int(os.environ.get("LOG_BUFFER_LINES", "3000")))


_redact_cache: dict = {"t": 0.0, "names": set()}


def _redact(text: str) -> str:
    """Log lines never carry what a private library made: a line about one of its jobs keeps only the job id, and its
    file and reference names are cut from request paths. (Names come from prompts, and anyone can read the log.)"""
    try:
        if time.time() - _redact_cache["t"] > 5:
            _redact_cache.update(t=time.time(), names=private_names())
        priv = _redact_cache["names"]
        if not priv:
            return text
        for lib in priv:
            text = re.sub(rf"(/files/{re.escape(lib)}/|/api/private/refs/{re.escape(lib)}/)[^\s\"']+", r"\1...", text)
            text = re.sub(rf"(%2Ffiles%2F{re.escape(lib)}%2F)[^\s\"'&]+", r"\1...", text, flags=re.I)
            # 5.63.0: and from paths on disk (ffmpeg and encode warnings name the file, not the job)
            text = re.sub(rf"({re.escape(str(OUTPUT_ROOT))}/{re.escape(lib)}/)[^\s\"']+", r"\1...", text)
        for jid in set(re.findall(r"\b[0-9a-f]{12}\b", text)):
            job = _jobs.get(jid)
            if job and job.get("library") in priv and "/api/" not in text:
                return f"job {jid} (private library): details not logged"
        # 5.63.0: a line that names a file as <name>_<first 8 of the job id> carried the name (the prompt's words)
        for short in set(re.findall(r"_([0-9a-f]{8})(?![0-9a-f])", text)):
            jid = next((j for j in list(_jobs) if j.startswith(short)), None)
            if jid and (_jobs.get(jid) or {}).get("library") in priv and "/api/" not in text:
                return f"job {jid} (private library): details not logged"
    except Exception:  # noqa: BLE001      (also covers lines logged before the job store exists)
        pass
    return text


class _Redactor(logging.Filter):
    def filter(self, record):
        try:
            if record.name == "uvicorn.access" and isinstance(record.args, tuple) and len(record.args) == 5:
                args = list(record.args)             # uvicorn's own formatter needs the five fields kept
                args[2] = _redact(str(args[2]))
                record.args = tuple(args)
                return True
            msg = record.getMessage()
            new = _redact(msg)
            if new != msg:
                record.msg, record.args = new, ()
                record.exc_info = record.exc_text = None
        except Exception:  # noqa: BLE001
            pass
        return True


class _RingHandler(logging.Handler):
    """Keeps the last few thousand log lines in memory for the web console's log viewer."""
    def emit(self, record):
        try:
            LOG_BUFFER.append(self.format(record))
        except Exception:  # noqa: BLE001
            pass


_ring = _RingHandler()
_ring.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
_ring.addFilter(_Redactor())
for _h in logging.getLogger().handlers:
    _h.addFilter(_Redactor())
logging.getLogger("uvicorn.access").addFilter(_Redactor())
for _name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
    logging.getLogger(_name).addHandler(_ring)


class JobCancelled(Exception):
    """Raised inside the worker when the user cancelled the running job."""


# ---------------------------------------------------------------- workflows
ACE_FILE = "acestep_xl_turbo.json"
SA3_FILE = "stable_audio_3.json"

# node id -> expected class_type. Checked on every load so a re-exported workflow
# with different ids fails loudly instead of silently ignoring the prompt.
EXPECTED_NODES = {
    ACE_FILE: {
        "3": "KSampler", "104": "UNETLoader", "94": "TextEncodeAceStepAudio1.5",
        "98": "EmptyAceStep1.5LatentAudio", "109": "PrimitiveInt", "111": "SaveAudioAdvanced",
    },
    SA3_FILE: {
        "52:31": "PrimitiveStringMultiline", "52:6": "CLIPTextEncode", "52:7": "CLIPTextEncode",
        "52:11": "EmptyLatentAudio", "52:34": "ComfySwitchNode", "52:36": "PrimitiveFloat", "52:3": "KSampler",
        "52:35": "PrimitiveBoolean", "52:43": "CustomCombo", "52:25": "CheckpointLoaderSimple",
        "52:28": "TextGenerateV2", "57": "SaveAudioAdvanced",
    },
    "klein_t2i.json": {
        "18:17": "PrimitiveStringMultiline", "18:16": "ComfySwitchNode", "18:7": "KSampler",
        "18:8": "VAEDecode", "19": "ResolutionSelector", "9": "SaveImage",
    },
    "klein_edit.json": {
        "49": "PrimitiveStringMultiline", "51": "ComfySwitchNode", "11": "LoadImage", "17": "ReferenceMultiLatent",
        "50": "BatchImagesNode", "44": "EmptyFlux2LatentImage", "7": "KSampler", "8": "VAEDecode", "9": "SaveImage",
    },
    "krea_t2i.json": {
        "30:19": "PrimitiveStringMultiline", "30:24": "PrimitiveBoolean", "30:23": "PrimitiveBoolean",
        "30:16": "TextGenerateV2", "30:3": "KSampler", "30:8": "VAEDecode", "49": "ResolutionSelector", "29": "SaveImage",
    },
    "krea_style.json": {
        "30:19": "PrimitiveStringMultiline", "30:24": "PrimitiveBoolean", "30:16": "TextGenerateV2",
        "30:63": "RandomNoise", "30:15": "LoraLoaderModelOnly", "30:62": "VAEDecode", "69": "LoadImage",
        "71": "ResolutionSelector", "29": "SaveImage",
    },
    "birefnet.json": {"17": "LoadImage", "19:16": "JoinImageWithAlpha", "9": "SaveImage"},
    "seedvr2.json": {
        "1": "LoadImage", "66:57": "ResizeImageMaskNode", "66:52": "UNETLoader", "66:54": "KSampler", "9": "SaveImage",
    },
    "film.json": {"4": "LoadVideo", "16:9": "PrimitiveInt", "7": "SaveVideo"},
    "ltx_t2v.json": {
        "267:266": "PrimitiveStringMultiline", "267:330": "PrimitiveBoolean", "267:257": "PrimitiveInt",
        "267:258": "PrimitiveInt", "267:260": "PrimitiveInt", "267:225": "PrimitiveInt",
        "267:228": "EmptyLTXVLatentVideo", "267:214": "LTXVEmptyLatentAudio", "267:237": "RandomNoise",
        "267:247": "CLIPTextEncode", "75": "SaveVideo",
    },
    "ltx_i2v.json": {
        "320:319": "PrimitiveStringMultiline", "320:328": "PrimitiveBoolean", "320:312": "PrimitiveInt",
        "320:299": "PrimitiveInt", "320:300": "PrimitiveInt", "320:301": "PrimitiveInt",
        "320:295": "EmptyLTXVLatentVideo", "320:305": "LTXVEmptyLatentAudio", "320:277": "RandomNoise",
        "320:313": "CLIPTextEncode", "269": "LoadImage", "75": "SaveVideo",
    },
    "ltx25.json": {
        "75": "SaveVideo", "395": "LoadImage", "398:364": "CLIPTextEncode", "398:373": "CLIPTextEncode",
        "398:372": "PrimitiveInt", "398:360": "PrimitiveInt", "398:361": "PrimitiveInt", "398:362": "PrimitiveInt",
        "398:363": "PrimitiveBoolean", "398:378": "ComfyMathExpression", "398:339": "RandomNoise", "398:338": "RandomNoise",
    },
    "ltx_ia2v.json": {
        "340:319": "PrimitiveStringMultiline", "340:349": "PrimitiveBoolean", "340:330": "PrimitiveInt",
        "340:324": "PrimitiveInt", "340:323": "PrimitiveInt", "340:331": "PrimitiveFloat",
        "340:302": "EmptyLTXVLatentVideo", "340:332": "TrimAudioDuration", "340:286": "RandomNoise",
        "340:314": "CLIPTextEncode", "269": "LoadImage", "276": "LoadAudio", "341": "SaveVideo",
    },
}

SA3_MODELS = {
    "medium": "stable_audio_3_medium.safetensors",
    "small": "stable_audio_3_small_sfx.safetensors",
    "medium_base": "stable_audio_3_medium_base.safetensors",   # 5.51: the undistilled model, generate_bgm quality="high"
}
# (steps, cfg): the distilled files use the graph's 8 steps at cfg 1; Medium Base the official template's 50 at cfg 7
SA3_SAMPLING = {"medium_base": (50, 7.0)}
SA3_CATEGORIES = ["Music", "Instrument", "SFX", "One-shot"]  # CustomCombo index is 0-based in this order
SA3_TRACK_PREFIX = {"Music": "TrackType: Music, VocalType: Instrumental, ", "Instrument": "TrackType: Instrument, ", "SFX": "TrackType: SFX, "}
SA3_MAX = {"medium": 380.0, "small": 120.0, "medium_base": 380.0}
SA3_TAIL_PAD = float(os.environ.get("SA3_TAIL_PADDING_SECONDS", "6"))
ACE_INSTRUMENTAL_LYRICS = "[Instrumental]"   # official ACE-Step 1.5 convention
# Values accepted by ComfyUI 0.42 TextEncodeAceStepAudio1.5 (comfy_extras/nodes_ace.py)
ACE_KEYS = [f"{r} {q}" for q in ("major", "minor") for r in ("C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B")]
ACE_TIME_SIGNATURES = {"2": "2", "2/4": "2", "3": "3", "3/4": "3", "4": "4", "4/4": "4", "6": "6", "6/8": "6"}
ACE_LANGUAGES = ['ar', 'az', 'bg', 'bn', 'ca', 'cs', 'da', 'de', 'el', 'en', 'es', 'fa', 'fi', 'fr', 'he', 'hi', 'hr', 'ht', 'hu', 'id', 'is', 'it', 'ja', 'ko', 'la', 'lt', 'ms', 'ne', 'nl', 'no', 'pa', 'pl', 'pt', 'ro', 'ru', 'sa', 'sk', 'sr', 'sv', 'sw', 'ta', 'te', 'th', 'tl', 'tr', 'uk', 'ur', 'vi', 'yue', 'zh', 'unknown']
# Official settings: turbo = 8 steps, cfg 1 (distilled); SFT = 50 steps, cfg 7 (Comfy-Org XL templates). Both use shift 3.
ACE_QUALITY = {
    "fast": {"unet": "acestep_v1.5_xl_turbo_bf16.safetensors", "steps": 8, "cfg": 1.0},
    "high": {"unet": "acestep_v1.5_xl_sft_bf16.safetensors", "steps": 50, "cfg": 7.0},
}

# (min, max) seconds
LIMITS = {
    "music": (10.0, 600.0),
    "bgm": (1.0, 380.0),
    "sfx_small": (1.0, 120.0),
    "sfx_medium": (1.0, 380.0),
}

# ResolutionSelector values (comfy_extras/nodes_resolution.py)
ASPECTS = {
    "1:1": "1:1 (Square)", "2:3": "2:3 (Portrait Photo)", "3:2": "3:2 (Photo)", "3:4": "3:4 (Portrait Standard)",
    "4:3": "4:3 (Standard)", "9:16": "9:16 (Portrait Widescreen)", "16:9": "16:9 (Widescreen)", "21:9": "21:9 (Ultrawide)",
}
SEEDVR2_MODELS = {"7b": "seedvr2_7b_int8_convrot.safetensors", "3b": "seedvr2_3b_int8_convrot.safetensors"}
# LTX-2.3 renders at half size, then upsamples 2x: width/height should be multiples of 64.
VIDEO_SIZES = {
    # what LTX really outputs: it renders at half size in 32 px blocks, so both sides are multiples of 64
    "720p": (1280, 704), "720p_vertical": (704, 1280), "square": (960, 960),
    "480p": (832, 448), "480p_vertical": (448, 832),
}
VIDEO_ASPECT = {"720p": "16:9", "720p_vertical": "9:16", "square": "1:1", "480p": "16:9", "480p_vertical": "9:16"}
LTX_NEGATIVE = "pc game, console game, video game, cartoon, childish, ugly"
# Which LTX renders shots without sound input: "auto" = LTX-2.5 when its workflow file is installed (faster, better
# motion), else LTX-2.3. Image+audio lip-sync always uses LTX-2.3 (LTX-2.5 has no official image+audio graph yet).
VIDEO_ENGINE = os.environ.get("VIDEO_ENGINE", "auto").strip().lower()
LTX25_FILE = "ltx25.json"
LTX25_BLANK = "mcp_ltx25_blank.png"     # LTX-2.5's graph always loads an image; text-to-video bypasses it
def _env_seconds(name: str, default: float, low: float, high: float) -> float:
    try:
        return min(high, max(low, float(os.environ.get(name, "") or default)))
    except ValueError:
        return default


# One clip is rendered in one go: every extra second is more frames in VRAM at once. 10 s is what a 16 GB card is
# known to handle at 720p; VIDEO_MAX_SECONDS raises it (up to 20) for cards / resolutions that cope.
LTX_MAX_SECONDS = _env_seconds("VIDEO_MAX_SECONDS", 10.0, 5.0, 20.0)
# Longer requests are rendered as several clips, each starting on the last frame of the one before, and joined.
LONG_MAX_SECONDS = _env_seconds("VIDEO_LONG_MAX_SECONDS", 60.0, LTX_MAX_SECONDS, 180.0)
LONG_SEGMENT_SECONDS = _env_seconds("VIDEO_SEGMENT_SECONDS", 8.0, 3.0, LTX_MAX_SECONDS)
AUDIO_PAD_SECONDS = 15.0   # silence appended to audio inputs so a shot near the end never runs out of audio

LTX_NODES = {
    "t2v": {"file": "ltx_t2v.json", "prompt": "267:266", "enhance": "267:330", "w": "267:257", "h": "267:258",
            "fps": "267:260", "secs": "267:225", "latent": "267:228", "alatent": "267:214", "seed": "267:237",
            "neg": "267:247", "save": "75"},
    "i2v": {"file": "ltx_i2v.json", "prompt": "320:319", "enhance": "320:328", "w": "320:312", "h": "320:299",
            "fps": "320:300", "secs": "320:301", "latent": "320:295", "alatent": "320:305", "seed": "320:277",
            "neg": "320:313", "save": "75", "image": "269"},
    "ia2v": {"file": "ltx_ia2v.json", "prompt": "340:319", "enhance": "340:349", "w": "340:330", "h": "340:324",
             "fps": "340:323", "secs": "340:331", "latent": "340:302", "seed": "340:286", "neg": "340:314",
             "save": "341", "image": "269", "audio": "276", "trim": "340:332"},
}

MODEL_LICENSES = {
    "ACE-Step": "Apache-2.0", "Stable Audio": "Stability AI Community License (free under $1M annual revenue)",
    "FLUX 3 Klein": "FLUX 3 Klein license (commercial use allowed under $5M annual revenue)",
    "Krea 2": "Krea 2 license (commercial use allowed under $1M annual revenue)",
    "LTX-2.3": "LTX-2 Community License (commercial use allowed under $10M annual revenue)",
    "LTX-2.5": "LTX-2 Community License (commercial use allowed under $10M annual revenue)",
    "SeedVR2": "Apache-2.0", "BiRefNet": "MIT", "FILM": "Apache-2.0", "ffmpeg": "n/a",
    "SoulX-Singer": "Apache-2.0 (model); the song you upload keeps its own copyright",
    "Mel-Band RoFormer": "MIT (separation models: becruily karaoke, anvuew dereverb)",
}


def load_workflow(name: str) -> dict:
    path = WORKFLOW_DIR / name
    if not path.is_file():
        raise RuntimeError(f"workflow file {path} is missing")
    graph = json.loads(path.read_text())
    for nid, ctype in EXPECTED_NODES[name].items():
        found = graph.get(nid, {}).get("class_type")
        if found != ctype:
            raise RuntimeError(f"{name}: node {nid} should be {ctype} but is {found}. Re-capture this workflow.")
    _fill_textgen(graph)
    return graph


# ComfyUI 0.42+ requires every sampling input of TextGenerate* when sampling_mode is "on";
# a workflow saved by an older ComfyUI may lack some and is then rejected ("Required input is missing").
TEXTGEN_SAMPLING = {"temperature": 0.7, "top_k": 64, "top_p": 0.95, "min_p": 0.05,
                    "repetition_penalty": 1.05, "presence_penalty": 0.0, "seed": 0}


def _fill_textgen(graph: dict) -> None:
    for node in graph.values():
        if not isinstance(node, dict) or not str(node.get("class_type", "")).startswith("TextGenerate"):
            continue
        inp = node.setdefault("inputs", {})
        if inp.get("sampling_mode") == "on":
            for k, v in TEXTGEN_SAMPLING.items():
                inp.setdefault(f"sampling_mode.{k}", v)


def _set_save(graph: dict, node: str, prefix: str) -> None:
    s = graph[node]["inputs"]
    s["filename_prefix"] = prefix
    s["format"] = "flac"
    s.pop("format.quality", None)


# the key's root is matched in capitals only ("a major hit" is not A major); only what generate_music reads back is
# taken out of the caption (5.45.2: "D sharp minor" and "7/8" were removed but never reached the metadata)
_KEY_RE = (r"\b([A-G])(#|b|\u266f|\u266d|(?i:\s+sharp|\s+flat))?\s*((?i:major|minor|maj|min))\b")
_ACE_META = [
    r"(?i)\b(?:at|around|about|~)?\s*\d{2,3}\s*(?:bpm|beats per minute)\b",
    r"\b(?:(?i:in)\s+(?:(?i:the)\s+)?)?(?:(?i:key\s+of)\s+)?" + _KEY_RE[2:] + r"(?:(?i:\s+key))?",
    r"(?i)\b(?:in\s+)?(?:time\s+signature\s+)?(?:2\s*/\s*4|3\s*/\s*4|4\s*/\s*4|6\s*/\s*8)(?:\s+time)?\b",
    r"(?i)\btempo\s*[:=]?\s*\d{2,3}\b",
]


def ace_caption(caption: str) -> str:
    """ACE-Step 1.5 reads BPM, key and time signature from their own inputs; the same facts left in the caption
    (tags) fight the planner and blur the style. Take them out of the text the model sees; the values were already
    read into the metadata by generate_music."""
    text = caption or ""
    for pat in _ACE_META:
        text = re.sub(pat, " ", text)
    text = re.sub(r"\s+([,.;])", r"\1", text)
    text = re.sub(r"([,;])\s*(?=[,;.]|$)", "", text)
    text = re.sub(r"^[\s,;.]+|[\s,;]+$", "", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text or caption


def build_ace(p: dict, prefix: str, names: dict) -> dict:
    g = load_workflow(ACE_FILE)
    t = g["94"]["inputs"]
    t["tags"] = ace_caption(p["caption"])
    t["lyrics"] = p["lyrics"]
    t["duration"] = float(p["duration"])          # must equal the latent length: the planner writes duration x 5 codes
    t["bpm"] = int(p["bpm"])                      # ComfyUI has no "auto": these always reach the planner
    t["keyscale"] = p["key"]
    t["timesignature"] = p["time_signature"]
    t["language"] = p["language"]
    t["temperature"] = float(p["temperature"])
    g["98"]["inputs"]["seconds"] = float(p["duration"])
    g["109"]["inputs"]["value"] = int(p["seed"])  # feeds both the planner seed and the DiT noise seed
    mode = ACE_QUALITY[p["quality"]]
    g["104"]["inputs"]["unet_name"] = mode["unet"]
    g["3"]["inputs"]["steps"] = mode["steps"]
    g["3"]["inputs"]["cfg"] = mode["cfg"]
    _set_save(g, "111", prefix)
    return g


def sa3_prompt_text(prompt: str, category: str, duration: float, bpm: Optional[int]) -> str:
    """Format a literal prompt the way Stable Audio 3 was trained: '... BPM: X. Length: N seconds.'"""
    text = re.sub(r"\s*\.?\s*(BPM:\s*\d+\.?\s*)?Length:\s*\d+\s*seconds\.?\s*$", "", prompt.strip(), flags=re.I).rstrip(" .")
    if bpm and category in ("Music", "Instrument") and not re.search(r"BPM:\s*\d+", text, re.I):
        text += f". BPM: {int(bpm)}"
    return f"{text}. Length: {max(1, round(duration))} seconds."


# 5.51: defaults that a live A/B can change without a new release (POST /api/prefs from the console or a script)
PREFS_ALLOWED = {
    "bgm_quality": ("standard", "high"),                  # generate_bgm: Stable Audio 3 Medium or Medium Base
    "segment_engine": ("wevisone", "sam3"),               # segment_image engine="auto"
    "d3d_version": ("1.0", "1.1"),                        # Direct3D-V3 built-in refiner: stage files
    "refiner_auto": ("direct3d", "direct3d_native"),      # generate_3d_model refiner="auto" with several views
    "refiner_single": ("direct3d_native", "hi3d"),        # 5.62.1: refiner="auto" for one picture (A/B 2026-12-21)
    "d3d_precision": ("int8", "bf16"),                    # 5.62.1: was read (5.62.0) but never allowed, so ignored
    "quality": ("best", "standard", "fast"),              # 5.52: how hard every tool works (quality.py)
}
_prefs_cache: dict = {"mtime": None, "data": {}}
_prefs_lock = threading.Lock()


def prefs() -> dict:
    f = STATE_DIR / "prefs.json"
    try:
        st = f.stat()
        mt = (st.st_mtime_ns, st.st_size)       # two saves inside one coarse mtime tick still read fresh
    except OSError:
        return {}
    if mt != _prefs_cache["mtime"]:
        try:
            data = json.loads(f.read_text())
            _prefs_cache.update(mtime=mt, data={k: v for k, v in (data or {}).items()
                                                 if k in PREFS_ALLOWED and v in PREFS_ALLOWED[k]})
        except (OSError, json.JSONDecodeError):
            _prefs_cache.update(mtime=mt, data={})
    return dict(_prefs_cache["data"])


def pref(key: str, default: str) -> str:
    return prefs().get(key, default)


def quality_for(asked: Optional[str] = None) -> str:
    """5.52: the quality level a new job runs at: the call's own choice, else the console setting, else best."""
    import quality as _q
    return _q.resolve_level(asked, pref("quality", _q.DEFAULT_LEVEL))


def set_prefs(changes: dict) -> dict:
    bad = [f"{k}={v}" for k, v in changes.items() if k not in PREFS_ALLOWED or v not in PREFS_ALLOWED[k]]
    if bad:
        raise ValueError("unknown setting or value: " + ", ".join(bad) + "; allowed: "
                         + "; ".join(f"{k}: {'/'.join(v)}" for k, v in PREFS_ALLOWED.items()))
    with _prefs_lock:                           # two saves at once must not lose one's change or race on the tmp file
        data = {**prefs(), **changes}
        f = STATE_DIR / "prefs.json"
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, f)
        _prefs_cache.update(mtime=None)
        return prefs()


_sa3_systems: dict = {}


def sa3_expander_text(prompt: str, category: str, duration: float) -> Optional[str]:
    """5.51: the text the official template builds for its prompt expander (StringReplace x3): the category's system
    prompt, the user's words and the target length. The captured graph had lost that chain, so the expander was fed
    the placeholder "x" and the sound followed whatever it made of that. None when the prompts file is missing."""
    if not _sa3_systems:
        try:
            _sa3_systems.update(json.loads((WORKFLOW_DIR / "stable_audio_3_prompts.json").read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            return None
    system = _sa3_systems.get(category)
    if not system:
        return None
    return f"{system}\n\nInput: {prompt}\nTarget audio length: {duration:g} seconds.\nOutput:"


def build_sa3(p: dict, prefix: str, names: dict) -> dict:
    g = load_workflow(SA3_FILE)
    duration = float(p["duration"])
    pad = float(p.get("tail_pad", 0))
    expand = bool(p["expand_prompt"])
    exp_text = sa3_expander_text(p["prompt"], p["category"], duration) if expand else None
    if expand and exp_text is None:
        expand = False                           # no system prompts: the literal prompt, never the placeholder
    if expand:
        g["52:28"]["inputs"]["prompt"] = exp_text
    # 52:36 feeds the latent length -> the real length
    g["52:36"]["inputs"]["value"] = duration
    g["52:31"]["inputs"]["value"] = p["prompt"] if expand else sa3_prompt_text(p["prompt"], p["category"], duration, p.get("bpm"))
    g["52:35"]["inputs"]["value"] = expand
    combo = g["52:43"]["inputs"]
    combo["choice"] = p["category"]
    combo["index"] = SA3_CATEGORIES.index(p["category"])
    g["52:25"]["inputs"]["ckpt_name"] = SA3_MODELS[p["model"]]
    if p["model"] in SA3_SAMPLING:
        g["52:3"]["inputs"]["steps"], g["52:3"]["inputs"]["cfg"] = SA3_SAMPLING[p["model"]]
    g["52:3"]["inputs"]["seed"] = int(p["seed"])
    g["52:28"]["inputs"]["sampling_mode.seed"] = int(p["seed"])
    # Official TrackType prefix (stable_audio_3/interface/reprompt.py), applied to the literal or expanded prompt
    track_prefix = SA3_TRACK_PREFIX.get(p["category"], "")
    if track_prefix:
        g["900"] = {"class_type": "StringConcatenate",
                    "inputs": {"string_a": track_prefix.rstrip(), "string_b": ["52:34", 0], "delimiter": " "}}
        g["52:6"]["inputs"]["text"] = ["900", 0]
    # Like the reference sampler: condition on the real length, generate a few seconds more, trim later
    if pad > 0:
        g["52:11"]["inputs"]["seconds"] = duration + pad
        g["901"] = {"class_type": "ConditioningStableAudio",
                    "inputs": {"positive": ["52:6", 0], "negative": ["52:7", 0],
                               "seconds_start": 0.0, "seconds_total": duration}}
        g["52:3"]["inputs"]["positive"] = ["901", 0]
        g["52:3"]["inputs"]["negative"] = ["901", 1]
    _set_save(g, "57", prefix)
    return g


# ---- image graphs

def _cutout(g: dict, image_link: list) -> list:
    """Append BiRefNet background removal to an image output; returns the RGBA image link."""
    g["950"] = {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": _birefnet_file()}}
    g["951"] = {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["950", 0], "image": image_link}}
    g["952"] = {"class_type": "InvertMask", "inputs": {"mask": ["951", 0]}}
    g["953"] = {"class_type": "JoinImageWithAlpha", "inputs": {"image": image_link, "alpha": ["952", 0]}}
    return ["953", 0]


def _save_image(g: dict, node: str, image_link: list, prefix: str, cutout: bool) -> None:
    if cutout:
        image_link = _cutout(g, image_link)
    g[node]["inputs"]["images"] = image_link
    g[node]["inputs"]["filename_prefix"] = prefix


# 5.51: the official Klein templates let the Qwen 3.5 upsampler write up to 3584 tokens with greedy decoding; an
# upsampled prompt is a few hundred tokens, and a run that never stops costs many minutes on a 16 GB card.
KLEIN_UPSAMPLE_TOKENS = int(os.environ.get("KLEIN_UPSAMPLE_TOKENS", "1024"))


def _cap_upsampler(g: dict, node: str) -> None:
    inp = g[node]["inputs"]
    inp["max_length"] = min(int(inp.get("max_length") or KLEIN_UPSAMPLE_TOKENS), KLEIN_UPSAMPLE_TOKENS)


def build_klein_t2i(p: dict, prefix: str, names: dict) -> dict:
    g = load_workflow("klein_t2i.json")
    g["18:17"]["inputs"]["value"] = p["prompt"]
    g["18:16"]["inputs"]["switch"] = bool(p["enhance"])          # true = Qwen 3.5 9B prompt upsampler
    _cap_upsampler(g, "18:11")
    if p["enhance"]:
        # 5.51: the official upsampler prompt reads an optional "TARGET CANVAS: W:H" first line to compose for the
        # shape (wide spreads sideways, tall stacks); nothing sent it. Only the upsampler sees it, never the model.
        g["975"] = {"class_type": "StringConcatenate",
                    "inputs": {"string_a": f"TARGET CANVAS: {p['aspect']}", "string_b": g["18:11"]["inputs"]["prompt"],
                               "delimiter": "\n"}}
        g["18:11"]["inputs"]["prompt"] = ["975", 0]
    g["19"]["inputs"]["aspect_ratio"] = ASPECTS[p["aspect"]]
    g["19"]["inputs"]["megapixels"] = float(p["megapixels"])
    g["19"]["inputs"]["multiple"] = 16
    g["18:7"]["inputs"]["seed"] = int(p["seed"])
    if p.get("seamless"):              # 5.51: ComfyUI 0.49's seamless tiling (attention and VAE wrap at the edges)
        g["970"] = {"class_type": "SeamlessTiling", "inputs": {"model": ["18:1", 0], "tile_x": True, "tile_y": True}}
        g["971"] = {"class_type": "SeamlessTilingVAE", "inputs": {"vae": ["18:3", 0], "tile_x": True, "tile_y": True}}
        g["18:7"]["inputs"]["model"] = ["970", 0]
        g["18:8"]["inputs"]["vae"] = ["971", 0]
    _save_image(g, "9", ["18:8", 0], prefix, p.get("cutout", False))
    return g


def build_klein_edit(p: dict, prefix: str, names: dict) -> dict:
    g = load_workflow("klein_edit.json")
    g["49"]["inputs"]["value"] = p["prompt"]
    g["51"]["inputs"]["switch"] = not p["enhance"]               # in this template false = upsampled prompt
    _cap_upsampler(g, "47")
    refs = [names[k] for k in sorted(names) if k.startswith("image")]
    g["11"]["inputs"]["image"] = refs[0]
    for i, ref in enumerate(refs[1:], start=1):
        nid = f"6{i}"
        g[nid] = {"class_type": "LoadImage", "inputs": {"image": ref}}
        g["17"]["inputs"][f"images.image{i}"] = [nid, 0]
        g["50"]["inputs"][f"images.image{i}"] = [nid, 0]
    g["17"]["inputs"]["resolution"] = "resize"
    g["17"]["inputs"]["resolution.megapixels"] = float(p["megapixels"])
    if p.get("aspect"):  # otherwise the output follows the first reference image
        g["70"] = {"class_type": "ResolutionSelector",
                   "inputs": {"aspect_ratio": ASPECTS[p["aspect"]], "megapixels": float(p["megapixels"]), "multiple": 16}}
        g["44"]["inputs"]["width"] = ["70", 0]
        g["44"]["inputs"]["height"] = ["70", 1]
        g["7"]["inputs"]["latent_image"] = ["44", 0]
    g["7"]["inputs"]["seed"] = int(p["seed"])
    _save_image(g, "9", ["8", 0], prefix, p.get("cutout", False))
    return g


def build_krea_t2i(p: dict, prefix: str, names: dict) -> dict:
    g = load_workflow("krea_t2i.json")
    g["30:19"]["inputs"]["value"] = p["prompt"]
    g["30:24"]["inputs"]["value"] = bool(p["enhance"])
    g["30:23"]["inputs"]["value"] = bool(p.get("sketch"))         # "darkbrush" LoRA + "muted minimalist sketch style"
    g["30:16"]["inputs"]["sampling_mode.seed"] = int(p["seed"])
    g["30:3"]["inputs"]["seed"] = int(p["seed"])
    g["49"]["inputs"]["aspect_ratio"] = ASPECTS[p["aspect"]]
    g["49"]["inputs"]["megapixels"] = float(p["megapixels"])
    g["49"]["inputs"]["multiple"] = 16
    _save_image(g, "29", ["30:8", 0], prefix, p.get("cutout", False))
    return g


def build_krea_style(p: dict, prefix: str, names: dict) -> dict:
    g = load_workflow("krea_style.json")
    g["69"]["inputs"]["image"] = names["style"]
    g["30:19"]["inputs"]["value"] = p["prompt"]
    g["30:24"]["inputs"]["value"] = bool(p["enhance"])
    g["30:15"]["inputs"]["strength_model"] = float(p["style_strength"])
    g["30:16"]["inputs"]["sampling_mode.seed"] = int(p["seed"])
    g["30:63"]["inputs"]["noise_seed"] = int(p["seed"])
    g["71"]["inputs"]["aspect_ratio"] = ASPECTS[p["aspect"]]
    g["71"]["inputs"]["megapixels"] = float(p["megapixels"])
    g["71"]["inputs"]["multiple"] = 16
    _save_image(g, "29", ["30:62", 0], prefix, p.get("cutout", False))
    return g


def _birefnet_file() -> str:
    """BiRefNet v2 when it is installed and ComfyUI is 0.48+ (engines26), BiRefNet v1 otherwise."""
    try:
        return engines26.birefnet_file() if engines26 else "birefnet.safetensors"
    except Exception:  # noqa: BLE001
        return "birefnet.safetensors"


def _need_comfy(key: str, what: str) -> None:
    """Refuse an engine the running ComfyUI is too old for (engines26.MIN_COMFY), before anything is queued."""
    need = (getattr(engines26, "MIN_COMFY", {}) if engines26 else {}).get(key)
    if engines26 is None:
        raise ValueError(f"{what} is not available in this build")
    if need and not install_check_off() and not engines26.comfy_at_least(need):
        raise ValueError(f"{what} needs ComfyUI {'.'.join(map(str, need))} or newer on the media server; tell the "
                         "user to update ComfyUI (docs/COMFYUI_UPGRADE_0482.md), or use another model. Nothing was queued.")


def build_birefnet(p: dict, prefix: str, names: dict) -> dict:
    g = load_workflow("birefnet.json")
    g["17"]["inputs"]["image"] = names["image"]
    for node in g.values():
        if node.get("class_type") == "LoadBackgroundRemovalModel":
            node["inputs"]["bg_removal_name"] = _birefnet_file()
    g["9"]["inputs"]["filename_prefix"] = prefix
    return g


def build_seedvr2(p: dict, prefix: str, names: dict) -> dict:
    g = load_workflow("seedvr2.json")
    g["1"]["inputs"]["image"] = names["image"]
    g["66:57"]["inputs"]["resize_type.multiplier"] = float(p["scale"])
    g["66:52"]["inputs"]["unet_name"] = SEEDVR2_MODELS[p["model"]]
    g["66:54"]["inputs"]["seed"] = int(p["seed"])
    g["9"]["inputs"]["filename_prefix"] = prefix
    return g


def build_film(p: dict, prefix: str, names: dict) -> dict:
    g = load_workflow("film.json")
    g["4"]["inputs"]["file"] = names["video"]
    g["16:9"]["inputs"]["value"] = int(p["multiplier"])
    g["7"]["inputs"]["filename_prefix"] = prefix
    return g


def ltx_frames(seconds: float, fps: int) -> tuple[int, int]:
    """(frames wanted, frames generated). LTX latents hold 8n+1 frames, so generate the next size up and trim later."""
    wanted = max(9, round(seconds * fps))
    return wanted, 8 * math.ceil((wanted - 1) / 8) + 1


def ltx25_installed() -> bool:
    return (WORKFLOW_DIR / LTX25_FILE).is_file()


def video_engine(p: dict) -> str:
    """'ltx2.5' or 'ltx2.3' for a set of LTX params (mode t2v / i2v / ia2v, optional engine)."""
    if p.get("mode") == "ia2v":
        return "ltx2.3"
    if p.get("ltx_model"):                       # an LTX-2.5 fine-tune picked by file name (private.py)
        return "ltx2.5"
    want = (p.get("engine") or VIDEO_ENGINE or "auto").lower()
    if want in ("ltx2.5", "ltx-2.5", "2.5"):
        return "ltx2.5"
    if want in ("ltx2.3", "ltx-2.3", "2.3"):
        return "ltx2.3"
    return "ltx2.5" if ltx25_installed() else "ltx2.3"


def _ltx25_blank(client: httpx.Client) -> str:
    """Upload (once per container start) the small black picture LTX-2.5's text-to-video path loads and ignores."""
    if not _ltx25_blank_name.get("v"):
        f = UPLOAD_DIR / LTX25_BLANK
        if not f.is_file():
            _ffmpeg("-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=64x64", "-frames:v", "1", str(f))
        _ltx25_blank_name["v"] = _comfy_upload(client, str(f), LTX25_BLANK)
    return _ltx25_blank_name["v"]


_ltx25_blank_name: dict = {}


def build_ltx25(p: dict, prefix: str, names: dict) -> dict:
    """LTX-2.5 distilled (int8): 8 steps at half size, x2 latent upscale, 3 refine steps; picture and sound."""
    if p.get("dfr") and engines29 is not None and (names.get("image") or names.get("blank")):
        return engines29.build_ltx25_dfr(p, prefix, names)
    g = load_workflow(LTX25_FILE)
    fps = int(p["fps"])
    _, frames = ltx_frames(p["duration"], fps)
    w, h = VIDEO_SIZES[p["resolution"]]
    seed = int(p["seed"])
    g["398:364"]["inputs"]["text"] = p["prompt"]
    g["398:373"]["inputs"]["text"] = p.get("negative") or LTX_NEGATIVE
    g["398:372"]["inputs"]["value"] = w
    g["398:360"]["inputs"]["value"] = h
    g["398:361"]["inputs"]["value"] = fps
    g["398:362"]["inputs"]["value"] = max(1, round(p["duration"]))
    g["398:378"]["inputs"]["expression"] = str(frames)          # exact 8n+1 frame count (video and audio latents)
    g["398:339"]["inputs"]["noise_seed"] = seed
    g["398:338"]["inputs"]["noise_seed"] = (seed + 1) % (2 ** 63)
    image = names.get("image") or names.get("blank")
    if not image:
        raise RuntimeError("LTX-2.5 needs an image or the blank placeholder")
    g["395"]["inputs"]["image"] = image
    g["398:363"]["inputs"]["value"] = not names.get("image")    # True = text to video (image bypassed)
    g["75"]["inputs"]["filename_prefix"] = prefix
    if p.get("ltx_model"):                       # a fine-tune of the same architecture: same graph, other weights
        unet = g["398:384"]
        unet["inputs"]["unet_name"] = p["ltx_model"]
        if p["ltx_model"].lower().endswith(".gguf"):
            g["398:384"] = {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": p["ltx_model"]}}
    if p.get("ltx_text_encoder"):
        g["398:387"]["inputs"]["clip_name"] = p["ltx_text_encoder"]
        if p["ltx_text_encoder"].lower().endswith(".gguf"):
            g["398:387"] = {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": p["ltx_text_encoder"], "type": "ltxv"}}
    if p.get("ltx_cfg"):                         # first pass only; the 3 refine steps stay at 1
        g["398:388"]["inputs"]["video_cfg"] = float(p["ltx_cfg"])
        g["398:388"]["inputs"]["audio_cfg"] = float(p["ltx_cfg"])
    return g


def ltx_family(graph: dict) -> Optional[str]:
    """Which big LTX model family a graph loads (switching families means unloading the other, ~30 GB of RAM)."""
    found = None
    for node in graph.values():
        if node.get("class_type") in ("UNETLoader", "UnetLoaderGGUF"):
            name = str((node.get("inputs") or {}).get("unet_name") or "")
            if "ltx" in name.lower() and not name.startswith(("ltx-2.5", "ltx-2.3")):
                return "ltx:" + name                 # a fine-tune: its own 20 GB of weights
        for v in (node.get("inputs") or {}).values():
            if isinstance(v, str) and v.startswith("ltx-2.5"):
                found = found or "ltx2.5"
            if isinstance(v, str) and v.startswith("ltx-2.3"):
                found = found or "ltx2.3"
    return found


_ltx_loaded: dict = {"family": None}


def build_ltx(p: dict, prefix: str, names: dict) -> dict:
    if video_engine(p) == "ltx2.5":
        return build_ltx25(p, prefix, names)
    n = LTX_NODES[p["mode"]]
    g = load_workflow(n["file"])
    fps = int(p["fps"])
    _, frames = ltx_frames(p["duration"], fps)
    w, h = VIDEO_SIZES[p["resolution"]]
    g[n["prompt"]]["inputs"]["value"] = p["prompt"]
    g[n["enhance"]]["inputs"]["value"] = bool(p["enhance"])   # Gemma 3 12B prompt enhancer
    g[n["w"]]["inputs"]["value"] = w
    g[n["h"]]["inputs"]["value"] = h
    g[n["fps"]]["inputs"]["value"] = fps
    g[n["seed"]]["inputs"]["noise_seed"] = int(p["seed"])
    g[n["neg"]]["inputs"]["text"] = p.get("negative") or LTX_NEGATIVE
    g[n["latent"]]["inputs"]["length"] = frames                 # exact 8n+1 frame count instead of seconds*fps+1
    if "alatent" in n:
        g[n["secs"]]["inputs"]["value"] = max(1, round(p["duration"]))
        g[n["alatent"]]["inputs"]["frames_number"] = frames
    if "image" in n:
        g[n["image"]]["inputs"]["image"] = names["image"]
    if "audio" in n:
        g[n["audio"]]["inputs"]["audio"] = names["audio"]
        g[n["secs"]]["inputs"]["value"] = round((frames - 1) / fps, 4)   # audio length that matches the frames
        g[n["trim"]]["inputs"]["start_index"] = float(p.get("audio_start", 0.0))
    g[n["save"]]["inputs"]["filename_prefix"] = prefix
    return g


BUILDERS = {
    "ace": build_ace, "sa3": build_sa3, "klein_t2i": build_klein_t2i, "klein_edit": build_klein_edit,
    "krea_t2i": build_krea_t2i, "krea_style": build_krea_style, "birefnet": build_birefnet,
    "seedvr2": build_seedvr2, "film": build_film, "ltx": build_ltx,
}
AUDIO_KINDS = ("music", "bgm", "sfx")
FINISHERS: dict = {}             # job kind -> function(jid, history entry) for kinds added by modules (mesh3d: model3d)
RUN_TIMEOUTS: dict = {}          # workflow -> seconds one ComfyUI run may take at least (JOB_TIMEOUT when that is longer)
HEALTH_EXTRA: list = []          # functions(info) that add lines to /health (run in a worker thread)
PROMPT_REWRITERS: dict = {}      # workflow name -> function(prompt, start picture path or None) -> prompt (other video engines)

# ---------------------------------------------------------------- job store
_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_queue: "queue.Queue[str]" = queue.Queue()
# CPU-only work (editing, captions, graphics: studio.py) runs in its own lane beside the GPU queue, so a caption job
# never waits behind a two-hour music video
LIGHT_WORKFLOWS: set[str] = set()
_light_queue: "queue.Queue[str]" = queue.Queue()
# long CPU jobs (a 90-minute playthrough review) get a lane of their own, so they don't hold up captions, edits and the
# finishing step of GPU jobs in the light lane
LONG_WORKFLOWS: set[str] = set()
_long_queue: "queue.Queue[str]" = queue.Queue()


def _lane(workflow: str) -> str:
    return "long" if workflow in LONG_WORKFLOWS else "light" if workflow in LIGHT_WORKFLOWS else "gpu"


def _lane_queue(workflow: str) -> "queue.Queue[str]":
    return {"long": _long_queue, "light": _light_queue}.get(_lane(workflow), _queue)
CLIENT_ID = uuid.uuid4().hex


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _job_file(jid: str) -> Path:
    return STATE_DIR / "jobs" / f"{jid}.json"


def _save(job: dict) -> None:
    job["updated"] = now()
    path = _job_file(job["id"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, indent=1))
    tmp.replace(path)


def _wants_finish(job: dict) -> bool:
    try:
        return bool(finisher.wants(job))
    except Exception:  # noqa: BLE001          a broken brand kit or project must never stop a job from finishing
        log.exception("finish check failed for job %s", job.get("id"))
        return False


JOB_END_HOOKS: list = []          # functions(job) called once when a top-level job ends (done / failed / cancelled)


# 5.63.0: a private library keeps a picture or clip only when it passed the age check, whatever made it. Until now
# only the main file of a single picture or clip job was checked (5.61): the best level's alternates, the 2x copy,
# the steps of a pipeline and every long (joined) video went into the library unseen. The check is made in one place,
# when a job of a private library is recorded as done, on every picture and clip the job lists. It fails closed: a
# file that fails, or that cannot be checked (no vision model, the check itself failing), is deleted.
AGE_PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif", ".tif", ".tiff"}
AGE_CLIPS = {".mp4", ".webm", ".mov", ".m4v", ".mkv", ".avi", ".gif"}
AGE_REFUSED = ("the result was not kept: the age check said someone in it may look under 18, or it could not tell "
               "(or could not run). Describe everyone clearly as an adult.")
_age_passed: dict = {}            # SHA-1 of files that passed, so an unchanged file or a copy is not asked about twice


def _age_digest(path: Path) -> Optional[str]:
    try:
        import hashlib
        h = hashlib.sha1()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def age_mark_ok(path) -> None:
    """Record a file as passed without asking again: only for a file put together from pictures that passed (the
    private pipeline's sheet of its candidates)."""
    key = _age_digest(Path(path))
    if key:
        _age_passed[key] = True


def age_check_file(path: Path) -> bool:
    """May this file stay in a private library? True for anything that is not a picture or a clip, and for a picture
    or clip the vision model passed. A clip is looked at on 3 frames, and on more the longer it is (12 at most)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in AGE_PICTURES and ext not in AGE_CLIPS:
        return True
    key = _age_digest(path)
    if key and key in _age_passed:
        return True
    mod = sys.modules.get("private")
    try:
        if mod is None or key is None:
            bad = True
        elif ext in AGE_CLIPS:
            seconds = float(_probe(path).get("duration") or 0)
            bad = bool(mod.video_minor(path, frames=max(3, min(12, int(seconds // 5) + 1))))
        else:
            bad = bool(mod.picture_minor(path))
    except Exception as exc:  # noqa: BLE001
        log.warning("age check of a private library's file failed (%s); the file is not kept", exc)
        bad = True
    if not bad:
        _age_passed[key] = True
        if len(_age_passed) > 4000:
            _age_passed.pop(next(iter(_age_passed)))
    return not bad


def _private_gate(jid: str, fields: dict) -> dict:
    """The fields for _update(status="done") after the age check of a private library's job (see above). A picture
    or clip that does not pass is deleted and left out of the job's files, with a note on the job. When that is the
    job's main picture or clip (files "png" or "mp4"), or nothing is left, the job fails instead and everything it
    saved is deleted. Runs outside the job lock: it asks the vision model."""
    with _lock:
        job = _jobs.get(jid)
        if job is None:
            return fields
        library = job.get("library")
        files = json.loads(json.dumps(fields.get("files", job.get("files")) or {}))
        notes = list(fields.get("notes", job.get("notes")) or [])
    if not files or not is_private(library):
        return fields
    paths: list = []                   # every local file of the job, for the case that it fails
    dropped: list = []
    main_gone = False

    def keep(obj, top_key=None):
        nonlocal main_gone
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                got = keep(v, k if top_key is None and obj is files else None)
                if got is not None:
                    out[k] = got
            return out
        if isinstance(obj, list):
            return [g for g in (keep(v) for v in obj) if g is not None]
        if isinstance(obj, str) and "/files/" in obj and len(obj) < 1000:
            path = _url_to_path(obj)
            if path is None or not path.is_file() or not is_private(_path_library(path)):
                return obj
            paths.append(path)
            if age_check_file(path):
                return obj
            path.unlink(missing_ok=True)
            dropped.append(path.name)
            main_gone = main_gone or top_key in ("png", "mp4")
            return None
        return obj

    kept = keep(files)
    if not dropped:
        return fields
    log.warning("job %s: %d file(s) not kept after the age check", jid, len(dropped))
    names = ", ".join(dropped[:8]) + (f" and {len(dropped) - 8} more" if len(dropped) > 8 else "")
    if main_gone or not kept:
        for path in paths:             # nothing of a refused job stays: its other files, sidecars, unmoved takes
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)
        shutil.rmtree(OUTPUT_ROOT / COMFY_OUTPUT_SUBDIR / "mcp" / jid, ignore_errors=True)
        out = {k: v for k, v in fields.items() if k not in ("status", "files", "progress", "error", "notes")}
        out.update(status="failed", finished=fields.get("finished") or now(), files={}, progress=None,
                   error=AGE_REFUSED, age_gate="failed",
                   notes=notes + [f"Not kept after the age check: {names}. The job's other files were deleted too."])
        return out
    return dict(fields, files=kept, age_gate="dropped", notes=notes + [
        f"Not kept: {names}. The age check said someone in it may look under 18, or it could not tell (or could not "
        "run); the job's other files passed."])


def _update(jid: str, **fields) -> dict:
    hand_off = False
    ended = False
    if fields.get("status") == "done":
        fields = _private_gate(jid, fields)        # 5.63.0: outside the lock (it asks the vision model)
    with _lock:
        job = _jobs.get(jid)
        if job is None:
            # 5.63.0: the record was deleted under a thread that is still in a step (a cancelled job whose library
            # was deleted with its files). It was a KeyError, recorded as the failure of a job that no longer
            # exists; now the thread stops at this step like a cancelled job, and writes nothing more.
            log.info("job %s: its record is gone (deleted while a step was still running); stopping", jid)
            raise JobCancelled()
        before = job.get("status")
        if fields.get("status") in ("running", "done", "failed") and SERVER_VERSION not in str(job.get("version") or ""):
            # the Media_Gen version a job ran on, for every result (brief MG-13); a job queued before an update and
            # run after it says both
            fields = dict(fields, version=(f"{job['version']}, run on {SERVER_VERSION}" if job.get("version")
                                           else SERVER_VERSION))
        if before == "cancelled" and fields.get("status") in ("running", "done", "failed"):
            # a cancelled job stays cancelled: its own thread may still be finishing a step (5.38.2: a build cancelled
            # during its rebuild went back to "running" and painted the model, holding the queue for five minutes)
            fields = {k: v for k, v in fields.items() if k not in ("status", "progress", "finished", "started")}
        if before in ("done", "failed") and fields.get("status") == "cancelled":
            # a cancel that raced the job's end: it finished (or failed) first, keep that (5.45.2)
            fields = {k: v for k, v in fields.items() if k not in ("status", "finished")}
        if (fields.get("status") == "done" and finisher is not None and not job.get("parent")
                and "finish" not in fields and job.get("finish") != "done" and _wants_finish({**job, **fields})):
            # finishing (brand kit, quality checks) runs on the CPU lane; the job is done after that
            fields = dict(fields, status="running", phase="finish", finish="pending",
                          progress="finishing: brand kit and quality checks")
            hand_off = True
        job.update(fields)
        if "progress" in fields and "step_progress" not in fields:
            job.pop("step_progress", None)         # the job's own new step replaces a step's detail
        par = _jobs.get(job.get("parent") or "")
        if par is not None and par.get("status") == "running" and ("progress" in fields or "status" in fields):
            # 5.51: a pipeline shows what its running step is doing ("rendering window 2 of 5"), not only its
            # own label; kept in memory only (it changes every few seconds)
            detail = job.get("progress") if job.get("status") == "running" else None
            if detail:
                par["step_progress"] = str(detail)[:200]
            else:
                par.pop("step_progress", None)
        _save(job)
        out = json.loads(json.dumps(job))
        ended = (job.get("status") in ("done", "failed", "cancelled") and before != job.get("status")
                 and not job.get("parent"))
    if hand_off:
        _light_queue.put(jid)
    if ended:
        for hook in JOB_END_HOOKS:
            try:
                hook(out)
            except Exception:  # noqa: BLE001        a notice must never break a job
                log.exception("job end hook failed for %s", jid)
    return out


def _get(jid: str) -> Optional[dict]:
    with _lock:
        job = _jobs.get(jid)
        return json.loads(json.dumps(job)) if job else None


def _note(jid: str, text: str) -> None:
    """5.63.0: a plain line on the job (the console and media_check_job show a job's notes), for a step that failed
    and left a weaker result while the job went on. These were log lines only, and the job looked fine."""
    notes = list((_get(jid) or {}).get("notes") or [])
    if text not in notes:
        _update(jid, notes=notes + [text])


RESUMES_MOST = 5


def load_state() -> None:
    (STATE_DIR / "jobs").mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for path in (STATE_DIR / "jobs").glob("*.json"):
        try:
            job = json.loads(path.read_text())
            _jobs[job["id"]] = job
        except Exception:  # noqa: BLE001
            log.warning("skipping unreadable job file %s", path)
    try:
        _find_removed_private()
    except OSError as exc:
        log.warning("could not look for private libraries removed earlier: %s", exc)
    pending = [j for j in _jobs.values() if j["status"] in ("queued", "running")]
    pending.sort(key=lambda j: (j["status"] != "running", j["created"], j.get("seq", 0)))
    resumed = []
    for job in pending:
        if job.get("parent"):                    # a step of a pipeline job: its parent runs it again when it resumes
            parent = _jobs.get(job["parent"])
            if not parent or parent["status"] not in ("queued", "running"):
                job.update(status="cancelled", finished=now(), error="its pipeline job is no longer running")
                _save(job)
            continue
        if job["status"] == "running":
            job["resumed"] = True                # its run time spans a restart: not used for timing estimates
            job["resumes"] = int(job.get("resumes") or 0) + 1
            if job["resumes"] > RESUMES_MOST:    # 5.74.0: a job that takes the server down was started again for ever
                job.update(status="failed", finished=now(), error=f"the server stopped {job['resumes']} times while this job ran, so "
                           "it was not started again by itself. Retry starts it once more")
                _save(job)
                continue
            _save(job)
        (_light_queue if job.get("phase") == "finish" else _lane_queue(job.get("workflow", ""))).put(job["id"])
        resumed.append(job)
    pending = resumed
    log.info("loaded %d jobs, %d to resume", len(_jobs), len(pending))


def _active_count() -> int:
    """Jobs waiting or running, as the queue limit counts them. 5.51: a pipeline's own steps (they have a parent) are
    not counted: one short film's 30 steps used to fill the 20-job queue for everyone else."""
    with _lock:
        return sum(1 for j in _jobs.values() if j["status"] in ("queued", "running") and not j.get("parent"))


def _position(jid: str) -> int:
    """Place in this job's own lane (GPU queue or the light CPU lane)."""
    with _lock:
        me = _jobs[jid]
        key = (me["created"], me.get("seq", 0))     # seq breaks ties between jobs queued in the same second
        lane = _lane(me.get("workflow", ""))
        return 1 + sum(
            1 for j in _jobs.values()
            if j["status"] in ("queued", "running") and (j["created"], j.get("seq", 0)) < key
            and _lane(j.get("workflow", "")) == lane
        )

# ---------------------------------------------------------------- helpers


def slug(text: str, default: str = "audio") -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:40].strip("_") or default


def _check_duration(kind: str, seconds: float) -> float:
    lo, hi = LIMITS[kind]
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        raise ValueError("duration_seconds must be a number")
    if not lo <= seconds <= hi:
        raise ValueError(f"duration_seconds must be between {lo:g} and {hi:g} for this tool (got {seconds:g}). Tell the user; don't use "
                         "another tool to get around the limit unless they ask.")
    return round(seconds, 2)


def _check_text(name: str, value: str, max_len: int, required: bool = True) -> str:
    # a list where text is expected is joined (round 17: create_comic failed with "'list' object has no attribute
    # 'strip'"); anything else that isn't text is refused with the parameter's name
    if isinstance(value, (list, tuple)):
        if not all(isinstance(x, (str, int, float)) for x in value):
            raise ValueError(f"{name} must be text (got a list holding {type(next(x for x in value if not isinstance(x, (str, int, float)))).__name__})")
        value = ", ".join(str(x).strip() for x in value if str(x).strip())
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    elif value is not None and not isinstance(value, str):
        raise ValueError(f"{name} must be text (got {type(value).__name__})")
    value = (value or "").strip()
    if required and not value:
        raise ValueError(f"{name} must not be empty")
    if len(value) > max_len:
        raise ValueError(f"{name} is too long ({len(value)} characters, max {max_len})")
    return value


# ---------------------------------------------------------------- libraries
# Each library is a separate output folder + voice set. Its type sets the licence rule:
#   commercial - with COMMERCIAL_LIMITS=on, only models whose licence allows commercial use (Breeze, LeVo, UltraTex
#                and animate_3d_from_video are refused); off (the default), every model, with a licence note on the job
#   personal   - every model
#   private    - every model, plus the console-only private tools (private.py). Never listed or reachable over MCP,
#                left out of the console's lists unless it is the selected library, optional PIN (state/secrets)
_LIBS_LOCK = threading.Lock()
_DEFAULT_LIBS = [
    {"name": "game", "type": "commercial", "description": "Animal Uprising game assets", "protected": True},
    {"name": "personal", "type": "personal", "description": "Everything else", "protected": True},
]


def _libs_file() -> Path:
    return STATE_DIR / "libraries.json"


def libraries() -> list[dict]:
    try:
        data = json.loads(_libs_file().read_text())
        libs = [l for l in data if isinstance(l, dict) and l.get("name")]
    except (OSError, json.JSONDecodeError):
        libs = []
    names = {l["name"] for l in libs}
    for d in _DEFAULT_LIBS:                       # the built-in two always exist
        if d["name"] not in names:
            libs.insert(0 if d["name"] == "game" else 1, dict(d))
    for l in libs:
        l["type"] = l.get("type") if l.get("type") in LIB_TYPES else "personal"
        l["protected"] = l["name"] in LIBRARIES
    return libs


LIB_TYPES = ("commercial", "personal", "household", "private")   # household: like personal (every model), its own shelf
# True while a call may see and use private libraries: console requests (unlocked when a PIN is set) and the
# workers running a private library's job. MCP calls never set it.
PRIVATE_OK: "contextvars.ContextVar[bool]" = contextvars.ContextVar("mg_private_ok", default=False)


def is_private(library: Optional[str]) -> bool:
    info = library_info(library) if library else None
    return info["type"] == "private" if info else bool(library) and library in _removed_private()


def private_names(removed: bool = True) -> set:
    """The names that are to be kept from who may not see private libraries. 5.74.0: also those of private libraries
    that were removed while files, job records or trash of theirs stayed; removed=False leaves these out."""
    return {l["name"] for l in libraries() if l["type"] == "private"} | (_removed_private() if removed else set())


# 5.74.0: a private library that is removed with its files kept stays private. The names are kept in a file.
def _removed_file() -> Path:
    return STATE_DIR / "private_removed.json"


def _removed_private() -> set:
    try:
        return {str(n) for n in json.loads(_removed_file().read_text())}
    except FileNotFoundError:
        return set()
    except (OSError, ValueError, TypeError) as exc:
        log.warning("%s can't be read: %s", _removed_file().name, exc)
        return set()


def _set_removed(names: set) -> None:
    tmp = _removed_file().with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(sorted(names), f)
    tmp.replace(_removed_file())


def _find_removed_private() -> None:
    """Private libraries removed by versions before 5.74.0: known by what such a library leaves behind."""
    live = {l["name"] for l in libraries()}
    found = {d.name for d in (STATE_DIR / "private").glob("*") if d.is_dir() and re.fullmatch(r"[a-z][a-z0-9_-]{1,23}", d.name)}
    found |= {d.name[len("private_"):] for d in (STATE_DIR / "thumbs").glob("private_*") if d.is_dir()}
    found |= {str(j.get("library")) for j in _jobs.values() if j.get("library") and str(j.get("tool") or "") in PRIVATE_JOB_TOOLS}
    new = found - live - _removed_private()
    if new:
        _set_removed(_removed_private() | new)
        log.info("%d private librar%s removed earlier stay private", len(new), "ies" if len(new) != 1 else "y")


PRIVATE_JOB_TOOLS = {"private_image", "private_video", "create_private_image", "create_private_video"}


# set by the console for a browser that hasn't entered the PIN: private libraries stay shut whatever else is allowed
PRIVATE_LOCKED: "contextvars.ContextVar[bool]" = contextvars.ContextVar("mg_private_locked", default=False)


def private_chat() -> bool:
    """Has the user switched chat (MCP) access to private libraries on? (Private page; off by default.)"""
    mod = sys.modules.get("private")
    try:
        return bool(mod and mod.S is not None and mod.chat_on())
    except Exception:  # noqa: BLE001
        return False


def private_open() -> bool:
    """May this call see and use private libraries?"""
    return not PRIVATE_LOCKED.get() and (PRIVATE_OK.get() or private_chat())


def _hidden(library: Optional[str]) -> bool:
    """Is this library out of bounds for the current call?"""
    return not private_open() and is_private(library)


def library_names(kind: Optional[str] = None) -> list[str]:
    return [l["name"] for l in libraries() if kind is None or l["type"] == kind]


def library_info(name: str) -> Optional[dict]:
    return next((l for l in libraries() if l["name"] == name), None)


def is_commercial(library: str) -> bool:
    info = library_info(library)
    return bool(info) and info["type"] == "commercial"


# Licence limits on commercial libraries (game). Off by default: the game is a personal / in-house project that makes no
# money, so every model is allowed everywhere and the better (non-commercial) models are used. COMMERCIAL_LIMITS=on
# brings the old refusals back (Breeze, LeVo, UltraTex, animate_3d_from_video refused in commercial libraries).
COMMERCIAL_LIMITS = os.environ.get("COMMERCIAL_LIMITS", "off").strip().lower() in ("1", "on", "true", "yes")


def nc_note(library: str, model: str) -> Optional[str]:
    """A note for files made with non-commercial weights in a commercial library while the limits are off, so the
    assets can be found and replaced if the project ever earns money."""
    if is_commercial(library) and not COMMERCIAL_LIMITS:
        return (f"made with {model}, whose weights are licensed for non-commercial use: fine for a personal or "
                "in-house project that makes no money; replace it before the game is sold or monetised")
    return None


def _write_libs(libs: list[dict]) -> None:
    tmp = _libs_file().with_suffix(".tmp")
    tmp.write_text(json.dumps([{k: v for k, v in l.items() if k != "protected"} for l in libs], indent=1))
    tmp.replace(_libs_file())
    try:
        import mcp_compat
        mcp_compat.set_libraries(sys.modules[__name__])
        if sys.modules.get("private") is not None:
            sys.modules["private"].refresh_listing()
    except Exception as exc:  # noqa: BLE001
        log.warning("could not refresh the library list in the tool schemas: %s", exc)


def create_library(name: str, kind: str, description: str = "") -> dict:
    name = (name or "").strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9_-]{1,23}", name):
        raise ValueError("library names are 2-24 characters: lower-case letters, digits, - and _, starting with a letter")
    if name in LIB_RESERVED:
        raise ValueError(f"'{name}' is reserved; pick another name")
    if kind not in LIB_TYPES:
        raise ValueError('type must be "commercial" (only commercially licensed models), "personal" (all models), '
                         '"household" (all models, a shelf for the family) or "private" (all models, console only)')
    with _LIBS_LOCK:
        libs = libraries()
        if any(l["name"] == name for l in libs):
            raise ValueError(f"a library named '{name}' already exists")
        if len(libs) >= 24:
            raise ValueError("at most 24 libraries")
        gone = _removed_private()
        if name in gone:
            # the PIN for private libraries is asked by the console before it may be brought back
            if kind != "private" or PRIVATE_LOCKED.get():
                raise ValueError(f"'{name}' is reserved; pick another name")
        rec = {"name": name, "type": kind, "description": (description or "").strip()[:200], "created": now()}
        libs.append(rec)
        _write_libs(libs)
        if name in gone:
            _set_removed(gone - {name})
    (OUTPUT_ROOT / name).mkdir(parents=True, exist_ok=True)
    (VOICE_DIR / name).mkdir(parents=True, exist_ok=True)
    return rec


def update_library(name: str, description: Optional[str] = None, kind: Optional[str] = None) -> dict:
    with _LIBS_LOCK:
        libs = libraries()
        rec = next((l for l in libs if l["name"] == name), None)
        if not rec:
            raise ValueError(f"no library named '{name}'")
        if kind is not None:
            if kind not in LIB_TYPES:
                raise ValueError('type must be "commercial", "personal", "household" or "private"')
            if rec["protected"] and kind != rec["type"]:
                raise ValueError(f"the type of the built-in '{name}' library can't be changed")
            if kind != rec["type"] and "private" in (kind, rec["type"]):
                raise ValueError("a library can't be changed to or from private; make a new library instead")
            rec["type"] = kind
        if description is not None:
            rec["description"] = description.strip()[:200]
        _write_libs(libs)
        return rec


def delete_library(name: str, delete_files: bool = False) -> dict:
    """Remove a library from the list. Its files and voices stay on disk unless delete_files (then they are deleted,
    and so are its job records)."""
    with _LIBS_LOCK:
        libs = libraries()
        rec = next((l for l in libs if l["name"] == name), None)
        if not rec:
            raise ValueError(f"no library named '{name}'")
        if rec["protected"]:
            raise ValueError(f"the built-in '{name}' library can't be deleted")
        # 5.63.0: also the jobs a worker is still inside. A cancelled job is no longer "running", but its thread
        # finishes the step it is in; deleting the library then removed the record under it and the step's late
        # files brought the deleted folder back.
        at_work = {CURRENT_JOB.get("id"), CURRENT_JOB.get("light"), CURRENT_JOB.get("long")}
        busy = [j["id"] for j in _jobs.values() if j.get("library") == name
                and (j["status"] in ("queued", "running") or j["id"] in at_work)]
        if busy:
            raise ValueError(f"{len(busy)} job(s) in '{name}' are queued or running (a cancelled job stops at its "
                             "next step); cancel them or let them finish first")
        if rec["type"] == "private":              # before the list changes, so there is no moment without protection
            _set_removed(_removed_private() | {name})
        _write_libs([l for l in libs if l["name"] != name])
    removed = {"files": 0, "jobs": 0, "voices": 0, "projects": 0}
    if finisher is not None:                      # projects live in one library: they go with it
        for pr in [x for x in finisher.projects() if x.get("library") == name]:
            try:
                finisher.delete_project(pr["name"])
                removed["projects"] += 1
            except Exception as exc:  # noqa: BLE001
                log.warning("library %s: project %s not removed: %s", name, pr["name"], exc)
    if delete_files:
        shutil.rmtree(STATE_DIR / "characters" / name, ignore_errors=True)
        shutil.rmtree(STATE_DIR / "private" / name, ignore_errors=True)       # a private library's saved references
        shutil.rmtree(STATE_DIR / "thumbs" / f"private_{name}", ignore_errors=True)
        out_dir, voice_dir = OUTPUT_ROOT / name, VOICE_DIR / name
        if out_dir.is_dir():
            removed["files"] = sum(1 for f in out_dir.rglob("*") if f.is_file())
            shutil.rmtree(out_dir, ignore_errors=True)
        if voice_dir.is_dir():
            removed["voices"] = sum(1 for f in voice_dir.glob("*.json"))
            shutil.rmtree(voice_dir, ignore_errors=True)
        with _lock:
            for jid in [j["id"] for j in _jobs.values() if j.get("library") == name]:
                _jobs.pop(jid, None)
                (STATE_DIR / "jobs" / f"{jid}.json").unlink(missing_ok=True)
                removed["jobs"] += 1
        if rec["type"] == "private":              # nothing is left that could show: the name is free again
            import libtrash
            if not any(name in libtrash.group_libraries(g) for g in libtrash._load()):
                _set_removed(_removed_private() - {name})
    return removed


def _check_library(library: str, personal_only: bool = False) -> str:
    library = str(library or "").strip().lower()
    info = library_info(library)
    if not info or _hidden(library):
        names = ", ".join(f"{l['name']} ({l['type']})" for l in libraries() if not _hidden(l["name"]))
        raise ValueError(f"library must be one of: {names}. If the user asked for a library that isn't in that list, "
                         "tell them it isn't available here; don't save to another library instead.")
    if personal_only and info["type"] == "commercial" and COMMERCIAL_LIMITS:
        raise ValueError(f"'{library}' is a commercial library; this model is licensed for non-commercial use only. "
                         f"Use a personal library ({', '.join(library_names('personal') + library_names('household'))}).")
    return library


def _check_range(name: str, value, lo: float, hi: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number")
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be between {lo:g} and {hi:g} (got {value:g}). Tell the user; don't use "
                         "another tool or setting to get around the limit unless they ask.")
    return value


def _seed(seed: Optional[int]) -> int:
    if seed is None:
        return random.randint(0, 2**31 - 1)
    if not 0 <= int(seed) <= 2**53:
        raise ValueError("seed must be between 0 and 2^53")
    return int(seed)


PROJECT_CTX: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("mg_project", default=None)
_RUN_BRAND = threading.local()      # the brand kit of the job a worker is running (captions pick up its colours)
finisher = None                     # finish.py: projects, brand kits, branding and quality checks (set at register)


def _nc_model(workflow: str, params: dict) -> Optional[str]:
    """The non-commercial model a job uses, if any (for nc_note)."""
    params = params or {}
    if workflow == "levo":
        return "LeVo 2"
    if workflow == "speech" and params.get("engine") == "breeze":
        return "Breeze TTS 2"
    if workflow == "animate3d":
        return "CoTracker3 and Video Depth Anything"
    if params.get("texture_model") == "ultratex":
        return "UltraTex (FLUX.2 Klein 9B)"
    return None


def _enqueue(*, tool: str, workflow: str, kind: str, library: str, name: str, params: dict, model_label: str) -> str:
    if getattr(_CAPTURE, "on", False):         # capture_job: hand the checked job back instead of queueing it
        raise _Captured({"tool": tool, "workflow": workflow, "kind": kind, "library": library, "name": name,
                         "params": params, "model_label": model_label})
    if _active_count() >= MAX_QUEUE:
        raise ValueError(f"The queue is full ({MAX_QUEUE} jobs). Try again after some finish.")
    rq = sys.modules.get("requirements")
    if rq is not None and getattr(rq, "S", None) is not None:    # missing model files: a clear refusal, not ComfyUI's error
        rq.check_job(tool, workflow, params)
    jid = uuid.uuid4().hex[:12]
    job = {
        "id": jid, "tool": tool, "workflow": workflow, "kind": kind, "library": library,
        "name": name, "model": model_label, "params": params, "status": "queued",
        "created": now(), "seq": time.time_ns(), "prompt_id": None, "files": {}, "error": None,
        "version": SERVER_VERSION,
    }
    if PROJECT_CTX.get():
        job["project"] = PROJECT_CTX.get()
    nc = _nc_model(workflow, params)
    if nc and nc_note(library, nc):
        job["licence_note"] = nc_note(library, nc)
    with _lock:
        _jobs[jid] = job
        try:
            _save(job)
        except Exception:
            # 5.63.0: a record that could not be written (state disk full) stayed in memory as "queued" without
            # being in any queue, and counted against the queue limit until the restart
            _jobs.pop(jid, None)
            raise
    _lane_queue(workflow).put(jid)
    return jid


_CAPTURE = threading.local()   # pipeline jobs call a tool's own function to get its checked job, without queueing


class _Captured(Exception):
    def __init__(self, job: dict):
        super().__init__("captured")
        self.job = job


def install_check_off() -> bool:
    """True while the workflow check builds sample graphs: a tool's own 'not installed' refusal is skipped there,
    so a graph is checked against ComfyUI even before its models are downloaded."""
    return bool(getattr(_CAPTURE, "wfcheck", False))


def capture_job(tool_name: str, **kwargs) -> dict:
    """Run tool_name's validation with kwargs and return the job it would have queued (tool, workflow, params...).
    Raises the tool's own ValueError for bad arguments."""
    t = mcp._tool_manager.get_tool(tool_name)
    if t is None:
        raise ValueError(f"tool {tool_name} is not available")
    fn = getattr(t.fn, "__wrapped__", t.fn)
    before = getattr(_CAPTURE, "on", False)          # a pipeline tool may validate through another tool while captured
    _CAPTURE.on = True
    try:
        fn(**kwargs)
    except _Captured as cap:
        return cap.job
    finally:
        _CAPTURE.on = before
    raise RuntimeError(f"{tool_name} did not create a job")


def create_child(parent: str, job: dict) -> str:
    """A job record for one step of a pipeline job. It is not queued: the parent runs it in its own worker."""
    jid = uuid.uuid4().hex[:12]
    rec = {"id": jid, "tool": job["tool"], "workflow": job["workflow"], "kind": job["kind"], "library": job["library"],
           "name": job["name"], "model": job["model_label"], "params": job["params"], "status": "queued",
           "created": now(), "seq": time.time_ns(), "prompt_id": None, "files": {}, "error": None, "parent": parent,
           "version": SERVER_VERSION}
    with _lock:
        if _jobs.get(parent, {}).get("project"):
            rec["project"] = _jobs[parent]["project"]
        _jobs[jid] = rec
        _save(rec)
    return jid


def run_child(client: httpx.Client, cjid: str, label: str) -> dict:
    """Run a pipeline step now, in the caller's worker. Returns the finished job; raises if it failed."""
    job = _get(cjid)
    if job["status"] != "done":
        try:
            run_job(client, cjid)
        except JobCancelled:
            _update(cjid, status="cancelled", finished=now())
            raise
        except Exception as exc:  # noqa: BLE001
            if _get(cjid)["status"] not in ("cancelled", "done"):
                _update(cjid, status="failed", finished=now(), error=str(exc)[:800])
            raise RuntimeError(f"{label} failed (job {cjid}): {str(exc)[:600]}") from exc
    job = _get(cjid)
    if job["status"] == "cancelled":
        raise JobCancelled()
    if job["status"] != "done":
        raise RuntimeError(f"{label} did not finish (job {cjid} is {job['status']}): {job.get('error') or ''}")
    return job


_ETA_RE = re.compile(r"(\d+(?:\.\d+)?)(?:\s*-\s*(\d+(?:\.\d+)?))?\s*(seconds?|s\b|minutes?|min\b|hours?|h\b)")


def eta_seconds(text: str) -> Optional[int]:
    """'about 30-60 minutes' -> 3600; '3 minutes ..., then the model (10-60 minutes)' -> 3780: the upper bounds of
    every duration in an estimate, added up. None when there is none."""
    total = 0.0
    for a, b, unit in _ETA_RE.findall(str(text or "")):
        mult = 1 if unit.startswith("s") else 60 if unit.startswith("m") else 3600
        total += float(b or a) * mult
    return int(total) if total else None


# 5.63.5: the estimate a job shows comes from the jobs like it that ran on this server. The written estimates are one
# sentence per tool from when the tool was added, and the times have moved since (measured on 186 finished jobs:
# create_3d_assembly said "30-120 minutes" and takes 8; generate_3d_model said "10-25 minutes" and takes 51; a dub
# with lip sync said "2-4 minutes" and takes 17; generate_music said up to 8 minutes and takes 2).
ETA_KEYS = ("quality_level", "quality", "lip_sync", "model", "engine", "video_engine", "resolution", "detail", "texture",
            "texture_model", "refiner", "sampling", "complete_parts", "parts_engine", "mode", "multiplier", "scale",
            "steps", "width", "height", "megapixels", "fps", "angles", "singer_kind", "method", "qa", "plan", "copier",
            "output", "layers", "side", "keep", "click")
ETA_SIZE_KEYS = ("duration", "seconds", "length")      # how much is made: time goes up with it
ETA_RUNS = 8                                            # the most recent runs that count
ETA_MIN_RUNS = 2


def _eta_signature(job: dict) -> tuple:
    """What makes two jobs take about the same time: the tool, the workflow and the settings that choose the model,
    the quality level and the size of the picture (not the prompt, the seed or the name)."""
    p = job.get("params") or {}
    return (job.get("tool"), job.get("workflow"),
            tuple((k, p[k]) for k in ETA_KEYS if isinstance(p.get(k), (bool, int, float, str))))


def _eta_size(job: dict) -> Optional[float]:
    p = job.get("params") or {}
    for k in ETA_SIZE_KEYS:
        v = p.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return float(v)
    return None


def _ran_seconds(job: dict) -> Optional[float]:
    try:
        return (datetime.fromisoformat(job["finished"]) - datetime.fromisoformat(job["started"])).total_seconds()
    except Exception:  # noqa: BLE001
        return None


def _dur_words(seconds: float) -> str:
    s = float(seconds)
    if s < 90:
        return f"{max(5, int(round(s / 5) * 5))} seconds"
    m = s / 60
    if m < 10:
        return f"{round(m * 2) / 2:g} minutes"
    if m < 90:
        return f"{int(round(m))} minutes"
    return f"{round(m / 60 * 4) / 4:g} hours"


def learned_eta(job: dict) -> Optional[tuple]:
    """-> (seconds, text) from the last finished jobs like this one, or None when fewer than ETA_MIN_RUNS ran.
    Jobs with the same settings and about the same size (within a quarter) count as they are; when there are none,
    jobs with the same settings and another size count in proportion to the size. The number is the middle one of the
    runs, so one run that also loaded the models, or waited for another job, does not move it."""
    sig, size = _eta_signature(job), _eta_size(job)
    if not sig[0]:
        return None
    try:
        hidden = private_names()                 # a private library's jobs count for private jobs only
    except Exception:  # noqa: BLE001
        hidden = set()
    mine = job.get("library") in hidden
    with _lock:
        past = [(j.get("finished") or "", _ran_seconds(j), _eta_size(j)) for j in _jobs.values()
                if j.get("status") == "done" and j.get("tool") == sig[0] and j.get("started") and j.get("finished")
                and bool(j.get("parent")) == bool(job.get("parent")) and (j.get("library") in hidden) == mine
                and _eta_signature(j) == sig]
    past = sorted((x for x in past if x[1] and x[1] > 0), reverse=True)
    same = [r for _, r, z in past if (size is None and z is None) or (size and z and 0.75 <= z / size <= 1.25)]
    scaled = [r * size / z for _, r, z in past if size and z]
    runs, how = (same, "") if len(same) >= ETA_MIN_RUNS else (scaled, ", in proportion to the length") \
        if len(scaled) >= ETA_MIN_RUNS else ([], "")
    runs = runs[:ETA_RUNS]
    if len(runs) < ETA_MIN_RUNS:
        return None
    mid = sorted(runs)[len(runs) // 2] if len(runs) % 2 else sum(sorted(runs)[len(runs) // 2 - 1:len(runs) // 2 + 1]) / 2
    lo, hi = _dur_words(min(runs)), _dur_words(max(runs))
    spread = f"took {lo}" if lo == hi else f"took {lo} to {hi}"
    return int(round(mid)), f"about {_dur_words(mid)} (the last {len(runs)} jobs like this {spread}{how})"


def submit(*, variations: int = 1, eta: str = "15-90 seconds per job", **job) -> str:
    """Queue one job, or several with consecutive seeds (results vary a lot by seed; pick the best)."""
    if getattr(_CAPTURE, "on", False):
        raise _Captured(job)
    variations = int(variations)
    if not 1 <= variations <= 4:
        raise ValueError("variations must be between 1 and 4")
    if _active_count() + variations > MAX_QUEUE:
        raise ValueError(f"The queue is full ({MAX_QUEUE} jobs). Try again after some finish.")
    base_seed = job["params"]["seed"]
    ids = []
    eta_s = eta_seconds(eta)
    for i in range(variations):
        params = dict(job["params"], seed=base_seed + i)
        ids.append(_enqueue(**dict(job, params=params)))
        try:
            learned = learned_eta(_get(ids[-1]))               # 5.63.5: from this server's own runs, when it has them
        except Exception:  # noqa: BLE001
            learned = None
        if learned:
            _update(ids[-1], eta=learned[0], eta_text=learned[1], eta_first=eta)
        else:
            _update(ids[-1], eta=eta_s, eta_text=eta)
    light = job["workflow"] in LIGHT_WORKFLOWS or job["workflow"] in LONG_WORKFLOWS
    lines = [f"job_id: {j}  (" + ("" if light else f"seed {base_seed + i}, ") + f"queue position {_position(j)})"
             for i, j in enumerate(ids)]
    where = ("This runs on the media server's CPU, in a lane of its own for long jobs (beside the GPU queue and the "
             "editing lane)" if job["workflow"] in LONG_WORKFLOWS
             else "This runs on the media server's CPU editing lane (beside the GPU queue)" if light
             else "This runs on the remote media server" if job["workflow"] in ("explainer", "tutorial", "parody_video", "comic", "presenter", "short_film")
             else "This runs on a remote GPU server")
    return (
        "\n".join(lines) + "\nSTATUS: queued\n"
        f"{where} and usually takes {eta}. "
        "Tell the user the job_id(s) and STOP. Do not poll in a loop: call media_check_job(job_id) once "
        "later (or when the user asks), report the result, and stop. "
        "(If this reply goes on with a 'STATUS: done' or 'STATUS: failed' report for the job, the chat program "
        "already waited for it: that report is the result, so present it and do not check again.)"
    )


# ---------------------------------------------------------------- ffmpeg helpers


def _ffmpeg(*args: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run([FFMPEG, "-hide_banner", "-nostdin", *args], capture_output=True, text=True, timeout=timeout)


def _ffmpeg_ok(*args: str, what: str = "ffmpeg") -> None:
    res = _ffmpeg("-y", "-loglevel", "error", *args)
    if res.returncode != 0:
        raise RuntimeError(f"{what} failed: {res.stderr.strip()[-500:]}")


def _probe(path) -> dict:
    """width, height, fps, duration, has_audio, has_video for a media file (empty dict if unreadable)."""
    res = subprocess.run([FFPROBE, "-v", "error", "-show_entries",
                          "stream=codec_type,width,height,r_frame_rate,duration:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, timeout=60)
    try:
        data = json.loads(res.stdout or "{}")
    except json.JSONDecodeError:
        return {}
    info: dict = {"has_audio": False, "has_video": False}
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and not info["has_video"]:
            info.update(has_video=True, width=s.get("width"), height=s.get("height"))
            try:
                info["video_duration"] = round(float(s.get("duration")), 3)
            except (TypeError, ValueError):
                pass
            num, _, den = (s.get("r_frame_rate") or "0/1").partition("/")
            try:
                info["fps"] = round(float(num) / float(den or 1), 3)
            except (ValueError, ZeroDivisionError):
                pass
        elif s.get("codec_type") == "audio":
            info["has_audio"] = True
    try:
        info["duration"] = round(float(data.get("format", {}).get("duration")), 3)
    except (TypeError, ValueError):
        pass
    return info


GAME_CODECS = {"ogg": ["-c:a", "libvorbis", "-q:a", "6"], "mp3": ["-c:a", "libmp3lame", "-q:a", "2"]}
GAME_CODECS_SAFE = {"ogg": ["-c:a", "libvorbis", "-b:a", "160k", "-ar", "44100"],
                    "mp3": ["-c:a", "libmp3lame", "-b:a", "192k", "-ar", "44100"]}


def _decoded_seconds(path: Path) -> Optional[float]:
    """How long a file really plays: every audio packet is decoded (to 8 kHz mono) and the samples counted.
    None when it can't be decoded. Unlike the container's stated duration, a header-only or cut-off file shows up."""
    try:
        res = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
                              "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return None
    err = (res.stderr or b"").decode("utf-8", "replace")
    if res.returncode != 0 or "Invalid data" in err or "End of file" in err:
        return None
    return len(res.stdout) / 16000.0


def _copy_ok(out: Path, want: Optional[float]) -> bool:
    """A game copy is good when it decodes from start to end and plays for (nearly) as long as its source."""
    try:
        if out.stat().st_size < 512:
            return False
    except OSError:
        return False
    got = _decoded_seconds(out)
    if got is None:
        return False
    return got >= max(0.05, (want or 0) * 0.9)


def _game_copy(src: Path, out: Path, ext: str, fallback: Optional[Path] = None) -> bool:
    """Encode an OGG/MP3 game copy and check that it decodes and is as long as its source. A bad copy is redone at
    a fixed bitrate and 44.1 kHz, then from the master, and dropped if it is still bad: a missing link is better
    than a silent one. The source itself is checked against the master, so an empty processed WAV can't pass."""
    want = _decoded_seconds(src)
    tries = [(src, GAME_CODECS[ext]), (src, GAME_CODECS_SAFE[ext])]
    if fallback and fallback != src:
        full = _decoded_seconds(fallback)
        if full and (not want or want < 0.25 * full):       # the processed WAV lost the sound: use the master
            log.warning("%s: processed audio is %s s of %.2f s, encoding from the master", out.name, want, full)
            want, tries = full, []
        tries.append((fallback, GAME_CODECS[ext]))
        tries.append((fallback, GAME_CODECS_SAFE[ext]))
    for i, (inp, codec) in enumerate(tries):
        w = want if inp == src or not fallback else (_decoded_seconds(inp) or want)
        res = _ffmpeg("-y", "-loglevel", "error", "-i", str(inp), "-map", "0:a:0", *codec, str(out))
        if res.returncode == 0 and _copy_ok(out, w):
            if i:
                log.warning("%s: first %s encode was bad, redone (try %d)", out.name, ext, i + 1)
            return True
        log.warning("%s encode of %s bad (try %d): %s", ext, out.name, i + 1, (res.stderr or "").strip()[-300:])
    out.unlink(missing_ok=True)
    return False

def _levels(path: Path) -> dict:
    res = _ffmpeg("-i", str(path), "-af", "volumedetect", "-f", "null", "-")
    out = res.stderr
    info: dict = {}
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    if m:
        info["duration"] = round(int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]), 2)
    for key in ("mean_volume", "max_volume"):
        m = re.search(key + r": (-?[\d.]+|-inf) dB", out)
        if m:
            info[key] = float(m[1]) if m[1] != "-inf" else -999.0
    return info


def _quality_warning(levels: dict) -> Optional[str]:
    mean, peak = levels.get("mean_volume"), levels.get("max_volume")
    if mean is None or peak is None:
        return "could not measure the output levels"
    if peak < -60:
        return f"output looks silent (peak {peak} dB)"
    if mean > -3:
        return f"output looks like full-scale noise (mean {mean} dB); check the VAE precision setting"
    return None


# loudness targets (5.44.0, from the research pass): songs -14 LUFS (YouTube / streaming reference), music made for
# the game -16, background music beds -17 (sits under dialogue and SFX), all at -1 dBTP true peak
MUSIC_LUFS = float(os.environ.get("MUSIC_TARGET_LUFS", "-14"))
MUSIC_GAME_LUFS = float(os.environ.get("MUSIC_GAME_TARGET_LUFS", "-16"))
BGM_LUFS = float(os.environ.get("BGM_TARGET_LUFS", "-17"))
TRUE_PEAK_DB = float(os.environ.get("TRUE_PEAK_DB", "-1"))
SFX_PEAK_DB = float(os.environ.get("SFX_TARGET_PEAK_DB", "-1"))


def _loudness_target(kind: str, library: Optional[str]) -> float:
    if kind == "speech":
        return SPEECH_LUFS
    if kind == "bgm":
        return BGM_LUFS
    return MUSIC_GAME_LUFS if library == "game" else MUSIC_LUFS


def _sound_span(path: Path, threshold_db: float, keep_start: float, keep_end: float) -> Optional[tuple]:
    """(start, end) seconds of the audio between its first and last 10 ms window louder than threshold_db, padded by
    keep_start / keep_end; None when it can't be read or is silent throughout. Pauses inside are never touched."""
    res = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, timeout=120)
    if res.returncode != 0 or not res.stdout:
        return None
    import numpy as _np
    a = _np.frombuffer(res.stdout, _np.float32)
    w = 160
    n = len(a) // w
    if n == 0:
        return None
    rms = _np.sqrt((a[: n * w].reshape(n, w).astype(_np.float64) ** 2).mean(axis=1))
    loud = _np.nonzero(20 * _np.log10(rms + 1e-12) > threshold_db)[0]
    if not len(loud):
        return None
    total = len(a) / 16000.0
    return max(0.0, loud[0] * 0.01 - keep_start), min(total, (loud[-1] + 1) * 0.01 + keep_end)


def _game_ready(master: Path, kind: str, normalize: bool, trim: bool,
                library: Optional[str] = None, one_gain: bool = False) -> tuple[Path, list[str]]:
    """Make a processed WAV for the OGG/MP3 game copies. The FLAC master is never changed.
    Music/BGM: two-pass EBU R128 loudness normalisation. Speech and anything under a few seconds: one measured
    gain to the loudness target (two-pass loudnorm can return an almost empty file for clips that short).
    SFX: trim leading/trailing silence, then peak-normalise. Every step is checked: a step whose output lost the
    sound is skipped."""
    steps: list[str] = []
    work = master.with_suffix(".work.wav")
    src = master
    full = _decoded_seconds(master) or 0.0

    def kept(path: Path, what: str, ratio: float) -> bool:
        got = _decoded_seconds(path)
        if got is not None and got >= max(0.05, full * ratio):
            return True
        log.warning("%s: %s left %s s of %.2f s; skipped", master.name, what, got, full)
        return False

    if kind in ("sfx", "speech") and trim:
        keep_end = 0.08 if kind == "sfx" else 0.15        # speech keeps a little more breath at the end
        cut = _sound_span(src, -55.0, 0.05, keep_end)
        # 5.51: the ends are found here and cut with atrim. ffmpeg's silenceremove (Debian's 5.1) also cut at a pause
        # INSIDE a line: "The market opens at dawn, so get some rest." came out as "get some rest" in the MP3/OGG
        if cut and (cut[0] > 0.01 or cut[1] < full - 0.01) \
                and _ffmpeg("-y", "-loglevel", "error", "-i", str(src), "-af",
                            f"atrim=start={cut[0]:.3f}:end={cut[1]:.3f},asetpts=PTS-STARTPTS", str(work)).returncode == 0 \
                and kept(work, "silence trim", 0.5):
            src = work
            steps.append("trimmed silence")
    if normalize:
        out = master.with_suffix(".norm.wav")
        base = _decoded_seconds(src) or full
        if kind == "sfx":
            peak = _levels(src).get("max_volume")
            if peak is not None and peak > -90:
                gain = round(SFX_PEAK_DB - peak, 2)
                if _ffmpeg("-y", "-loglevel", "error", "-i", str(src), "-af", f"volume={gain}dB", str(out)).returncode == 0:
                    src = out
                    steps.append(f"peak-normalised to {SFX_PEAK_DB:g} dBFS ({gain:+g} dB)")
        else:
            lufs = _loudness_target(kind, library)
            target = f"I={lufs:g}:TP={TRUE_PEAK_DB:g}:LRA=11"
            probe = _ffmpeg("-i", str(src), "-af", f"loudnorm={target}:print_format=json", "-f", "null", "-")
            m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", probe.stderr)
            st = json.loads(m.group(0)) if m else {}
            done = False
            if st and kind != "speech" and base >= 3.5 and not one_gain:   # loops: one gain, so the seam can't jump
                af = (f"loudnorm={target}:measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
                      f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:offset={st['target_offset']}:linear=true")
                if _ffmpeg("-y", "-loglevel", "error", "-i", str(src), "-af", af, "-ar", "48000", str(out)).returncode == 0 \
                        and kept(out, "loudness normalisation", 0.9 * base / full if full else 0.9):
                    src = out
                    done = True
                    steps.append(f"loudness-normalised to {lufs:g} LUFS")
            if not done:
                try:
                    measured, peak_tp = float(st.get("input_i")), float(st.get("input_tp"))
                except (TypeError, ValueError):
                    measured = peak_tp = None
                if measured is not None and measured > -70:
                    gain = round(min(lufs - measured, TRUE_PEAK_DB - peak_tp), 2)     # never past the true-peak ceiling
                    if _ffmpeg("-y", "-loglevel", "error", "-i", str(src), "-af", f"volume={gain}dB", "-ar", "48000",
                               str(out)).returncode == 0 and kept(out, "loudness gain", 0.9 * base / full if full else 0.9):
                        src = out
                        steps.append(f"levelled to about {lufs:g} LUFS ({gain:+g} dB)")
    return src, steps

def _url(path: Path) -> str:
    return f"{PUBLIC_BASE_URL}/files/{path.relative_to(OUTPUT_ROOT).as_posix()}"


def _url_to_path(url: str) -> Optional[Path]:
    """A /files/ URL of this server -> the file on disk (only inside the game/personal libraries)."""
    if "/files/" not in url:
        return None
    rel = unquote(url.split("/files/", 1)[1].split("?", 1)[0])
    target = (OUTPUT_ROOT / rel).resolve()
    allowed = [(OUTPUT_ROOT / lib).resolve() for lib in library_names()]
    if not any(target.is_relative_to(a) for a in allowed):
        return None
    return target


def _path_library(path: Path) -> Optional[str]:
    """The library a file under the output folder belongs to."""
    try:
        return path.resolve().relative_to(OUTPUT_ROOT.resolve()).parts[0]
    except (ValueError, IndexError, OSError):
        return None


def _dest(library: str, kind: str) -> Path:
    d = OUTPUT_ROOT / library / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def _license(model_label: str) -> str:
    return "; ".join(v for k, v in MODEL_LICENSES.items() if k.lower() in model_label.lower()) or "see model card"


def _sidecar(path: Path, job: dict, **extra) -> None:
    meta = {
        "job_id": job["id"], "tool": job["tool"], "model": job["model"], "library": job["library"],
        "license": _license(job["model"]), "params": job["params"], "created": job["created"], "finished": now(),
        "media_gen_version": job.get("version") or SERVER_VERSION, **extra,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))


# ---------------------------------------------------------------- media inputs

MEDIA_EXT = {
    "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp"},
    "video": {".mp4", ".mov", ".webm", ".mkv", ".m4v"},
    "audio": {".flac", ".wav", ".mp3", ".ogg", ".m4a", ".opus", ".aac"},
    "model": {".glb", ".fbx", ".obj", ".stl"},
    "document": {".txt", ".md", ".pdf", ".docx", ".html", ".htm"},
}
MEDIA_HELP = ("Pass a job_id from this server (e.g. 'a1b2c3d4e5f6', or 'a1b2c3d4e5f6#2' for its 3rd file), "
              "an 'upload:...' reference from the upload page, 'recordings:<path>' for a file in the server's "
              "recordings folder, a download URL from this server, "
              "any http(s) URL, or a data: URI.")


def _ext_for(kind: str, name: str, content_type: str = "") -> str:
    ext = Path(urlparse(name).path).suffix.lower()
    if ext in MEDIA_EXT[kind]:
        return ext
    guess = mimetypes.guess_extension((content_type or "").split(";")[0].strip()) or ""
    if guess == ".jpe":
        guess = ".jpg"
    if guess in MEDIA_EXT[kind]:
        return guess
    return {"image": ".png", "video": ".mp4", "audio": ".flac", "model": ".glb", "document": ".txt", "print": ".stl"}[kind]


# ---------------------------------------------------------------- uploads: one identity per file, findable by name
# An upload's reference starts with the first 8 hex digits of its SHA-256, so the same file always gets the same
# reference, from the upload page, the console, a chat program's attachment, a script or curl. The index keeps the
# name it was uploaded under (with its folder, for a folder upload) and the words printed on a picture, so
# search_library finds "the King Coon boss sheet" later without the reference in the chat.
UPLOAD_INDEX = STATE_DIR / "uploads.json"
_upidx_lock = threading.Lock()


def _upload_index() -> dict:
    try:
        return json.loads(UPLOAD_INDEX.read_text())
    except (OSError, ValueError):
        return {}


def _upload_note(fname: str, **fields) -> None:
    with _upidx_lock:
        idx = _upload_index()
        rec = idx.setdefault(fname, {})
        rec.update({k: v for k, v in fields.items() if v not in (None, "")})
        tmp = UPLOAD_INDEX.with_suffix(".tmp")
        tmp.write_text(json.dumps(idx, ensure_ascii=False, indent=0))
        tmp.replace(UPLOAD_INDEX)


def _upload_text_later(path: Path) -> None:
    """The words on an uploaded picture (a concept sheet's title and labels), read in the background."""
    st = sys.modules.get("studio")
    if st is None or not hasattr(st, "ocr_lines"):
        return

    def run():
        try:
            words = [ln["text"] for ln in st.ocr_lines(str(path)) if ln.get("score", 1) >= 0.6]
            if words:
                _upload_note(path.name, text=" | ".join(words)[:600])
        except Exception as exc:  # noqa: BLE001
            log.info("reading the text on upload %s skipped: %s", path.name, exc)

    threading.Thread(target=run, name="upload-ocr", daemon=True).start()


def _upload_stem(name: str, kind: str) -> str:
    """The readable part of an upload's file name: the file's own name, after its folder when it came with one
    ("bosses/BS-KING/concept-v2-production.png" -> "bs_king_concept_v2_production")."""
    parts = [p for p in urlparse(name).path.replace("\\", "/").split("/") if p]
    if not parts:
        return kind
    stem = Path(parts[-1]).stem
    if len(parts) >= 2 and parts[-2].lower() not in ("ref", "refs", "source", "src", "images", "img"):
        stem = f"{parts[-2]}_{stem}"
    elif len(parts) >= 3:
        stem = f"{parts[-3]}_{stem}"
    return slug(stem or kind, kind)[:48]


def _store_upload(data: bytes, kind: str, name: str, content_type: str = "", prefix: Optional[str] = None) -> Path:
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"file is larger than {MAX_UPLOAD_MB} MB")
    import hashlib
    digest = hashlib.sha256(data).hexdigest()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    known = None
    idx = _upload_index()
    for cand in UPLOAD_DIR.glob(f"{digest[:8]}_*"):        # the 8-digit prefix only narrows it: compare the whole hash
        h = (idx.get(cand.name) or {}).get("sha256")
        if h is None and cand.is_file() and cand.stat().st_size == len(data):
            h = hashlib.sha256(cand.read_bytes()).hexdigest()
        if h == digest:
            known = cand
            break
    if known is None and prefix is None and any(UPLOAD_DIR.glob(f"{digest[:8]}_*")):
        prefix = digest[:16]                    # a different file with the same short prefix: a longer one
    shown = name if not str(name).startswith(("http://", "https://")) else urlparse(name).path.rsplit("/", 1)[-1]
    if known is not None:                       # the same file again: the same reference
        rec = _upload_index().get(known.name) or {}
        if "/" in shown.replace("\\", "/") and "/" not in str(rec.get("name", "")):
            _upload_note(known.name, name=shown)    # a folder upload names it better than a loose one did
        if kind == "image" and not rec.get("text"):
            _upload_text_later(known)
        return known
    path = UPLOAD_DIR / f"{prefix or digest[:8]}_{_upload_stem(name, kind)}{_ext_for(kind, name, content_type)}"
    path.write_bytes(data)
    _upload_note(path.name, name=shown.replace("\\", "/"), kind=kind, size=len(data), sha256=digest, uploaded=now())
    if kind == "image":
        _upload_text_later(path)
    return path


def backfill_upload_text() -> None:
    """Uploads from before the index (5.28.18): read the words on their pictures once, in the background."""
    def run():
        time.sleep(30)
        idx = _upload_index()
        for p in sorted(UPLOAD_DIR.glob("*_*"), key=lambda x: x.stat().st_mtime, reverse=True)[:500] if UPLOAD_DIR.is_dir() else []:
            if p.is_file() and re.match(r"^[0-9a-f]{8}(?:[0-9a-f]{8})?_", p.name) and _upload_kind(p.name, "") == "image" \
                    and not (idx.get(p.name) or {}).get("text") and not (idx.get(p.name) or {}).get("text_done"):
                st = sys.modules.get("studio")
                if st is None:
                    return
                try:
                    words = [ln["text"] for ln in st.ocr_lines(str(p)) if ln.get("score", 1) >= 0.6]
                    _upload_note(p.name, text=" | ".join(words)[:600] if words else None, text_done=True)
                except Exception:  # noqa: BLE001
                    _upload_note(p.name, text_done=True)
    threading.Thread(target=run, name="upload-ocr-backfill", daemon=True).start()


def upload_records() -> list[dict]:
    """Every upload with its name, kind, size, time and the text read on it, newest first."""
    if not UPLOAD_DIR.is_dir():
        return []
    idx = _upload_index()
    out = []
    for p in UPLOAD_DIR.iterdir():
        if not p.is_file() or p.name.startswith(("brand-", "mcp_", "wfcheck_")) or not re.match(r"^[0-9a-f]{8}(?:[0-9a-f]{8})?_", p.name):
            continue
        rec = idx.get(p.name) or {}
        st = p.stat()
        out.append({"file": p.name, "ref": f"upload:{p.name}", "name": rec.get("name") or p.name[9:],
                    "kind": rec.get("kind") or _upload_kind(p.name, "") or "file", "size": st.st_size,
                    "uploaded": rec.get("uploaded") or datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds"),
                    "mtime": st.st_mtime, "text": rec.get("text") or ""})
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


def find_uploads(query: str = "", kind: Optional[str] = None, limit: int = 10) -> list[dict]:
    """Uploads whose name, folder or printed words contain every word of the query."""
    terms = [t for t in re.findall(r"[a-z0-9']+", (query or "").lower()) if len(t) > 1]
    hits = []
    for r in upload_records():
        if kind and r["kind"] != kind:
            continue
        hay = f"{r['name']} {r['file']} {r['text']}".lower()
        hay_join = re.sub(r"[^a-z0-9]+", "", hay)
        if all(t in hay or t in hay_join for t in terms):
            hits.append(r)
        if len(hits) >= limit:
            break
    return hits


def recording_path(rel: str, label: str = "media") -> Path:
    """A file in RECORDINGS_DIR (read in place). The path must stay inside the folder."""
    if RECORDINGS_DIR is None:
        raise ValueError(f"{label}: no recordings folder is set up on the media server (RECORDINGS_DIR). Upload the file, "
                         "or ask the server's owner to mount one")
    root = RECORDINGS_DIR.resolve()
    path = (root / rel.strip().lstrip("/\\")).resolve()
    if root not in path.parents and path != root:
        raise ValueError(f"{label}: that path is outside the recordings folder")
    if not path.is_file():
        raise ValueError(f"{label}: no file {rel!r} in the recordings folder; list_recordings shows what is there")
    return path


def list_recordings(limit: int = 200) -> list:
    """Video and audio files in RECORDINGS_DIR, newest first: [{ref, name, folder, bytes, mtime}]."""
    if RECORDINGS_DIR is None or not RECORDINGS_DIR.is_dir():
        return []
    ext = MEDIA_EXT["video"] | MEDIA_EXT["audio"]
    out = []
    for p in RECORDINGS_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in ext and not p.name.startswith("."):
            st = p.stat()
            rel = p.relative_to(RECORDINGS_DIR).as_posix()
            out.append({"ref": f"recordings:{rel}", "name": p.name, "folder": str(Path(rel).parent),
                        "bytes": st.st_size, "mtime": st.st_mtime})
    out.sort(key=lambda r: -r["mtime"])
    return out[:limit]


def _media(ref: Optional[str], kind: str, label: str) -> str:
    """Resolve an image/video/audio reference to a local file path (string, so it can live in job params)."""
    ref = (ref or "").strip()
    if not ref:
        raise ValueError(f"{label} is required. {MEDIA_HELP}")
    path: Optional[Path] = None
    m = re.fullmatch(r"([0-9a-f]{12})(?:#(\d+|[A-Za-z][\w-]*))?", ref)
    if m:
        job = _get(m[1])
        if not job:
            raise ValueError(f"{label}: no job with id {m[1]}")
        if _hidden(job.get("library")):
            raise ValueError(f"{label}: no job with id {m[1]}")
        if job["status"] != "done":
            raise ValueError(f"{label}: job {m[1]} is {job['status']}; wait until it is done")
        if m[2] and not m[2].isdigit():          # id#<file key>, e.g. a1b2c3d4e5f6#loop_ogg (5.45.2)
            u = (job.get("files") or {}).get(m[2])
            p_ = _url_to_path(u) if isinstance(u, str) else None
            if not p_ or p_.suffix.lower() not in MEDIA_EXT[kind]:
                keys = [k for k, v in (job.get("files") or {}).items() if isinstance(v, str)
                        and Path(v.split("?")[0]).suffix.lower() in MEDIA_EXT[kind]]
                raise ValueError(f"{label}: job {m[1]} has no {kind} file '{m[2]}'"
                                 + (f" (its {kind} files: {', '.join(keys)})" if keys else ""))
            path = p_
        else:
            found = [p for p in (_url_to_path(u) for u in job.get("files", {}).values() if isinstance(u, str))
                     if p and p.suffix.lower() in MEDIA_EXT[kind]]
            idx = int(m[2] or 0)
            if idx >= len(found):
                raise ValueError(f"{label}: job {m[1]} has no {kind} file #{idx}")
            path = found[idx]
    elif ref.startswith("upload:"):
        path = UPLOAD_DIR / Path(ref[7:]).name
    elif ref.startswith("recordings:"):
        path = recording_path(ref[11:], label)
    elif ref.startswith("/files/") or ref.startswith(PUBLIC_BASE_URL + "/files/") or \
            any(ref.startswith(b + "/files/") for b in _CLIENT_BASES):
        path = _url_to_path(ref)
        if path and _hidden(_path_library(path)):
            path = None
    elif ref.startswith(("http://", "https://")):
        data, ctype = safe_fetch(ref, label)
        path = _store_upload(data, kind, ref, ctype)
    elif ref.startswith("data:"):
        head, _, b64 = ref.partition(",")
        try:
            data = base64.b64decode(b64, validate=False)
        except (binascii.Error, ValueError):
            raise ValueError(f"{label}: the data: URI is not valid base64")
        path = _store_upload(data, kind, "inline", head[5:].split(";")[0])
    else:
        raise ValueError(f"{label}: '{ref[:80]}' is not a reference I understand. {MEDIA_HELP}")
    if not path or not path.is_file():
        raise ValueError(f"{label}: file not found ({ref[:80]})")
    if path.suffix.lower() not in MEDIA_EXT[kind]:
        raise ValueError(f"{label}: expected a {kind} file ({', '.join(sorted(MEDIA_EXT[kind]))}), got {path.name}")
    return str(path)


# links given as media inputs (5.45.2): public hosts only, by default on ports 80/443, every redirect re-checked, a
# total time limit, and no detail in the error that would map the inside network. FETCH_ALLOW_HOSTS (comma list of
# host names) lets chosen inside hosts through, e.g. a NAS share with pictures.
FETCH_ALLOW_HOSTS = {h.strip().lower() for h in os.environ.get("FETCH_ALLOW_HOSTS", "").split(",") if h.strip()}
FETCH_TOTAL_SECONDS = float(os.environ.get("FETCH_TOTAL_SECONDS", "300"))
_FETCH_BLOCKED_NAMES = {"localhost", "comfyui", "media-mcp", "singer", "levo", "puppet", "rig", "slicer", "host.docker.internal"}


def _fetch_host_ok(url: str) -> tuple[bool, str]:
    """Whether a link may be fetched: http(s), port 80/443 (any port for FETCH_ALLOW_HOSTS), and every address the
    host resolves to is public (not loopback, private, link-local, CGNAT, multicast or reserved)."""
    import ipaddress
    import socket
    from urllib.parse import urlsplit
    u = urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        return False, "only http and https links can be fetched"
    host = u.hostname.lower().rstrip(".")
    if host in FETCH_ALLOW_HOSTS:
        return True, ""
    try:
        port = u.port or (443 if u.scheme == "https" else 80)
    except ValueError:
        return False, "the link has a bad port"
    if port not in (80, 443):
        return False, "links to other ports than 80 and 443 are not fetched (FETCH_ALLOW_HOSTS allows chosen hosts)"
    if host in _FETCH_BLOCKED_NAMES or "." not in host:
        return False, "links to inside hosts are not fetched (FETCH_ALLOW_HOSTS allows chosen hosts)"
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except OSError:
        return False, "the link's host could not be found"
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if getattr(ip, "ipv4_mapped", None):
            ip = ip.ipv4_mapped
        if not ip.is_global or ip.is_multicast:
            return False, "links to inside addresses are not fetched (FETCH_ALLOW_HOSTS allows chosen hosts)"
    return True, ""


def _fetch_peer_inside(resp, url: str) -> bool:
    """5.63.0: True when the connection behind this answer went to an inside address although the link's name passed
    _fetch_host_ok. The name is looked up once for the check and again for the connection, and a hostile name can
    answer the two differently (a public address, then a private one). Nothing is concluded when the address cannot be
    read, or when a proxy makes the connection (HTTP_PROXY and the like)."""
    import ipaddress
    from urllib.parse import urlsplit
    try:
        if (urlsplit(url).hostname or "").lower().rstrip(".") in FETCH_ALLOW_HOSTS:
            return False
        if any(os.environ.get(k) or os.environ.get(k.lower()) for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")):
            return False
        stream = (getattr(resp, "extensions", None) or {}).get("network_stream")
        addr = stream.get_extra_info("server_addr") if stream is not None else None
        if not addr:
            return False
        ip = ipaddress.ip_address(str(addr[0]).split("%")[0])
        if getattr(ip, "ipv4_mapped", None):
            ip = ip.ipv4_mapped
        return not ip.is_global or ip.is_multicast
    except Exception:  # noqa: BLE001
        return False


def safe_fetch(url: str, label: str = "link", max_bytes: Optional[int] = None) -> tuple[bytes, str]:
    """Download a public link into memory (at most MAX_UPLOAD_MB): redirects followed by hand (3 at most) and
    checked again at every hop, a total time limit, generic errors."""
    from urllib.parse import urljoin
    limit = max_bytes or MAX_UPLOAD_MB * 1024 * 1024
    deadline = time.monotonic() + FETCH_TOTAL_SECONDS
    cur = url
    for _hop in range(4):
        ok, why = _fetch_host_ok(cur)
        if not ok:
            raise ValueError(f"{label}: {why}. Nothing was queued.")
        try:
            with httpx.stream("GET", cur, follow_redirects=False, timeout=httpx.Timeout(15, read=30)) as r:
                if _fetch_peer_inside(r, cur):
                    raise ValueError(f"{label}: links to inside addresses are not fetched (FETCH_ALLOW_HOSTS allows "
                                     "chosen hosts). Nothing was queued.")
                if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                    cur = urljoin(cur, r.headers["location"])
                    continue
                if r.status_code != 200:
                    raise ValueError(f"{label}: the download failed (HTTP {r.status_code}). Nothing was queued.")
                buf, size = bytearray(), 0
                for chunk in r.iter_bytes():
                    size += len(chunk)
                    if size > limit:
                        raise ValueError(f"{label}: the file is larger than {limit // (1024 * 1024)} MB. "
                                         "Nothing was queued.")
                    if time.monotonic() > deadline:
                        raise ValueError(f"{label}: the download took longer than {FETCH_TOTAL_SECONDS:.0f} s. "
                                         "Nothing was queued.")
                    buf += chunk
                return bytes(buf), r.headers.get("content-type", "")
        except httpx.HTTPError:
            raise ValueError(f"{label}: the link could not be downloaded. Nothing was queued.")
    raise ValueError(f"{label}: the link redirects too many times. Nothing was queued.")


LTX_DRIVE_PEAK_DB = float(os.environ.get("LTX_DRIVE_PEAK_DB", "-4"))


def _pad_audio(src: str, dest: Path) -> Path:
    """The audio LTX-2.3 lip-syncs to: mono at 24 kHz (what its audio VAE was trained on; it resamples anything else
    and copies mono to both channels itself), peaks set to about -4 dBFS (quiet or clipped drive audio weakens the
    mouth movement), and silence appended so LTX never runs out of audio at the end of a song. Only the drive copy:
    the finished video gets the original audio back."""
    peak = _levels(Path(src)).get("max_volume")
    gain = 0.0
    if peak is not None and peak > -90:
        gain = round(max(-12.0, min(18.0, LTX_DRIVE_PEAK_DB - peak)), 2)
    af = (f"volume={gain}dB," if abs(gain) >= 0.5 else "") + f"apad=pad_dur={AUDIO_PAD_SECONDS}"
    _ffmpeg_ok("-i", src, "-af", af, "-ar", "24000", "-ac", "1", str(dest), what="audio padding")
    return dest


def _comfy_upload(client: httpx.Client, local: str | Path, name: str, jid: Optional[str] = None) -> str:
    """Copy a local file into ComfyUI's input folder (LoadImage/LoadAudio/LoadVideo only list that folder). If ComfyUI
    is restarting, waits for it (the job's id comes from the running job when not given)."""
    jid = jid or CURRENT_JOB.get("id")
    for attempt in range(COMFY_DOWN_RETRIES + 1):
        try:
            with open(local, "rb") as fh:
                resp = client.post("/upload/image", files={"image": (name, fh)},
                                   data={"type": "input", "overwrite": "true"})
            break
        except Exception as exc:  # noqa: BLE001
            if not jid or not _comfy_down(exc) or attempt == COMFY_DOWN_RETRIES:
                raise
            _wait_comfy_back(client, jid, str(exc)[:120])
    if resp.status_code != 200:
        raise RuntimeError(f"upload of {name} to ComfyUI failed: HTTP {resp.status_code} {resp.text[:200]}")
    data = resp.json()
    return f"{data['subfolder']}/{data['name']}" if data.get("subfolder") else data["name"]


# ---------------------------------------------------------------- local LLM prompt writer


def _llm_ready() -> bool:
    return bool(PROMPT_LLM_URL and PROMPT_LLM_MODEL)


class LLMDown(RuntimeError):
    """The prompt LLM, or the model behind Foundry-Router, is not there right now: worth waiting for (with_llm)."""


LLM_LAST: dict = {}              # "text" / "pictures" -> {"at", "model", "served_by"} of the last answer (Health page)


def has_pictures(messages: list) -> bool:
    return any(isinstance(p, dict) and p.get("type") == "image_url"
               for m in messages for p in (m.get("content") if isinstance(m.get("content"), list) else ()))


def llm_target(pictures: bool = False) -> dict:
    """Where the next request goes. Read afresh for every request, and together: a change on the Settings page never
    sends one server's key or model name to another."""
    with livesettings.LOCK:
        return {"url": PROMPT_LLM_URL, "key": PROMPT_LLM_KEY, "timeout": PROMPT_LLM_TIMEOUT,
                "model": (PROMPT_LLM_VISION_MODEL if pictures else "") or PROMPT_LLM_MODEL}


def llm_headers(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"} if key else {}


def llm_chat(messages: list, max_tokens: int, temperature: float, timeout: float = 0, target: Optional[dict] = None) -> str:
    """5.67.0: the one place that talks to the prompt LLM (there were seven copies). The answer's text, thinking cut off.
    timeout: at least this many seconds, whatever PROMPT_LLM_TIMEOUT says. Raises httpx errors when the server cannot
    be reached, LLMDown when it says the model is not there, RuntimeError for any other refusal."""
    pictures = has_pictures(messages)
    t = target or llm_target(pictures)
    body = {"model": t["model"], "temperature": temperature, "max_tokens": max_tokens, "messages": messages, **llm_extra()}
    resp = httpx.post(f"{t['url']}/chat/completions", json=body, headers=llm_headers(t["key"]),
                      timeout=max(t["timeout"], timeout))
    try:
        data = resp.json()
    except ValueError:
        data = None
    err = data.get("error") if isinstance(data, dict) else None
    # Foundry-Router holds a slow request open with status 200, so a failure can also come in a 200 answer's body
    if resp.status_code != 200 or err or not isinstance(data, dict) or not data.get("choices"):
        code = str(err.get("code") or "") if isinstance(err, dict) else ""
        said = str((err.get("message") if isinstance(err, dict) else err) or resp.text)[:200]
        down = resp.status_code in (502, 503, 504) or code in ("route_unavailable", "list_unavailable")
        raise (LLMDown if down else RuntimeError)(
            f"prompt LLM HTTP {resp.status_code}: {said}" if resp.status_code != 200 else f"prompt LLM: {said}")
    if target is None:
        LLM_LAST["pictures" if pictures else "text"] = {"at": time.time(), "model": t["model"],
                                                        "served_by": str(data.get("served_by") or "")[:200]}
    out = (data["choices"][0].get("message") or {}).get("content") or ""
    return re.sub(r"<think>.*?</think>", "", out, flags=re.S)


_VISION = {"state": "not checked yet", "at": 0.0, "busy": False, "round": 0}


def vision_test(target: Optional[dict] = None) -> str:
    """Ask the prompt LLM about a panel-size test picture the way the comic check does (system prompt, picture, JSON
    answer, the same request code): answers that, or why not. Round 9: the comic picture checks got no answer and
    nobody could tell. target: another address or model than the one in use (the Settings page's test)."""
    import base64
    import io
    import random as _r
    from PIL import Image, ImageDraw
    try:
        rnd = _r.Random(7)
        im = Image.new("RGB", (1216, 832), (90, 120, 150))
        d = ImageDraw.Draw(im)
        for _ in range(60):                                  # some busy background, like a drawn panel
            x, y = rnd.randrange(1216), rnd.randrange(832)
            d.ellipse([x, y, x + rnd.randrange(20, 120), y + rnd.randrange(20, 120)],
                      fill=tuple(rnd.randrange(60, 200) for _ in range(3)))
        d.rectangle([508, 316, 708, 516], fill=(225, 25, 25), outline=(0, 0, 0), width=6)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        t0 = time.time()
        data = _llm_json("You check pictures. Answer only with JSON: {\"colour\": \"<the colour of the big "
                         "square in the middle>\"}",
                         [{"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                                                              + base64.b64encode(buf.getvalue()).decode()}},
                          {"type": "text", "text": "What colour is the square in the middle?"}], 200, 0.0, target=target)
        said = str(data.get("colour") or data).lower()
        took = time.time() - t0
        return (f"ok ({took:.0f} s for a panel-size picture)" if "red" in said else
                f"answers, but doesn't see the picture (said: {said[:40]!r})")
    except Exception as exc:  # noqa: BLE001
        return f"not answering pictures ({str(exc)[:160] or type(exc).__name__})"


def _vision_probe() -> None:
    mine = _VISION["round"]
    state = vision_test()
    if mine == _VISION["round"]:               # the model was changed meanwhile: this answer is about the old one
        _VISION.update(state=state, at=time.time(), busy=False)


def note_comic_vision(missed: int, total: int, why: str) -> None:
    """Record how the last comic's picture checks went, for the status line."""
    _VISION["comic"] = (time.time(), missed, total, why)


def vision_status(wait: bool = False) -> str:
    """The picture check's state, refreshed in the background at most every 10 minutes."""
    if not (_llm_ready() and PROMPT_LLM_VISION):
        return "off (no prompt LLM, or PROMPT_LLM_VISION=false)"
    if time.time() - _VISION["at"] > 600 and not _VISION["busy"]:
        _VISION["busy"] = True
        t = threading.Thread(target=_vision_probe, daemon=True)
        t.start()
        if wait:
            t.join(95)
    state = _VISION["state"]
    last = _VISION.get("comic")
    if last and last[1] and time.time() - last[0] < 6 * 3600:
        state += (f"; but the last comic got no answer for {last[1]} of {last[2]} panel(s) at "
                  f"{time.strftime('%H:%M', time.gmtime(last[0]))} UTC ({last[3]})")
    return state


def _llm_video_prompt(prompt: str, image: Optional[str] = None) -> str:
    """Expand a short video request with the official LTX-2 prompt guide, using the local LLM.
    The keyframe image is sent too when the LLM has vision (the image-to-video guide grounds on it)."""
    guides = json.loads((WORKFLOW_DIR / "ltx_prompt_guides.json").read_text())
    use_image = bool(image and PROMPT_LLM_VISION)
    system = guides["LTX2_I2V_SYSTEM_PROMPT" if use_image else "LTX2_T2V_SYSTEM_PROMPT"]
    text = f"User Raw Input Prompt: {prompt}."
    if use_image:
        mime = mimetypes.guess_type(image)[0] or "image/png"
        b64 = base64.b64encode(Path(image).read_bytes()).decode()
        content = [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}, {"type": "text", "text": text}]
    else:
        content = text
    out = llm_chat([{"role": "system", "content": system}, {"role": "user", "content": content}], 3000, 0.7)
    out = out.strip().strip('"').strip()
    if len(out) < 20:
        raise RuntimeError("prompt LLM returned an empty answer")
    return out[:4000]


def _video_prompt(jid: str, key: str, prompt: str, image: Optional[str]) -> tuple[str, Optional[str]]:
    """(prompt to render, warning). Cached in the job so a restart does not ask the LLM again."""
    job = _get(jid)
    cache = job.get("llm_prompts") or {}
    if key in cache:
        return cache[key], None
    try:
        text = _llm_video_prompt(prompt, image)
    except Exception as exc:  # noqa: BLE001  - never fail a render because the helper LLM is down
        log.warning("job %s: prompt LLM failed (%s); using the prompt as written", jid, exc)
        return prompt, f"local LLM prompt rewrite failed ({str(exc)[:120]}); used the prompt as written"
    cache[key] = text
    _update(jid, llm_prompts=cache)
    return text, None


# ---------------------------------------------------------------- ComfyUI execution


def _comfy_submit_error(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except Exception:  # noqa: BLE001
        return f"HTTP {resp.status_code}: {resp.text[:300]}"
    parts = []
    err = data.get("error") or {}
    if err.get("message"):
        parts.append(err["message"] + (f" ({err['details']})" if err.get("details") else ""))
    for nid, ne in (data.get("node_errors") or {}).items():
        for e in ne.get("errors", []):
            parts.append(f"node {nid} {ne.get('class_type', '')}: {e.get('message', '')} {e.get('details', '')}".strip())
    return "; ".join(parts)[:800] or f"HTTP {resp.status_code}"


def _poll_gap(elapsed: float) -> float:
    """5.62.4: how long to wait before asking ComfyUI again. A flat 2 s cost every step a second on average after it
    finished, more than the work itself for the short steps (frame grabs, judges, UltraTex's frame step); the job
    API is a cheap local call, so short steps are polled often and long ones every 2 s."""
    return 0.25 if elapsed < 5 else 0.5 if elapsed < 30 else 1.0 if elapsed < 120 else 2.0


def _wait(client: httpx.Client, jid: str, pid: str) -> dict:
    """Poll ComfyUI's job API until the prompt finishes; returns its /history entry."""
    limit = _run_timeout(_get(jid) or {})
    started = time.time()
    deadline = started + limit
    missing = 0
    while time.time() < deadline:
        if (_get(jid) or {}).get("status") == "cancelled":
            raise JobCancelled()
        # ComfyUI >= 0.40 job API: pending / in_progress / completed / failed / cancelled, 404 if unknown
        resp = client.get(f"/api/jobs/{pid}")
        if resp.status_code == 404:
            missing += 1
            if missing >= 5:
                raise RuntimeError("ComfyUI lost this job (not queued, running or finished; was ComfyUI restarted?)")
        elif resp.status_code == 200:
            missing = 0
            state = resp.json()
            status = state.get("status")
            if status == "completed":
                for _ in range(5):                   # 5.51: the history entry can lag the status by a moment
                    hist = client.get(f"/history/{pid}").json() or {}
                    if pid in hist:
                        return hist[pid]
                    time.sleep(1)
                raise RuntimeError("ComfyUI finished this step but kept no record of its outputs; run the job again")
            if status == "failed":
                err = state.get("execution_error") or {}
                raise RuntimeError(
                    "ComfyUI error: "
                    + f"{err.get('node_type', '?')}: {err.get('exception_type', '')}: {err.get('exception_message', '')}".strip()[:800]
                )
            if status == "cancelled":
                raise JobCancelled()
        time.sleep(_poll_gap(time.time() - started))
    _comfy_cancel_prompt(client, pid)            # or it keeps the GPU and the next jobs time out behind it
    raise RuntimeError(f"timed out after {limit} seconds")


def _run_timeout(job: dict) -> int:
    """Seconds one ComfyUI run may take. A video clip longer than 10 s gets proportionally more."""
    if (job.get("params") or {}).get("dfr"):   # 5.58: three passes; 10 s at 720p is about half an hour here
        return int(max(JOB_TIMEOUT, 900 + float(job["params"].get("duration") or 5) * 300))
    if job.get("workflow") in ("ltx", "wan"):
        try:
            return int(JOB_TIMEOUT * max(1.0, float((job.get("params") or {}).get("duration") or 0) / 10.0))
        except (TypeError, ValueError):
            pass
    p = job.get("params") or {}
    if job.get("workflow") == "speech" and p.get("engine") in ("drama", "ming"):
        # one prompt speaks every line; Drama 3 is slower than real time here and loads 36 GB first (5.45.2)
        chars = sum(len(str(l.get("text") or "")) for l in p.get("lines") or [])
        per = 6.0 if p["engine"] == "drama" else 2.0          # seconds of work per second of speech (generous)
        return int(max(JOB_TIMEOUT, 600 + chars / 14.0 * per))
    return max(JOB_TIMEOUT, RUN_TIMEOUTS.get(job.get("workflow"), 0))       # 5.67.0: compared here, as JOB_TIMEOUT can change


# How long a job waits for ComfyUI to come back when it goes away mid-job (a crash or a restart): it restarts on its
# own in a minute or two; the job then submits its step again instead of failing (round-6 chat test: a 48-minute film
# was lost to two quick "Connection refused" tries).
COMFY_DOWN_WAIT = int(os.environ.get("COMFY_DOWN_WAIT", "900") or 900)
COMFY_DOWN_RETRIES = 2


def _comfy_down(exc: BaseException) -> bool:
    """Is this error ComfyUI being unreachable (stopped, restarting), rather than a fault in the job?"""
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadError,
                        httpx.WriteError, ConnectionError)):
        return True
    t = str(exc)
    return ("Connection refused" in t or "Errno 111" in t or "lost this job" in t
            or "Server disconnected" in t or "Connection reset" in t)


def _wait_comfy_back(client: httpx.Client, jid: str, why: str) -> None:
    """Wait (up to COMFY_DOWN_WAIT) until ComfyUI answers again; the job shows that it is waiting, and a cancel ends
    the wait. Raises when it doesn't come back in time."""
    start = time.time()
    log.warning("job %s: ComfyUI went away (%s); waiting up to %d s for it to come back", jid, why, COMFY_DOWN_WAIT)
    prog = (_get(jid) or {}).get("progress")
    while time.time() - start < COMFY_DOWN_WAIT:
        if (_get(jid) or {}).get("status") == "cancelled":
            raise JobCancelled()
        try:
            r = client.get("/system_stats", timeout=5)
            if r.status_code == 200:
                time.sleep(10)                         # let it finish starting (nodes, models list)
                log.info("job %s: ComfyUI is back after %d s; trying the step again", jid, time.time() - start)
                _update(jid, progress=prog)
                _ltx_loaded["family"] = None
                return
        except Exception:  # noqa: BLE001
            pass
        j = _get(jid) or {}
        _update(jid, progress=f"ComfyUI went away and is restarting; waiting for it ({int(time.time() - start)} s)",
                **({"status": "running", "started": j.get("started") or now()} if j.get("status") == "queued" else {}))
        time.sleep(10)
    raise RuntimeError(f"ComfyUI went away during this job ({why}) and didn't come back within "
                       f"{COMFY_DOWN_WAIT // 60} minutes. For long videos and foley, Retry (same seed) in the console "
                       "continues from the finished windows; other jobs start again")


def _comfy_exec(client: httpx.Client, jid: str, key: str, make_graph) -> dict:
    """Run one ComfyUI prompt for a job, waiting out a ComfyUI restart (it submits the step again once ComfyUI is back,
    up to COMFY_DOWN_RETRIES times)."""
    for attempt in range(COMFY_DOWN_RETRIES + 1):
        try:
            return _comfy_exec_once(client, jid, key, make_graph)
        except JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            if not _comfy_down(exc) or attempt == COMFY_DOWN_RETRIES:
                raise
            _update(jid, pending=None)
            _wait_comfy_back(client, jid, str(exc)[:120])
            j = _get(jid) or {}
            notes = list(j.get("comfy_restarts") or []) + [f"{now()} during {key}"]
            _update(jid, comfy_restarts=notes)
    raise RuntimeError("unreachable")


def _comfy_cancel_prompt(client: Optional[httpx.Client], pid: Optional[str]) -> None:
    """Interrupt (if running) or dequeue (if waiting) one ComfyUI prompt; never raises."""
    if not pid:
        return
    try:
        if client is None:
            with httpx.Client(base_url=COMFY_URL, timeout=15) as c:
                c.post(f"/api/jobs/{pid}/cancel")
        else:
            client.post(f"/api/jobs/{pid}/cancel", timeout=15)
    except Exception as exc:  # noqa: BLE001
        log.warning("cancel of ComfyUI prompt %s failed: %s", pid, exc)


def _comfy_exec_once(client: httpx.Client, jid: str, key: str, make_graph) -> dict:
    """Run one ComfyUI prompt for a job. Remembers the prompt id under `key`, so after a restart of this
    container it waits for the same prompt instead of submitting it twice."""
    job = _get(jid)
    pend = job.get("pending") or {}
    pid = pend.get("prompt_id") if pend.get("key") == key else None
    if pid and client.get(f"/api/jobs/{pid}").status_code == 404:
        pid = None
    if not pid:
        graph = make_graph()
        fam = ltx_family(graph)
        if fam and _ltx_loaded["family"] and fam != _ltx_loaded["family"]:
            log.info("job %s switches %s -> %s: unloading the other LTX first", jid, _ltx_loaded["family"], fam)
            _comfy_free(client)
        if fam:
            _ltx_loaded["family"] = fam
        _ram_guard(client, jid)
        _polish_graph(client, jid, graph)
        _free_before_decode(client, jid, graph)
        resp = client.post("/prompt", json={"prompt": graph, "client_id": CLIENT_ID})
        if resp.status_code != 200:
            raise RuntimeError("ComfyUI rejected the job: " + _comfy_submit_error(resp))
        pid = resp.json()["prompt_id"]
        fields = {"pending": {"key": key, "prompt_id": pid}, "prompt_id": pid}
        now_status = (_get(jid) or {}).get("status")
        if now_status == "cancelled":            # cancelled while the prompt was being sent: take it off ComfyUI too
            _comfy_cancel_prompt(client, pid)
            raise JobCancelled()
        if now_status != "running":
            fields.update(status="running", started=now())
        _update(jid, **fields)
        log.info("job %s step %s submitted as %s", jid, key, pid)
    try:
        entry = _wait(client, jid, pid)
    except Exception as exc:
        # 5.74.0: only a step that succeeded was cleared; a failed, cancelled or timed-out one left its prompt and pictures
        if is_private(job.get("library")):
            if not _comfy_down(exc):
                _comfy_settled(client, pid)
            _comfy_forget(client, jid, pid)
        raise
    _update(jid, pending=None)
    if is_private(job.get("library")):
        _comfy_forget(client, jid, pid)
    return entry


def _comfy_settled(client: httpx.Client, pid: str, limit: float = 30) -> None:
    """Wait until ComfyUI is done with a prompt that is being cancelled: it writes its history entry at the very end."""
    end = time.time() + limit
    while time.time() < end:
        try:
            r = client.get(f"/api/jobs/{pid}", timeout=5)
            if r.status_code == 404 or (r.json() or {}).get("status") not in ("pending", "in_progress"):
                return
        except Exception:  # noqa: BLE001
            return
        time.sleep(1)


# 5.51.3: 5, was 10. ComfyUI 0.49 caches models until only its --cache-ram headroom is left (10 GB by default on this
# box), so free RAM normally sits near 10 GB; a 10 GB guard here then released every model before nearly every step
# and each step reloaded them from disk. The guard is for emergencies only; set ComfyUI's own headroom with --cache-ram.
COMFY_MIN_FREE_RAM_GB = float(os.environ.get("COMFY_MIN_FREE_RAM_GB", "5"))
# 5.61.4: the card ComfyUI must be on (part of its name, e.g. "4060"); empty = no check. After the move to the X299
# board the cards enumerated in a new order and CUDA_VISIBLE_DEVICES '0' put ComfyUI on a 2080 Ti beside Strata.
EXPECT_GPU = os.environ.get("EXPECT_GPU", "").strip()


def wrong_gpu(stats: dict) -> Optional[str]:
    """The card ComfyUI reports when it is not EXPECT_GPU, else None."""
    if not EXPECT_GPU:
        return None
    try:
        name = str(((stats.get("devices") or [])[0]).get("name") or "")
    except Exception:  # noqa: BLE001
        return None
    clean = re.sub(r"^cuda:\d+\s*", "", name).split(" : ")[0].strip()      # "cuda:0 NVIDIA ... : cudaMallocAsync"
    return None if not name or EXPECT_GPU.lower() in name.lower() else clean


def wrong_gpu_message(card: str) -> str:
    return (f"ComfyUI is on the wrong graphics card ({card}; EXPECT_GPU={EXPECT_GPU}). Set CUDA_VISIBLE_DEVICES in "
            f"the compose file to the {EXPECT_GPU}'s UUID (nvidia-smi --query-gpu=index,name,uuid --format=csv) and "
            "restart the app.")


# 5.51: other processes on the card (a node pack's own worker, a desktop session, a transcode) leave ComfyUI too little room; a
# language model step (prompt enhancement) then streams its weights over the PCIe link for every word it writes.
VRAM_OUTSIDE_WARN_GB = float(os.environ.get("VRAM_OUTSIDE_WARN_GB", "3"))


def vram_outside_gb(stats: dict) -> tuple[float, float]:
    """(GB of the graphics card held outside ComfyUI, GB ComfyUI can use) from /system_stats; (0, 0) if unknown.
    ComfyUI reports vram_free = free on the card + free inside its own pool, and torch_vram_total = its pool."""
    try:
        d = (stats.get("devices") or [])[0]
        total, pool = float(d["vram_total"]), float(d["torch_vram_total"])
        card_free = float(d["vram_free"]) - float(d.get("torch_vram_free") or 0)
        outside = max(0.0, total - card_free - pool)
        return outside / 1e9, (total - outside) / 1e9
    except Exception:  # noqa: BLE001
        return 0.0, 0.0


VRAM_NOTE = "Another process holds {out:.1f} GB of the graphics card (ComfyUI can use {mine:.1f} GB)"


_worker_release = {"at": 0.0, "busy": False}


def _release_workers(client: httpx.Client, jid: str) -> None:
    """When part of the card is held outside ComfyUI, first ask the node packs that run in their own worker process
    (Hunyuan3D-Part: P3-SAM, X-Part) to let go of their models; at most every 10 minutes."""
    if _worker_release["busy"] or time.time() - _worker_release["at"] < 600:
        return
    mod = sys.modules.get("assembly3d")
    if mod is None or not hasattr(mod, "release_part_models"):
        return
    _worker_release.update(busy=True, at=time.time())
    try:
        if mod.release_part_models(client, jid):
            log.info("job %s: asked the 3D part worker to release its models", jid)
    finally:
        _worker_release["busy"] = False


def _ram_guard(client: httpx.Client, jid: str) -> None:
    """Before a prompt: when the box has less than COMFY_MIN_FREE_RAM_GB of RAM available (ComfyUI keeps every model
    it loaded in RAM, and Strata shares the box), release ComfyUI's models first. 5.45.3 test: with 1.5 GB free a
    20 s short film took over 80 minutes, the clips crawling while memory was swapped. 5.51: also notes on the job
    when another program holds part of the graphics card."""
    try:
        stats = client.get("/system_stats", timeout=10).json()
        free = float(stats["system"]["ram_free"]) / 1e9
    except Exception:  # noqa: BLE001
        return
    card = wrong_gpu(stats)
    if card:                     # 5.61.4: fail at once rather than fill a card another service (Strata) is using
        raise RuntimeError(wrong_gpu_message(card))
    out, mine = vram_outside_gb(stats)
    if VRAM_OUTSIDE_WARN_GB > 0 and out >= VRAM_OUTSIDE_WARN_GB:
        notes = list(_get(jid).get("notes") or [])
        if not any(str(n).startswith("Another process holds") for n in notes):
            note = VRAM_NOTE.format(out=out, mine=mine) + ": steps run slower; nvidia-smi on the host shows which one."
            log.warning("job %s: %s", jid, note)
            _update(jid, notes=notes + [note])
        _release_workers(client, jid)
    if COMFY_MIN_FREE_RAM_GB <= 0:
        return
    if free < COMFY_MIN_FREE_RAM_GB:
        log.info("job %s: only %.1f GB of RAM available; releasing ComfyUI's models before the next step", jid, free)
        _comfy_free(client)
        _ltx_loaded["family"] = None


_free_node = {"at": 0.0, "ok": False}


def free_node_installed(client: httpx.Client) -> bool:
    """Whether ComfyUI has the MediaGenFreeVRAM node (ComfyUI-MediaGen pack); asked again every 5 minutes, so an
    add-on install followed by a ComfyUI restart is picked up without restarting media-mcp."""
    if freevram is None:
        return False
    if time.time() - _free_node["at"] > 300:
        try:
            r = client.get(f"/object_info/{freevram.NODE}", timeout=10)
            _free_node["ok"] = r.status_code == 200 and freevram.NODE in (r.json() or {})
        except Exception:  # noqa: BLE001
            _free_node["ok"] = False
        _free_node["at"] = time.time()
    return _free_node["ok"]


_node_cache: dict = {}


def comfy_has_node(client: httpx.Client, cls: str) -> bool:
    """Whether ComfyUI has a node class; each answer is kept for 5 minutes."""
    hit = _node_cache.get(cls)
    if hit and time.time() - hit[0] < 300:
        return hit[1]
    try:
        r = client.get(f"/object_info/{cls}", timeout=10)
        ok = r.status_code == 200 and cls in (r.json() or {})
    except Exception:  # noqa: BLE001
        ok = False
    _node_cache[cls] = (time.time(), ok)
    return ok


_opt_cache: dict = {}


def comfy_node_options(client: httpx.Client, cls: str, inp: str) -> list:
    """The choices of a COMBO input of a ComfyUI node (empty when the node or input is missing); kept 5 minutes."""
    key = (cls, inp)
    hit = _opt_cache.get(key)
    if hit and time.time() - hit[0] < 300:
        return hit[1]
    opts: list = []
    try:
        r = client.get(f"/object_info/{cls}", timeout=10)
        info = (r.json() or {}).get(cls) or {} if r.status_code == 200 else {}
        spec = {**(info.get("input") or {}).get("required", {}), **(info.get("input") or {}).get("optional", {})}.get(inp)
        if isinstance(spec, list) and spec:
            first = spec[0]
            if isinstance(first, list):
                opts = list(first)
            elif first == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
                opts = list(spec[1].get("options") or [])
    except Exception:  # noqa: BLE001
        opts = []
    _opt_cache[key] = (time.time(), opts)
    return opts


def _polish_graph(client: httpx.Client, jid: str, graph: dict) -> None:
    """Per-model quality settings (polish.py): video VAEs in bf16, SeedVR2 colour correction."""
    if polish is None:
        return
    try:
        notes = polish.polish(graph, lambda c: comfy_has_node(client, c),
                              lambda c, i: comfy_node_options(client, c, i))
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: quality settings not applied: %s", jid, exc)
        _note(jid, "The per-model quality settings (video decode precision, upscaler colour correction) could not be "
                   f"applied to a step ({type(exc).__name__}: {str(exc)[:100]}); it ran on the model's defaults.")
        return
    if notes:
        log.info("job %s: %s", jid, "; ".join(notes))


def _free_before_decode(client: httpx.Client, jid: str, graph: dict) -> None:
    """FREE_BEFORE_DECODE (on by default): unload every model from VRAM right before each big decode (see
    freevram.py). Only when ComfyUI has the node, so a graph never fails on an older pack."""
    if freevram is None or not freevram.enabled() or not free_node_installed(client):
        return
    try:
        added = freevram.add_free_vram(graph)
        # 5.65.1: and before sampling with a model larger than the card (it was loaded beside the text encoder and
        # got a third of the card; see freevram.py)
        first = freevram.add_free_before_sampling(graph) if freevram.sampling_enabled() else 0
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: could not add the free-VRAM steps: %s", jid, exc)
        return
    if added or first:
        log.info("job %s: %d free-VRAM step(s) before the decodes, %d before sampling", jid, added, first)


def _comfy_forget(client: httpx.Client, jid: str, pid: str) -> None:
    """A private library's job leaves nothing behind in ComfyUI: its entry (prompt and graph) is taken out of
    ComfyUI's history, and the pictures it uploaded into ComfyUI's input folder are deleted."""
    try:
        client.post("/history", json={"delete": [pid]}, timeout=15)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not clear a private job from ComfyUI's history: %s", exc)
    inp = Path(os.environ.get("COMFY_INPUT_DIR", "/comfy-input"))
    if inp.is_dir():
        for f in inp.glob(f"mcp_{jid}_*"):
            try:
                f.unlink()
            except OSError:
                pass


# ComfyUI keeps every model it loaded in system RAM after a job (fast restarts, but 15-25 GB held while idle).
# After this many idle seconds with nothing queued on the GPU lane, ask it to unload models and drop its caches.
COMFY_IDLE_FREE_SECONDS = int(os.environ.get("COMFY_IDLE_FREE_SECONDS", "600") or 0)
# 5.63.0: counted from the start of this process, not only from the first GPU job. Most updates restart media-mcp
# alone, and ComfyUI then kept the 15-25 GB it had cached until somebody queued a GPU job.
_gpu_last_used: dict = {"t": time.time()}
# 5.63.0: held while the idle release runs and taken by the GPU worker before it starts a job, so a job never submits
# its first prompt in the middle of a release (the release then unloaded the models 20 s into that job).
_idle_free_lock = threading.Lock()


def idle_free_once(client: httpx.Client) -> bool:
    """One look by the idle timer; True when it asked ComfyUI to release."""
    with _idle_free_lock:
        t = _gpu_last_used["t"]
        if not (COMFY_IDLE_FREE_SECONDS > 0 and t and not CURRENT_JOB.get("id") and _queue.empty()
                and time.time() - t >= COMFY_IDLE_FREE_SECONDS):
            return False
        _gpu_last_used["t"] = None
        if _comfy_free(client, release_ram=True) is False:
            # 5.63.0: ComfyUI was running a prompt of its own (its page, or a CPU-lane step): look again after
            # another idle period instead of never (the timer was only set again by the next GPU job)
            _gpu_last_used["t"] = time.time()
            log.info("GPU lane idle %d s, but ComfyUI is running a prompt: its RAM is released later",
                     COMFY_IDLE_FREE_SECONDS)
            return False
        log.info("GPU lane idle %d s: asked ComfyUI to release its models and RAM", COMFY_IDLE_FREE_SECONDS)
        return True


def idle_free_loop() -> None:
    client = httpx.Client(base_url=COMFY_URL, timeout=30)
    while True:
        time.sleep(30)
        try:
            idle_free_once(client)
        except Exception as exc:  # noqa: BLE001        the timer's thread must not end
            log.warning("idle release failed: %s", exc)


WORK_KEEP_DAYS = float(os.environ.get("WORK_KEEP_DAYS", "3"))


def _older_than(stamp, days: float) -> bool:
    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(str(stamp))).total_seconds() > days * 86400
    except (TypeError, ValueError):
        return True


# 5.74.0: the job list only ever grew. 0 (the default) keeps every job
JOB_KEEP_DAYS = float(os.environ.get("JOB_KEEP_DAYS", "0") or 0)


def drop_old_jobs() -> int:
    """Records of jobs that ended more than JOB_KEEP_DAYS ago leave the list, their steps with them; the files stay."""
    if JOB_KEEP_DAYS <= 0:
        return 0
    private = private_names()
    with _lock:
        old = [j["id"] for j in _jobs.values() if j.get("status") in ("done", "failed", "cancelled") and not j.get("parent")
               and not j.get("project") and j.get("library") not in private and _older_than(j.get("finished"), JOB_KEEP_DAYS)
               and j["id"] not in CURRENT_JOB.values()]
        todo, gone = list(old), set()
        while todo:
            jid = todo.pop()
            if jid not in gone and (jid in _jobs):
                gone.add(jid)
                todo += [c for c in _jobs[jid].get("children") or [] if isinstance(c, str)]
        for jid in gone:
            _jobs.pop(jid, None)
            _job_file(jid).unlink(missing_ok=True)
    if gone:
        log.info("%d job record(s) older than %g days left the list; their files stay", len(gone), JOB_KEEP_DAYS)
    return len(gone)


def sweep_work() -> dict:
    """Reclaim what long runners leave behind (5.45.2): work/<job> folders of finished, deleted or long-failed jobs,
    and the frames / audio parts of the steps of jobs that failed or were cancelled more than WORK_KEEP_DAYS ago (kept
    until then so a retry with the same seed continues from them)."""
    freed = {"folders": 0, "files": 0}
    root = STATE_DIR / "work"
    if root.is_dir():
        for d in root.iterdir():
            if not d.is_dir():
                continue
            j = _get(d.name.split("_")[0])
            st = (j or {}).get("status")
            if st in ("queued", "running"):
                continue
            if j is None or st == "done" or _older_than(j.get("finished"), WORK_KEEP_DAYS):
                shutil.rmtree(d, ignore_errors=True)
                freed["folders"] += 1
    with _lock:
        stale = [dict(j) for j in _jobs.values() if j.get("status") in ("failed", "cancelled") and j.get("prod")
                 and not j.get("swept") and _older_than(j.get("finished"), WORK_KEEP_DAYS)]
    for j in stale:
        for cid in (j.get("prod") or {}).values():
            c = _get(cid) if isinstance(cid, str) else None
            for f in list((c or {}).get("frames") or []) + [(c or {}).get("audio_file")]:
                if f and Path(f).is_file():
                    Path(f).unlink(missing_ok=True)
                    freed["files"] += 1
        _update(j["id"], swept=True)
    if freed["folders"] or freed["files"]:
        log.info("work sweep: removed %d work folder(s) and %d leftover step file(s)", freed["folders"], freed["files"])
    return freed


def work_sweep_loop() -> None:
    while True:
        try:
            sweep_work()
            drop_old_jobs()
        except Exception as exc:  # noqa: BLE001
            log.warning("work sweep failed: %s", exc)
        try:
            import libtrash
            libtrash.purge()                   # 5.57: library trash groups past LIB_TRASH_KEEP_DAYS
        except Exception as exc:  # noqa: BLE001
            log.warning("library trash purge failed: %s", exc)
        time.sleep(6 * 3600)


def _comfy_free(client: httpx.Client, release_ram: bool = False) -> Optional[bool]:
    """Ask ComfyUI to unload every model and release cached VRAM (/free). release_ram (5.62.2, the idle timer): hand
    system RAM back too through ComfyUI-MediaGen's /mediagen/release_ram (its pinned-host cache and heap, which /free
    leaves), falling back to /free on an older image. Between a job's stages the plain /free is enough.
    5.63.0: False when ComfyUI refused because a prompt is running (nothing was released), else None."""
    if not release_ram:
        try:
            client.post("/free", json={"unload_models": True, "free_memory": True}, timeout=30)
        except Exception as exc:  # noqa: BLE001
            log.warning("ComfyUI /free failed: %s", exc)
        return
    try:
        r = client.post("/mediagen/release_ram", timeout=60)
        if r.status_code == 200:
            rep = r.json() or {}
            log.info("ComfyUI released its models and RAM: %.1f -> %.1f GB", rep.get("rss_before_gb", -1),
                     rep.get("rss_after_gb", -1))
            return
        if r.status_code == 409:
            return False                            # a prompt started in the meantime: nothing to free now
        if r.status_code >= 500:                    # 5.63.0: the add-on's own error (a CUDA error), said as it is
            log.warning("ComfyUI /mediagen/release_ram answered HTTP %s: %s", r.status_code,
                        str(getattr(r, "text", ""))[:200])
    except Exception as exc:  # noqa: BLE001
        log.warning("ComfyUI /mediagen/release_ram failed: %s", exc)
    try:
        client.post("/free", json={"unload_models": True, "free_memory": True}, timeout=30)
    except Exception as exc:  # noqa: BLE001
        log.warning("ComfyUI /free failed: %s", exc)


# a true-peak-safe limiter for a song carried into a video as it is: oversampled 4x so peaks between samples are caught,
# about -1.4 dBFS, so the AAC encode stays under -1 dBTP (the quality check's limit); quiet passages are untouched
TP_LIMIT = ("aformat=sample_fmts=dbl:sample_rates=192000:channel_layouts=stereo,alimiter=limit=0.85:attack=5:release=50:"
            "level=false,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo")   # layouts pinned (ffmpeg 5.1)


def _wait_vram(client: httpx.Client, timeout: float = 120, slack_gb: float = 3.0) -> bool:
    """After another GPU process (the puppet or rig service) stops: wait until the card is really free again (at most
    slack_gb in use, ComfyUI's own models released). A killed process can hold its memory for some seconds after it
    reports stopped, and a ComfyUI job started in that window fails to load its models. True when free."""
    end = time.time() + timeout
    _comfy_free(client)
    while True:
        try:
            dev = (client.get("/system_stats", timeout=10).json().get("devices") or [{}])[0]
            total, free = float(dev.get("vram_total") or 0), float(dev.get("vram_free") or 0)
            if not total or total - free <= slack_gb * 1024 ** 3:      # no device figures (CPU ComfyUI): nothing to wait for
                return True
        except Exception:  # noqa: BLE001
            pass
        if time.time() > end:
            log.warning("the GPU still had memory in use %d s after the other service stopped", timeout)
            return False
        time.sleep(3)


def _outputs(entry: dict, key: str) -> list[dict]:
    """Saved output files (type 'output') of a history entry, e.g. key='images' or 'audio'."""
    return [it for out in entry.get("outputs", {}).values() for it in (out.get(key) or [])
            if isinstance(it, dict) and it.get("type", "output") == "output"]


def _enhanced_prompts(entry: dict) -> list[str]:
    texts = [t for out in entry.get("outputs", {}).values() for t in (out.get("text") or []) if isinstance(t, str)]
    return [t for t in texts if t.strip()]


def _take(item: dict, dest: Path) -> Path:
    """Move a ComfyUI output file to dest and tidy the per-job folder ComfyUI wrote into."""
    src = OUTPUT_ROOT / COMFY_OUTPUT_SUBDIR / item.get("subfolder", "") / item["filename"]
    if not src.is_file():
        raise RuntimeError(f"output file not found at {src}")
    shutil.move(str(src), dest)
    mcp_root = (OUTPUT_ROOT / COMFY_OUTPUT_SUBDIR / "mcp").resolve()
    parent = src.parent.resolve()
    while parent != mcp_root and parent.is_relative_to(mcp_root):   # only tidy our own mcp/<job>/ folders
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent
    return dest


def loop_plan(seconds: float, bpm: float, beats_per_bar: int = 4, room: float = 3.0) -> tuple[float, float]:
    """(loop length, crossfade) for a seamless game loop: a whole number of bars near `seconds`, and an equal-power
    crossfade of half a bar (at most 2 s) taken from the audio just after the loop point; `room` is how much audio
    there is after `seconds`."""
    bar = 60.0 / float(bpm) * int(beats_per_bar)
    xf = min(bar / 2, 2.0)
    n = max(1, round(seconds / bar))
    while n > 1 and n * bar + xf > seconds + room:
        n -= 1
    return round(n * bar, 4), round(xf, 4)


def make_loop(src: Path, out: Path, length: float, xfade: float, sr: int = 48000) -> Path:
    """Cut `length` seconds (a bar boundary) and fold the `xfade` seconds that follow back over the start with an
    equal-power crossfade (sin/cos), so the file repeats without a click or a gap. Written as FLAC."""
    import numpy as np
    raw = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(src), "-f", "f32le",
                          "-ac", "2", "-ar", str(sr), "-"], capture_output=True, timeout=600)
    if raw.returncode != 0:
        raise RuntimeError("loop: could not decode the audio")
    a = np.frombuffer(raw.stdout, dtype=np.float32).reshape(-1, 2).copy()
    ln, xs = int(round(length * sr)), int(round(xfade * sr))
    if len(a) < ln + xs:
        raise RuntimeError(f"loop: needs {length + xfade:.2f} s of audio, got {len(a) / sr:.2f} s")
    head, tail = a[:ln].copy(), a[ln:ln + xs]
    t = np.linspace(0.0, 1.0, xs, dtype=np.float32)[:, None]
    head[:xs] = head[:xs] * np.sin(t * np.pi / 2) + tail * np.cos(t * np.pi / 2)
    head = np.clip(head, -1.0, 1.0)
    res = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "f32le", "-ac", "2",
                          "-ar", str(sr), "-i", "-", "-c:a", "flac", str(out)], input=head.tobytes(),
                         capture_output=True, timeout=600)
    if res.returncode != 0:
        raise RuntimeError("loop: could not write " + out.name)
    return out


# ---------------------------------------------------------------- finishers


def finish_audio(jid: str, entry: dict, alternates: Optional[list] = None, quality_report: Optional[dict] = None) -> None:
    job = _get(jid)
    audio = _outputs(entry, "audio")
    if not audio:
        raise RuntimeError("ComfyUI finished but returned no audio file")
    dest_dir = _dest(job["library"], job["kind"])
    base = f"{job['name']}_{jid[:8]}"
    master = _take(audio[0], dest_dir / f"{base}.flac")
    alt_files = {}
    weak: list = []                                  # 5.63.0: failed steps that left a weaker result, said on the job
    for k, item in enumerate(alternates or [], 1):   # 5.53: the best level's runners-up (as rendered), best first
        try:
            alt_files[f"alt{k}_flac"] = _url(_take(item, dest_dir / f"{base}_alt{k}.flac"))
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: alternate %d not kept: %s", jid, k, exc)
            _note(jid, f"Alternate {k} could not be saved ({str(exc)[:100]}); the main file is complete.")
    if quality_report:
        _update(jid, quality=quality_report)
    sp = (job["params"].get("post") or {}).get("splice")
    if sp and engines30 is not None:              # 5.62: repaint_music keeps only its stretch of the new render
        render = master.with_name(master.stem + "_render.flac")
        master.replace(render)
        try:
            info = engines30.splice(sp["original"], render, master, float(sp["start"]), float(sp["end"]),
                                    float(sp.get("fade") or engines30.FADE_S))
            _update(jid, notes=list((_get(jid) or {}).get("notes") or []) + [
                f"Rendered {sp['start']:.1f}-{sp['end']:.1f} s again and spliced it in (rhythm match "
                f"{info['rhythm_match']:.2f}, level {info.get('gain_db', 0):+.1f} dB to match the song); the whole "
                f"new render is kept as _render.flac."])
            alt_files["render_flac"] = _url(render)
        except ValueError as exc:
            render.replace(master)
            raise RuntimeError(f"repaint not spliced: {exc}")

    pad, wanted = job["params"].get("tail_pad", 0), job["params"].get("duration")
    loop_cfg = (job["params"].get("post") or {}).get("loop")
    loop_master, loop_len = None, 0.0
    if loop_cfg:                                 # from the untrimmed render: the crossfade needs the audio after the cut
        try:
            length, xf = loop_plan(float(wanted or loop_cfg["seconds"]), float(loop_cfg["bpm"]),
                                   int(loop_cfg.get("beats_per_bar") or 4), room=max(0.0, float(pad or 0) * 0.6))
            loop_master = make_loop(master, dest_dir / f"{base}_loop.flac", length, xf)
            loop_len = length
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: loop not made: %s", jid, exc)
            loop_master = None
            weak.append(f"the seamless loop that was asked for could not be made ({str(exc)[:120]}); the other "
                        "files are complete")
    if pad and wanted:  # drop the generation padding: back to the requested length, 0.1 s fade to avoid a click
        fade = min(0.1, wanted / 10)
        tmp = master.with_suffix(".trim.flac")
        res = _ffmpeg("-y", "-loglevel", "error", "-i", str(master), "-t", f"{wanted}",
                      "-af", f"afade=t=out:st={wanted - fade}:d={fade}", str(tmp))
        if res.returncode == 0:
            tmp.replace(master)
        else:
            tmp.unlink(missing_ok=True)
            log.warning("trim failed for %s: %s", jid, res.stderr[-300:])
            weak.append(f"the end could not be trimmed: the audio runs up to {float(pad):g} s past the "
                        f"{float(wanted):g} s asked for and has no fade-out")

    _master_peak_safe(jid, master)
    levels = _levels(master)
    warning = _quality_warning(levels)

    post = job["params"].get("post", {})
    game_src, steps = _game_ready(master, job["kind"], post.get("normalize", True), post.get("trim_silence", True),
                                  job.get("library"))
    files = {"flac": _url(master)}
    for ext in ("ogg", "mp3"):
        out = dest_dir / f"{base}.{ext}"
        if _game_copy(game_src, out, ext, master):
            files[ext] = _url(out)
        else:
            log.warning("%s conversion failed for %s", ext, jid)
            weak.append(f"the {ext.upper()} copy could not be encoded and is missing; the FLAC is complete")
    for tmp in (master.with_suffix(".work.wav"), master.with_suffix(".norm.wav")):
        tmp.unlink(missing_ok=True)
    if loop_master is not None and loop_master.is_file():
        files["loop_flac"] = _url(loop_master)
        lsrc, _ = _game_ready(loop_master, job["kind"], post.get("normalize", True), False, job.get("library"),
                              one_gain=True)
        lout = dest_dir / f"{base}_loop.ogg"
        if _game_copy(lsrc, lout, "ogg", loop_master):
            files["loop_ogg"] = _url(lout)
        else:
            weak.append("the OGG copy of the loop could not be encoded and is missing; the loop's FLAC is complete")
        for tmp in (loop_master.with_suffix(".work.wav"), loop_master.with_suffix(".norm.wav")):
            tmp.unlink(missing_ok=True)
        steps = steps + [f"seamless loop: {loop_len:g} s (whole bars at {loop_cfg['bpm']} BPM, equal-power crossfade at the seam), OGG"]
    files.update(alt_files)
    for w in weak:                                # 5.63.0: as notes and in the warning (it was a log line only)
        _note(jid, w[0].upper() + w[1:] + ".")
    warning = "; ".join(x for x in [warning] + weak if x) or None

    _sidecar(master, job, levels=levels, game_copy_processing=steps, warning=warning)
    _update(jid, status="done", finished=now(), files=files, levels=levels, warning=warning, processing=steps)
    log.info("job %s done: %s", jid, master.name)


def _master_peak_safe(jid: str, master: Path) -> None:
    """5.45.7: a song master that peaks above -1 dBTP between samples (MiniMax gave +1.4) is turned down so it peaks at
    -1 dBTP; only the gain changes, nothing is compressed or limited. 5.45.8: voice lines too, any file type."""
    try:
        r = _ffmpeg("-hide_banner", "-nostats", "-i", str(master), "-af", "ebur128=peak=true", "-f", "null", "-")
        m = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r.stderr or "")
        tp = float(m[-1]) if m else None
        if tp is None or tp <= -0.9:
            return
        tmp = master.with_name(master.stem + ".peak" + master.suffix)
        res = _ffmpeg("-y", "-loglevel", "error", "-i", str(master), "-af", f"volume=-{tp + 1.0:.2f}dB", str(tmp))
        if res.returncode == 0:
            tmp.replace(master)
            log.info("job %s: master true peak %+.1f dBTP turned down by %.1f dB", jid, tp, tp + 1.0)
        else:
            tmp.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        log.info("job %s: master peak check skipped: %s", jid, exc)


OUTLINE_KEEP = os.environ.get("OUTLINE_KEEP", "1").strip().lower() not in ("0", "off", "false", "no")
OUTLINE_DARK = 80          # luminance (0-255) under which an edge pixel counts as outline ink
OUTLINE_MAX_GROW = 0.5     # an outline adds at most this share of the cut-out's area (more: the background is dark)


def keep_outline(path) -> Optional[str]:
    """5.45.8: BiRefNet cuts off the thick dark outline of icons and stickers (5.45.4 run: the potion lost its black
    line). Dark pixels joined to the cut-out's edge, within about 4 % of the picture's size, are put back, on a
    light background only. Rewrites the PNG in place; returns a note when it changed anything."""
    if not OUTLINE_KEEP:
        return None
    try:
        import numpy as np
        from PIL import Image
        from scipy import ndimage
        im = Image.open(path)
        if im.mode != "RGBA":
            return None
        a = np.asarray(im).copy()
        rgb, alpha = a[..., :3].astype(np.float32), a[..., 3]
        lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        fg = alpha > 127
        if fg.sum() < 64 or fg.all():
            return None
        far = ~ndimage.binary_dilation(fg, iterations=max(4, int(0.04 * max(a.shape[:2]))))
        if far.sum() < 64 or float(np.median(lum[far])) < 140:
            return None                       # a dark or busy background: an outline can't be told from it
        dark = (lum < OUTLINE_DARK) & ~fg
        grown = fg.copy()
        for _ in range(max(3, int(0.04 * max(a.shape[:2])))):
            step = ndimage.binary_dilation(grown) & dark
            if not (step & ~grown).any():
                break
            grown |= step
        added = grown & ~fg
        n = int(added.sum())
        if n < 16 or n > OUTLINE_MAX_GROW * fg.sum():
            return None
        a[..., 3] = np.where(added, 255, alpha)
        Image.fromarray(a, "RGBA").save(path)
        return f"kept the dark outline the background removal cut off ({n} px)"
    except Exception as exc:  # noqa: BLE001
        log.info("outline keep skipped for %s: %s", path, exc)
        return None


def _upscale_alpha(job: dict, out: Path) -> None:
    """5.51: SeedVR2 works in RGB, so a cut-out came back on a solid background. Give the result the source's
    transparency, scaled up to match. Also refuse a black result (a known SeedVR2 int8 failure)."""
    from PIL import Image
    src = Path(((job.get("params") or {}).get("inputs") or {}).get("image") or "")
    with Image.open(out) as im:
        res = im.convert("RGB")
    if max(res.convert("L").getextrema()) < 8:
        out.unlink(missing_ok=True)
        raise RuntimeError("SeedVR2 returned a black picture; run it again, or with model 3b")
    if not src.is_file():
        return
    with Image.open(src) as s_im:
        if s_im.mode not in ("RGBA", "LA") and not (s_im.mode == "P" and "transparency" in s_im.info):
            return
        alpha = s_im.convert("RGBA").getchannel("A")
    if alpha.getextrema()[0] >= 255:
        return
    res.putalpha(alpha.resize(res.size, Image.LANCZOS))
    res.save(out)


IMAGE_DETAIL = os.environ.get("IMAGE_DETAIL", "on").strip().lower() not in ("off", "0", "false", "no")
HIRES_MIN_MP = 1.5        # 5.59: best-level pictures asked at this size or more also get a SeedVR2 x2 copy


def _detail_image(client: httpx.Client, jid: str, job: dict, entry: dict, alternates: list,
                  report: Optional[dict]) -> tuple:
    """5.59: at the best level, faces (YuNet) and hands (the vision judge's boxes) of the kept picture are repainted
    lightly by FLUX 3 Klein at twice their size and blended back; the touched-up picture is kept only when the judge
    prefers its close-ups, and the picture before is kept as an alternate. Returns (alternates, report)."""
    p = job.get("params") or {}
    if (not IMAGE_DETAIL or job.get("tool") not in ("generate_image", "edit_image") or _job_level(job) != "best"
            or p.get("cutout") or job.get("workflow") == "ideogram" or "gameassets" not in sys.modules):
        return alternates, report
    src = _image_src(entry)
    if src is None or not src.is_file():
        return alternates, report
    import detail as _d
    ask = _vision_ask()
    rep = dict(report or {"level": "best", "candidates": 1})
    try:
        regs = _d.regions(src, ask)
        if not regs:
            rep["detail"] = {"regions": 0}
            return alternates, rep
        _update(jid, progress=f"touching up {len(regs)} face(s)/hand(s) (FLUX 3 Klein at twice the size)")
        ga = sys.modules["gameassets"]
        work = studio_work(jid)
        seed = int(p.get("seed") or 0)

        def repaint(kind, crop, mask, key):
            return ga._comfy_step(client, jid, key, ga.build_klein_inpaint,
                                  {"prompt": _d.PROMPTS[kind] + " " + str(p.get("prompt") or "")[:200],
                                   "seed": seed + 31, "denoise": _d.DENOISE[kind]},
                                  {"image": str(crop), "mask": str(mask)})
        after = work / "detailed.png"
        n = _d.refine(src, after, regs, repaint)
        kinds = [k for k, _ in regs]
        verdict = _d.prefer_after(src, after, regs, ask) if n else None
        rep["detail"] = {"regions": len(regs), "faces": kinds.count("face"), "hands": kinds.count("hand"),
                         "repainted": n, "kept": bool(verdict),
                         "verdict": "after" if verdict else "before" if verdict is False else "undecided"}
        notes = list((_get(jid) or {}).get("notes") or [])
        if verdict:
            before = src.with_name(src.stem + "_before_detail" + src.suffix)
            shutil.copyfile(src, before)
            shutil.copyfile(after, src)
            alternates = list(alternates) + [dict(_outputs(entry, "images")[0], filename=before.name)]   # last
            notes.append(f"Faces and hands touched up ({kinds.count('face')} face(s), {kinds.count('hand')} hand(s)); "
                         "the picture before is kept as an alternate.")
        elif n and verdict is False:
            notes.append("A face and hand touch-up was tried, but the judge preferred the picture as it was.")
        elif n:                 # 5.61.3: a split or a tie is not a preference
            notes.append("A face and hand touch-up was tried, but the judge could not tell it was better (its pick "
                         "changed when the two were swapped, or it called them even), so the picture is unchanged.")
        _update(jid, notes=notes)
        return alternates, rep
    except JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: detail pass skipped (%s)", jid, exc)
        rep["detail"] = {"error": str(exc)[:200]}
        return alternates, rep


def studio_work(jid: str) -> Path:
    w = STATE_DIR / "work" / jid
    w.mkdir(parents=True, exist_ok=True)
    return w


def _hires_image(client: httpx.Client, jid: str, job: dict, entry: dict) -> Optional[dict]:
    """5.59: a best-level picture asked at HIRES_MIN_MP megapixels or more also gets a SeedVR2 7B x2 copy (hires),
    up to 4096 px on the long side. The main picture stays as rendered."""
    p = job.get("params") or {}
    if (job.get("tool") not in ("generate_image", "edit_image") or _job_level(job) != "best"
            or float(p.get("megapixels") or 1) < HIRES_MIN_MP or p.get("cutout") or "gameassets" not in sys.modules):
        return None
    src = _image_src(entry)
    if src is None or not src.is_file():
        return None
    try:
        info = _probe(src)
        if max(info.get("width") or 0, info.get("height") or 0) * 2 > 4096:
            return None
        _update(jid, progress="making a 2x high-resolution copy (SeedVR2 7B)")
        ga = sys.modules["gameassets"]
        got = ga._comfy_step(client, jid, "hires", build_seedvr2, {"scale": 2, "model": "7b", "seed": int(p.get("seed") or 0)},
                             {"image": str(src)})
        w, h = int(info.get("width") or 0) * 2, int(info.get("height") or 0) * 2
        _update(jid, notes=list((_get(jid) or {}).get("notes") or []) +       # 5.61.1: say so (it was silent)
                [f"A {w}x{h} copy upscaled 2x with SeedVR2 7B is saved as _hires.png."])
        return {"hires": str(got)}
    except JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: high-resolution copy skipped (%s)", jid, exc)
        _note(jid, f"The 2x high-resolution copy could not be made ({str(exc)[:120]}); the picture itself is "
                   "complete.")                   # 5.63.0: said on the job
        return None


def finish_image(jid: str, entry: dict, alternates: Optional[list] = None, quality_report: Optional[dict] = None,
                 extras: Optional[dict] = None) -> None:
    job = _get(jid)
    images = _outputs(entry, "images")
    if not images:
        raise RuntimeError("ComfyUI finished but returned no image")
    dest_dir = _dest(job["library"], "image")
    base = f"{job['name']}_{jid[:8]}"
    files = {}
    for i, item in enumerate(images):
        out = _take(item, dest_dir / (f"{base}.png" if i == 0 else f"{base}_{i + 1}.png"))
        files["png" if i == 0 else f"png{i + 1}"] = _url(out)
    # 5.63.0: a private library's age check (5.61) is made on every file below when the job is recorded as done
    # (_private_gate), not here on the main picture alone
    for k, item in enumerate(alternates or [], 1):     # 5.52: the best level's runners-up, best first
        try:
            files[f"alt{k}"] = _url(_take(item, dest_dir / f"{base}_alt{k}.png"))
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: alternate %d not kept: %s", jid, k, exc)
            _note(jid, f"Alternate {k} could not be saved ({str(exc)[:100]}); the main picture is complete.")
    for key, local in (extras or {}).items():           # 5.59: e.g. hires, the SeedVR2 x2 copy
        try:
            dest = dest_dir / f"{base}_{key}.png"
            shutil.move(str(local), dest)
            files[key] = _url(dest)
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: %s not kept: %s", jid, key, exc)
            _note(jid, f"The {key} copy could not be saved ({str(exc)[:100]}); the main picture is complete.")
    if quality_report:
        _update(jid, quality=quality_report)
    if job.get("tool") == "upscale_image":
        _upscale_alpha(job, dest_dir / f"{base}.png")
    if job.get("tool") == "remove_background" or (job.get("params") or {}).get("cutout"):
        for k in list(files):
            note = keep_outline(_url_to_path(files[k]))
            if note:                                # 5.51: a job note the user sees (it went into params, unseen)
                _update(jid, notes=list((_get(jid) or {}).get("notes") or []) + [note])
    info = _probe(dest_dir / f"{base}.png")
    enhanced = _enhanced_prompts(entry)
    _sidecar(dest_dir / f"{base}.png", job, size=[info.get("width"), info.get("height")], enhanced_prompt=enhanced[-1:] or None)
    _update(jid, status="done", finished=now(), files=files, size=[info.get("width"), info.get("height")],
            enhanced_prompt=(enhanced[-1][:600] if enhanced else None))
    log.info("job %s done: %s", jid, base)


def finish_video(jid: str, entry: dict, alternates: Optional[list] = None, quality_report: Optional[dict] = None) -> None:
    job = _get(jid)
    videos = _outputs(entry, "images")  # SaveVideo reports its file under "images" (with animated: true)
    if not videos:
        raise RuntimeError("ComfyUI finished but returned no video")
    dest_dir = _dest(job["library"], "video")
    base = f"{job['name']}_{jid[:8]}"
    out = _take(videos[0], dest_dir / f"{base}.mp4")
    # 5.63.0: a private library's age check (5.61) is made on the clip and its alternates when the job is recorded
    # as done (_private_gate), on the file as it is kept
    alt_files = {}
    for k, item in enumerate(alternates or [], 1):   # 5.54: the best level's runner-up clip(s)
        try:
            alt_files[f"alt{k}_mp4"] = _url(_take(item, dest_dir / f"{base}_alt{k}.mp4"))
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: alternate %d not kept: %s", jid, k, exc)
            _note(jid, f"Alternate {k} could not be saved ({str(exc)[:100]}); the main clip is complete.")
    if quality_report:
        _update(jid, quality=quality_report)
    p = job["params"]
    warning = job.get("warning")
    if p.get("restore_audio"):  # replace LTX's re-encoded copy of the input audio with the original
        info = _probe(out)
        tmp = out.with_suffix(".mux.mp4")
        # 5.63.0: audio_source is the full-quality original when inputs.audio is only a drive copy (LongCat's 16 kHz
        # mono cut, which its node also saved as the sound track); 48 kHz so no player has to resample an odd rate
        a_src = p.get("audio_source") or p["inputs"]["audio"]
        res = _ffmpeg("-y", "-loglevel", "error", "-i", str(out), "-ss", str(p.get("audio_start", 0)),
                      "-i", a_src, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                      "-b:a", "256k", *(["-ar", "48000"] if p.get("audio_source") else []),
                      "-t", str(info.get("duration", p["duration"])), "-movflags", "+faststart", str(tmp))
        if res.returncode == 0:
            tmp.replace(out)
        else:
            tmp.unlink(missing_ok=True)
            log.warning("audio restore failed for %s: %s", jid, res.stderr[-300:])
            weak = ("the original audio could not be put back into the video, so it carries "
                    + ("the 16 kHz mono copy the lip-sync was driven with" if p.get("audio_source") else
                       "the video model's re-encoded copy of it (lower quality)"))       # 5.63.0: said on the job
            _note(jid, weak[0].upper() + weak[1:] + ".")
            warning = "; ".join(x for x in (warning, weak) if x)
    if job.get("workflow") == "retake":
        # 5.63.1: the tool's own result is spliced too (engines29.splice_retake_tool): outside the stretch the clip is
        # the original's, not the Retake render's softer copy of it
        try:
            import engines29 as _e29
            spl = out.with_suffix(".splice.mp4")
            cut = _e29.splice_retake_tool(Path(p["inputs"]["video"]), out, float(p["start"]), float(p["end"]),
                                          str(p.get("mode") or "video_and_audio"), spl)
            if cut and spl.is_file() and spl.stat().st_size > 0:
                spl.replace(out)
                _note(jid, f"Only {float(p['start']):.1f}-{float(p['end']):.1f} s was replaced: the picture"
                           + ("" if cut.get("frames") else " (untouched)") + " and the sound outside it are the "
                           "original's" + ("; the sound inside it is the redone one." if cut.get("sound", "").startswith("redone")
                                           else "; the sound is the original's throughout."))
            else:
                spl.unlink(missing_ok=True)
                _note(jid, "The whole clip is the Retake render (it could not be spliced in frame by frame), so the "
                           "frames outside the stretch are one generation softer than the original.")
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: the retake could not be spliced in: %s", jid, exc)
            _note(jid, "The whole clip is the Retake render (splicing failed), so the frames outside the stretch are "
                       "one generation softer than the original.")
    try:
        # 5.63.0: a clip that does not say its colours has them written into the stream (no re-encode): what players
        # assume for its size, so it looks the same and every later step knows what it is (studio.copy_tags)
        import studio as _studio
        tag = _studio.copy_tags(out)
        if tag:
            tmp = out.with_suffix(".tag.mp4")
            res = _ffmpeg("-y", "-loglevel", "error", "-i", str(out), "-map", "0", "-map_metadata", "0", "-c", "copy", *tag,
                          "-movflags", "use_metadata_tags+faststart", str(tmp))
            if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
                tmp.replace(out)
            else:
                tmp.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: colour tags not written: %s", jid, exc)
    info = _probe(out)
    enhanced = _enhanced_prompts(entry)
    _sidecar(out, job, video=info, enhanced_prompt=enhanced[-1:] or None)
    _update(jid, status="done", finished=now(), files={"mp4": _url(out), **alt_files}, video=info,
            enhanced_prompt=(enhanced[-1][:600] if enhanced else None), warning=warning)
    log.info("job %s done: %s", jid, out.name)


START_EXTEND = os.environ.get("START_EXTEND", "auto").strip().lower()     # auto | off
START_EXTEND_MIN = 1.12    # aspect ratios this far apart (either way) get extended instead of only cropped
START_EXTEND_MAX = 2.0     # a side grows at most to this many times its length; the graph crops what is left
EXTEND_TRIES = int(os.environ.get("EXTEND_TRIES", "3"))   # 5.59: widenings tried before the picture is only cropped


def start_extension(w: int, h: int, tw: int, th: int) -> Optional[dict]:
    """Pixels to add on each side of a w x h start picture so it comes closer to the video's tw x th shape, or None
    when the shapes are close enough. {"left", "right", "top", "bottom"}."""
    if w <= 0 or h <= 0 or tw <= 0 or th <= 0:
        return None
    ar, tar = w / h, tw / th
    if max(ar / tar, tar / ar) < START_EXTEND_MIN:
        return None
    if ar < tar:                                  # too narrow: new canvas left and right
        add = int(min(h * tar, w * START_EXTEND_MAX)) - w
        return {"left": add // 2, "right": add - add // 2, "top": 0, "bottom": 0} if add > 8 else None
    add = int(min(w / tar, h * START_EXTEND_MAX)) - h  # too wide: new canvas above and below
    return {"left": 0, "right": 0, "top": add // 2, "bottom": add - add // 2} if add > 8 else None


def _extend_start(client: httpx.Client, jid: str, params: dict) -> Optional[str]:
    """5.45.8: a start picture of a different shape than the video is extended outward by FLUX 3 Klein (outpaint,
    the original pixels kept exactly) instead of only centre-cropped by the graph. 5.45.4 run: a square fox cut to
    16:9 lost the tops of its ears. Returns the new picture's path, or None (unchanged) on any problem."""
    if START_EXTEND == "off":
        return None
    tw, th = VIDEO_SIZES[params["resolution"]]
    return fit_picture(client, jid, params["inputs"]["image"], tw, th, str(params.get("prompt") or ""),
                       int(params.get("seed") or 0))


def fit_picture(client: httpx.Client, jid: str, src_path: str, tw: int, th: int, prompt: str = "", seed: int = 0,
                key: str = "extend_start") -> Optional[str]:
    """A picture extended outward (FLUX 3 Klein outpaint, the original pixels kept) toward the tw x th shape, each
    side grown at most START_EXTEND_MAX times; None when the shapes are already close or on any problem. Used for
    the start pictures of LTX, and for the full-body photos of the dance and singing tools (5.46.0)."""
    try:
        import numpy as np
        from PIL import Image, ImageFilter
        from scipy import ndimage
        ga = sys.modules.get("gameassets")
        if ga is None:
            return None
        src = Image.open(src_path).convert("RGB")
        W, H = src.size
        ex = start_extension(W, H, tw, th)
        if not ex:
            return None
        _update(jid, progress="extending the picture to the video's shape (FLUX 3 Klein)")
        cw, ch = W + ex["left"] + ex["right"], H + ex["top"] + ex["bottom"]
        arr = np.asarray(src)
        padded = Image.fromarray(np.pad(arr, ((ex["top"], ex["bottom"]), (ex["left"], ex["right"]), (0, 0)), mode="edge"))
        blur = padded.filter(ImageFilter.GaussianBlur(max(8, max(ex.values()) // 6)))
        keep = Image.new("L", padded.size, 0)
        keep.paste(255, (ex["left"], ex["top"], ex["left"] + W, ex["top"] + H))
        base = Image.composite(padded, blur, keep)
        mask = np.ones((ch, cw), np.float32)
        f = max(4, min(W, H) // 64)
        mask[ex["top"] + (f if ex["top"] else 0):ex["top"] + H - (f if ex["bottom"] else 0),
             ex["left"] + (f if ex["left"] else 0):ex["left"] + W - (f if ex["right"] else 0)] = 0.0
        soft = np.maximum(np.clip(ndimage.gaussian_filter(mask, f / 2), 0, 1), (mask > 0.5) * 1.0)
        k = min(1.0, (1.4e6 / (cw * ch)) ** 0.5)
        gw, gh = max(16, int(cw * k) // 16 * 16), max(16, int(ch * k) // 16 * 16)
        gin, gm = UPLOAD_DIR / f"{jid}_{key}_in.png", UPLOAD_DIR / f"{jid}_{key}_mask.png"
        base.resize((gw, gh), Image.LANCZOS).save(gin)
        Image.fromarray((soft * 255).astype(np.uint8)).resize((gw, gh), Image.BILINEAR).save(gm)
        # 5.59: background only. The video prompt used to ride along ("the woman in the teal blazer ..."), and Klein
        # painted a second teal sleeve into the new strip (seen twice live, 5.57.2 and 5.58.0).
        text = ("Extend only the background and surroundings beyond the edges of the picture: the same room or place, "
                "lighting, colours, style and camera. Empty background in the new areas: no people, no arms, hands or "
                "clothing, no second copy of anything in the picture, no text.")
        box = (ex["left"], ex["top"], ex["left"] + W, ex["top"] + H)
        ask = _vision_ask()
        import quality as _q
        out, problems = None, []
        for attempt in range(EXTEND_TRIES):
            got = ga._comfy_step(client, jid, f"{key}{attempt or ''}", ga.build_klein_inpaint,
                                 {"prompt": text, "seed": int(seed or 0) + 101 * attempt, "denoise": 1.0},
                                 {"image": str(gin), "mask": str(gm)})
            gen = np.asarray(Image.open(got).convert("RGB").resize((cw, ch), Image.LANCZOS), np.float32)
            m3 = soft[..., None]
            final = gen * m3 + np.asarray(base, np.float32) * (1 - m3)
            cand = UPLOAD_DIR / f"{jid}_{key}_extended{attempt or ''}.png"
            Image.fromarray(np.clip(final + 0.5, 0, 255).astype(np.uint8)).save(cand)
            verdict = _q.check_extension(cand, box, ask)
            if verdict["clean"] is not False:
                out = cand
                break
            problems.append(verdict["problem"] or "something painted into the new area")
            _update(jid, progress=f"the widened picture had a flaw ({problems[-1][:80]}); painting it again")
        for pth in (gin, gm):
            pth.unlink(missing_ok=True)
        j = _get(jid) or {}
        notes = list(j.get("notes") or [])          # 5.51: a job note the user sees (it went into params, unseen)
        if out is None:
            notes.append(f"the picture ({W}x{H}) was cropped to the video's shape: {EXTEND_TRIES} widenings by FLUX 3 "
                         f"Klein all added something to the new area ({'; '.join(problems)[:240]})")
            _update(jid, notes=notes)
            return None
        notes.append(f"the picture ({W}x{H}) was extended to {cw}x{ch} by FLUX 3 Klein to fit the video's shape "
                     "instead of being cropped" + (f", on try {len(problems) + 1} (the vision check turned down: "
                                                   f"{'; '.join(problems)[:200]})" if problems else "")
                     + " (START_EXTEND=off turns this off)")
        _update(jid, notes=notes)
        return str(out)
    except JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: picture not extended (%s); the graph crops it", jid, exc)
        _note(jid, "The start picture could not be extended to the video's shape "
                   f"({type(exc).__name__}: {str(exc)[:100]}), so it was cropped to fit instead.")     # 5.63.0
        return None


def _unused_inputs_note(jid: str, job: dict) -> None:
    """5.63.0: tell the caller about an input that does nothing on this path, once per job.
    negative_prompt: every LTX graph here samples at cfg 1.0 (distilled models), where ComfyUI never evaluates the
    negative; only a graph that raises the guidance (params ltx_cfg) reads it.
    enhance_prompt: the Qwen-Image and LTX-2.5 graphs have no prompt writer of their own, so when the prompt LLM is
    not ready the prompt runs as written."""
    p = job.get("params") or {}
    notes = list((_get(jid) or {}).get("notes") or [])
    add = []
    if job.get("workflow") in ("ltx", "long_video") and p.get("negative") and not p.get("ltx_cfg"):
        add.append("negative_prompt was not used: the distilled LTX graphs sample without guidance (cfg 1.0), where a "
                   "negative prompt has no effect. Put what you want into the prompt instead.")
    own_writer = job.get("workflow") == "ltx" and video_engine(p) != "ltx2.5"
    if (p.get("enhance") and not _llm_ready() and not own_writer
            and (job.get("workflow") in PROMPT_REWRITERS or job.get("workflow") == "ltx")):
        add.append("enhance_prompt had no effect: the prompt LLM was not ready, so the prompt was used as written.")
    add = [a for a in add if a not in notes]
    if add:
        _update(jid, notes=notes + add)


def run_comfy_job(client: httpx.Client, jid: str) -> None:
    job = _get(jid)
    params = job["params"]
    _unused_inputs_note(jid, job)
    if job["workflow"] == "ltx" and params.get("enhance") and _llm_ready():
        text, warning = _video_prompt(jid, "main", params["prompt"], (params.get("inputs") or {}).get("image"))
        params = dict(params, prompt=text, enhance=False)       # LTX's own Gemma enhancer stays off
        if warning:
            _update(jid, warning=warning)
    if job["workflow"] in PROMPT_REWRITERS and params.get("enhance") and _llm_ready():
        try:
            text = PROMPT_REWRITERS[job["workflow"]](params["prompt"], (params.get("inputs") or {}).get("image"))
            params = dict(params, prompt=text, enhance=False)
            _update(jid, llm_prompts={"main": text})
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: prompt rewrite failed (%s)", jid, exc)
            _update(jid, warning=f"the prompt rewrite failed ({str(exc)[:80]}); the prompt was used as written")
    job = dict(job, params=params)
    if job["workflow"] == "ltx" and (params.get("inputs") or {}).get("image") and params.get("resolution") in VIDEO_SIZES:
        ext = _extend_start(client, jid, params)
        if ext:
            params = dict(params, inputs=dict(params["inputs"], image=ext))
            job = dict(job, params=params)
        if str((_get(jid) or {}).get("progress") or "").startswith(("extending the picture", "the widened picture")):
            _update(jid, progress="rendering the video")      # 5.61.1: the widening label stayed up for the render

    def make_graph() -> dict:
        names = {}
        if job["workflow"] == "ltx" and video_engine(job["params"]) == "ltx2.5" and not (job["params"].get("inputs") or {}).get("image"):
            names["blank"] = _ltx25_blank(client)
        for key, local in (job["params"].get("inputs") or {}).items():
            src = local
            if key == "audio" and job["params"].get("pad_audio"):
                src = str(_pad_audio(local, UPLOAD_DIR / f"{jid}_padded.wav"))
            names[key] = _comfy_upload(client, src, f"mcp_{jid}_{key}{Path(src).suffix.lower()}")
            if src != local:                         # 5.51: the padded copy is on ComfyUI now (it piled up here)
                Path(src).unlink(missing_ok=True)
        prefix = f"mcp/{jid}/{'image' if job['kind'] == 'image' else job['kind']}"
        return BUILDERS[job["workflow"]](job["params"], prefix, names)

    entry = _comfy_exec(client, jid, "main", make_graph)
    if job["kind"] in ("speech", "transcribe"):
        try:
            if job["kind"] == "speech":
                finish_speech(jid, _best_of_speech(client, jid, job, entry))
            else:
                finish_transcribe(jid, entry)
        finally:
            _comfy_free(client)   # voice models (VoxCPM2, Breeze, Whisper) would otherwise stay in VRAM and squeeze LTX
    elif job["kind"] in AUDIO_KINDS:
        entry, alternates, report = _best_of_audio(client, jid, job, entry)
        finish_audio(jid, entry, alternates=alternates, quality_report=report)
    elif job["kind"] == "image":
        entry = _retry_for_text(client, jid, job, entry, make_graph)
        entry, alternates, report = _best_of_images(client, jid, job, entry)
        alternates, report = _detail_image(client, jid, job, entry, alternates, report)
        extras = _hires_image(client, jid, job, entry)
        finish_image(jid, entry, alternates=alternates, quality_report=report, extras=extras)
    elif job["kind"] in FINISHERS:
        FINISHERS[job["kind"]](jid, entry)
    elif job["tool"] == "generate_video":
        entry, alternates, report = _best_of_video(client, jid, job, entry)
        alternates, report = _repair_video(client, jid, job, entry, alternates, report)
        finish_video(jid, entry, alternates=alternates, quality_report=report)
    else:
        finish_video(jid, entry)


IMAGE_TEXT_RETRIES = int(os.environ.get("IMAGE_TEXT_RETRIES", "2"))
TEXT_REJECT = 0.5      # 5.52.1: at the best level, a take whose quoted text reads back below this is left out


def _retry_for_text(client: httpx.Client, jid: str, job: dict, entry: dict, make_graph) -> dict:
    """AI image models garble lettering now and then. When the prompt asks for text in quotes, read the picture back
    with OCR; if the words aren't there, render again with the next seed (IMAGE_TEXT_RETRIES times) and keep the take
    that reads best. Jobs with no quoted text, and every other tool, pass straight through."""
    if finisher is None or IMAGE_TEXT_RETRIES <= 0 or job["tool"] not in ("generate_image", "edit_image"):
        return entry
    if _best_of_count(job) > 1:
        return entry            # 5.52.1: the best level's candidates are read back and judged instead (fewer renders)
    want = finisher._expected_text(job)
    if not want:
        return entry
    try:
        import studio
    except ImportError:
        return entry

    def score(e: dict) -> tuple[float, Optional[Path]]:
        items = _outputs(e, "images")
        if not items:
            return 0.0, None
        src = OUTPUT_ROOT / COMFY_OUTPUT_SUBDIR / items[0].get("subfolder", "") / items[0]["filename"]
        try:
            found = " ".join(l["text"] for l in studio.ocr_lines(str(src)))
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: text read-back failed: %s", jid, exc)
            _note(jid, "Text check skipped: the lettering in the picture could not be read back "
                       f"({type(exc).__name__}: {str(exc)[:100]}), so its words were not checked.")    # 5.63.0
            return 1.0, src                       # can't check: don't burn GPU time on retries
        return min(studio.text_match(w, found) for w in want), src

    best, (best_score, best_src) = entry, score(entry)
    tries = 1
    base_seed = int(job["params"].get("seed") or 0)
    while best_score < 0.9 and tries <= IMAGE_TEXT_RETRIES and (_get(jid) or {}).get("status") != "cancelled":
        _update(jid, progress=f"text read back {best_score:.0%}: trying seed {tries + 1} of {IMAGE_TEXT_RETRIES + 1}")
        retry_job = dict(job, params=dict(job["params"], seed=(base_seed + tries) % (2 ** 63)))

        def graph(rj=retry_job):
            names = {}
            for key, local in (rj["params"].get("inputs") or {}).items():
                names[key] = _comfy_upload(client, local, f"mcp_{jid}_{key}{Path(local).suffix.lower()}")
            return BUILDERS[rj["workflow"]](rj["params"], f"mcp/{jid}/image", names)
        try:
            e = _comfy_exec(client, jid, f"text{tries}", graph)
        except JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: text retry %d failed: %s", jid, tries, exc)
            break
        sc, src = score(e)
        loser = src if sc <= best_score else best_src
        if sc > best_score:
            best, best_score, best_src = e, sc, src
        if loser and loser != best_src:
            loser.unlink(missing_ok=True)
        tries += 1
    if tries > 1 or best_score < 0.9:
        words = ", ".join(f'"{w}"' for w in want[:3])
        note = (f"text check: {words} reads back correctly (take {tries} of {tries})" if best_score >= 0.9 else
                f"text check: {words} still reads back only {best_score:.0%} after {tries} take(s); kept the best one. "
                "For exact lettering, put the words on with make_graphic (image = this job).")
        _update(jid, notes=(_get(jid).get("notes") or []) + [note], progress=None)
    return best



def _vision_ask():
    """5.52: the judge's vision call (the prompt LLM's vision model), or None when it cannot be asked."""
    if not (_llm_ready() and PROMPT_LLM_VISION) or str(_VISION.get("state", "")).startswith("not answering"):
        return None
    import producer as _producer
    return lambda system, content, max_tokens: _producer._llm_json(system, content, max_tokens, 0.1)


def _job_level(job: dict) -> str:
    p = job.get("params") or {}
    if job.get("parent") and not p.get("quality_asked"):
        return "standard"        # a pipeline's own pictures: it has its own checks; it asks for best when it wants it
    return p.get("quality_level") or quality_for()


def _keyframe_level(job: dict) -> str:
    """5.63.0: the level a pipeline's keyframe pictures are made at: the pipeline's own (the top job's quality_level,
    else the console setting), also when the pipeline runs as a step of another (a presenter's music-video step)."""
    top = job
    for _ in range(6):
        par = _get(top["parent"]) if top.get("parent") else None
        if not par:
            break
        top = par
    return (top.get("params") or {}).get("quality_level") or quality_for()


def keyframe_best(client: httpx.Client, jid: str, key: str, entry: dict, graph_for, seed: int, brief: str,
                  refs: Sequence = (), edit: bool = False) -> dict:
    """5.63.0: best-of for a keyframe picture made inside a longer pipeline (short film, music video, presenter
    shots, explainer). These were always one take ("a pipeline's own pictures"), though a keyframe costs about 40 s
    and the clip animated from it 8-14 minutes: a poor keyframe wasted the clip. At the best level the usual number
    of candidates is rendered (as generate_image / edit_image: new seeds 7919 apart), the vision judge ranks them
    (quality.judge_pictures, with the reference pictures when the keyframe is drawn from them) and the winner's
    history entry is returned; the others are deleted. entry: the first candidate, already rendered.
    graph_for(seed): the graph of one more candidate. One take, as before, at the other levels, when the vision judge
    cannot be asked (sharpness alone is not worth three more renders), and on any problem."""
    try:
        import quality as _q
        job = _get(jid) or {}
        n = _q.candidate_count("edit_image" if edit else "generate_image", _keyframe_level(job))
        first = _image_src(entry)
        ask = _vision_ask()
        if n <= 1 or ask is None or first is None or not first.is_file() or len(_outputs(entry, "images")) != 1:
            return entry
        cands = [(entry, first)]
        for k in range(1, n):
            if (_get(jid) or {}).get("status") == "cancelled":
                raise JobCancelled()
            sd = (int(seed) + 7919 * k) % (2 ** 63)
            try:
                e = _comfy_exec(client, jid, f"{key}_c{k}", lambda sd=sd: graph_for(sd))
            except JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: keyframe %s candidate %d failed: %s", jid, key, k + 1, exc)
                continue
            src = _image_src(e)
            if src is not None and src.is_file() and len(_outputs(e, "images")) == 1:
                cands.append((e, src))
        if len(cands) == 1:
            return entry
        refs = [r for r in refs if r and Path(r).is_file()][:3]
        rep = _q.judge_pictures([c[1] for c in cands], str(brief or ""), ask=ask, refs=refs,
                                ref_note="the character or person the picture must show" if refs else "")
        win = rep["order"][0]
        for i, (_, src) in enumerate(cands):
            if i != win:
                _drop_output(src)
        picks = dict((_get(jid) or {}).get("keyframe_picks") or {})
        picks[key] = {"candidates": len(cands), "kept": win + 1, "judge": rep["judge"]}
        notes = list((_get(jid) or {}).get("notes") or [])
        line = "Best level: each keyframe picture is the vision judge's pick of several candidates (see keyframe_picks)."
        _update(jid, keyframe_picks=picks, **({} if line in notes else {"notes": notes + [line]}))
        return cands[win][0]
    except JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: keyframe best-of for %s skipped: %s", jid, key, exc)
        return entry


def _best_of_count(job: dict) -> int:
    import quality as _q
    return _q.candidate_count(job.get("tool", ""), _job_level(job))


def _image_src(e: dict) -> Optional[Path]:
    items = _outputs(e, "images")
    if not items:
        return None
    return OUTPUT_ROOT / COMFY_OUTPUT_SUBDIR / items[0].get("subfolder", "") / items[0]["filename"]


def _best_of_images(client: httpx.Client, jid: str, job: dict, entry: dict) -> tuple:
    """5.52: at the best quality level, render more candidates with new seeds, let the vision judge rank them all
    (quality.judge_pictures), and keep the winner; the others come back as alternates (best first). Returns
    (winner entry, [alternate output items], report or None). Other levels and tools pass straight through."""
    import quality as _q
    p = job["params"]
    level = _job_level(job)
    n = _q.candidate_count(job["tool"], level)
    first = _image_src(entry)
    if n <= 1 or first is None or len(_outputs(entry, "images")) != 1:
        return entry, [], ({"level": level, "candidates": 1} if job["tool"] in _q.CANDIDATES else None)
    cands = [(entry, first)]
    base_seed = int(p.get("seed") or 0)
    seeds = [base_seed % (2 ** 63)]              # 5.63.0: kept with each candidate (see below)
    for k in range(1, n):
        if (_get(jid) or {}).get("status") == "cancelled":
            raise JobCancelled()
        _update(jid, progress=f"best of {n}: candidate {k + 1} of {n}")
        cj = dict(job, params=dict(p, seed=(base_seed + 7919 * k) % (2 ** 63)))

        def graph(rj=cj):
            names = {}
            for key, local in (rj["params"].get("inputs") or {}).items():
                names[key] = _comfy_upload(client, local, f"mcp_{jid}_{key}{Path(local).suffix.lower()}")
            return BUILDERS[rj["workflow"]](rj["params"], f"mcp/{jid}/image", names)
        try:
            e = _comfy_exec(client, jid, f"cand{k}", graph)
        except JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: candidate %d failed: %s", jid, k + 1, exc)
            continue
        src = _image_src(e)
        if src is not None and src.is_file():
            cands.append((e, src))
            seeds.append(cj["params"]["seed"])
    if len(cands) == 1:
        return entry, [], {"level": level, "candidates": 1, "note": "the extra candidates failed"}
    # quoted text must still read back: candidates well below the best reading drop out first
    want = finisher._expected_text(job) if finisher is not None else []
    text_scores = None
    if want:
        try:
            import studio
            text_scores = []
            for _, src in cands:
                found = " ".join(l["text"] for l in studio.ocr_lines(str(src)))
                text_scores.append(min(studio.text_match(w, found) for w in want))
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: text read-back for candidates failed: %s", jid, exc)
            text_scores = None
    pool = list(range(len(cands)))
    if text_scores:
        # 5.52.1: OCR misreads carved or stylised lettering (all four Rusty Kettle signs were spelled right, OCR gave
        # three of them 71-79 %), so it only rejects clearly broken text; the vision judge checks the spelling
        top = max(text_scores)
        if top >= 0.8:
            pool = [i for i in pool if text_scores[i] >= TEXT_REJECT]
    _update(jid, progress=f"best of {len(cands)}: judging")
    refs = []
    if job["tool"] in ("edit_image", "relight_image"):
        refs = [v for k, v in sorted((p.get("inputs") or {}).items()) if Path(v).is_file()][:3]
    brief = (f"Edit instruction for the reference picture(s): {p.get('prompt', '')}" if job["tool"] in ("edit_image", "relight_image")
             else p.get("prompt", ""))
    if want:
        brief += " | The picture must show this text spelled exactly: " + "; ".join(f'"{w}"' for w in want[:4])
    rep = _q.judge_pictures([cands[i][1] for i in pool], brief, ask=_vision_ask(), refs=refs,
                            ref_note="the picture(s) being edited" if refs else "")
    order = [pool[i] for i in rep["order"]] + [i for i in range(len(cands)) if i not in pool]
    # 5.63.0: seeds were rebuilt here as base + 7919*k over the candidates that survived, so after a failed candidate
    # every later one was reported with its neighbour's seed and kept_seed gave another picture when run again
    report = {"level": level, "candidates": len(cands), "judge": rep["judge"], "why": rep.get("why", ""),
              "kept_seed": seeds[order[0]], "close_look": rep.get("close_look", False),
              "scores": [{"seed": seeds[i], "score": (rep["scores"][pool.index(i)] if i in pool else None),
                          **(rep["details"][pool.index(i)] if i in pool else {"dropped": "text garbled"}),
                          **({"text": round(text_scores[i], 2)} if text_scores else {})} for i in order]}
    note = _q.summary(rep, len(pool), [f"seed {seeds[i]}" for i in pool])
    notes = list((_get(jid) or {}).get("notes") or [])
    if note:
        notes.append(note)
    if text_scores is not None:
        kept_text = text_scores[order[0]]
        words = ", ".join(f'"{w}"' for w in want[:3])
        if kept_text < TEXT_REJECT:
            notes.append(f"text check: {words} reads back only {kept_text:.0%} on every take. For exact lettering, put "
                         "the words on with make_graphic (image = this job).")
        elif len(pool) < len(cands):
            notes.append(f"text check: {len(cands) - len(pool)} take(s) with garbled {words} were left out.")
    if notes != list((_get(jid) or {}).get("notes") or []):
        _update(jid, notes=notes)
    winner = cands[order[0]][0]
    alternates = [_outputs(cands[i][0], "images")[0] for i in order[1:4]]
    for i in order[4:]:
        _drop_output(cands[i][1])
    return winner, alternates, report


def _audio_src(item: dict) -> Path:
    return OUTPUT_ROOT / COMFY_OUTPUT_SUBDIR / item.get("subfolder", "") / item["filename"]


def _drop_output(src: Path) -> None:
    """Delete a losing take's ComfyUI file and the per-job folders it leaves empty (only under mcp/)."""
    src.unlink(missing_ok=True)
    mcp_root = (OUTPUT_ROOT / COMFY_OUTPUT_SUBDIR / "mcp").resolve()
    parent = src.parent.resolve()
    while parent != mcp_root and parent.is_relative_to(mcp_root):
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _singer_score(jid: str, items: list, tag: str = "score") -> Optional[list]:
    """5.53: the audio judges (singer service, CPU; it does not unload ComfyUI). items: [{"file": local path,
    "ref": local path or None, "text": str or None, "want": [...]}]. The files are copied into the shared singer
    folder. Returns one score dict per item, or None when the judges cannot be asked (the caller falls back)."""
    if not SINGER_URL:
        return None
    sid = f"{jid}_{tag}"
    work = SINGER_DIR / "work" / sid
    try:
        work.mkdir(parents=True, exist_ok=True)
        copied, refs = [], {}
        for k, it in enumerate(items):
            f = work / f"take{k}{Path(it['file']).suffix.lower() or '.wav'}"
            shutil.copyfile(it["file"], f)
            ref = None
            if it.get("ref"):
                ref = refs.get(it["ref"])
                if ref is None:
                    ref = work / f"ref{len(refs)}{Path(it['ref']).suffix.lower() or '.wav'}"
                    shutil.copyfile(it["ref"], ref)
                    refs[it["ref"]] = ref
            copied.append({"file": str(f), "ref": str(ref) if ref else None, "text": it.get("text"),
                           "want": it.get("want") or ["aes"],
                           **({"lyrics": it["lyrics"]} if it.get("lyrics") else {})})   # 5.61.1: was dropped
        with httpx.Client(base_url=SINGER_URL, timeout=30) as sc:
            deadline = time.time() + 900
            while True:
                r = sc.post("/jobs", json={"id": sid, "kind": "score", "items": copied, "device": "cpu"})
                if r.status_code != 409:
                    break
                if time.time() > deadline or (_get(jid) or {}).get("status") == "cancelled":
                    return None
                time.sleep(1)                   # 5.62.4: was 5 s; the singer is usually free again within a second
            if r.status_code not in (200, 202):
                log.warning("job %s: the audio judges refused: HTTP %s %s", jid, r.status_code, r.text[:200])
                return None
            t_judge = time.time()
            while time.time() < deadline:
                st = sc.get(f"/status/{sid}")
                if st.status_code != 200:
                    return None
                s = st.json()
                if s.get("state") == "done":
                    out = (s.get("result") or {}).get("scores")
                    return out if isinstance(out, list) and len(out) == len(items) else None
                if s.get("state") in ("failed", "cancelled"):
                    log.warning("job %s: the audio judges failed: %s", jid, s.get("error"))
                    return None
                time.sleep(_poll_gap(time.time() - t_judge))     # 5.62.4: was a flat 2 s
        return None
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: the audio judges could not be asked: %s", jid, exc)
        return None
    finally:
        try:
            # 5.63.0: stop it first. After a timeout, a cancel or an HTTP error the score job was left running (the
            # DELETE is refused for a running job), and the singer service stayed busy with it for every job after.
            # For a job that has ended, or that the service never took, the cancel does nothing.
            httpx.post(f"{SINGER_URL}/cancel/{sid}", timeout=10)
            httpx.delete(f"{SINGER_URL}/job/{sid}", timeout=10)
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(work, ignore_errors=True)


def _render_takes(client: httpx.Client, jid: str, job: dict, n: int, what: str) -> list:
    """5.53: n-1 more renders of a ComfyUI job with new seeds (7919 apart), on the warm model. Returns
    [(seed, entry)] for the ones that worked."""
    p = job["params"]
    base_seed = int(p.get("seed") or 0)
    out = []
    for k in range(1, n):
        if (_get(jid) or {}).get("status") == "cancelled":
            raise JobCancelled()
        _update(jid, progress=f"best of {n}: {what} {k + 1} of {n}")
        seed = (base_seed + 7919 * k) % (2 ** 63)
        cj = dict(job, params=dict(p, seed=seed))

        def graph(rj=cj):
            names = {}
            for key, local in (rj["params"].get("inputs") or {}).items():
                names[key] = _comfy_upload(client, local, f"mcp_{jid}_{key}{Path(local).suffix.lower()}")
            return BUILDERS[rj["workflow"]](rj["params"], f"mcp/{jid}/{job['kind']}_t{k}", names)
        try:
            out.append((seed, _comfy_exec(client, jid, f"take{k}", graph)))
        except JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: take %d failed: %s", jid, k + 1, exc)
    return out


def _clip_frames(video: Path, work: Path, n: int) -> list:
    """n frames spread over a clip (5 % to 95 % of its length), as JPEGs in work."""
    work.mkdir(parents=True, exist_ok=True)
    dur = float(_probe(video).get("duration") or 0)
    out = []
    for k in range(n):
        t = dur * (0.05 + 0.9 * k / max(1, n - 1)) if dur > 0 else 0
        f = work / f"f{k}.jpg"
        r = _ffmpeg("-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-q:v", "3", str(f))
        if r.returncode == 0 and f.is_file():
            out.append(f)
    return out


def _frames_at(video: Path, work: Path, times: list) -> list:
    """5.61.1: [(JPEG, time)] in order; a time that cannot be read is skipped (so frames and times stay paired)."""
    work.mkdir(parents=True, exist_ok=True)
    out = []
    for k, t in enumerate(times):
        f = work / f"t{k}.jpg"
        r = _ffmpeg("-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-q:v", "3", str(f))
        if r.returncode == 0 and f.is_file():
            out.append((f, t))
    return out


def _best_of_video(client: httpx.Client, jid: str, job: dict, entry: dict) -> tuple:
    """5.54: a short generate_video clip at the best level gets a second take (new seed); the vision judge compares
    both as strips of frames in time order (identity across frames, hands, motion against the brief), a frozen take
    loses outright, and the runner-up is kept as alt1_mp4. Returns (entry, alternates, report or None)."""
    import quality as _q
    p = job["params"]
    level = _job_level(job)
    n = _q.candidate_count(job["tool"], level)
    if float(p.get("duration") or 0) > _q.VIDEO_BEST_MAX_S:
        n = 1
    if p.get("dfr"):                     # 5.58: the DFR graph is the best level's quality step: one take
        return entry, [], {"level": level, "candidates": 1, "note": "one LTX-2.5 DFR take (three passes, 48 fps)"}
    first = _image_src(entry)
    if n <= 1 or first is None or not first.is_file():
        return entry, [], ({"level": level, "candidates": 1} if job["tool"] in _q.CANDIDATES else None)
    takes = [(int(p.get("seed") or 0), entry)] + [(s, e) for s, e in _render_takes(client, jid, job, n, "clip")
                                                  if _image_src(e) is not None and _image_src(e).is_file()]
    if len(takes) == 1:
        return entry, [], {"level": level, "candidates": 1, "note": "the second take failed"}
    _update(jid, progress=f"best of {len(takes)}: judging the clips frame by frame")
    work = STATE_DIR / "tmp" / f"judge_{jid}"
    try:
        strips, motion = [], []
        for k, (_, e) in enumerate(takes):
            frames = _clip_frames(_image_src(e), work / f"t{k}", _q.STRIP_FRAMES)
            motion.append(_q.motion_level(frames) if frames else 0.0)
            sp = work / f"strip{k}.jpg"
            if frames:
                _q.frame_strip(frames).save(sp, quality=90)
            else:
                from PIL import Image as _Image
                _Image.new("RGB", (64, 36)).save(sp)
            strips.append(sp)
        refs = [v for k, v in (p.get("inputs") or {}).items() if k in ("image", "start", "first") and Path(v).is_file()][:1]
        rep = _q.judge_pictures(strips, str(p.get("prompt") or ""), ask=_vision_ask(), refs=refs,
                                ref_note="the start picture the clip begins from" if refs else "", video=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    order = list(rep["order"])
    frozen = [i for i in range(len(takes)) if motion[i] < _q.FROZEN_MOTION]
    if frozen and len(frozen) < len(takes):        # a frozen take only wins when every take is frozen
        order = [i for i in order if i not in frozen] + [i for i in order if i in frozen]
    # 5.63.0: the model-free frame-jump scan ran only on the clip already chosen, so a take with a flash frame could
    # beat a clean one (six frames on a strip rarely show it). Like a frozen take, it only wins when every take has one.
    jumpy = [i for i in range(len(takes)) if i not in frozen and _q.frame_jumps(_image_src(takes[i][1]), 1)]
    if jumpy and len(jumpy) + len(frozen) < len(takes):
        order = [i for i in order if i not in jumpy] + [i for i in order if i in jumpy]
        order = [i for i in order if i not in frozen] + [i for i in order if i in frozen]
    rows = [{"take": i + 1, "seed": takes[i][0], "score": rep["scores"][i], "motion": motion[i],
             **({"frozen": True} if i in frozen else {}), **({"frame_jump": True} if i in jumpy else {}),
             **rep["details"][i]} for i in order]
    report = {"level": level, "candidates": len(takes), "judge": rep["judge"] + " on frame strips",
              "why": rep.get("why", ""), "kept_seed": takes[order[0]][0], "close_look": rep.get("close_look", False),
              "takes": rows}
    note = _q.summary(dict(rep, order=order), len(takes), [f"take {i + 1}" for i in range(len(takes))])
    if frozen and len(frozen) < len(takes):
        note += f" Take {', '.join(str(i + 1) for i in frozen)} barely moved and was left out."
    if jumpy and len(jumpy) + len(frozen) < len(takes):
        note += f" Take {', '.join(str(i + 1) for i in jumpy)} has a sudden frame jump and was ranked last."
    _update(jid, notes=list((_get(jid) or {}).get("notes") or []) + [note])
    alternates = [_outputs(takes[i][1], "images")[0] for i in order[1:2]]
    for i in order[2:]:
        _drop_output(_image_src(takes[i][1]))
    return takes[order[0]][1], alternates, report


VIDEO_REPAIR = os.environ.get("VIDEO_REPAIR", "on").strip().lower() not in ("off", "0", "false", "no")


def _repair_wanted(job: dict) -> bool:
    p = job.get("params") or {}
    e29 = sys.modules.get("engines29")
    return (VIDEO_REPAIR and e29 is not None and _job_level(job) == "best" and job.get("tool") == "generate_video"
            and p.get("engine") == "ltx2.5" and p.get("mode") in ("t2v", "i2v") and not p.get("ltx_model")
            and 0 < float(p.get("duration") or 0) <= e29.RETAKE_MAX_SECONDS)


def _repair_video(client: httpx.Client, jid: str, job: dict, entry: dict, alternates: list,
                  report: Optional[dict]) -> tuple:
    """5.59: at the best level, the kept LTX-2.5 clip is checked once more for a fixable fault (a face or hand that
    melts, an object that morphs) with its frames time-stamped; when the judge names one, that stretch is rendered
    again with JoyLTX Retake (the rest of the clip and its sound stay), and the repaired clip is kept only if the
    judge prefers it side by side. The clip before the repair is kept as an alternate. Returns (alternates, report)."""
    import quality as _q
    jumps = []
    if _job_level(job) == "best" and job.get("tool") == "generate_video":     # 5.61.1: model-free frame-jump scan
        s0 = _image_src(entry)
        jumps = _q.frame_jumps(s0) if s0 is not None and s0.is_file() else []
        if jumps:
            report = dict(report or {"level": "best", "candidates": 1}, jumps=jumps)
            _update(jid, notes=list((_get(jid) or {}).get("notes") or []) + [
                "Sudden frame jump(s) at " + ", ".join(f"{j['t']:.2f} s" + (" (one bad frame)" if j["snap_back"] else "")
                                                     for j in jumps) + " (frame-to-frame check)."])
    if not _repair_wanted(job):
        return alternates, report
    e29 = sys.modules["engines29"]
    ask = _vision_ask()
    src = _image_src(entry)
    if ask is None or src is None or not src.is_file() or e29.nodes_ready("JoyLTX_Retake"):
        return alternates, report
    p = job["params"]
    rep = dict(report or {"level": "best", "candidates": 1})
    work = STATE_DIR / "tmp" / f"repair_{jid}"
    dest = UPLOAD_DIR / f"{jid}_repair_src.mp4"
    try:
        _update(jid, progress="checking the clip frame by frame for a fault to repair")
        dur = float(_probe(src).get("duration") or 0)
        n = _q.REPAIR_FRAMES
        times = [dur * (0.05 + 0.9 * k / (n - 1)) for k in range(n)]
        for j in jumps:                     # 5.61.1: the judge sees the frames a jump was measured at
            k = min(range(n), key=lambda i: abs(times[i] - j["t"]))
            times[k] = min(max(0.0, j["t"]), max(0.0, dur - 0.05))
        times.sort()
        got = _frames_at(src, work / "check", times)
        frames, times = [f for f, _ in got], [t for _, t in got]
        refs = [v for k, v in (p.get("inputs") or {}).items() if k == "image" and Path(v).is_file()][:1]
        flaw = _q.find_flaw(frames, times[:len(frames)], str(p.get("prompt") or ""), ask, refs)
        if not flaw:
            rep["repair"] = {"checked": True, "fault": None}
            _update(jid, notes=list((_get(jid) or {}).get("notes") or []) +     # 5.61.1: say so
                    ["Checked frame by frame for a fault worth repairing: none found."])
            return alternates, rep
        guard = 0.5 if p.get("mode") == "i2v" else 0.0            # keep the start picture's frames
        start = max(guard, flaw["start"] - 0.3)
        end = min(dur, max(flaw["end"] + 0.3, start + 1.0))
        if flaw["end"] <= guard or end - start < 0.5:
            rep["repair"] = {"checked": True, "fault": flaw, "skipped": "the fault is in the first half second"}
            _update(jid, notes=list((_get(jid) or {}).get("notes") or []) +
                    [f"The frame check found a fault in the first half second ({flaw['what'][:80]}); it was left alone "
                     "because those frames come from the start picture."])
            return alternates, rep
        _update(jid, progress=f"repairing {start:.1f}-{end:.1f} s ({flaw['what'][:60]}) with Retake")
        info = e29.prepare_retake(src, dest)
        rp = {"prompt": str(p.get("prompt") or ""), "negative": p.get("negative"), "start": round(start, 3),
              "end": round(min(end, info["seconds"]), 3), "mode": "video_only", "fps": info["fps"],
              "seed": (int(p.get("seed") or 0) + 7) % (2 ** 63)}
        fixed = sys.modules["gameassets"]._comfy_step(client, jid, "repair", e29.build_retake, rp, {"video": str(dest)},
                                                      suffix=".mp4")
        win = [start + (end - start) * k / 5 for k in range(6)]

        def at(video: Path, tag: str) -> list:
            out = []
            for i, t in enumerate(win):
                f = work / f"{tag}{i}.jpg"
                r = _ffmpeg("-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                            "-q:v", "3", str(f))
                if r.returncode == 0 and f.is_file():
                    out.append(f)
            return out
        verdict = _q.compare_clips(at(src, "b"), at(fixed, "a"), str(p.get("prompt") or ""), ask)
        rep["repair"] = {"checked": True, "fault": flaw, "window": [round(start, 2), round(end, 2)], "kept": verdict == "after"}
        notes = list((_get(jid) or {}).get("notes") or [])
        if verdict == "after":
            before = src.with_name(src.stem + "_before_repair" + src.suffix)
            shutil.copyfile(src, before)
            # 5.63.0: only the repaired stretch goes into the clip (engines29.splice_retake); the whole Retake
            # render replaced it before, a softer copy of every frame the judge never compared
            spliced, cut = work / "spliced.mp4", None
            try:
                work.mkdir(parents=True, exist_ok=True)
                cut = e29.splice_retake(src, Path(fixed), start, min(end, info["seconds"]), spliced)
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: the repair could not be spliced in (%s); the whole Retake render is kept", jid, exc)
            shutil.copyfile(spliced if cut else fixed, src)
            rep["repair"]["spliced"] = bool(cut)
            item = dict(_outputs(entry, "images")[0], filename=before.name)
            alternates = list(alternates) + [item]          # last: alt1 stays the judge's runner-up
            notes.append(f"Repaired {start:.1f}-{end:.1f} s with Retake ({flaw['what']}); the clip before the repair "
                         "is kept as an alternate." + (
                             " Only that stretch was replaced; the frames outside it are the original's."
                             if cut else " The whole clip is the Retake render (it could not be spliced in frame by "
                             "frame: another size or frame rate), so frames outside the stretch are one generation "
                             "softer than before."))
        else:
            # 5.61.3: the attempt is kept as the last alternate, so it can be looked at (it cost a Retake render)
            tried = src.with_name(src.stem + "_repair_try" + src.suffix)
            shutil.copyfile(fixed, tried)
            alternates = list(alternates) + [dict(_outputs(entry, "images")[0], filename=tried.name)]
            why = ("the judge preferred the original" if verdict == "before" else
                   "the judge could not tell it was better (its pick changed when the two were swapped)")
            notes.append(f"Tried to repair {start:.1f}-{end:.1f} s ({flaw['what']}), but {why}, so the original is "
                         "kept; the attempt is kept as an alternate.")
        rep["repair"]["verdict"] = verdict
        _update(jid, notes=notes)
        return alternates, rep
    except JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: repair skipped (%s)", jid, exc)
        rep["repair"] = {"checked": False, "error": str(exc)[:200]}
        return alternates, rep
    finally:
        dest.unlink(missing_ok=True)        # 5.63.0: a failed or cancelled repair left this copy in uploads
        shutil.rmtree(work, ignore_errors=True)


def _best_of_speech(client: httpx.Client, jid: str, job: dict, entry: dict) -> dict:
    """5.53: at the best level, every line is spoken 3 times (new seeds); per line, takes that fail the words check
    lose, then the judges pick: closest to the voice clip (when the line clones one) and best production quality.
    Returns one entry holding each line's chosen take, for finish_speech."""
    import quality as _q
    p = job["params"]
    level = _job_level(job)
    n = _q.candidate_count(job["tool"], level)
    lines = p.get("lines") or []
    if n <= 1 or not lines:
        return entry
    takes = [(int(p.get("seed") or 0), entry)] + _render_takes(client, jid, job, n, "take")
    if len(takes) == 1:
        return entry
    _update(jid, progress=f"best of {len(takes)}: judging every line")
    per_line, items, where = [], [], []
    for i, line in enumerate(lines):
        row = []
        for t, (seed, e) in enumerate(takes):
            out = (e.get("outputs", {}).get(str(300 + i)) or {}).get("audio") or []
            if not out:
                continue
            heard = [x for x in ((e.get("outputs", {}).get(f"asrp{i}") or {}).get("text") or []) if isinstance(x, str)]
            wer = word_error_rate(line["text"], heard[0]) if heard else None
            row.append({"take": t, "seed": seed, "item": out[0], "wer": wer})
            ref = (p.get("inputs") or {}).get(line.get("voice_key")) if line.get("voice_key") else None
            items.append({"file": str(_audio_src(out[0])), "ref": ref if ref and Path(ref).is_file() else None,
                          "want": ["speaker", "aes"] if ref else ["aes"]})
            where.append((i, len(row) - 1))
        per_line.append(row)
    scores = _singer_score(jid, items) if items else None
    judge = "voice match + production quality" if scores else "words check only"
    for (i, r), sc in zip(where, scores or [{}] * len(where)):
        per_line[i][r]["scores"] = sc
    combined = {"outputs": dict(entry.get("outputs") or {})}
    report_lines, chosen_takes = [], []
    for i, row in enumerate(per_line):
        if not row:
            continue
        order = _q.rank_takes("speech", [x.get("scores") or {} for x in row], [x["wer"] for x in row], WORDS_WER_WARN)
        best = row[order[0]]
        e = takes[best["take"]][1]
        combined["outputs"][str(300 + i)] = e["outputs"][str(300 + i)]
        if f"asrp{i}" in e.get("outputs", {}):
            combined["outputs"][f"asrp{i}"] = e["outputs"][f"asrp{i}"]
        chosen_takes.append(best["take"] + 1)
        report_lines.append({"line": i + 1, "kept_take": best["take"] + 1, "takes": [
            {"take": x["take"] + 1, "seed": x["seed"], "word_error": None if x["wer"] is None else round(x["wer"], 3),
             **(x.get("scores") or {}), "score": _q.audio_score("speech", x.get("scores") or {}, x["wer"])}
            for x in (row[j] for j in order)]})
        for j in order[1:]:
            _drop_output(_audio_src(row[j]["item"]))
    _update(jid, quality={"level": level, "candidates": len(takes), "judge": judge, "lines": report_lines},
            notes=list((_get(jid) or {}).get("notes") or []) + [
                f"best of {len(takes)} takes per line ({judge}): kept take "
                + ", ".join(str(t) for t in chosen_takes) + (" (line by line)" if len(chosen_takes) > 1 else "") + "."])
    return combined


def _best_of_audio(client: httpx.Client, jid: str, job: dict, entry: dict) -> tuple:
    """5.53: music, BGM and SFX at the best level: more takes with new seeds, ranked by the judges (text match for
    sounds, production quality, enjoyment for music); the winner is finished as usual and the others are kept as
    alt1_flac... (as rendered). Returns (entry, alternates, report or None)."""
    import quality as _q
    p = job["params"]
    level = _job_level(job)
    n = _q.candidate_count(job["tool"], level)
    if (job["tool"] == "generate_music" and str(job.get("workflow") or "") in _q.SLOW_MUSIC_WORKFLOWS
            and float(p.get("duration") or 0) > _q.SLOW_MUSIC_SECONDS):
        n = 1          # 5.61.1: these songs carry no "engine" param, so the old check never fired; short ones take ~2 min
    first = _outputs(entry, "audio")
    if n <= 1 or len(first) != 1:
        return entry, [], ({"level": level, "candidates": 1} if job["tool"] in _q.CANDIDATES else None)
    takes = [(int(p.get("seed") or 0), entry)] + [(s, e) for s, e in _render_takes(client, jid, job, n, "take")
                                                  if len(_outputs(e, "audio")) == 1]
    if len(takes) == 1:
        return entry, [], {"level": level, "candidates": 1, "note": "the extra takes failed"}
    _update(jid, progress=f"best of {len(takes)}: judging")
    kind = job["kind"]
    text = p.get("prompt") or p.get("caption") or p.get("tags") or ""
    want = ["clap", "aes"] if kind in ("sfx", "bgm") and text else ["aes"]
    lyrics = str(p.get("lyrics") or "").strip() if kind == "music" and not p.get("instrumental") else ""
    if not any(l.strip() and not l.strip().startswith("[") for l in lyrics.splitlines()):
        lyrics = ""                     # 5.61.1: only section tags such as "[Instrumental]": no words to read back
    if kind == "music":
        want = ["aes", "song"] + (["lyrics"] if lyrics else [])     # 5.62: SongEval, and the words read back
    items = [{"file": str(_audio_src(_outputs(e, "audio")[0])), "text": str(text)[:400] or None, "want": want,
              **({"lyrics": lyrics[:3000]} if lyrics else {})} for _, e in takes]
    scores = _singer_score(jid, items)
    judged = bool(scores)
    # 5.63.0: the clipping / dropout checks need no model, so they run (and rank) when the judges are down too: a
    # clipped take 1 was kept unjudged over a clean take 2
    scores = scores or [{} for _ in items]
    for sc, it in zip(scores, items):            # 5.61.2: model-free clipping / dropout checks on each raw take
        d = _q.audio_defects(it["file"], kind)
        if d.get("defects"):
            sc["defects"] = d["defects"]
        if d:
            sc["checks"] = {k: v for k, v in d.items() if k != "defects"}
    order = _q.rank_takes(kind, scores)
    uneven = _q.uneven_terms(kind, scores)       # 5.63.0: a judge that failed on some takes only
    if judged:
        judge = ("text match + production quality" if "clap" in want else
                 "song judges (SongEval, production quality, enjoyment" + (", words read back)" if lyrics else ")")
                 if kind == "music" else "production quality + enjoyment")
    elif any(sc.get("defects") for sc in scores):
        judge = "clipping and dropout checks only (the judges did not answer)"
    else:
        judge = "unjudged (the judges did not answer): first take kept"
    rows = [{"take": i + 1, "seed": takes[i][0], **scores[i], "score": _q.audio_score(kind, scores[i])} for i in order]
    report = {"level": level, "candidates": len(takes), "judge": judge, "kept_seed": takes[order[0]][0], "takes": rows,
              **({"not_ranked_on": uneven} if uneven else {})}
    best = rows[0]
    bits = [f"best of {len(takes)} ({judge}): kept take {order[0] + 1}"]
    if best.get("aes"):
        bits.append(f"production quality {best['aes'].get('PQ', 0):.1f}/10")
    if best.get("clap") is not None:
        bits.append(f"text match {best['clap']:.2f}")
    if best.get("song"):
        bits.append(f"SongEval {best['song'].get('mean', 0):.2f}/5")
    if best.get("lyrics") is not None:
        bits.append(f"words {round(100 * best['lyrics'])}% clear")
    flagged = [f"take {r['take']} {' and '.join(r['defects'])}" for r in rows if r.get("defects")]
    if flagged:
        bits.append("checks: " + ", ".join(flagged) + (" (the kept take too)" if best.get("defects") else ""))
    if uneven:            # 5.63.0: said, so the kept take's score is not read as if every take had been scored alike
        bits.append("ranked without " + ", ".join(_q.TERM_NAMES.get(k, k) for k in uneven)
                    + " (it did not answer for every take; a take it missed is ranked lower)")
    failed = sorted({e.split(":", 1)[0] for e in (best.get("errors") or []) if ":" in e})
    if failed:            # 5.61.1: a judge that errored was silent (SongEval failed on every take live)
        bits.append("not judged by " + ", ".join({"song": "SongEval", "lyrics": "the word check", "aes": "audiobox",
                                                   "clap": "CLAP"}.get(f, f) for f in failed) + " (it failed; see the log)")
    _update(jid, notes=list((_get(jid) or {}).get("notes") or []) + ["; ".join(bits) + "."])
    alternates = [_outputs(takes[i][1], "audio")[0] for i in order[1:4]]
    return takes[order[0]][1], alternates, report


# ---------------------------------------------------------------- voice (VoxCPM2 / Breeze TTS 2 node packs)
# Graphs are built in code from the node definitions (ComfyUI-VoxCPM2, ComfyUI-Breeze-TTS-2), no workflow files.
VOICE_NODE_CLASSES = ["VoxCPM2_TTS", "VoxCPM2_Clone", "BreezeTTS2LoadModel", "BreezeTTS2VoiceDesign",
                      "BreezeTTS2VoiceClone", "BreezeTTS2VoiceDirection", "BreezeWhisperTranscribe"]
VOX_QUALITY = {"standard": 10, "high": 25}
BREEZE_MODEL = os.environ.get("BREEZE_MODEL", "int8 hybrid (recommended)")


def _voice_file(library: str, key: str) -> Path:
    return VOICE_DIR / library / f"{key}.json"


def _load_voice(library: str, name: str) -> Optional[dict]:
    path = _voice_file(library, slug(name, "voice"))
    return json.loads(path.read_text()) if path.is_file() else None


def _save_voice(rec: dict) -> None:
    path = _voice_file(rec["library"], rec["key"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(path)


def _speech_save(g: dict, nid: str, audio_link: list, prefix: str) -> None:
    g[nid] = {"class_type": "SaveAudioAdvanced", "inputs": {"audio": audio_link, "filename_prefix": prefix, "format": "flac"}}


def build_speech(p: dict, prefix: str, names: dict) -> dict:
    """The speech graph, plus (5.49) a words check: when Qwen3-ASR is installed each line is transcribed in the same
    run, and finish_speech warns about a take that doesn't say the words as written (the TTSDS2 study found an ASR
    check good for rejecting bad takes, not for ranking good ones)."""
    g = _build_speech_core(p, prefix, names)
    if p.get("check_words", True) and engines27 is not None and p.get("asr") == "qwen3":
        g["asr_load"] = {"class_type": "Qwen3ASRLoader", "inputs": {"model_name": engines27.QWEN3_ASR}}
        for nid in [k for k in g if g[k].get("class_type") == "SaveAudioAdvanced" and k.isdigit() and 300 <= int(k) < 400]:
            i = int(nid) - 300
            g[f"asr{i}"] = {"class_type": "Qwen3ASRTranscribe", "inputs": {
                "model": ["asr_load", 0], "audio": g[nid]["inputs"]["audio"], "language": "auto", "context": "",
                "max_new_tokens": 1024}}
            g[f"asrp{i}"] = {"class_type": "PreviewAny", "inputs": {"source": [f"asr{i}", 0]}}
    return g


_TAG = re.compile(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>")


_NUMBER_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
                    "hundred thousand million billion".split())


def _words(text: str, drop_numbers: bool = False) -> list[str]:
    """Words for the words check. 5.51: accented letters stay in their word (Café, Müller split in two), curly
    apostrophes count as apostrophes (don't). drop_numbers leaves digits and number words out (word_error_rate sets it
    when either side has digits: a script's "2026" and the transcript's "twenty twenty-six" are the same words)."""
    import unicodedata
    t = _TAG.sub(" ", text or "").lower().replace("\u2019", "'").replace("\u2018", "'")
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))   # café = cafe
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)*", t)
    if not drop_numbers:
        return words
    return [w for w in words if not re.fullmatch(r"\d+(st|nd|rd|th|s)?", w) and w not in _NUMBER_WORDS]


def word_error_rate(said: str, heard: str) -> float:
    """Word error rate of `heard` against `said` (style tags in brackets left out): edits / words said."""
    nums = bool(re.search(r"\d", f"{said} {heard}"))
    a, b = _words(said, nums), _words(heard, nums)
    if not a:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, wb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wa != wb))
        prev = cur
    return prev[-1] / len(a)


WORDS_WER_WARN = float(os.environ.get("WORDS_WER_WARN", "0.35"))


def _build_speech_core(p: dict, prefix: str, names: dict) -> dict:
    """One graph for all lines of a job (so the voice model loads once). Line i: node 200+i, save node 300+i."""
    g: dict = {}
    loaders: dict = {}
    for key, uploaded in names.items():          # one LoadAudio per reference voice
        nid = str(100 + len(loaders))
        g[nid] = {"class_type": "LoadAudio", "inputs": {"audio": uploaded}}
        loaders[key] = nid
    if p["engine"] == "breeze":
        g["10"] = {"class_type": "BreezeTTS2LoadModel", "inputs": {
            "model": BREEZE_MODEL, "dtype": "auto", "device": "auto", "attention": "auto",
            "decode_mode": "eager", "download_if_missing": True}}
    if p["engine"] in ("ming", "drama") and engines27 is None:
        raise RuntimeError(f"the {p['engine']} voice engine is not loaded on this server (engines27.py); update "
                           "media-mcp or pick another engine")
    for i, line in enumerate(p["lines"]):
        nid, seed = str(200 + i), int(p["seed"]) + i
        ref = loaders.get(line.get("voice_key")) if line.get("voice_key") else None
        if p["engine"] in ("ming", "drama") and engines27 is not None:
            ref_path = (p.get("inputs") or {}).get(line.get("voice_key")) if line.get("voice_key") else None
            link = (engines27.ming_nodes(g, p, i, line, ref, ref_path) if p["engine"] == "ming"
                    else engines27.drama_nodes(g, p, i, line, ref))
            _speech_save(g, str(300 + i), link, f"{prefix}_l{i:03d}")
            continue
        if p["engine"] == "voxcpm":
            # a leading "(whispering, scared)" in the text is a delivery instruction: move it into the style field,
            # so it is never spoken and cloning switches to controllable mode
            text, style = line["text"], line.get("style") or ""
            m = re.match(r"^\s*\(([^)]{1,200})\)\s*(.+)$", text, re.S)
            if m:
                style = ", ".join(x for x in (style, m.group(1).strip()) if x)
                text = m.group(2)
            line = dict(line, text=text, style=style or None)
            common = {"model_name": "VoxCPM2", "lora_name": "None", "text": text, "cfg_value": float(p["cfg"]),
                      "inference_timesteps": VOX_QUALITY[p["quality"]], "max_tokens": 4096, "normalize_text": True,
                      "seed": seed, "force_offload": VOICE_FORCE_OFFLOAD, "dtype": "auto", "device": "cuda",
                      "torch_compile": False}
            if ref:
                style = line.get("style") or ""
                g[nid] = {"class_type": "VoxCPM2_Clone", "inputs": dict(
                    common, voice_description=style, reference_audio=[ref, 0],
                    # with a style instruction use controllable cloning (no transcript); otherwise ultimate cloning
                    prompt_text="" if style else (line.get("transcript") or ""),
                    enable_denoiser=False, enable_asr=False, retry_max_attempts=3, retry_threshold=6.0)}
            else:
                desc = ", ".join(x for x in (line.get("description"), line.get("style")) if x)
                g[nid] = {"class_type": "VoxCPM2_TTS", "inputs": dict(common, voice_description=desc)}
        else:
            bseed = seed % 2147483646 + 1
            sampling = {"max_new_tokens": 3000, "temperature": 0.9,   # 5.51: 240 s (12.5 frames/s); 1500 cut off long lines
                         "top_k": 50, "top_p": 1.0,
                        "repetition_penalty": 1.1, "depth_temperature": 0.9, "depth_top_k": 50,
                        "depth_top_p": 1.0, "seed": bseed}
            base = {"breeze_model": ["10", 0], "text": line["text"]}
            if ref and line.get("style"):
                g[nid] = {"class_type": "BreezeTTS2VoiceDirection", "inputs": dict(
                    base, **sampling, reference_audio=[ref, 0], reference_text=line["transcript"],
                    instruction=line["style"], cfg_scale=4.0, stitch_reference="none")}
            elif ref:
                g[nid] = {"class_type": "BreezeTTS2VoiceClone", "inputs": dict(
                    base, **sampling, reference_audio=[ref, 0], reference_text=line["transcript"], cfg_scale=1.0)}
            else:
                desc = ". ".join(x for x in (line.get("description"), line.get("style")) if x)
                g[nid] = {"class_type": "BreezeTTS2VoiceDesign", "inputs": dict(base, **sampling, instruction=desc, cfg_scale=4.0)}
        _speech_save(g, str(300 + i), [nid, 0], f"{prefix}_l{i:03d}")
    return g


def asr_engine() -> str:
    """5.49: "qwen3" when Qwen3-ASR 1.7B is installed (about 5.4-5.8% word error rate on the Open ASR board against
    7.8% for Whisper large-v3 turbo, and half Whisper's error on sung vocals), else "whisper". ASR_ENGINE=whisper keeps
    Whisper. Used where only the words matter (voice transcripts); captions and word timing stay on faster-whisper,
    which gives timestamps."""
    if os.environ.get("ASR_ENGINE", "auto").strip().lower() == "whisper" or engines27 is None:
        return "whisper"
    try:
        return "qwen3" if engines27.QWEN3_ASR in _available_models("asr") else "whisper"
    except Exception:  # noqa: BLE001
        return "whisper"


ASR_LABELS = {"qwen3": "Qwen3-ASR 1.7B", "whisper": "whisper-large-v3-turbo"}


def asr_text(client, jid: str, audio_path, language: str = "auto", context: str = "") -> str:
    """The words of a clip from Qwen3-ASR (one ComfyUI run; no timestamps). Raises when it is not installed."""
    if asr_engine() != "qwen3":
        raise RuntimeError("Qwen3-ASR is not installed")
    up = _comfy_upload(client, audio_path, f"asr_{jid}_{Path(audio_path).name}", jid)
    lang = {"en": "English", "es": "Spanish", "de": "German", "fr": "French", "it": "Italian", "pt": "Portuguese",
            "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "ru": "Russian"}.get((language or "auto").lower(), "auto")
    entry = _comfy_exec(client, jid, "asr", lambda: build_transcribe(
        {"asr": "qwen3", "language": lang, "context": context}, "", {"audio": up})) or {}
    texts = [t for out in (entry.get("outputs") or {}).values() for t in (out.get("text") or []) if isinstance(t, str)]
    return (texts[0] if texts else "").strip()


def build_transcribe(p: dict, prefix: str, names: dict) -> dict:
    if p.get("asr") == "qwen3" and engines27 is not None:
        return {
            "1": {"class_type": "LoadAudio", "inputs": {"audio": names["audio"]}},
            "2": {"class_type": "Qwen3ASRLoader", "inputs": {"model_name": engines27.QWEN3_ASR}},
            "3": {"class_type": "Qwen3ASRTranscribe", "inputs": {"model": ["2", 0], "audio": ["1", 0],
                                                                 "language": p.get("language") or "auto",
                                                                 "context": p.get("context") or "",
                                                                 "max_new_tokens": 4096}},
            "4": {"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}},
        }
    return {
        "1": {"class_type": "LoadAudio", "inputs": {"audio": names["audio"]}},
        "2": {"class_type": "BreezeWhisperTranscribe", "inputs": {
            "audio": ["1", 0], "model": "whisper-large-v3-turbo", "dtype": "auto", "language": "auto",
            "task": "transcribe", "chunk_length_s": 30, "download_if_missing": True}},
        "3": {"class_type": "PreviewAny", "inputs": {"source": ["2", 1]}},
    }


BUILDERS["speech"] = build_speech
BUILDERS["transcribe"] = build_transcribe


def finish_speech(jid: str, entry: dict) -> None:
    job = _get(jid)
    p = job["params"]
    lines = p["lines"]
    dest_dir = _dest(job["library"], "speech")
    base = f"{job['name']}_{jid[:8]}"
    files: dict = {}
    warnings, line_info, game_srcs = [], [], []
    for i, line in enumerate(lines):
        out = (entry.get("outputs", {}).get(str(300 + i)) or {}).get("audio") or []
        if not out:
            raise RuntimeError(f"ComfyUI returned no audio for line {i + 1}")
        stem = base if len(lines) == 1 else f"{base}_line{i + 1:02d}"
        master = _take(out[0], dest_dir / f"{stem}.flac")
        _master_peak_safe(jid, master)          # 5.45.8: raw voice lines too (they peaked over 0 dBTP)
        levels = _levels(master)
        w = _quality_warning(levels)
        if w:
            warnings.append(f"line {i + 1}: {w}")
        game_src, steps = _game_ready(master, "speech", True, True)
        key = "" if len(lines) == 1 else f"line{i + 1:02d}_"
        files[f"{key}flac"] = _url(master)
        for ext in ("ogg", "mp3"):
            target = dest_dir / f"{stem}.{ext}"
            if _game_copy(game_src, target, ext, master):
                files[f"{key}{ext}"] = _url(target)
        keep = master.with_suffix(".game.wav")
        if game_src != master:
            shutil.copy(game_src, keep)
        game_srcs.append(keep if game_src != master else master)
        for tmp in (master.with_suffix(".work.wav"), master.with_suffix(".norm.wav")):
            tmp.unlink(missing_ok=True)
        info = {"speaker": line.get("speaker"), "text": line["text"], "seconds": levels.get("duration")}
        heard = [t for t in ((entry.get("outputs", {}).get(f"asrp{i}") or {}).get("text") or []) if isinstance(t, str)]
        if heard:
            wer = word_error_rate(line["text"], heard[0])
            info.update(heard=heard[0][:400], word_error=round(wer, 3))
            if wer > WORDS_WER_WARN:
                warnings.append(f"line {i + 1}: the words check heard \"{heard[0][:120]}\" ({wer:.0%} of the words "
                                "differ from the script) - generate this line again (another seed) before using it")
        line_info.append(info)
    if len(lines) > 1:  # the whole scene in one file, with pauses between turns
        pause = float(p.get("pause", 0.35))
        inputs, chains = [], []
        for i, src in enumerate(game_srcs):
            inputs += ["-i", str(src)]
            chains.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=mono,apad=pad_dur={pause}[a{i}]")
        fc = ";".join(chains) + ";" + "".join(f"[a{i}]" for i in range(len(game_srcs))) + f"concat=n={len(game_srcs)}:v=0:a=1[out]"
        scene = dest_dir / f"{base}_scene.flac"
        _ffmpeg_ok(*inputs, "-filter_complex", fc, "-map", "[out]", str(scene), what="scene assembly")
        files["scene_flac"] = _url(scene)
        for ext in ("ogg", "mp3"):
            target = dest_dir / f"{base}_scene.{ext}"
            if _game_copy(scene, target, ext):
                files[f"scene_{ext}"] = _url(target)
    for src in game_srcs:
        if src.name.endswith(".game.wav"):
            src.unlink(missing_ok=True)
    warning = "; ".join(warnings) or None
    _sidecar(dest_dir / f"{base}.flac", job, lines=line_info, warning=warning)
    _update(jid, status="done", finished=now(), files=files, lines=line_info, warning=warning,
            levels={"duration": round(sum((x["seconds"] or 0) for x in line_info), 2)})
    log.info("job %s speech done: %d line(s)", jid, len(lines))


def finish_transcribe(jid: str, entry: dict) -> None:
    job = _get(jid)
    texts = [t for out in entry.get("outputs", {}).values() for t in (out.get("text") or []) if isinstance(t, str)]
    transcript = (texts[0] if texts else "").strip()
    if not transcript:
        raise RuntimeError("the speech recogniser returned an empty transcript (is the clip speech?)")
    rec = _load_voice(job["library"], job["params"]["voice_name"])
    if rec:
        rec.update(transcript=transcript, transcript_source=ASR_LABELS.get(job["params"].get("asr") or "whisper"),
                   status="ready")
        _save_voice(rec)
    _update(jid, status="done", finished=now(), files={}, transcript=transcript)


# ---------------------------------------------------------------- local (ffmpeg) jobs


def _audio_chain(volume: float, delay: float, fade_out: float, duration: float) -> str:
    af = [f"volume={volume:g}"]
    if delay > 0:
        ms = int(delay * 1000)
        af.append(f"adelay={ms}|{ms}")
    af.append("apad")
    if fade_out > 0:
        af.append(f"afade=t=out:st={max(0.0, duration - fade_out):.3f}:d={fade_out:g}")
    return ",".join(af)


def run_add_audio(client: httpx.Client, jid: str) -> None:
    job = _get(jid)
    p = job["params"]
    _update(jid, status="running", started=now())
    video, audio = p["inputs"]["video"], p["inputs"]["audio"]
    info = _probe(video)
    dur = info.get("duration") or 0
    dest_dir = _dest(job["library"], "video")
    out = dest_dir / f"{job['name']}_{jid[:8]}.mp4"
    a_in = (["-stream_loop", "-1"] if p["loop"] else []) + ["-ss", str(p["audio_start"]), "-i", audio]
    chain = _audio_chain(p["volume"], p["at_seconds"], p["fade_out"], dur)
    if p["mode"] == "mix" and info.get("has_audio"):
        fc = (f"[1:a]{chain}[new];[0:a]volume={p['original_volume']:g},apad[orig];"
              f"[orig][new]amix=inputs=2:duration=first:normalize=0[a]")
    else:
        fc = f"[1:a]{chain}[a]"
    _ffmpeg_ok("-i", video, *a_in, "-filter_complex", fc, "-map", "0:v", "-map", "[a]", "-c:v", "copy",
               "-c:a", "aac", "-b:a", "256k", "-t", f"{dur:.3f}", "-movflags", "+faststart", str(out), what="audio mux")
    info = _probe(out)
    _sidecar(out, job, video=info)
    _update(jid, status="done", finished=now(), files={"mp4": _url(out)}, video=info)


def _normalize_clip(src: str, dest: Path, w: int, h: int, fps: float, frames: Optional[int] = None,
                    keep_audio: bool = True, grade: Optional[dict] = None, lossless: bool = False) -> Path:
    """Re-encode a clip to a common size/fps (letterbox-free crop) so clips can be joined.
    5.63.0: the picture is brought to BT.709 and tagged (an untagged SD clip is BT.601 and was scaled into HD as it
    was); grade is a colormatch correction applied in this same encode; lossless writes a work file (x264 qp 0, PCM
    sound; give dest an .mkv name) for a caller that encodes the joined result once more."""
    import studio as _studio
    pre, tags = _studio.to709(src)
    if grade:
        import colormatch as _cm
        pre += _cm.grade_step(grade)
    vf = pre + f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,fps={fps:g}"
    args = ["-i", src]
    out_opts: list[str] = []
    if frames:
        vf += f",tpad=stop_mode=clone:stop={frames}"
        out_opts = ["-frames:v", str(frames)]
    info = _probe(src)
    if keep_audio:
        if info.get("has_audio"):
            amap = ["-map", "0:a:0"]
            af = ["-af", "aresample=48000,apad"]
        else:
            args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
            amap = ["-map", "1:a:0"]
            af = []
        length = frames / fps if frames else info.get("duration", 0)
        codec = _studio.MEZZ_A if lossless else ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
        audio_args = amap + af + codec + ["-t", f"{length:.3f}"]
    else:
        audio_args = ["-an"]
    venc = _studio.MEZZ_V if lossless else ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p"]
    _ffmpeg_ok(*args, "-map", "0:v:0", "-vf", vf, *venc, *tags, "-r", f"{fps:g}", *out_opts, *audio_args, str(dest),
               what=f"normalising {Path(src).name}")
    return dest


def run_stitch(client: httpx.Client, jid: str) -> None:
    job = _get(jid)
    p = job["params"]
    _update(jid, status="running", started=now())
    clips = p["inputs"]["clips"]
    first = _probe(clips[0])
    w, h = (VIDEO_SIZES[p["resolution"]] if p.get("resolution") else (first.get("width", 1280), first.get("height", 720)))
    w, h = int(w) // 2 * 2, int(h) // 2 * 2
    fps = float(p.get("fps") or first.get("fps") or 24)
    work = STATE_DIR / "work" / jid
    work.mkdir(parents=True, exist_ok=True)
    try:
        segs, durs = [], []
        for i, c in enumerate(clips):
            if (_get(jid) or {}).get("status") == "cancelled":
                raise JobCancelled()
            # 5.63.0: with a crossfade the segments are work files (the crossfade is the one lossy encode); with
            # cuts they are the delivered encode, joined by copying
            xf = not (p["transition"] == "cut" or len(clips) == 1)
            seg = _normalize_clip(c, work / f"seg{i:03d}.{'mkv' if xf else 'mp4'}", w, h, fps, keep_audio=True, lossless=xf)
            segs.append(seg)
            durs.append(_probe(seg).get("duration", 0))
            _update(jid, progress=f"prepared clip {i + 1}/{len(clips)}")
        joined = work / "joined.mp4"
        t = float(p["transition_seconds"])
        if p["transition"] == "cut" or len(segs) == 1:
            lst = work / "list.txt"
            lst.write_text("".join(f"file '{s.resolve().as_posix()}'\n" for s in segs))
            _ffmpeg_ok("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(joined), what="concat")
        else:
            if min(durs) <= t * 2:
                raise RuntimeError(f"every clip must be longer than {t * 2:g} s for a {t:g} s crossfade")
            ins = []
            for s in segs:
                ins += ["-i", str(s)]
            fc, v_prev, a_prev, offset = [], "[0:v]", "[0:a]", 0.0
            for i in range(1, len(segs)):
                offset += durs[i - 1] - t
                fc.append(f"{v_prev}settb=AVTB[sa{i}];[{i}:v]settb=AVTB[sb{i}];"
                          f"[sa{i}][sb{i}]xfade=transition=fade:duration={t:g}:offset={offset:.3f}[v{i}]")
                fc.append(f"{a_prev}[{i}:a]acrossfade=d={t:g}[a{i}]")
                v_prev, a_prev = f"[v{i}]", f"[a{i}]"
            import studio as _studio
            _ffmpeg_ok(*ins, "-filter_complex", ";".join(fc), "-map", v_prev, "-map", a_prev, "-c:v", "libx264",
                       "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", *_studio.TAG709, "-c:a", "aac", "-b:a", "192k",
                       str(joined), what="crossfade")
        dest_dir = _dest(job["library"], "video")
        out = dest_dir / f"{job['name']}_{jid[:8]}.mp4"
        if p["inputs"].get("audio"):
            dur = _probe(joined).get("duration", 0)
            chain = _audio_chain(p["audio_volume"], 0, min(2.0, dur / 10), dur)
            if p["keep_clip_audio"]:
                fc = f"[1:a]{chain}[new];[0:a]volume=1,apad[orig];[orig][new]amix=inputs=2:duration=first:normalize=0[a]"
            else:
                fc = f"[1:a]{chain}[a]"
            _ffmpeg_ok("-i", str(joined), "-ss", str(p["audio_start"]), "-i", p["inputs"]["audio"], "-filter_complex", fc,
                       "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-t", f"{dur:.3f}",
                       "-movflags", "+faststart", str(out), what="soundtrack mux")
        elif not p["keep_clip_audio"]:
            _ffmpeg_ok("-i", str(joined), "-c", "copy", "-an", "-movflags", "+faststart", str(out), what="audio strip")
        else:
            _ffmpeg_ok("-i", str(joined), "-c", "copy", "-movflags", "+faststart", str(out), what="finalise")
        info = _probe(out)
        _sidecar(out, job, video=info)
        _update(jid, status="done", finished=now(), files={"mp4": _url(out)}, video=info, progress=None)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------- music video pipeline


_CONTRACTIONS = {
    "i'm": "i am", "you're": "you are", "we're": "we are", "they're": "they are", "it's": "it is",
    "that's": "that is", "what's": "what is", "there's": "there is", "here's": "here is", "he's": "he is",
    "she's": "she is", "let's": "let us", "i've": "i have", "you've": "you have", "we've": "we have",
    "they've": "they have", "i'll": "i will", "you'll": "you will", "we'll": "we will", "they'll": "they will",
    "it'll": "it will", "i'd": "i would", "you'd": "you would", "we'd": "we would", "they'd": "they would",
    "don't": "do not", "doesn't": "does not", "didn't": "did not", "can't": "can not", "cannot": "can not",
    "won't": "will not", "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "haven't": "have not", "hasn't": "has not", "couldn't": "could not", "wouldn't": "would not",
    "shouldn't": "should not", "ain't": "is not", "gonna": "going to", "wanna": "want to", "gotta": "got to",
    "'cause": "because", "cause": "because", "y'all": "you all", "o'er": "over",
}
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _num_words(n % 100))
    if 1100 <= n < 10000 and n % 100 and not 2000 <= n < 2010:                 # years: 1999, 2028
        return _num_words(n // 100) + " " + (_num_words(n % 100) if n % 100 >= 10 else "oh " + _ONES[n % 10])
    if n < 1_000_000:
        return _num_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + _num_words(n % 1000))
    return str(n)


def _spoken_words(text: str) -> list[str]:
    """Words as they are said, for comparing a script or lyrics with what speech recognition heard: curly and straight
    apostrophes alike ("it’s" stays one word), contractions written out ("it's" = "it is"), numbers spelled out,
    possessive 's and other apostrophes dropped ("nature's" = "natures")."""
    t = (text or "").lower().replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    t = re.sub(r"\d+", lambda m: " " + _num_words(int(m.group())) + " ", t)
    t = re.sub(r"in'(?=\s|$|[,.!?;:])", "ing", t)                         # singin' -> singing
    out = []
    for w in re.findall(r"[a-z0-9']+", t):
        w = _CONTRACTIONS.get(w, w)
        out.extend(x.replace("'", "") for x in w.split())
    return [w for w in out if w]


def _lyric_words(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text or "")          # [verse], [chorus], (ooh) are not sung words
    return _spoken_words(text)


def _lyrics_heard(known: Optional[str], lines: list) -> Optional[float]:
    """Share of the known lyric words (each word as often as it is sung) found in the recognised lines."""
    want = _lyric_words(known or "")
    if len(want) < 8:
        return None
    from collections import Counter
    got = Counter(_lyric_words(" ".join(str(ln.get("text") or "") for ln in lines)))
    need = Counter(want)
    return round(sum(min(c, got[w]) for w, c in need.items()) / len(want), 3)


def _shot_seed(base: int, i: int, attempt: int) -> int:
    return base + i * 101 + attempt * 7919


# Music-video stills must not carry words: Klein draws quoted (and shouted, all-caps) phrases as lettering, so lyrics
# that reach a scene came out painted into the shot, misspelled ("GO! I'M STTLL RUNNING!"), under the real captions.
MV_NO_TEXT = (" One single scene filling the frame, no split screen, no collage, no inset pictures."
              " No text, no lettering, no captions, no subtitles, no signs or banners with words.")


def _scene_text(text: str) -> str:
    """A scene or motion line without quoted phrases, so no model renders or speaks them as written words."""
    return re.sub(r'["\u201c\u201d\u00ab\u00bb]', "", text or "").strip()


def _mv_keyframe_params(p: dict, shot: dict, i: int, attempt: int) -> tuple[str, dict]:
    style = f" {_scene_text(p['style'])}" if p.get("style") else ""
    aspect = VIDEO_ASPECT[p["resolution"]]
    scene = _scene_text(shot["scene"])
    if shot.get("quiet"):
        scene = re.sub(r"\bsinging passionately\b", "listening to the music with lips closed", scene)
    if shot["use_singer"]:
        prompt = (f"Cinematic music video still. The person from the reference image, with exactly the same face, "
                  f"hair and identity, {scene}.{style}{MV_NO_TEXT}")
        return "klein_edit", {"prompt": prompt, "enhance": True, "aspect": aspect, "megapixels": 1.0,
                              "seed": _shot_seed(p["seed"], i, attempt)}
    prompt = f"Cinematic music video still, {scene}.{style}{MV_NO_TEXT}"
    return "klein_t2i", {"prompt": prompt, "enhance": True, "aspect": aspect, "megapixels": 1.0,
                         "seed": _shot_seed(p["seed"], i, attempt)}


def _mv_clip_params(p: dict, shot: dict, i: int, attempt: int) -> dict:
    style = f" {_scene_text(p['style'])}" if p.get("style") else ""
    dur = shot["end"] - shot["start"]
    base = {"resolution": p["resolution"], "fps": p["fps"], "duration": dur, "seed": _shot_seed(p["seed"], i, attempt)}
    if shot["type"] == "performance" and shot.get("quiet"):
        # 5.51: a performance shot over a part with no voice: no lip-sync (the mouth would move to nothing)
        # 5.51.4: on LTX-2.3, like the lip-sync shots beside it. A/B on the same keyframe: LTX-2.3 kept her face and
        # stayed calm; LTX-2.5 moved three times as much and her face drifted. (LTX-2.5 stays on b-roll scenes, where
        # it followed the camera move the prompt asked for and LTX-2.3 barely moved.)
        return dict(base, mode="i2v", prompt=f"{QUIET_MOTION}.{style} No on-screen text.", enhance=False,
                    engine="ltx2.3")
    if shot["type"] == "performance":
        motion = shot.get("motion") or ("The singer performs this part of the song with expressive emotion, "
                                        "lips perfectly synced to the vocals, natural head and body movement")
        return dict(base, mode="ia2v", prompt=f"{_scene_text(motion)}.{style} No on-screen text.", enhance=False,
                    audio_start=shot["start"])
    motion = shot.get("motion") or "Slow cinematic camera movement through the scene"
    return dict(base, mode="i2v", prompt=f"{_scene_text(motion)}.{style} No on-screen text.", enhance=False)


def _fit_shots_to_vocals(jid: str, p: dict, shots: list, steps: list, vocals: Path) -> list:
    """5.51: fit the shots to where the singing is, before any keyframe is drawn. An automatic plan is cut again
    along the sung and instrumental stretches; a planned performance shot that is mostly instrumental (under 25 %
    sung) is rendered without lip-sync. Saved in the job, so a resumed job keeps the same plan."""
    if any(st.get("keyframe") or st.get("clip") for st in steps) or p.get("vocal_fit"):
        return shots                                # already fitted (or under way with the old plan)
    try:
        active = _vocal_activity(vocals)
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: vocal activity not read: %s", jid, exc)
        active = None
    if not active:
        return shots
    total = shots[-1]["end"]
    notes = []
    if p.get("auto_plan"):
        new = _vocal_shots(total, p.get("concept") or "", active, p.get("broll_concept"))
        if new and all(1.0 <= s_["end"] - s_["start"] <= LTX_MAX_SECONDS for s_ in new):
            shots = new
            sync = [s_ for s_ in shots if s_["type"] == "performance" and not s_.get("quiet")]
            notes.append(f"shots follow the singing: {len(sync)} lip-synced "
                         f"({sum(s_['end'] - s_['start'] for s_ in sync):.1f} s), "
                         f"{len(shots) - len(sync)} over the parts with no voice (b-roll, or the singer listening)")
    quiet = 0
    for s_ in shots:
        if s_["type"] == "performance" and not s_.get("quiet") and _sung_share(active, s_["start"], s_["end"]) < 0.25:
            s_["quiet"] = True
            quiet += 1
    if quiet:
        notes.append(f"{quiet} performance shot(s) fall on a part with no singing: the singer listens there "
                     "instead of mouthing words")
    p = dict(p, shots=shots, vocal_fit=True)
    steps = [{} for _ in shots]
    old_notes = list((_get(jid) or {}).get("notes") or [])
    _update(jid, params=p, steps=steps, notes=old_notes + notes)
    return shots


LIP_PROMPT = ("These are frames from a music video. For each picture, in order, say whether the person's mouth is "
              "open as if singing or speaking (true) or closed / at rest (false). A smile with closed lips is false. "
              'Answer only with JSON: {"open": [true, false, ...]} with one value per picture.')


def lip_check(video: Path, vocals: Path, windows: list, work: Path, per_group: int = 4) -> Optional[dict]:
    """5.51: does the mouth move with the voice? Frames where the vocal track is silent and frames where it sings
    (only inside `windows`, the (start, end) seconds where the singer is on screen) are shown to the vision model.
    Returns {"quiet": [open, checked], "sung": [open, checked], "note": str | None, "warn": bool}, or None when the
    vision model is off or there is nothing to compare."""
    if not str(vision_status()).startswith("ok"):
        return None
    active = _vocal_activity(vocals)
    if not active:
        return None
    step = 0.1

    def pick(want: bool) -> list:
        out = []
        for a, b in windows:
            i, j = int(a / step) + 3, int(b / step) - 3          # keep clear of the cuts
            run = []
            for k in range(i, min(j, len(active))):
                near = active[max(0, k - 4):k + 5]
                if (want and all(near)) or (not want and not any(near)):   # well inside a sung / silent stretch
                    run.append(k)
            if run:
                out += [run[x * len(run) // 5] * step for x in range(1, 5)]
        out = sorted(set(round(t, 2) for t in out))
        if len(out) > per_group:                                   # spread over the whole video
            out = [out[round(x * (len(out) - 1) / (per_group - 1))] for x in range(per_group)]
        return out

    work.mkdir(parents=True, exist_ok=True)
    result: dict = {}
    for label, want in (("quiet", False), ("sung", True)):
        times = pick(want)
        if not times:
            result[label] = [0, 0]
            continue
        frames = []
        for t in times:
            f = work / f"lip_{label}_{t:.2f}.jpg"
            r = _ffmpeg("-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                        "-vf", "scale='min(768,iw)':-2", "-q:v", "3", str(f), timeout=60)
            if r.returncode == 0 and f.is_file():
                frames.append(f)
        if not frames:
            result[label] = [0, 0]
            continue
        content = [_image_part(f) for f in frames] + [{"type": "text", "text": LIP_PROMPT}]
        try:
            ans = _llm_json("You check lip-sync in videos. Look only at the mouth.", content, 300, 0.1)
        except Exception as exc:  # noqa: BLE001        a check must never fail the video
            log.warning("lip check failed: %s", exc)
            return None
        vals = [bool(v) for v in (ans or {}).get("open") or []][: len(frames)]
        if len(vals) != len(frames):
            return None
        result[label] = [sum(vals), len(vals)]
    q_open, q_n = result["quiet"]
    s_open, s_n = result["sung"]
    note, warn = None, False
    if q_n >= 2 and q_open / q_n >= 0.5:
        note, warn = (f"lip check: the mouth moves where there is no voice ({q_open} of {q_n} frames from the "
                      "parts with no singing show it open)"), True
    elif s_n >= 3 and s_open / s_n <= 0.25:
        note, warn = (f"lip check: the lip-sync looks weak (the mouth is closed in {s_n - s_open} of {s_n} frames "
                      "where the voice sings)"), True
    elif q_n or s_n:
        note = (f"lip check: mouth open in {s_open} of {s_n} sung frames and {q_open} of {q_n} frames with no voice")
    return {**result, "note": note, "warn": warn}


def _image_part(path: Path) -> dict:
    import base64
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                               + base64.b64encode(Path(path).read_bytes()).decode()}}


def run_music_video(client: httpx.Client, jid: str) -> None:
    job = _get(jid)
    p = job["params"]
    shots = p["shots"]
    n = len(shots)
    folder = _dest(job["library"], "music_video") / f"{job['name']}_{jid[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    steps = job.get("steps") or [{} for _ in shots]
    if job["status"] != "running":
        _update(jid, status="running", started=now(), steps=steps)

    def progress(text: str) -> None:
        _update(jid, progress=text, steps=steps)

    singer_name = None
    if any(s["use_singer"] for s in shots):
        singer_name = _comfy_upload(client, p["inputs"]["singer"], f"mcp_{jid}_singer{Path(p['inputs']['singer']).suffix.lower()}")
    song_name = None
    if any(s["type"] == "performance" for s in shots):
        # 5.45.3: the lip-sync is driven by the vocals alone when the singer service can split them, so drums and bass
        # don't move the mouth on the beat (as InfiniteTalk does since 5.44); the full mix stays the soundtrack
        drive = p["inputs"]["song"]
        voc = None
        given = p["inputs"].get("vocals")
        if given and Path(given).is_file():
            voc = Path(given)                       # 5.51: the song's own vocal track (a parody's new vocal)
        elif engines26 is not None and getattr(engines26, "MV_VOCAL_STEM", True) and SINGER_URL:
            progress("splitting off the vocals to drive the lip-sync")
            voc = engines26.vocal_drive(client, jid, Path(drive))
        if voc:
            try:
                act = _vocal_activity(Path(voc))
            except Exception:  # noqa: BLE001
                act = None
            if not act or sum(act) / len(act) < 0.03:
                # 5.51: a vocal track with (almost) no voice would drive every mouth with silence; the parody
                # sweep's split came back at -93 dB. The full mix drives it instead, and the notes say so
                old_notes = list((_get(jid) or {}).get("notes") or [])
                _update(jid, notes=old_notes + ["the vocal track had almost no voice in it, so the lip-sync is "
                                                "driven by the full mix and the shots were not fitted to the singing"])
                voc = None
        if voc:
            drive = str(voc)
            _update(jid, mv_drive="vocals", mv_vocals=str(voc))
            shots = _fit_shots_to_vocals(jid, p, shots, steps, Path(voc))
            n = len(shots)
            steps = (_get(jid) or {}).get("steps") or steps
        padded = _pad_audio(drive, UPLOAD_DIR / f"{jid}_song_padded.wav")
        song_name = _comfy_upload(client, padded, f"mcp_{jid}_song.wav")
        Path(padded).unlink(missing_ok=True)        # 5.51: uploaded; it piled up in the uploads folder

    # 1) every keyframe first (Klein), so the 22B video model is loaded once for all the clips
    for i, shot in enumerate(shots):
        kf = folder / f"shot{i + 1:02d}_keyframe.png"
        if steps[i].get("keyframe") and kf.is_file():
            continue
        progress(f"keyframes: {i + 1}/{n} (then {n} video clips, then assembly)")
        for attempt in range(2):
            workflow, kp = _mv_keyframe_params(p, shot, i, attempt)
            names = {"image0": singer_name} if workflow == "klein_edit" else {}
            try:
                entry = _comfy_exec(client, jid, f"kf{i}_{attempt}",
                                    lambda: BUILDERS[workflow](kp, f"mcp/{jid}/kf{i:02d}", names))
                if not _outputs(entry, "images"):
                    raise RuntimeError("no image returned")
                # 5.63.0: at the best level the keyframe is the judge's pick of several (see keyframe_best)
                entry = keyframe_best(client, jid, f"kf{i}_{attempt}", entry,
                                      lambda sd: BUILDERS[workflow](dict(kp, seed=sd), f"mcp/{jid}/kf{i:02d}", names),
                                      int(kp.get("seed") or 0), str(kp.get("prompt") or ""),
                                      refs=[(p.get("inputs") or {}).get("singer")] if workflow == "klein_edit" else (),
                                      edit=workflow == "klein_edit")
                images = _outputs(entry, "images")
                _take(images[0], kf)
                steps[i]["keyframe"] = str(kf)
                break
            except JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s keyframe %d attempt %d failed: %s", jid, i + 1, attempt + 1, exc)
                if attempt == 1:
                    raise RuntimeError(f"keyframe for shot {i + 1} failed twice: {exc}")
        progress(f"keyframes: {i + 1}/{n} done")

    # 2) video clips: performance shots lip-sync to the song section (LTX-2.3), b-roll animates the keyframe (LTX-2.5
    # when installed). Performance shots render first so the big model family switches only once.
    for i in sorted(range(n), key=lambda k: shots[k]["type"] != "performance"):    # LTX-2.3 shots, then LTX-2.5
        shot = shots[i]
        clip = folder / f"shot{i + 1:02d}.mp4"
        if steps[i].get("clip") and clip.is_file():
            continue
        progress(f"video clips: {i + 1}/{n} ({shot['type']}, {shot['end'] - shot['start']:.1f} s)")
        kf_name = _comfy_upload(client, steps[i]["keyframe"], f"mcp_{jid}_kf{i:02d}.png")
        for attempt in range(2):
            cp = _mv_clip_params(p, shot, i, attempt)
            if p.get("enhance") and _llm_ready():
                text, _ = _video_prompt(jid, f"clip{i}", cp["prompt"], steps[i]["keyframe"])
                cp = dict(cp, prompt=text, enhance=False)
            names = {"image": kf_name}
            if cp["mode"] == "ia2v":
                names["audio"] = song_name
            try:
                entry = _comfy_exec(client, jid, f"clip{i}_{attempt}",
                                    lambda: build_ltx(cp, f"mcp/{jid}/clip{i:02d}", names))
                videos = _outputs(entry, "images")
                if not videos:
                    raise RuntimeError("no video returned")
                _take(videos[0], clip)
                steps[i]["clip"] = str(clip)
                break
            except JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s clip %d attempt %d failed: %s", jid, i + 1, attempt + 1, exc)
                if attempt == 1:
                    raise RuntimeError(f"video clip for shot {i + 1} failed twice: {exc}")
        if not steps[i].get("graded"):              # 5.59: pull the clip's colours back toward its keyframe
            # 5.63.0: only measured here; the correction is applied in the assembly's own encode of the shot (it was
            # a CRF 16 pass over the clip, one more lossy generation). The shot's own file stays as rendered.
            import colormatch
            steps[i]["grade"] = colormatch.plan_clip(clip, Path(steps[i]["keyframe"]))
            steps[i]["graded"] = "in the final video" if steps[i]["grade"] else "close enough"
        progress(f"video clips: {i + 1}/{n} done")

    # 3) assembly: exact frame counts per shot (cuts land on the planned times), song as the soundtrack
    progress("assembling the final video")
    w, h = VIDEO_SIZES[p["resolution"]]
    fps = int(p["fps"])
    work = STATE_DIR / "work" / jid
    work.mkdir(parents=True, exist_ok=True)
    try:
        segs = []
        for i, shot in enumerate(shots):
            frames = round(shot["end"] * fps) - round(shot["start"] * fps)
            segs.append(_normalize_clip(steps[i]["clip"], work / f"seg{i:03d}.mp4", w, h, fps, frames=frames, keep_audio=False,
                                        grade=steps[i].get("grade") or None))
        lst = work / "list.txt"
        lst.write_text("".join(f"file '{s.resolve().as_posix()}'\n" for s in segs))
        silent = work / "video.mp4"
        _ffmpeg_ok("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(silent), what="concat")
        total = shots[-1]["end"]
        out = folder.parent / f"{job['name']}_{jid[:8]}.mp4"
        _ffmpeg_ok("-i", str(silent), "-i", p["inputs"]["song"], "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                   "-c:a", "aac", "-b:a", "256k", "-af", f"afade=t=out:st={max(0.0, total - 1.5):.3f}:d=1.5,"
                   + TP_LIMIT, "-ar", "48000",
                   "-t", f"{total:.3f}", "-movflags", "+faststart", str(out), what="final mux")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    info = _probe(out)
    files = {"mp4": _url(out)}
    for i in range(n):
        files[f"shot{i + 1:02d}_mp4"] = _url(Path(steps[i]["clip"]))
        files[f"shot{i + 1:02d}_keyframe"] = _url(Path(steps[i]["keyframe"]))
    _sidecar(out, job, video=info, shots_folder=str(folder))
    given_voc = (job.get("params") or {}).get("inputs", {}).get("vocals")
    mv_notes = ([f"the performance shots lip-sync to the vocals alone ("
                 f"{'the song’s own vocal track' if given_voc else 'split from the song'}); the soundtrack is the full mix"]
                if (_get(jid) or {}).get("mv_drive") == "vocals" else [])
    mv_notes = list((_get(jid) or {}).get("notes") or []) + mv_notes
    extra: dict = {}
    voc = (_get(jid) or {}).get("mv_vocals")
    windows = [(s_["start"], s_["end"]) for s_ in shots if s_.get("use_singer")]
    if voc and Path(voc).is_file() and windows:
        progress("checking the lip-sync")
        lc = lip_check(out, Path(voc), windows, STATE_DIR / "work" / f"{jid}_lip")
        shutil.rmtree(STATE_DIR / "work" / f"{jid}_lip", ignore_errors=True)
        if lc and lc.get("note"):
            mv_notes.append(lc["note"])
            extra["lip_check"] = {k: lc[k] for k in ("quiet", "sung")}
            if lc.get("warn"):
                extra["warning"] = lc["note"]
    _update(jid, status="done", finished=now(), files=files, video=info, progress=None, steps=steps,
            **({"notes": mv_notes} if mv_notes else {}), **extra)
    log.info("job %s music video done: %s", jid, out.name)



# ---------------------------------------------------------------- LeVo 2 songs (separate media-levo container)

LEVO_TAGS = [  # (pattern on the section label, LeVo structure tag, has lyrics)
    (r"pre-?chorus|verse|rap|spoken|post-?chorus", "verse", True),
    (r"chorus|hook|refrain", "chorus", True),
    (r"bridge|breakdown", "bridge", True),
    (r"intro", "intro-short", False),
    (r"outro|fade|ending|end", "outro-short", False),
    (r"inst|solo|break|interlude|drop|build|riff", "inst-medium", False),
    (r"silence", "silence", False),
]
LEVO_OFFICIAL_TAGS = {"verse", "chorus", "bridge", "intro-short", "intro-medium", "intro-long", "outro-short",
                      "outro-medium", "outro-long", "inst-short", "inst-medium", "inst-long", "silence"}


def _levo_lyrics(text: str) -> str:
    """Convert '[Verse 1]\nline\nline\n\n[Chorus]...' (ACE-Step style) into LeVo's format:
    '[intro-short] ; [verse] line. line. ; [chorus] line. ; [outro-short]'."""
    text = (text or "").strip()
    if not text:
        raise ValueError("lyrics are required (LeVo 2 sings them)")
    if " ; " in text and re.search(r"\[(verse|chorus)\]", text):
        tags = set(re.findall(r"\[([a-z-]+)\]", text))
        bad = tags - LEVO_OFFICIAL_TAGS
        if bad:
            raise ValueError(f"unknown LeVo structure tags: {', '.join(sorted(bad))}")
        return text                                  # already in LeVo's own format
    sections: list[tuple[str, list[str]]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.fullmatch(r"\[([^\]]+)\]", line)
        if m:
            label = m.group(1).lower()
            for pat, tag, _ in LEVO_TAGS:
                if re.search(pat, label):
                    sections.append((tag, []))
                    break
            else:
                sections.append(("verse", []))
            continue
        if not sections:
            sections.append(("verse", []))
        line = re.sub(r"[()\[\]]", "", line).replace(";", ",").strip()
        line = re.sub(r"[\s.,!?:;-]+$", "", line)
        if line:
            sections[-1][1].append(line + ".")
    has_lyrics = {t for _, t, lyr in LEVO_TAGS if lyr}
    parts = []
    for tag, lines in sections:
        if tag in has_lyrics:
            if lines:
                parts.append(f"[{tag}] " + " ".join(lines))
        else:
            parts.append(f"[{tag}]")
    if not any(p.startswith(("[verse]", "[chorus]", "[bridge]")) for p in parts):
        raise ValueError("the lyrics need at least one sung section with words ([Verse], [Chorus] or [Bridge])")
    if not parts[0].startswith("[intro"):
        parts.insert(0, "[intro-short]")
    if not parts[-1].startswith("[outro"):
        parts.append("[outro-short]")
    return " ; ".join(parts)


def run_levo(client: httpx.Client, jid: str) -> None:
    job = _get(jid)
    p = job["params"]
    if not LEVO_URL:
        raise RuntimeError("LEVO_URL is not set, so the LeVo 2 service is not configured")
    if job["status"] != "running":
        _update(jid, status="running", started=now(), progress="starting")
    lc = httpx.Client(base_url=LEVO_URL, timeout=60)
    try:
        st = lc.get(f"/status/{jid}")
        if st.status_code == 404:
            busy_since = time.time()
            while True:  # the LeVo service runs one song at a time
                _comfy_free(client)  # LeVo shares the 4060 Ti: unload ComfyUI's models first
                r = lc.post("/generate", json={"id": jid, "lyrics": p["levo_lyrics"], "prompt": p["prompt"],
                                               "duration": p["duration"], "seed": p["seed"] % 2147483647,
                                               "steps": p["steps"], "cfg": p["cfg"], "lm": p["model"]})
                if r.status_code != 409:
                    break
                if (_get(jid) or {}).get("status") == "cancelled":
                    raise JobCancelled()
                _busy_too_long("LeVo", busy_since, r)
                _update(jid, progress="waiting for the LeVo service to finish another song")
                time.sleep(10)
            if r.status_code not in (200, 202):
                raise RuntimeError(f"LeVo service refused the job: HTTP {r.status_code} {r.text[:300]}")
        deadline = time.time() + max(JOB_TIMEOUT, 4 * 3600)
        while True:
            if (_get(jid) or {}).get("status") == "cancelled":
                lc.post(f"/cancel/{jid}")
                raise JobCancelled()
            try:
                st = lc.get(f"/status/{jid}")
            except Exception:  # noqa: BLE001
                _remote_cancel(lc, jid)      # 5.63.0: this job fails here; the song must not go on holding the GPU
                raise
            if st.status_code != 200:
                raise RuntimeError("the LeVo service lost this job (was it restarted?)")
            s = st.json()
            if s.get("state") == "done":
                break
            if s.get("state") in ("failed", "cancelled"):
                raise RuntimeError("LeVo: " + (s.get("error") or s.get("state")))
            _update(jid, progress=str(s.get("progress") or s.get("state"))[:300])
            if time.time() > deadline:
                lc.post(f"/cancel/{jid}")
                raise RuntimeError("LeVo song timed out")
            time.sleep(5)
        dest_dir = _dest(job["library"], "music")
        base = f"{job['name']}_{jid[:8]}"
        wav = dest_dir / f"{base}.levo.wav"
        with lc.stream("GET", f"/file/{jid}", timeout=600) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"could not download the song from the LeVo service (HTTP {resp.status_code})")
            with open(wav, "wb") as fh:
                for chunk in resp.iter_bytes():
                    fh.write(chunk)
        master = dest_dir / f"{base}.flac"
        _ffmpeg_ok("-i", str(wav), "-c:a", "flac", "-sample_fmt", "s32", str(master), what="FLAC encode")
        wav.unlink(missing_ok=True)
        levels = _levels(master)
        warning = _quality_warning(levels)
        game_src, steps = _game_ready(master, "music", True, False)
        files = {"flac": _url(master)}
        for ext in ("mp3", "ogg"):
            out = dest_dir / f"{base}.{ext}"
            if _game_copy(game_src, out, ext, master):
                files[ext] = _url(out)
        for tmp in (master.with_suffix(".work.wav"), master.with_suffix(".norm.wav")):
            tmp.unlink(missing_ok=True)
        _sidecar(master, job, levels=levels, processing=steps, warning=warning)
        _update(jid, status="done", finished=now(), files=files, levels=levels, warning=warning, progress=None,
                **({"notes": list(p.get("notes") or [])} if p.get("notes") else {}))
        try:
            lc.delete(f"/job/{jid}")
        except Exception:  # noqa: BLE001
            pass
    finally:
        lc.close()


# ---------------------------------------------------------------- singer (SoulX-Singer: stems, analysis, parody, cover)


# 5.63.0: how long a job waits for the singer or LeVo service while it answers "busy" with another job. There was no
# limit: a judge model hanging in the singer's scorer kept the service busy, and the next parody, cover or stems job
# waited in the GPU lane for ever, with every job behind it.
SERVICE_BUSY_WAIT = int(os.environ.get("SERVICE_BUSY_WAIT_SECONDS", "3600") or 0)


def _busy_too_long(service: str, since: float, resp) -> None:
    """Raise when a service has answered "busy" for SERVICE_BUSY_WAIT seconds (0 = wait for ever, as before)."""
    waited = time.time() - since
    if SERVICE_BUSY_WAIT <= 0 or waited < SERVICE_BUSY_WAIT:
        return
    try:
        other = str((resp.json() or {}).get("busy") or "")[:64]
    except Exception:  # noqa: BLE001
        other = ""
    raise RuntimeError(f"the {service} service has been busy for {int(waited // 60)} minutes"
                       + (f" with job {other}" if other else "") + ", so this job was not started. If that job is "
                       f"not running any more, restart the {service} container and run this job again "
                       "(SERVICE_BUSY_WAIT_SECONDS sets how long to wait)")


def _remote_cancel(sc: httpx.Client, rid: str) -> None:
    """Ask the singer or LeVo service to stop a job; never raises."""
    try:
        sc.post(f"/cancel/{rid}", timeout=10)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not cancel %s on its service: %s", rid, exc)


def _singer_run(client: httpx.Client, jid: str, spec: dict) -> dict:
    """Submit a job to the singer service (one at a time; it shares the 4060 Ti) and wait for its result."""
    if not SINGER_URL:
        raise RuntimeError("SINGER_URL is not set, so the singer service is not configured")
    sc = httpx.Client(base_url=SINGER_URL, timeout=60)
    try:
        st = sc.get(f"/status/{jid}")
        known = st.status_code == 200 and st.json().get("state") not in ("failed", "cancelled")
        if not known:
            busy_since = time.time()
            while True:
                _comfy_free(client)  # unload ComfyUI's models first: the singer needs most of the card
                r = sc.post("/jobs", json={"id": jid, **spec})
                if r.status_code != 409:
                    break
                if (_get(jid) or {}).get("status") == "cancelled":
                    raise JobCancelled()
                _busy_too_long("singer", busy_since, r)
                _update(jid, progress="waiting for the singer service to finish another job")
                time.sleep(10)
            if r.status_code not in (200, 202):
                raise RuntimeError(f"singer service refused the job: HTTP {r.status_code} {r.text[:300]}")
        deadline = time.time() + max(JOB_TIMEOUT, 6 * 3600)
        while True:
            if (_get(jid) or {}).get("status") == "cancelled":
                sc.post(f"/cancel/{jid}")
                raise JobCancelled()
            try:
                st = sc.get(f"/status/{jid}")
            except Exception:  # noqa: BLE001
                _remote_cancel(sc, jid)      # 5.63.0: this job fails here; its singer job must not keep the GPU
                raise
            if st.status_code != 200:
                raise RuntimeError("the singer service lost this job (was it restarted?)")
            s = st.json()
            if s.get("state") == "done":
                return s.get("result") or {}
            if s.get("state") in ("failed", "cancelled"):
                raise RuntimeError("singer: " + (s.get("error") or s.get("state")))
            _update(jid, progress=str(s.get("progress") or s.get("state"))[:300])
            if time.time() > deadline:
                sc.post(f"/cancel/{jid}")
                raise RuntimeError("singer job timed out")
            time.sleep(4)
    finally:
        sc.close()


def _encode_set(src: Path, dest_base: Path, mp3: bool = True) -> dict:
    """WAV -> name.flac (+ name.mp3). Returns {"flac": url, "mp3": url}."""
    out = {}
    flac = dest_base.with_suffix(".flac")
    _ffmpeg_ok("-y", "-loglevel", "error", "-i", str(src), "-c:a", "flac", "-sample_fmt", "s16", str(flac), what="FLAC encode")
    out["flac"] = _url(flac)
    if mp3:
        m = dest_base.with_suffix(".mp3")
        if _game_copy(src, m, "mp3"):
            out["mp3"] = _url(m)
    return out


def _singer_stems(job: dict, work: Path, jid: str, **extra) -> dict:
    dest = _dest(job["library"], "stems")
    base = f"{job['name']}_{jid[:8]}"
    files = {}
    for key, fname, mp3 in (("instrumental", "acc.wav", True), ("vocals", "vocal_with_reverb.wav", True),
                            ("vocals_dry", "vocal.wav", False)):
        src = work / fname
        if src.is_file():
            for ext, url in _encode_set(src, dest / f"{base}_{key}", mp3).items():
                files[f"{key}_{ext}"] = url
            _sidecar(dest / f"{base}_{key}.flac", job, stem=key, **extra)
    return files


def _vocal_match(orig: Path, new: Path) -> Optional[dict]:
    """5.51.5: {"gain_db", "presence_db"} that bring a re-sung vocal to the original's level while singing (RMS over
    the windows where each one sings) and back toward its 2-5 kHz presence (relative to 100 Hz-1 kHz, 0-6 dB of
    boost). None when either track has too little singing to measure."""
    import numpy as _np

    def load(f: Path, weighted: bool = False):
        # 5.51.7: the level is compared K-weighted (the BS.1770 / LUFS curve: a 38 Hz high-pass and a +4 dB shelf
        # above 1.5 kHz), which follows how loud a voice sounds better than plain RMS
        af = ["-af", "highpass=f=38,highshelf=f=1500:g=4"] if weighted else []
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), *af, "-ac", "1", "-ar", "44100", "-f", "f32le", "-"],
                           capture_output=True, timeout=300)
        return _np.frombuffer(r.stdout or b"", _np.float32)

    def active(a):
        w = 2205                                    # 50 ms
        n = len(a) // w
        if n < 10:
            return None
        frames = a[: n * w].reshape(n, w).astype(_np.float64)
        rms = _np.sqrt((frames ** 2).mean(axis=1)) + 1e-9
        db = 20 * _np.log10(rms)
        on = db > max(db.max() - 30.0, -55.0)
        if on.sum() < 10:
            return None
        return frames[on].ravel(), 20 * _np.log10(_np.sqrt((frames[on] ** 2).mean()) + 1e-9)

    def band(x, lo, hi):
        spec = _np.abs(_np.fft.rfft(x[: 44100 * 20] * _np.hanning(min(len(x), 44100 * 20)))) ** 2
        f = _np.fft.rfftfreq(min(len(x), 44100 * 20), 1 / 44100)
        return float(spec[(f >= lo) & (f < hi)].sum()) + 1e-12

    a, b = active(load(orig)), active(load(new))
    ka, kb = active(load(orig, True)), active(load(new, True))
    if not a or not b or not ka or not kb:
        return None
    (xa, _la), (xb, _lb) = a, b
    tilt = lambda x: 10 * _np.log10(band(x, 2000, 5000) / band(x, 100, 1000))
    return {"gain_db": round(float(ka[1] - kb[1]), 2),
            "presence_db": round(float(min(6.0, max(0.0, tilt(xa) - tilt(xb)))), 1)}


PARODY_CLARITY_DB = 1.5     # 5.51.7: new words need a little more help than familiar ones (on top of the level match)
PARODY_DUCK = {"threshold": 0.05, "ratio": 3, "attack": 5, "release": 120}   # about 2-4 dB on the music's 0.8-5 kHz
PARODY_REVERB_DB = -15.0    # the convolution send, under the dry vocal
# 5.51.9: the exciter is stepped up until the vocal's top octave is within PARODY_TOP_GAP_DB of the original singer's
# (a two-stage vocal came out about 20 dB short above 11.5 kHz), then a broad tone match against the original vocal
PARODY_EXCITE_STEPS = ((1, 5500, 8), (3, 7500, 8), (6, 7500, 10), (10, 9000, 10))   # amount, freq, drive
PARODY_TOP_GAP_DB = 10.0
PARODY_TONE_EDGES = (200, 500, 1000, 2000, 4000, 8000, 11500, 16000)
PARODY_TONE_MAX_DB = (4.0, 4.0, 4.0, 4.0, 4.0, 6.0, 6.0)     # per band; above 8 kHz it may lift more


def _tone_bands(x, rate: int = 44100) -> list:
    """Long-term level of each PARODY_TONE_EDGES band against the 200 Hz-8 kHz total, in dB, over the loud
    (sung) frames only."""
    import numpy as _np
    n = 4096
    x = _np.asarray(x, dtype=_np.float32)
    if len(x) < n * 4:
        raise ValueError("too short to measure")
    frames = x[: len(x) // n * n].reshape(-1, n) * _np.hanning(n).astype(_np.float32)
    spec = _np.abs(_np.fft.rfft(frames, axis=1)) ** 2
    e = spec.sum(axis=1)
    spec = spec[e > _np.percentile(e, 40)]
    fr = _np.fft.rfftfreq(n, 1 / rate)
    base = float(spec[:, (fr >= 200) & (fr < 8000)].sum()) + 1e-20
    return [float(10 * _np.log10(float(spec[:, (fr >= lo) & (fr < hi)].sum()) / base + 1e-12))
            for lo, hi in zip(PARODY_TONE_EDGES[:-1], PARODY_TONE_EDGES[1:])]


def _tone_eq(ref_bands: list, new_bands: list) -> tuple:
    """firequalizer curve that moves the new vocal's broad tone toward the original vocal's, each band capped
    (PARODY_TONE_MAX_DB); returns (filter or "", gains)."""
    gains = [max(-m, min(m, r - v)) for r, v, m in zip(ref_bands, new_bands, PARODY_TONE_MAX_DB)]
    gains = [round(g * 2) / 2 for g in gains]
    if max(abs(g) for g in gains) < 1.0:
        return "", gains
    edges = PARODY_TONE_EDGES
    centres = [(lo * hi) ** 0.5 for lo, hi in zip(edges[:-1], edges[1:])]
    pts = [(0, gains[0])] + list(zip(centres, gains)) + [(22050, gains[-1])]
    entries = ";".join(f"entry({int(f)},{g:.1f})" for f, g in pts)
    return f"firequalizer=gain_entry='{entries}'", gains



def _pcm_read(path: Path, channels: int = 1, rate: int = 44100):
    """float64 samples through ffmpeg (soundfile is not in the media-mcp image)."""
    import numpy as _np
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", str(channels), "-ar", str(rate),
                        "-f", "f32le", "-"], capture_output=True, timeout=600)
    a = _np.frombuffer(r.stdout or b"", _np.float32).astype(_np.float64)
    return a.reshape(-1, channels) if channels > 1 else a


def _pcm_write(path: Path, data, rate: int = 44100) -> None:
    import numpy as _np
    arr = _np.ascontiguousarray(data, dtype=_np.float32)
    ch = 1 if arr.ndim == 1 else arr.shape[1]
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", str(ch), "-i", "-",
                        "-c:a", "pcm_f32le", str(path)], input=arr.tobytes(), capture_output=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"writing {path.name} failed: {r.stderr.decode(errors='replace')[-300:]}")


def _plate_ir(path: Path, rt60: float = 1.2, predelay: float = 0.03, rate: int = 44100) -> Path:
    """A small synthetic plate: decorrelated stereo noise with an exponential decay, high frequencies dying faster,
    a short pre-delay and a soft onset. Made once; the convolution reverb replaces aecho's comb-like repeats."""
    if path.is_file():
        return path
    import numpy as _np
    rng = _np.random.default_rng(7)
    n = int((rt60 * 1.2 + predelay) * rate)
    t = _np.arange(n) / rate
    out = _np.zeros((n, 2), dtype=_np.float64)
    for ch in range(2):
        noise = rng.standard_normal(n)
        spec = _np.fft.rfft(noise)
        f = _np.fft.rfftfreq(n, 1 / rate)
        spec *= 1.0 / _np.sqrt(1.0 + (f / 6000.0) ** 2)            # darker than white, like a plate
        noise = _np.fft.irfft(spec, n)
        lo = noise * _np.exp(-6.91 * t / rt60)                     # -60 dB at rt60
        hi_cut = _np.fft.irfft(_np.fft.rfft(noise) * (f < 4000), n) * _np.exp(-6.91 * t / (rt60 * 0.6))
        out[:, ch] = 0.6 * lo + 0.4 * hi_cut
    out[t < predelay] = 0.0
    ramp = (t >= predelay) & (t < predelay + 0.01)
    out[ramp] *= ((t[ramp] - predelay) / 0.01)[:, None]
    out /= _np.sqrt((out ** 2).sum(axis=0, keepdims=True)) + 1e-12   # unit energy per channel
    path.parent.mkdir(parents=True, exist_ok=True)
    _pcm_write(path, out, rate)
    return path


def _reverb_send(dry: "object", rate: int = 44100) -> "object":
    """Convolve a mono vocal with the plate IR, band-limited to 300 Hz - 8 kHz: the wet stereo send at unit gain."""
    import numpy as _np
    ir = _pcm_read(_plate_ir(STATE_DIR / "parody_plate_ir.wav"), 2, rate)
    n = len(dry) + len(ir) - 1
    size = 1 << (n - 1).bit_length()
    D = _np.fft.rfft(dry, size)
    f = _np.fft.rfftfreq(size, 1 / rate)
    band = 1.0 / _np.sqrt(1.0 + (300.0 / _np.maximum(f, 1.0)) ** 4) / _np.sqrt(1.0 + (f / 8000.0) ** 4)
    wet = _np.stack([_np.fft.irfft(D * _np.fft.rfft(ir[:, c], size) * band, size)[: len(dry)] for c in range(2)], axis=1)
    return wet


def _duck_mid(inst, voice, rate: int = 44100, lo: float = 800.0, hi: float = 5000.0):
    """Turn the instrumental's lo-hi Hz band down while the voice sings: about 2-4 dB, at most 5 (research: 2-4 dB of
    gain reduction, attack 1-5 ms, release 50-200 ms, ratio 2-4, trigger high-passed at 300 Hz). The band is split
    with a linear-phase FFT mask, so the untouched part plus the band adds back to the original exactly."""
    import numpy as _np
    d = PARODY_DUCK
    n = len(inst)
    f = _np.fft.rfftfreq(n, 1 / rate)
    edge = lambda x, f0, w: _np.clip((x - (f0 - w)) / (2 * w), 0, 1)
    mask = _np.sin(0.5 * _np.pi * edge(f, lo, lo * 0.25)) ** 2 * (1 - _np.sin(0.5 * _np.pi * edge(f, hi, hi * 0.25)) ** 2)
    mid = _np.stack([_np.fft.irfft(_np.fft.rfft(inst[:, c]) * mask, n) for c in range(inst.shape[1])], axis=1)
    rest = inst - mid
    v = _np.zeros(n)
    v[: min(n, len(voice))] = voice[:n]
    fv = _np.fft.rfftfreq(n, 1 / rate)
    key = _np.fft.irfft(_np.fft.rfft(v) * (fv > 300), n)
    hop = int(rate * 0.01)
    frames = len(key) // hop
    if frames < 10:
        return inst, 0.0
    db = 20 * _np.log10(_np.sqrt((key[: frames * hop].reshape(frames, hop) ** 2).mean(axis=1)) + 1e-9)
    active = db > max(db.max() - 30.0, -55.0)
    if active.sum() < 10:
        return inst, 0.0
    thr = float(_np.median(db[active])) - 6.0          # the voice's usual level, 6 dB down
    target = _np.minimum(5.0, _np.maximum(0.0, db - thr) * (1 - 1 / d["ratio"]))
    a_att = _np.exp(-10.0 / max(1.0, d["attack"]))       # per 10 ms frame
    a_rel = _np.exp(-10.0 / max(1.0, d["release"]))
    gr = _np.zeros(frames)
    g = 0.0
    for i, t in enumerate(target):
        g = (a_att * g + (1 - a_att) * t) if t > g else (a_rel * g + (1 - a_rel) * t)
        gr[i] = g
    gain = 10 ** (-_np.interp(_np.arange(n), _np.arange(frames) * hop + hop / 2, gr) / 20)
    return rest + mid * gain[:, None], round(float(gr.max()), 1)


def _parody_mix_v2(jid: str, p: dict, work: Path, acc: Path, new_vocal: Path, orig_vocal: Path, an_work: Path,
                   trim: list, vproc: Path, mix: Path) -> None:
    """5.51.7 parody mix, from the parody-singing research: the vocal gets back its top octave (exciter on the
    24 kHz render), is de-essed after that, compressed, matched to the original vocal by K-weighted level while
    singing (+1.5 dB for new words) with up to 6 dB of presence returned, gets a convolution plate instead of
    aecho, and the music's 0.8-5 kHz band ducks 2-4 dB under the voice so the new words are heard. 5.51.9: the exciter
    steps up (PARODY_EXCITE_STEPS) until the top octave is near the original's, then a capped broad tone match."""
    import numpy as _np
    ref = orig_vocal
    if (an_work / "vocal_with_reverb.wav").is_file():
        ref = work / "orig_vocal_inmix.wav"
        _ffmpeg_ok("-y", "-loglevel", "error", *trim, "-i", str(an_work / "vocal_with_reverb.wav"), "-ar", "44100",
                   str(ref), what="cut in-mix vocal")
    try:
        ref_bands = _tone_bands(_pcm_read(ref, 1, 44100))
    except Exception as exc:  # noqa: BLE001
        ref_bands = None
        log.warning("job %s: tone match skipped: %s", jid, exc)
    probe = work / "vocal_probe.wav"
    excite, tone, new_bands = PARODY_EXCITE_STEPS[0], [], None
    for step in PARODY_EXCITE_STEPS:
        amt, fq, drive = step
        chain = (f"highpass=f=80,aexciter=amount={amt}:drive={drive}:blend=0:freq={fq}:ceil=16000,"
                 "deesser=i=0.35:m=0.5:f=0.5,acompressor=threshold=-20dB:ratio=2.5:attack=8:release=140:makeup=1.5,"
                 "equalizer=f=250:t=q:w=1.2:g=-1.5")
        _ffmpeg_ok("-y", "-loglevel", "error", "-i", str(new_vocal), "-af", f"aresample=44100,{chain}", "-ac", "1",
                   str(probe), what="vocal probe")
        excite = step
        if ref_bands is None:
            break
        try:
            new_bands = _tone_bands(_pcm_read(probe, 1, 44100))
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: tone match skipped: %s", jid, exc)
            ref_bands = None
            break
        if new_bands[-1] >= ref_bands[-1] - PARODY_TOP_GAP_DB:
            break
    if ref_bands is not None and new_bands is not None:
        teq, tone = _tone_eq(ref_bands, new_bands)
        if teq:
            toned = work / "vocal_probe_tone.wav"
            _ffmpeg_ok("-y", "-loglevel", "error", "-i", str(probe), "-af", teq, "-ac", "1", str(toned),
                       what="tone match")
            probe = toned
    matched = None
    try:
        matched = _vocal_match(ref, probe)
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: vocal match skipped: %s", jid, exc)
    gain = (max(-20.0, min(20.0, matched["gain_db"])) if matched else 0.0) + PARODY_CLARITY_DB + p.get("vocal_db", 0.0)
    presence = matched["presence_db"] if matched else 0.0
    eq = (f",equalizer=f=3000:t=q:w=1.1:g={presence:.1f},highshelf=f=7500:g={presence / 2:.1f}"
          if presence >= 0.5 else "")
    _ffmpeg_ok("-y", "-loglevel", "error", "-i", str(probe), "-af", f"anull{eq},volume={gain:.2f}dB", "-ac", "1",
               "-c:a", "pcm_f32le", str(vproc), what="vocal level")
    rate = 44100
    dry = _pcm_read(vproc, 1, rate)
    bus = _np.stack([dry, dry], axis=1)
    if p.get("reverb", True):
        bus = bus + _reverb_send(dry, rate) * (10 ** (PARODY_REVERB_DB / 20))
    vbus = work / "vocal_bus.wav"
    _pcm_write(vbus, bus, rate)
    # the music's 0.8-5 kHz band ducks under the voice (numpy: ffmpeg 5.1's acrossover + sidechaincompress graph
    # stalled at the end of the file)
    inst = _pcm_read(acc, 2, rate)
    ducked, gr_max = _duck_mid(inst, dry, rate)
    instw = work / "inst_ducked.wav"
    _pcm_write(instw, ducked, rate)
    fc = "[0:a][1:a]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95[out]"
    _ffmpeg_ok("-y", "-loglevel", "error", "-i", str(instw), "-i", str(vbus), "-filter_complex", fc,
               "-map", "[out]", "-c:a", "pcm_s24le", str(mix), what="mix")
    _update(jid, mix={"version": 2, "gain_db": round(gain, 2), "presence_db": presence,
                      "clarity_db": PARODY_CLARITY_DB, "ducking_max_db": gr_max,
                      "exciter": {"amount": excite[0], "freq": excite[1], "drive": excite[2]}, "tone_eq_db": tone,
                      "reverb": "plate send" if p.get("reverb", True) else "off"})


def run_singer(client: httpx.Client, jid: str) -> None:
    job = _get(jid)
    p = job["params"]
    if job["status"] != "running":
        _update(jid, status="running", started=now(), progress="starting")
    work = SINGER_DIR / "work" / jid
    work.mkdir(parents=True, exist_ok=True)
    kind = p["singer_kind"]
    spec: dict = {"kind": kind}
    if kind in ("analyze", "separate"):
        src = Path(p["inputs"]["song"])
        dst = work / f"in{src.suffix.lower() or '.wav'}"
        if not dst.is_file():
            shutil.copyfile(src, dst)
        spec.update(input=dst.name, language=p.get("language", "English"))
    else:
        voice = Path(p["inputs"]["voice"])
        vdst = work / f"voice{voice.suffix.lower() or '.wav'}"
        if not vdst.is_file():
            shutil.copyfile(voice, vdst)
        spec.update(analysis_dir=str(SINGER_DIR / "work" / p["analysis"]), voice_path=str(vdst), mode=p["mode"],
                    lines={str(k): v for k, v in (p.get("lines") or {}).items()}, range=p.get("range"),
                    pitch_shift=p.get("pitch_shift", "auto"), steps=p["steps"], cfg=p["cfg"], seed=p["seed"],
                    control=p.get("control", "score"), word_check=bool(p.get("word_check", True)),
                    retries=int(p.get("retries", 2)), tune=float(p.get("tune", 0) or 0), legato=bool(p.get("legato", True)),
                    voice_language=p.get("voice_language", "English"),
                    voice_has_music=bool(p.get("voice_has_music")), method=p.get("method", "direct"))
    result = _singer_run(client, jid, spec)
    _update(jid, progress="saving the results")
    if kind == "separate":
        files = _singer_stems(job, work, jid)
        extra: dict = {}
        try:
            act = _vocal_activity(work / "vocal_with_reverb.wav") if (work / "vocal_with_reverb.wav").is_file() else []
            # 5.51.4: "almost no voice" counts too: the parody mix's split had a 1 s blip and passed as singing
            if (act is None or (act and sum(act) / len(act) < 0.03)) \
                    and (_levels(Path(p["inputs"]["song"])).get("mean_volume") or -99) > -40:
                # 5.51.1: the lead-vocal model found no voice in a loud song (it happened on parody mixes); say so
                # rather than hand back a silent vocals file as if it were the singing
                extra["warning"] = ("no lead vocal was found: the vocals file is (almost) silent. The separator keeps "
                                    "only a lead vocal; for a parody, use the parody job's own vocal_only_flac")
        except Exception:  # noqa: BLE001
            pass
        _update(jid, status="done", finished=now(), files=files, progress=None, **extra)
        try:
            httpx.delete(f"{SINGER_URL}/job/{jid}", timeout=30)
        except Exception:  # noqa: BLE001
            pass
        return
    if kind == "analyze":
        files = _singer_stems(job, work, jid, analysis={k: v for k, v in result.items() if k != "lines"})
        warning = (result.get("checks") or {}).get("note")
        heard = _lyrics_heard(p.get("known_lyrics"), result.get("lines") or [])
        if heard is not None:
            result["words_heard"] = heard
            if heard < 0.6:
                note = (f"speech recognition heard only {heard:.0%} of the song's real words, so the line text below is "
                        "unreliable and the syllable counts may be off. The vocal is probably unclear (or the words "
                        "differ from the lyrics given). For a parody, use a song with clearer singing (generate_music "
                        "quality \"high\", another seed, or a studio recording) and analyse it again.")
                warning = f"{warning}; {note}" if warning else note
        _update(jid, status="done", finished=now(), files=files, analysis=result, warning=warning, progress=None)
        return  # the singer work folder stays: parody / cover jobs read the analysis from it
    # sing: mix the new vocal over the original instrumental
    an_work = SINGER_DIR / "work" / p["analysis"]
    new_vocal = work / result.get("vocal", "vocal_new.wav")
    if not new_vocal.is_file():
        raise RuntimeError("the singer service finished but wrote no vocal")
    rng = result.get("range")
    trim = ["-ss", f"{max(0.0, rng[0] - 0.5):.3f}", "-to", f"{rng[1] + 0.5:.3f}"] if rng else []
    acc = work / "acc_part.wav"
    orig_vocal = work / "orig_vocal_part.wav"
    _ffmpeg_ok("-y", "-loglevel", "error", *trim, "-i", str(an_work / "acc.wav"), "-ar", "44100", str(acc), what="cut instrumental")
    _ffmpeg_ok("-y", "-loglevel", "error", *trim, "-i", str(an_work / "vocal.wav"), "-ar", "44100", str(orig_vocal), what="cut vocal")
    old_mean = _levels(orig_vocal).get("mean_volume", -25.0)
    new_mean = _levels(new_vocal).get("mean_volume", -25.0)
    gain = max(-20.0, min(20.0, (old_mean - new_mean) if old_mean > -90 and new_mean > -90 else 0.0)) + p.get("vocal_db", 0.0)
    polish = p.get("polish", False)          # jobs from before v5.4 keep their old sound on retry
    mix = work / "mix.wav"
    vproc = work / "vocal_processed.wav"
    if polish and p.get("mix_version", 2) >= 2:
        _parody_mix_v2(jid, p, work, acc, new_vocal, orig_vocal, an_work, trim, vproc, mix)
        gain = float(_get(jid).get("mix", {}).get("gain_db", gain)) if _get(jid) else gain
    else:
        if polish:
            chain = ("highpass=f=80,deesser=i=0.35:m=0.5:f=0.5,"
                     "acompressor=threshold=-20dB:ratio=2.5:attack=8:release=140:makeup=1.5,"
                     "equalizer=f=250:t=q:w=1.2:g=-1.5,equalizer=f=3200:t=q:w=1:g=1.5")
            verb = ",aecho=0.8:0.72:31|53|89|137:0.16|0.12|0.09|0.06" if p.get("reverb", True) else ""
        else:
            chain = "highpass=f=70"
            verb = ",aecho=0.8:0.6:55|110:0.16|0.09" if p.get("reverb", True) else ""
        fc = (f"[1:a]aresample=44100,{chain},volume={gain:.2f}dB{verb},pan=stereo|c0=c0|c1=c0[v];"
              "[0:a][v]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95[out]")
        _ffmpeg_ok("-y", "-loglevel", "error", "-i", str(acc), "-i", str(new_vocal), "-filter_complex", fc,
                   "-map", "[out]", "-c:a", "pcm_s24le", str(mix), what="mix")
    dest_dir = _dest(job["library"], "music")
    base = f"{job['name']}_{jid[:8]}"
    master = dest_dir / f"{base}.flac"
    _ffmpeg_ok("-y", "-loglevel", "error", "-i", str(mix), "-c:a", "flac", "-sample_fmt", "s32", str(master), what="FLAC encode")
    levels = _levels(master)
    warning = _quality_warning(levels)
    game_src, steps = _game_ready(master, "music", True, False)
    files = {"flac": _url(master)}
    for ext in ("mp3", "ogg"):
        out = dest_dir / f"{base}.{ext}"
        if _game_copy(game_src, out, ext, master):
            files[ext] = _url(out)
    vflac = dest_dir / f"{base}_vocal_only.flac"
    if (vproc.is_file() and _ffmpeg("-y", "-loglevel", "error", "-i", str(vproc), "-c:a", "flac",
                                    str(vflac)).returncode == 0) or \
            _ffmpeg("-y", "-loglevel", "error", "-i", str(new_vocal), "-af", f"volume={gain:.2f}dB", "-c:a", "flac",
                    str(vflac)).returncode == 0:
        files["vocal_only_flac"] = _url(vflac)
    for tmp in (master.with_suffix(".work.wav"), master.with_suffix(".norm.wav")):
        tmp.unlink(missing_ok=True)
    _sidecar(master, job, levels=levels, processing=steps + [f"new vocal {gain:+.1f} dB"], warning=warning,
             lines=result.get("lines"))
    an_job = _get(p.get("analysis") or "") or {}
    heard = (an_job.get("analysis") or {}).get("words_heard")
    an_note = []
    report = result.get("lines") or []
    asked = [str(k) for k, v in (p.get("lines") or {}).items() if v not in ("=", "-")]
    sung_new = [r for r in report if str(r.get("n")) in asked and not r.get("kept")]
    if p.get("mode") == "parody" and asked and not sung_new and not warning:
        # 5.51.1: none of the new lines made it in; the song re-sang the original words and still said "done"
        why = next((r.get("error") for r in report if str(r.get("n")) in asked and r.get("error")), None)
        warning = ("none of the new lines were sung: the song keeps the original words"
                   + (f" ({why})" if why else "") + ". Shorten the new lines or give them to longer lines "
                   "('12: new words')")
    vclip = result.get("voice_clip") or {}
    if p.get("mode") == "parody" and vclip.get("kind") == "speech" and result.get("method") == "two_stage":
        an_note.append("the voice clip is speech, so this was sung in the original singer's voice first and then "
                       "turned into the voice clip's voice (two-stage); a clip of the voice SINGING still copies it "
                       "most closely")
    elif p.get("mode") == "parody" and vclip.get("kind") == "speech" and not warning:
        # 5.51.5: an A/B on the same song and seed: a sung clip gave held notes (0.43 s average against 0.18 s) in the
        # singer's range (258 Hz); the spoken clip came out choppy and low (167 Hz), "like someone talking". The
        # note about it was only in media_check_job's text, so the console never showed it
        warning = ("the voice clip is speech, so this sounds more spoken than sung (short, choppy notes, low pitch). "
                   "Use method \"two_stage\" (or \"auto\"), or register 10-30 s of the voice SINGING with register_voice "
                   "(a song's vocal stem works)")
    if heard is not None and heard < 0.6:
        # 5.51: the sweep's parody sat on an analysis that heard 8 % of the words, and nothing on the parody said so
        an_note.append(f"the analysis heard only {heard:.0%} of the original words, so its line times and the words "
                       "kept from the original are unreliable; analyse a song with clearer singing for a better fit")
    _update(jid, status="done", finished=now(), files=files, levels=levels, warning=warning, progress=None,
            line_report=result.get("lines"), voice_clip=result.get("voice_clip"),
            sing_method=result.get("method"), conversion_shift=result.get("conversion_shift"),
            **({"notes": list((_get(jid) or {}).get("notes") or []) + an_note} if an_note else {}))
    try:
        httpx.delete(f"{SINGER_URL}/job/{jid}", timeout=30)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------- long video (clips chained on their last frame)

LONG_PLAN_SYSTEM = """You plan ONE continuous video that a video model renders as {n} clips of about {secs:g} seconds each.
Each clip starts on the last frame of the clip before it, so the clips join into one unbroken take.
Write one prompt per clip. Rules:
- The video model sees only the previous clip's last frame and that clip's own prompt. So every prompt first restates,
  in a few words, who or what is on screen, the place, the light and the camera style, in the same words each time.
- Then it says only what happens DURING that clip, in order, in present tense, continuing from where the clip before
  ended. The action moves forward: nothing repeats, nothing restarts, and no clip cuts or jumps to a new scene unless
  the user's idea asks for a scene change at that point.
- Spread the idea over all {n} clips at an even pace; the last clip ends it.
- Include the sounds heard in that clip. Spoken words go in quotes, each line in one clip only, in order.
- One flowing paragraph per clip, 50 to 110 words. No lists, no headings, no clip numbers.
RULE_LINEAnswer with JSON only: {{"clips": ["prompt for clip 1", "prompt for clip 2"]}} with exactly {n} prompts."""


def parse_llm_json(out: str) -> dict:
    """The JSON object in an LLM answer, repairing the slips local models make (5.45.3: a podcast failed on a missing
    comma): code fences, trailing commas, smart quotes, a missing comma between values on separate lines."""
    out = re.sub(r"<think>.*?</think>", "", out or "", flags=re.S)
    m = re.search(r"\{.*\}", out, re.S)
    if not m:
        raise ValueError("no JSON object in the answer")
    text = m.group(0)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    def repair(t):
        t = re.sub(r",\s*([}\]])", r"\1", t)                                       # trailing commas
        t = re.sub(r'(["}\]\d]|true|false|null)(\s*\n\s*)(["{\[])', r"\1,\2\3", t)  # missing comma at a line break
        return re.sub(r'([}\]])(\s*)([{\[])', r"\1,\2\3", t)                        # "} {" -> "}, {"
    try:
        return json.loads(repair(text))
    except json.JSONDecodeError:                  # smart quotes used as the JSON's own quotes: the last resort
        return json.loads(repair(text.replace("\u201c", '"').replace("\u201d", '"')))


def _llm_json(system: str, content, max_tokens: int = 1200, temperature: float = 0.5, _retry: bool = True,
              timeout: float = 180, target: Optional[dict] = None) -> dict:
    """One JSON object from the prompt LLM. content is text, or a list of OpenAI content parts (text + image).
    An answer that isn't valid JSON even after repair is asked for once more, cooler."""
    out = llm_chat([{"role": "system", "content": system}, {"role": "user", "content": content}], max_tokens, temperature,
                   timeout, target)
    try:
        return parse_llm_json(out)
    except ValueError as exc:                     # JSONDecodeError is a ValueError
        if _retry:
            log.info("prompt LLM answer was not valid JSON (%s); asking once more", str(exc)[:80])
            return _llm_json(system + "\nAnswer with one valid JSON object only: double quotes, commas between "
                             "items, no comments.", content, max_tokens, min(temperature, 0.3), _retry=False,
                             timeout=timeout, target=target)
        raise RuntimeError("the prompt LLM did not answer with valid JSON") from exc


LLM_DOWN_WAIT = int(os.environ.get("LLM_DOWN_WAIT", "300"))


def with_llm(jid: str, ask):
    """5.62.5: ask() for a step that cannot go on without the prompt LLM (planning a 3D assembly). When the LLM is not
    reachable (restarting, being tuned) the job waits up to LLM_DOWN_WAIT seconds for it and asks once more, instead
    of failing on "Connection refused". Steps with a fallback do not use this: they carry on without the LLM."""
    try:
        return ask()
    except (httpx.ConnectError, httpx.ConnectTimeout, LLMDown) as exc:
        log.warning("job %s: the prompt LLM is not reachable (%s); waiting up to %d s", jid, exc, LLM_DOWN_WAIT)
    prog, start = (_get(jid) or {}).get("progress"), time.time()
    while time.time() - start < LLM_DOWN_WAIT:
        if (_get(jid) or {}).get("status") == "cancelled":
            raise JobCancelled()
        _update(jid, progress=f"the prompt LLM is not reachable; waiting for it ({int(time.time() - start)} s)")
        time.sleep(5)
        t = llm_target()
        try:
            httpx.get(f"{t['url']}/models", timeout=5, headers=llm_headers(t["key"])).raise_for_status()
        except Exception:  # noqa: BLE001
            continue
        _update(jid, progress=prog)
        try:
            return ask()
        except LLMDown:                  # 5.67.0: Foundry-Router answers, the model behind it does not yet
            time.sleep(10)
    raise RuntimeError(f"the prompt LLM did not come back within {LLM_DOWN_WAIT // 60} minutes; start it and Retry")


class PlanRefused(ValueError):
    pass


PLAN_CHECKS: dict = {}       # tool name -> function(idea) that raises ValueError when the idea must not be made


def plan_long_video(prompt: str, n: int, secs: float, image: Optional[str] = None, rule: str = "") -> list[str]:
    """One prompt per clip of a chained video, written so the action carries on from clip to clip."""
    system = LONG_PLAN_SYSTEM.format(n=n, secs=secs).replace("RULE_LINE", (rule.strip() + "\n") if rule else "")
    text = f"The user's idea: {prompt}"
    content = text
    if image and PROMPT_LLM_VISION and Path(image).is_file():
        mime = mimetypes.guess_type(image)[0] or "image/png"
        b64 = base64.b64encode(Path(image).read_bytes()).decode()
        content = [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                   {"type": "text", "text": text + "\nThe attached picture is the first frame of clip 1."}]
    data = _llm_json(system, content, 500 + 320 * n, 0.6)
    if data.get("refuse") is True or not data.get("clips"):
        raise RuntimeError("the prompt LLM declined to plan the clips")      # not a verdict: the caller falls back
    clips = [str(c).strip() for c in (data.get("clips") or []) if str(c).strip()]
    if len(clips) != n or min(len(c) for c in clips) < 20:
        raise RuntimeError(f"the plan came back with {len(clips)} usable clip prompts instead of {n}")
    return [c[:4000] for c in clips]


def clip_problems(path: Path, sound: bool = True) -> list[str]:
    """What is plainly wrong with a rendered clip: mostly black, mostly a frozen picture, or silent. [] = fine.
    sound=False for an engine that makes no sound."""
    if finisher is None:
        return []
    try:
        info = _probe(path)
        dur = float(info.get("duration") or 0)
        if dur <= 0:
            return []
        scan = finisher._scan_av(Path(path), {"has_video": True, "has_audio": bool(info.get("has_audio")), "duration": dur}, True)
        out = []
        if sum(b - a for a, b in scan.get("black", [])) > dur * 0.5:
            out.append("mostly black")
        if sum(b - a for a, b in scan.get("freeze", [])) > dur * 0.6:
            out.append("mostly a frozen picture")
        if sound and (not info.get("has_audio") or sum(scan.get("silence", [])) > dur * 0.9):
            out.append("silent")
        return out
    except Exception as exc:  # noqa: BLE001
        log.warning("clip check failed for %s: %s", Path(path).name, exc)
        return []


def _tail_frame(path: Path, png: Optional[Path] = None) -> tuple[int, int]:
    """(frames to keep, frames in the clip). With png: saves the hand-over frame the next clip starts on, the sharpest
    of the frames near the end (a motion-blurred last frame makes every later clip softer), and leaves at least two
    frames after it so the sound of both clips can overlap at the join."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    ring, n = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ring.append((n, frame))
        n += 1
        if len(ring) > 9:
            ring.pop(0)
    cap.release()
    if png is None:
        return n, n
    if n < 12:
        raise RuntimeError(f"{Path(path).name} has only {n} frames; too short to continue from")
    scored = [(float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), i, f) for i, f in ring if i <= n - 3]
    top = max(sc for sc, _, _ in scored)
    _, idx, frame = max((t for t in scored if t[0] >= top * 0.92), key=lambda t: t[1])      # the latest of the sharp ones
    if not cv2.imwrite(str(png), frame):
        raise RuntimeError("could not save the hand-over frame")
    return idx + 1, n


def _join_chain(segs: list, fps: float, out: Path, total: float) -> None:
    """Join chained clips. segs: (file, frames to keep, frames in the clip). Each later clip loses its first frame
    (it repeats the hand-over frame); the sound of two clips overlaps in a short crossfade at every join."""
    args, fc, vlab, overlaps = [], [], [], []
    for k, (path, keep, n) in enumerate(segs):
        args += ["-i", str(path)]
        last = k == len(segs) - 1
        first, end = (1 if k else 0), (n if last else keep)
        ov = 0.0 if last else min(0.25, (n - keep) / fps)
        overlaps.append(ov)
        fc.append(f"[{k}:v]trim=start_frame={first}:end_frame={end},setpts=PTS-STARTPTS,fps={fps:g}[v{k}]")
        vlab.append(f"[v{k}]")
        a0, a1 = first / fps, end / fps + ov
        if _probe(path).get("has_audio"):
            fc.append(f"[{k}:a]aresample=48000,aformat=channel_layouts=stereo,atrim=start={a0:.4f}:end={a1:.4f},asetpts=PTS-STARTPTS[a{k}]")
        else:
            fc.append(f"anullsrc=r=48000:cl=stereo,atrim=end={a1 - a0:.4f}[a{k}]")
    cur = "[a0]"
    for k in range(1, len(segs)):
        ov = overlaps[k - 1]
        fc.append(f"{cur}[a{k}]acrossfade=d={ov:.4f}:c1=tri:c2=tri[x{k}]" if ov >= 0.03 else f"{cur}[a{k}]concat=n=2:v=0:a=1[x{k}]")
        cur = f"[x{k}]"
    fc.append("".join(vlab) + f"concat=n={len(segs)}:v=1:a=0[v]")
    import studio as _studio
    pre, tags = _studio.to709(segs[0][0])       # 5.63.0: the clips share one source; the joined video says what it is
    if pre:
        fc[-1] = fc[-1][:-3] + "[vj]"
        fc.append(f"[vj]{pre.rstrip(',')}[v]")
    _ffmpeg_ok(*args, "-filter_complex", ";".join(fc), "-map", "[v]", "-map", cur, "-c:v", "libx264", "-preset", "slow",
               "-crf", "16", "-pix_fmt", "yuv420p", *tags, "-c:a", "aac", "-b:a", "256k", "-t", f"{total:.3f}",
               "-movflags", "+faststart", str(out), what="joining the clips")


def long_submit(job: dict, duration: float, variations: int = 1, rule: str = "", segment: Optional[float] = None,
                clip_max: Optional[float] = None) -> str:
    """Queue a video longer than one clip. job is what submit() would get for a single clip of it.
    segment / clip_max: the longest clip to plan with and the engine's hard limit, when they are not LTX's."""
    fps = int(job["params"]["fps"])
    n = max(2, math.ceil(duration / (segment or LONG_SEGMENT_SECONDS) - 1e-9))
    seg = min(clip_max or LTX_MAX_SECONDS, round(duration / n + 9 / fps, 2))   # a little extra: the hand-over frame is picked near the end
    params = dict(job["params"], duration=duration, segments=n, segment_seconds=seg, step_label=job["model_label"],
                  step_workflow=job["workflow"], plan=bool(job["params"].get("enhance")))
    if rule:
        params["plan_rule"] = rule
    mins = n * (6 if job["params"].get("resolution", "720p").startswith("720") or job["params"].get("resolution") == "square" else 3)
    return submit(tool=job["tool"], workflow="long_video", kind="video", library=job["library"], name=job["name"],
                  params=params, model_label=f"{job['model_label']}, {n} clips joined", variations=variations,
                  eta=f"about {mins}-{mins * 2} minutes ({n} clips of {seg:g} s, rendered one after another and joined)")


def run_long_video(client: httpx.Client, jid: str) -> None:
    job = _get(jid)
    p = job["params"]
    if job["status"] != "running":
        _update(jid, status="running", started=now())
    prod = dict(job.get("prod") or {})
    n, fps = int(p["segments"]), int(p["fps"])
    step = {k: v for k, v in p.items() if k not in ("segments", "segment_seconds", "step_label", "step_workflow", "plan", "plan_rule")}
    sound = not p.get("silent_ok")
    start = (p.get("inputs") or {}).get("image")
    work = STATE_DIR / "work" / jid
    work.mkdir(parents=True, exist_ok=True)
    _unused_inputs_note(jid, dict(job, params=dict(p, enhance=False)))     # 5.63.0: an inert negative_prompt is said
    notes: list = []
    warn: list = []
    # 1. one prompt per clip, so the action carries on instead of starting over
    if "prompts" not in prod:
        if job["tool"] in PLAN_CHECKS:
            PLAN_CHECKS[job["tool"]](p["prompt"])
        prompts, why = None, None
        if p.get("plan") and _llm_ready():
            _update(jid, progress="planning the clips")
            try:
                prompts = plan_long_video(p["prompt"], n, p["duration"] / n, start, p.get("plan_rule") or "")
            except PlanRefused:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: clip plan failed (%s)", jid, exc)
                why = f"the clip plan failed ({str(exc)[:100]}), so every clip used the prompt as written"
        prod.update(prompts=prompts, plan_warn=why)
        _update(jid, prod=prod)
    prompts = prod.get("prompts")
    if prod.get("plan_warn"):
        warn.append(prod["plan_warn"])
    if not prompts:
        notes.append("Every clip used the same prompt, so the action may repeat."
                     + ("" if p.get("plan") else " With prompt rewriting on, each clip gets its own part of the idea."))
    # 2. the clips: each starts on the hand-over frame of the one before
    segs: list = []
    hand: Optional[Path] = None
    for k in range(n):
        path, problems = None, []
        for attempt in range(2):
            if (_get(jid) or {}).get("status") == "cancelled":
                raise JobCancelled()
            key = f"seg{k}" + ("b" if attempt else "")
            if not prod.get(key):
                params = dict(step, duration=p["segment_seconds"], seed=(int(p["seed"]) + k * 7919 + attempt * 1009) % (2 ** 63))
                if prompts:
                    params.update(prompt=prompts[k], enhance=False)
                if k:
                    params.update(mode="i2v", inputs={"image": str(hand)})
                    params.pop("audio_start", None)
                prod[key] = create_child(jid, {"tool": job["tool"], "workflow": p.get("step_workflow") or "ltx", "kind": "video", "library": job["library"],
                                                "name": f"{job['name']}_part{k + 1}", "model_label": p.get("step_label") or job["model"],
                                                "params": params})
                kids = list((_get(jid) or {}).get("children") or [])
                _update(jid, prod=prod, children=kids + [prod[key]])
            _update(jid, progress=f"rendering clip {k + 1} of {n}" + (" again" if attempt else ""))
            cj = run_child(client, prod[key], f"clip {k + 1}")
            path = _url_to_path((cj.get("files") or {}).get("mp4") or "")
            if not path or not path.is_file():
                raise RuntimeError(f"clip {k + 1} left no video file")
            problems = clip_problems(path, sound)
            if not problems:
                break
            if attempt == 0:
                notes.append(f"Clip {k + 1} came out {' and '.join(problems)}, so it was rendered again.")
        if problems:
            warn.append(f"clip {k + 1} is still {' and '.join(problems)} after a second try")
        if k < n - 1:
            hand = work / f"hand{k}.png"
            keep, total = _tail_frame(path, hand)
        else:
            keep, total = _tail_frame(path)
        segs.append((path, keep, total))
    # 3. one video
    _update(jid, progress="joining the clips")
    out = _dest(job["library"], "video") / f"{job['name']}_{jid[:8]}.mp4"
    _join_chain(segs, float(fps), out, float(p["duration"]))
    info = _probe(out)
    notes.insert(0, f"{n} clips of about {p['duration'] / n:.1f} s, each continuing from the last frame of the one before.")
    _sidecar(out, _get(jid), video=info, clip_prompts=prompts)
    for key, cid in prod.items():                 # the parts are in the joined video; they are not kept twice
        if key.startswith("seg") and isinstance(cid, str):
            for url in ((_get(cid) or {}).get("files") or {}).values():
                part = _url_to_path(url or "")
                if part and part.is_file() and part != out:
                    part.unlink(missing_ok=True)
                    part.with_suffix(".json").unlink(missing_ok=True)
            _update(cid, files={}, discarded=True)
    shutil.rmtree(work, ignore_errors=True)
    notes = [n for n in (_get(jid).get("notes") or []) if n not in notes] + notes    # 5.51: keep notes from the run
    _update(jid, status="done", finished=now(), files={"mp4": _url(out)}, video=info, duration=info.get("duration"),
            notes=notes, warning="; ".join(warn) or None, progress=None, prod=prod)
    log.info("job %s done: %s", jid, out.name)


LOCAL_RUNNERS_EXTRA = {"levo": run_levo, "singer": run_singer}

LOCAL_RUNNERS = {"add_audio": run_add_audio, "stitch": run_stitch, "music_video": run_music_video,
                 "long_video": run_long_video, **LOCAL_RUNNERS_EXTRA}

# ---------------------------------------------------------------- worker


def run_job(client: httpx.Client, jid: str) -> None:
    job = _get(jid)
    if not job or job["status"] in ("cancelled", "done", "failed"):
        return
    token = PRIVATE_OK.set(True) if is_private(job.get("library")) else None    # its own steps may use the library
    try:
        import studio as _studio
        ltoken = _studio.LEVEL_NOTES.set([])        # notes from the sound levelling's fallbacks, for this job only
    except Exception:  # noqa: BLE001
        _studio, ltoken = None, None
    try:
        _run_job(client, jid, job)
    finally:
        if token is not None:
            PRIVATE_OK.reset(token)
        if ltoken is not None:
            _studio.LEVEL_NOTES.reset(ltoken)


def _run_job(client: httpx.Client, jid: str, job: dict) -> None:
    if job.get("phase") == "finish" and finisher is not None:
        try:
            return finisher.run(client, jid)
        except Exception as exc:  # noqa: BLE001      the result itself is fine: never fail a job in its finishing step
            log.exception("job %s: finishing step failed", jid)
            # 5.63.0: said on the job. It was marked done with nothing on it: a branded project video came out
            # unbranded and unchecked, and looked finished.
            weak = (f"the finishing step failed ({type(exc).__name__}: {str(exc)[:120]}), so the result is as it was "
                    "rendered: the project's brand kit (logo, intro, outro) and the quality checks were not applied")
            cur = _get(jid) or {}
            _update(jid, status="done", phase=None, finish="done", progress=None, finished=now(),
                    notes=list(cur.get("notes") or []) + [weak[0].upper() + weak[1:] + "."],
                    warning="; ".join(x for x in (cur.get("warning"), weak) if x))
            return None
    _RUN_BRAND.brand = finisher.brand_for_job(job) if finisher is not None else None
    try:
        runner = LOCAL_RUNNERS.get(job["workflow"])
        if runner:
            runner(client, jid)
        else:
            run_comfy_job(client, jid)
    finally:
        _RUN_BRAND.brand = None


QUEUE_PAUSED = threading.Event()     # set = finish the running job, start nothing new (web console "Pause queue")
CURRENT_JOB: dict = {"id": None, "light": None, "long": None}   # jobs the workers are executing now (the console won't delete them)


MIN_FREE_GB = float(os.environ.get("MIN_FREE_GB", "5"))


def _disk_ok() -> bool:
    try:
        return all(shutil.disk_usage(d).free >= MIN_FREE_GB * 1e9 for d in (OUTPUT_ROOT, STATE_DIR) if Path(d).exists())
    except OSError:
        return True


def _finish_quietly(client, jid: str, status: str, error: Optional[str]) -> None:
    """Mark a job cancelled / failed after its run ended, take its ComfyUI prompt off the GPU, and never raise: a full
    disk used to make this update raise again and end the lane's worker thread for good."""
    try:
        job = _get(jid) or {}
        if not job:                       # 5.63.0: its record was deleted while it ran: there is nothing to mark
            return
        _comfy_cancel_prompt(client, (job.get("pending") or {}).get("prompt_id"))
        if status == "cancelled" and job.get("status") != "cancelled":
            _update(jid, status="cancelled", finished=now())
        elif status == "failed" and job.get("status") not in ("cancelled", "done"):
            _update(jid, status="failed", finished=now(), error=error)
    except Exception as exc:  # noqa: BLE001
        log.error("job %s: could not record %s (%s); kept in memory only", jid, status, exc)
        try:
            with _lock:
                if jid in _jobs:
                    _jobs[jid].update(status=status, finished=now(), error=error)
        except Exception:  # noqa: BLE001
            pass


def worker(q: "queue.Queue[str]" = _queue, slot: str = "id") -> None:
    client = httpx.Client(base_url=COMFY_URL, timeout=120)
    while True:
        jid = q.get()
        # Checked after get(): an idle worker is already waiting inside get(). A pause holds back jobs that haven't
        # started; a job already under way (its assembly or finishing step) still runs to the end.
        while QUEUE_PAUSED.is_set() and (_get(jid) or {}).get("status") == "queued":
            time.sleep(1)
        if slot == "id":
            with _idle_free_lock:                  # 5.63.0: an idle release in flight finishes first (see the lock)
                CURRENT_JOB[slot] = jid
        else:
            CURRENT_JOB[slot] = jid
        try:
            if slot == "id" and not _disk_ok():
                raise RuntimeError(f"less than {MIN_FREE_GB:g} GB free on the output or state disk: free some space "
                                   "(old jobs, the model trash) and run the job again")
            run_job(client, jid)
        except JobCancelled:
            log.info("job %s cancelled", jid)
            _finish_quietly(client, jid, "cancelled", None)
        except Exception as exc:  # noqa: BLE001
            log.exception("job %s failed", jid)
            _finish_quietly(client, jid, "failed", str(exc)[:800])
        except (KeyboardInterrupt, SystemExit):  # shutting down: the job resumes on the next start
            log.info("job %s stopped by shutdown", jid)
        except BaseException as exc:  # noqa: BLE001  (never let a lane's worker thread end)
            log.exception("job %s stopped", jid)
            # 5.51: it stayed "running" for ever (counted against the queue, resumed on every restart)
            _finish_quietly(client, jid, "failed", f"stopped unexpectedly: {type(exc).__name__}: {str(exc)[:300]}")
        finally:
            CURRENT_JOB[slot] = None
            if slot == "id":
                _gpu_last_used["t"] = time.time()
            q.task_done()

# ---------------------------------------------------------------- MCP server


def _security() -> TransportSecuritySettings:
    hosts = os.environ.get("ALLOWED_HOSTS", "*").strip()
    if hosts in ("", "*", "off"):
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    host_list = [h.strip() for h in hosts.split(",") if h.strip()]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=host_list,
        allowed_origins=[f"http://{h}" for h in host_list],
    )


mcp = FastMCP(
    "media-gen",
    instructions=(
        "Media generator on a remote GPU server: music, sound effects, speech and dialogue (voice cloning), images, "
        "videos, music videos, parody/cover songs, and finished narrated videos (create_explainer_video from a topic "
        "or script, create_tutorial_video from screenshots or recordings), parody music videos in one call, voice "
        "conversion (convert_voice), comics (create_comic), talking presenters (create_presenter_video) and short films "
        "(create_short_film), 3D models from a picture (generate_3d_model, GLB) that can be checked, previewed, converted "
        "and rigged (check_3d_model, preview_3d_model, convert_3d_model, rig_3d_model), turned into drivable Roblox cars "
        "(build_vehicle) or animated from a motion prompt or "
        "video (animate_3d_model, personal libraries), game assets (generate_texture, "
        "generate_icon_set, generate_sprite_sheet, create_character_sheet), upscale_video, dubbing (dub_video), podcasts "
        "(create_podcast), vector art (image_to_svg) and inpainting/outpainting (paint_image), plus editing, captions and graphics. "
        "Every generate tool queues a job and returns a job_id at once. Tell the user the job_id and stop; when they "
        "ask, call media_check_job once (job_id \"last\" = newest job) and give them the download links it lists. "
        "Never call media_check_job in a loop. media_list_jobs finds a job_id. "
        "A job exists only when a tool returned its job_id: never tell the user about a job or job_id you did not get "
        "from a tool in this conversation. If the user names a library that isn't in a tool's library list (a private "
        "library is hidden unless the console allows chat access), say it isn't available; never use another library "
        "instead. When a tool refuses a value (a limit, a library, a licence), tell the user what it said; don't reach "
        "the same result with a different tool unless they ask. Make one version (variations=1) unless the user asks "
        "for options; each "
        "extra one is a full GPU run. To say a line in a registered voice use convert_voice or generate_speech; "
        "register_voice only saves a new voice and must not be used to overwrite one unless the user asks. "
        "Some chat programs wait for the job themselves and show its files under your reply: when a tool reply "
        "already carries a 'STATUS: done' report, present that result at once, and when it says the files are "
        "shown to the user, describe what was made instead of repeating the links. "
        "A finished job_id can be passed straight into another tool as its image/video/audio/3D model input. "
        f"Files the user wants to use (a face, a song, a voice clip, a concept sheet) are uploaded at {PUBLIC_BASE_URL}/upload "
        "(people: that page or the console's Uploads page, whole folders too), which gives an 'upload:...' reference; "
        "the same file always gets the same reference. Chat programs that pass attachments (Foundry Router) upload them "
        "and give you the reference. If you have a file on your own machine and a shell, upload it yourself: "
        f"curl -F file=@<path> {PUBLIC_BASE_URL}/upload (repeat -F for more files; "
        "-F \"file=@<path>;filename=<folder>/<name>\" keeps a folder name) and use the upload:... reference in the JSON reply; "
        "never paste a file's contents into a tool argument. Earlier uploads are found by name, folder or the words "
        "printed on them with search_library (\"the King Coon concept sheet\"). Each library keeps its own files, voices and saved characters; "
        + ("commercial ones only use commercially licensed models. " if COMMERCIAL_LIMITS else "every model works in every library. ")
        + "'game' is for Animal Uprising assets, 'personal' "
        "for anything else; ask if the library isn't clear. When the user names a project, pass project=... (it files the "
        "result there and applies that project's brand kit). Parody: analyze_song, then media_check_job to read its numbered lines, then "
        "generate_parody_song. "
        "If a tool answers that something is not installed on the media server, tell the user what is missing and "
        "that it installs from the media-gen console; don't switch to another tool or model on your own. "
        "A WARNING line in a result is for the user: pass it on (it usually says how to get a better result). "
        "For the Roblox game: audio as .ogg or .mp3 (under 7 minutes), pictures as .png, 3D models as the game .glb, a "
        "rigged or animated model (rig_3d_model, animate_3d_model) as its .fbx. "
        "search_library finds earlier results to reuse by their job_id; media_status says what is installed and how "
        "busy the server is before you queue; transcribe_media and media_info read audio and video."
    ),
    host="0.0.0.0",
    port=PORT,
    transport_security=_security(),
    stateless_http=True,    # streamable HTTP: every call is self-contained, so idle or restarted sessions can't go stale
    json_response=True,
)

mcp._mcp_server.version = SERVER_VERSION     # serverInfo.version (FastMCP would report the SDK's)
_tool = mcp.tool


def _threaded_tool(*dargs, **dkwargs):
    """Register sync tools so they run in a worker thread instead of on the event loop
    (FastMCP calls plain functions inline, so one slow call - a download, an ffprobe - would stall every client)."""
    import functools

    import anyio

    # plain text results only: an output schema adds a duplicate {"result": ...} copy to every answer and to
    # every tool listing, and some chat clients show that JSON instead of the text
    dkwargs.setdefault("structured_output", False)

    def deco(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            ctx = contextvars.copy_context()        # carries the call's project into the worker thread
            return await anyio.to_thread.run_sync(ctx.run, functools.partial(fn, *args, **kwargs))
        _tool(*dargs, **dkwargs)(wrapper)
        return fn
    return deco


mcp.tool = _threaded_tool

REMOTE_NOTE = (
    "THIS IS A REMOTE SERVER. It returns a job_id now and download URLs later (via media_check_job), never file bytes. "
    "Agents with a shell should download the URL with curl; chat clients should give the user the link. "
    "Never try to read, view or play the files."
)
LIBRARY_NOTE = ("library: where the result is saved; each library has its own files and voices and they never mix. "
                + ("Commercial libraries (game = Animal Uprising) only use commercially licensed models." if COMMERCIAL_LIMITS
                   else "Every model works in every library (the game is a personal, in-house project)."))
MEDIA_NOTE = ("Image/video/audio inputs accept: a finished job_id from this server (e.g. 'a1b2c3d4e5f6'; "
              "'a1b2c3d4e5f6#mp3' for one of its files by the name media_check_job lists, '#1' for the 2nd file of that kind), "
              "an 'upload:...' reference (uploaded at "
              f"{PUBLIC_BASE_URL}/upload; search_library finds earlier uploads by name), a download URL from this "
              "server, any http(s) URL, or a data: URI.")


DOC_GENERATE_MUSIC = """Compose a song or music track with ACE-Step 1.5 XL (can sing lyrics). Licensed for use in the game.

caption: describe the music (max 512 chars). Natural language or comma-separated tags both work. Combine genre/style,
  mood, instruments, timbre/texture words (warm, crisp, airy, punchy), era, production style and, for songs, the vocal
  type (e.g. "breathy female vocal"). Avoid conflicting styles. Example: "Upbeat orchestral adventure theme for a
  kids' game, bouncy pizzicato strings, glockenspiel, playful woodwinds, light snare, bright and heroic".
  Put tempo and key in bpm/key, not in the caption.
lyrics: up to 4096 chars with section tags on their own lines: [Intro], [Verse 1], [Pre-Chorus], [Chorus], [Bridge],
  [Outro], [Instrumental], [Guitar Solo], [Build], [Drop], [Fade Out]. One optional modifier per tag, e.g.
  "[Chorus - anthemic]". Lines of 6-10 syllables, blank line between sections, (parentheses) = backing vocals.
  Ignored when instrumental is true.
instrumental: leave it out to follow the lyrics: with lyrics the song is sung, without them it is instrumental.
  true = no vocals even when lyrics are given (the lyrics are then ignored, and the reply says so).
duration_seconds: 10-600. 30-180 s is most stable; very long tracks can repeat.
bpm: 30-300 (most reliable 60-180). key: e.g. "E minor", "F# major", "Bb major". time_signature: "4/4" (most
  reliable), "3/4", "6/8" or "2/4". These are ALWAYS sent to the model, so pick values that fit the caption; if omitted
  they are read from the caption ("120 BPM", "in D minor") or default to 100 BPM, C major, 4/4.
language: ISO code of the lyrics (en, es, ja, ...). Ignored for instrumentals.
quality: "fast" (XL Turbo, 8 steps, ~40 s for 30 s of audio) or "high" (XL SFT, 50 steps, several minutes; needs the
  SFT model installed on the server).
variations: 1-4 (default 1). Use more than 1 only when the user asks for options or takes; each one costs a full GPU run.
temperature: 0.5-1.2 (default 0.85). Lower = more predictable, higher = more adventurous.
library: "game" (default) or "personal" (e.g. a song for a music video).
seed: optional, for reproducible results. name: optional short file name.
engine: "auto" (default: MiniMax Music 3 for a sung English song up to 240 s when it is installed - ACE-Step's
  vocals sound scratchy next to it - and ACE-Step for instrumentals, quality="high", other languages or longer songs),
  "ace" (ACE-Step 1.5 XL - fast, about a minute, follows bpm/key/time signature), "minimax" (MiniMax Music 3 - the
  strongest songs: production, vocals and long-form structure; about 4-8 minutes per song, up to 240 s), "yue2"
  (YuE2 3B - writes a score first, then sings it; up to 360 s) or "ace_flash" (ACE-Music V1 Flash - writes a score
  and a plan, then the song; up to 600 s, 48 kHz stereo, 30 languages; about 15 s of compute per 30 s of song on a
  fast card; needs ComfyUI 0.49). For minimax, yue2 and ace_flash put tempo, key, language and
  vocal type in the caption ("English, warm female vocal, indie pop, 96 BPM, piano"); bpm/key/time_signature/
  quality/temperature only apply to ace.
cover_of: yue2 only - a song (upload:, job_id or URL) whose MELODY the new song follows, with your lyrics and the
  caption's style (YuE2 Music Cover). Good for parody songs and re-styling a tune.

"""+REMOTE_NOTE


def _norm_key(key: Optional[str], caption: str) -> str:
    text = key or ""
    if not text:
        m = re.search(_KEY_RE, caption)
        if not m:
            return "C major"
        acc = (m.group(2) or "").strip().lower()
        text = m.group(1) + {"sharp": "#", "flat": "b"}.get(acc, m.group(2) or "") + " " + m.group(3)
    m = re.fullmatch(r"\s*([A-Ga-g])\s*([#b♯♭]?)\s*(major|minor|maj|min|m|M)?\s*", text)
    if not m:
        raise ValueError(f'key "{text}" not understood; use e.g. "E minor" or "F# major"')
    root = m.group(1).upper() + m.group(2).replace("♯", "#").replace("♭", "b")
    qual = m.group(3) or "major"
    quality = "minor" if qual.lower() in ("minor", "min") or qual == "m" else "major"
    value = f"{root} {quality}"
    if value not in ACE_KEYS:
        raise ValueError(f'key "{value}" is not supported; use one of: {", ".join(ACE_KEYS)}')
    return value


_MODEL_LIST_CACHE: dict = {}     # folder -> (time, names): media_status and the forms ask for many folders at once


def _available_models(folder: str) -> list[str]:
    hit = _MODEL_LIST_CACHE.get(folder)
    if hit and time.monotonic() - hit[0] < 5:
        return list(hit[1])
    try:
        r = httpx.get(f"{COMFY_URL}/models/{folder}", timeout=5)
        names = r.json() if r.status_code == 200 else []
    except Exception:  # noqa: BLE001
        return []
    if r.status_code == 200:
        _MODEL_LIST_CACHE[folder] = (time.monotonic(), list(names))
    return names


@mcp.tool(description=DOC_GENERATE_MUSIC)
def generate_music(
    caption: str,
    lyrics: str = "",
    instrumental: Optional[bool] = None,
    duration_seconds: float = 60,
    bpm: Optional[int] = None,
    key: Optional[str] = None,
    time_signature: Optional[str] = None,
    language: str = "en",
    quality: Literal["fast", "high"] = "fast",
    variations: int = 1,
    temperature: float = 0.85,
    library: str = "game",
    seed: Optional[int] = None,
    name: Optional[str] = None,
    engine: Literal["auto", "ace", "ace_flash", "minimax", "yue2"] = "auto",
    cover_of: Optional[str] = None,
    quality_level: Optional[Literal["best", "standard", "fast"]] = None,
) -> str:
    caption = _check_text("caption", caption, 512)
    lyrics = _check_text("lyrics", lyrics, 4096, required=False)
    if engine == "auto":
        engine = music_auto_engine(lyrics, instrumental, duration_seconds, language, quality, cover_of)
    if cover_of and engine != "yue2":
        raise ValueError('cover_of works with engine="yue2" only')
    if engine == "ace_flash":
        return _music_ace_flash(caption, lyrics, instrumental, duration_seconds, bpm, key, variations, library, seed,
                                name, quality_level)
    if engine in ("minimax", "yue2"):
        return _music_engine26(engine, caption, lyrics, instrumental, duration_seconds, bpm, key, cover_of, variations,
                               library, seed, name, quality_level)
    dropped = bool(instrumental) and bool(lyrics) and lyrics.strip().lower() != "[instrumental]"
    if instrumental is None:
        instrumental = not lyrics
    if instrumental or not lyrics:
        lyrics, language = ACE_INSTRUMENTAL_LYRICS, "unknown"
    elif language not in ACE_LANGUAGES:
        raise ValueError(f"language must be one of: {', '.join(ACE_LANGUAGES)}")
    if bpm is None:
        m = re.search(r"\b(\d{2,3})\s*bpm\b", caption, re.I)
        bpm = int(m.group(1)) if m else 100
    if not 30 <= int(bpm) <= 300:
        raise ValueError("bpm must be between 30 and 300")
    if not time_signature:                       # "a waltz in 3/4" in the caption: the caption itself is cleaned in build_ace
        m = re.search(r"\b(?:2\s*/\s*4|3\s*/\s*4|4\s*/\s*4|6\s*/\s*8)\b", caption)
        time_signature = m.group(0).replace(" ", "") if m else None
    ts = ACE_TIME_SIGNATURES.get(str(time_signature or "4").strip())
    if ts is None:
        raise ValueError('time_signature must be "4/4", "3/4", "6/8" or "2/4"')
    if not 0.5 <= float(temperature) <= 1.2:
        raise ValueError("temperature must be between 0.5 and 1.2")
    if quality == "high" and not install_check_off() and ACE_QUALITY["high"]["unet"] not in _available_models("diffusion_models"):
        raise ValueError("ACE-Step 1.5 XL SFT (generate_music quality='high') is not installed on the media server: missing "
                         "diffusion_models/acestep_v1.5_xl_sft_bf16.safetensors. Tell the user to install it in the "
                         "media-gen console (the Music form with quality 'high' has a 'Download the missing files' "
                         "button), or offer quality='fast'. Nothing was queued.")
    params = {
        "caption": caption, "lyrics": lyrics, "duration": _check_duration("music", duration_seconds),
        "bpm": int(bpm), "key": _norm_key(key, caption), "time_signature": ts, "language": language,
        "quality": quality, "temperature": float(temperature), "seed": _seed(seed),
        "post": {"normalize": True},
    }
    label = "ACE-Step 1.5 XL Turbo" if quality == "fast" else "ACE-Step 1.5 XL SFT"
    if dropped:
        params["note_lyrics_dropped"] = True
    params.update(quality_level=quality_for(quality_level), quality_asked=quality_level)   # 5.60
    reply = submit(tool="generate_music", workflow="ace", kind="music", library=_check_library(library),
                   name=slug(name or caption), params=params, model_label=label, variations=variations,
                   eta="about 40-90 seconds per job ('high' quality takes several minutes)")
    if dropped:
        reply += ("\nNOTE: instrumental=true, so the lyrics were NOT used and this is an instrumental. For a sung song, "
                  "call generate_music again without instrumental (or with instrumental=false).")
    return reply


MUSIC_AUTO_MINIMAX = os.environ.get("MUSIC_AUTO_MINIMAX", "1").strip().lower() not in ("0", "off", "false", "no")


def music_auto_engine(lyrics: str, instrumental, duration_seconds, language: str, quality: str, cover_of) -> str:
    """5.46.2: the engine for engine="auto". A sung English song of up to 240 s goes to MiniMax Music 3 when its files
    are installed: ACE-Step 1.5 XL's vocals came out scratchy (a cut-off near 16.5 kHz and tonal artifacts from its
    VAE) where MiniMax's were clean (2026-12-12 tests). Instrumentals, quality="high", other languages and longer
    songs stay on ACE-Step (fast, follows bpm/key/time signature). MUSIC_AUTO_MINIMAX=0 keeps ACE-Step always."""
    if cover_of:
        return "yue2"
    sung = bool(lyrics) and lyrics.strip().lower() != "[instrumental]" and not instrumental
    try:
        secs = float(duration_seconds)
    except (TypeError, ValueError):
        secs = 60.0
    if not (MUSIC_AUTO_MINIMAX and sung and quality != "high" and (language or "en") == "en"
            and engines26 is not None and secs <= engines26.MINIMAX_MAX_SECONDS):
        return "ace"
    if install_check_off():
        return "minimax"
    try:
        have = set(_available_models("diffusion_models"))
        return "minimax" if engines26.MINIMAX_DIT in have else "ace"
    except Exception:  # noqa: BLE001
        return "ace"


def _music_ace_flash(caption, lyrics, instrumental, duration_seconds, bpm, key, variations, library, seed, name,
                     quality_level=None) -> str:
    """generate_music with ACE-Music V1 Flash (engines28, ComfyUI 0.49)."""
    if engines28 is None:
        raise ValueError('engine "ace_flash" is not available in this build')
    engines28._need_comfy('engine "ace_flash"')
    duration = round(_check_range("duration_seconds", duration_seconds, 10, engines28.ACE_FLASH_MAX_SECONDS), 1)
    sung = bool(lyrics) and lyrics.strip().lower() != "[instrumental]" and not instrumental
    if bpm is not None and not 30 <= int(bpm) <= 300:
        raise ValueError("bpm must be between 30 and 300")
    params = {"caption": caption, "lyrics": lyrics if sung else "[Instrumental]", "bpm": int(bpm) if bpm else None,
              "key": key or None, "sung": sung, "duration": duration, "seed": _seed(seed), "post": {"normalize": True},
              "quality_level": quality_for(quality_level), "quality_asked": quality_level}    # 5.61.1: was missing
    return submit(tool="generate_music", workflow="ace_flash", kind="music", library=_check_library(library),
                  name=slug(name or caption), params=params, model_label="ACE-Music V1 Flash", variations=variations,
                  eta="about 1-3 minutes per song")


def _music_engine26(engine, caption, lyrics, instrumental, duration_seconds, bpm, key, cover_of, variations, library,
                    seed, name, quality_level=None) -> str:
    """generate_music with MiniMax Music 3 or YuE2 (engines26)."""
    if engines26 is None:
        raise ValueError(f"engine {engine!r} is not available in this build")
    most = engines26.MINIMAX_MAX_SECONDS if engine == "minimax" else engines26.YUE2_MAX_SECONDS
    duration = round(_check_range("duration_seconds", duration_seconds, 10, most), 1)
    sung = bool(lyrics) and not instrumental
    if bpm is not None and not 30 <= int(bpm) <= 300:
        raise ValueError("bpm must be between 30 and 300")
    if bpm is None:
        m = re.search(r"\b(\d{2,3})\s*bpm\b", caption, re.I)
        bpm = int(m.group(1)) if m else None
    # each engine gets the caption in the shape it was trained on (engines26.minimax_caption / yue2_style)
    params = {"caption": caption, "style": engines26.yue2_style(caption, bpm, key, sung),
              "lyrics": lyrics if sung else "[Instrumental]", "bpm": int(bpm) if bpm else None, "key": key or None,
              "sung": sung, "duration": duration, "seed": _seed(seed), "post": {"normalize": True},
              # 5.61.1: the level was missing, so a "standard" MiniMax or YuE2 song ran at the server default
              "quality_level": quality_for(quality_level), "quality_asked": quality_level}
    if engine == "minimax":
        workflow, label, eta = "minimax_music", "MiniMax Music 3", "about 4-8 minutes per song"
    else:
        workflow, label, eta = "yue2", "YuE2", "about 3-8 minutes per song"
        if cover_of:
            params["inputs"] = {"cover": _media(cover_of, "audio", "cover_of")}
            label = "YuE2 Music Cover"
    return submit(tool="generate_music", workflow=workflow, kind="music", library=_check_library(library),
                  name=slug(name or caption), params=params, model_label=label, variations=variations, eta=eta)


SA3_PROMPT_GUIDE = """Stable Audio 3 is instrumental only (no vocals or lyrics; English prompts). Write one or two dense,
concrete sentences; the server adds the official 'TrackType' prefix and the 'BPM: X. Length: N seconds.' ending."""

DOC_GENERATE_BGM = """Background music, loops and stems with Stable Audio 3.0 Medium (instrumental only). Licensed for use in the game.

prompt: genre/style + main instruments + supporting layers + rhythm/percussion + mood/energy, as one sentence.
  Example: "Calm fantasy forest exploration theme with soft wooden flute lead, warm harp arpeggios, airy string pads
  and light hand percussion, peaceful and curious".
category: "Music" = full arrangement (default). "Instrument" = one instrument or a small group, for loops and stems,
  e.g. "Marimba and vibraphone percussive loop with resonant wooden and metallic tones".
duration_seconds: 1-374. Full tracks sound best at about 120-190 s; very short music tends to come out loop-like and
  very long (5-6 min) drifts from the prompt. Loops: 6-20 s. Stems: 20-180 s.
bpm: optional tempo, added to the prompt the way the model was trained.
loop: also make a seamless game loop (files loop_ogg / loop_flac): cut on a bar line near duration_seconds and
  crossfaded at the seam (equal power), so it repeats with no click or gap. Uses bpm (100 when not given).
expand_prompt: let a small language model enrich the prompt first. Default: automatic (on for prompts under 12 words,
  off for detailed prompts).
quality: "standard" (Stable Audio 3 Medium, distilled: 8 steps, quick), "high" (Medium Base, the undistilled model:
  50 steps at cfg 7, several times slower, richer arrangements) or "auto" (default: the server's chosen default).
variations: 1-4 versions with different seeds (default 1; more only when the user asks for options).
library: "game" (default) or "personal" (e.g. a soundtrack for a personal video).
seed, name: optional.

"""+SA3_PROMPT_GUIDE+"\n\n"+REMOTE_NOTE


def _sa3_params(prompt, category, duration_seconds, model, expand_prompt, bpm, seed, kind):
    prompt = _check_text("prompt", prompt, 1000)
    hi = SA3_MAX[model] - SA3_TAIL_PAD if SA3_TAIL_PAD > 0 else SA3_MAX[model]
    lo = LIMITS["sfx_small" if kind == "sfx" else "bgm"][0]
    try:
        duration = round(float(duration_seconds), 2)
    except (TypeError, ValueError):
        raise ValueError("duration_seconds must be a number")
    if not lo <= duration <= hi:
        raise ValueError(f"duration_seconds must be between {lo:g} and {hi:g} for this model (got {duration:g}). Tell the user; don't use "
                         "another tool to get around the limit unless they ask.")
    if bpm is not None and not 30 <= int(bpm) <= 300:
        raise ValueError("bpm must be between 30 and 300")
    if expand_prompt is None:
        expand_prompt = len(prompt.split()) < 12
    return {
        "prompt": prompt, "duration": duration, "category": category, "expand_prompt": bool(expand_prompt),
        "model": model, "bpm": int(bpm) if bpm else None, "seed": _seed(seed),
        "tail_pad": min(SA3_TAIL_PAD, SA3_MAX[model] - duration) if SA3_TAIL_PAD > 0 else 0,
    }


@mcp.tool(description=DOC_GENERATE_BGM)
def generate_bgm(
    prompt: str,
    duration_seconds: float = 120,
    category: Literal["Music", "Instrument"] = "Music",
    bpm: Optional[int] = None,
    expand_prompt: Optional[bool] = None,
    variations: int = 1,
    library: str = "game",
    seed: Optional[int] = None,
    name: Optional[str] = None,
    loop: bool = False,
    quality: Literal["auto", "standard", "high"] = "auto",
    quality_level: Optional[Literal["best", "standard", "fast"]] = None,
) -> str:
    if loop and bpm is None:
        bpm = 100                                # the loop is cut on bar lines, so the tempo has to be known
    if quality not in ("auto", "standard", "high"):
        raise ValueError('quality must be "auto", "standard" or "high"')
    q = pref("bgm_quality", "standard") if quality == "auto" else quality
    model = "medium_base" if q == "high" else "medium"
    params = _sa3_params(prompt, category, duration_seconds, model, expand_prompt, bpm, seed, "bgm")
    params["post"] = {"normalize": True}
    if loop:
        params["post"]["loop"] = {"bpm": int(bpm), "beats_per_bar": 4, "seconds": params["duration"]}
    params.update(quality_level=quality_for(quality_level), quality_asked=quality_level)   # 5.60
    return submit(tool="generate_bgm", workflow="sa3", kind="bgm", library=_check_library(library), name=slug(name or prompt),
                  params=params, model_label="Stable Audio 3.0 Medium" + (" Base" if model == "medium_base" else ""),
                  variations=variations, eta="about 1-3 minutes" if model == "medium_base" else "15-90 seconds per job")


DOC_GENERATE_SFX = """Sound effects, ambiences and one-shots with Stable Audio 3.0. Licensed for use in the game.

prompt: describe the sound source, its material/texture, the space (indoor/outdoor, dry/echoing, close/distant) and how it
  evolves (attack, decay, movement). Examples: "Wooden door creaking open slowly in an old house, echoing interior,
  eerie tone" / "Glass bottle shattering on concrete, sharp impact, scattered fragments" / "Quiet forest at dawn with
  birds chirping and soft wind through leaves".
category: "SFX" = effects and ambiences (default). "One-shot" = a single isolated hit or note for music production.
duration_seconds: impacts/clicks 1-3 s, actions/footsteps 3-6 s, ambiences 6-15 s (one-shots 1-11 s).
model: "medium" (default; better quality and prompt accuracy in Stability's benchmarks) or "small" (Small-SFX, faster).
expand_prompt: let a small language model rewrite the prompt first. Default: automatic (on under 12 words).
trim_silence: trim silence at the start/end of the game copies so the sound fires on time (default true).
variations: 1-4 versions with different seeds (default 1; more only when the user asks for options).
library: "game" (default) or "personal" (e.g. sound for a personal video; then add it with add_audio_to_video).
seed, name: optional.

"""+SA3_PROMPT_GUIDE+"\n\n"+REMOTE_NOTE


@mcp.tool(description=DOC_GENERATE_SFX)
def generate_sfx(
    prompt: str,
    duration_seconds: float = 3,
    category: Literal["SFX", "One-shot"] = "SFX",
    model: Optional[Literal["medium", "small"]] = None,
    expand_prompt: Optional[bool] = None,
    trim_silence: bool = True,
    variations: int = 1,
    library: str = "game",
    seed: Optional[int] = None,
    name: Optional[str] = None,
    quality_level: Optional[Literal["best", "standard", "fast"]] = None,
) -> str:
    model = model or SFX_DEFAULT_MODEL
    if model not in SA3_MODELS:
        raise ValueError('model must be "medium" or "small"')
    params = _sa3_params(prompt, category, duration_seconds, model, expand_prompt, None, seed, "sfx")
    params["post"] = {"normalize": True, "trim_silence": bool(trim_silence)}
    label = "Stable Audio 3.0 Small-SFX" if model == "small" else "Stable Audio 3.0 Medium"
    params.update(quality_level=quality_for(quality_level), quality_asked=quality_level)   # 5.60
    return submit(tool="generate_sfx", workflow="sa3", kind="sfx", library=_check_library(library), name=slug(name or prompt),
                  params=params, model_label=label, variations=variations)


# ---------------------------------------------------------------- image tools

DOC_GENERATE_IMAGE = """Create an image from a text prompt: concept art, game icons, textures, UI graphics, posters, scenes.
For a comic, comic strip, panels or speech bubbles use create_comic (real lettering, one picture per panel), not this.

prompt: describe subject, setting, composition, lighting, style and medium. For game assets say what it is and the
  look, e.g. "Game inventory icon of a glowing blue health potion in a round glass flask, cel-shaded, thick dark
  outline, centered on a plain background". Text in quotes is rendered as lettering.
model: "klein" (default; FLUX 3 Klein - best prompt following, lettering and photoreal), "krea" (Krea 2 Turbo -
  stronger artistic/illustrative looks), "qwen" (Qwen-Image 2.1 Turbo, 8 steps - top open model for detail, scenes
  and long prompts), "qwen_hq" (Qwen-Image 2.1, 35 steps, slower and a little finer) or "ideogram" (Ideogram 4.6 -
  best for readable text: posters, logos, signs, game UI; needs ComfyUI 0.48).
aspect_ratio: "1:1" (default), "2:3", "3:2", "3:4", "4:3", "9:16", "16:9", "21:9".
megapixels: 0.25-2.0 (default 1.0, about 1024x1024). Use upscale_image for larger results.
enhance_prompt: let a language model expand the prompt first (default true; turn off for exact wording).
style_reference: an image whose STYLE (palette, rendering, brushwork) should be copied - keeps a set of icons,
  cards or concept art consistent. Uses Krea 2 Style Reference. style_strength 0.3-1.5 (default 1.0).
sketch_style: Krea only - muted minimalist sketch look (darkbrush LoRA).
transparent_background: cut the subject out (BiRefNet) and save a PNG with alpha - ideal for icons, sprites and UI.
variations: 1-4 versions with different seeds (default 1; more only when the user asks for options).
quality_level: "best" (default, from the console setting) makes 4 candidates and keeps the one the vision judge
  rates best for the prompt (the others come back as alt1-alt3); "standard" or "fast" make one. Leave it unset.
"""+LIBRARY_NOTE+"\nseed, name: optional.\n\n"+MEDIA_NOTE+"\n\n"+REMOTE_NOTE


def _image_common(aspect_ratio: str, megapixels: float) -> tuple[str, float]:
    if aspect_ratio not in ASPECTS:
        raise ValueError(f"aspect_ratio must be one of: {', '.join(ASPECTS)}")
    return aspect_ratio, round(_check_range("megapixels", megapixels, 0.25, 2.0), 2)


@mcp.tool(description=DOC_GENERATE_IMAGE)
def generate_image(
    prompt: str,
    library: str,
    model: Literal["klein", "krea", "qwen", "qwen_hq", "ideogram"] = "klein",
    aspect_ratio: str = "1:1",
    megapixels: float = 1.0,
    enhance_prompt: bool = True,
    style_reference: Optional[str] = None,
    style_strength: float = 1.0,
    sketch_style: bool = False,
    transparent_background: bool = False,
    variations: int = 1,
    quality_level: Optional[Literal["best", "standard", "fast"]] = None,
    seed: Optional[int] = None,
    name: Optional[str] = None,
) -> str:
    prompt = _check_text("prompt", prompt, 4000)
    aspect, mp = _image_common(aspect_ratio, megapixels)
    params = {"prompt": prompt, "aspect": aspect, "megapixels": mp, "enhance": bool(enhance_prompt),
              "cutout": bool(transparent_background), "seed": _seed(seed), "quality_level": quality_for(quality_level),
              "quality_asked": quality_level}
    if style_reference:
        params["inputs"] = {"style": _media(style_reference, "image", "style_reference")}
        params["style_strength"] = round(_check_range("style_strength", style_strength, 0.3, 1.5), 2)
        workflow, label = "krea_style", "Krea 2 Turbo + Style Reference"
    elif model == "krea":
        params["sketch"] = bool(sketch_style)
        workflow, label = "krea_t2i", "Krea 2 Turbo"
    elif model in ("qwen", "qwen_hq"):
        params["variant"] = "base" if model == "qwen_hq" else "turbo"
        workflow, label = "qwen21_t2i", "Qwen-Image 2.1" + ("" if model == "qwen_hq" else " Turbo")
    elif model == "ideogram":
        _need_comfy("ideogram46", "Ideogram 4.6")
        workflow, label = "ideogram", "Ideogram 4.6 Dev"
    else:
        workflow, label = "klein_t2i", "FLUX 3 Klein (distilled)"
    if transparent_background:
        label += " + BiRefNet"
    return submit(tool="generate_image", workflow=workflow, kind="image", library=_check_library(library),
                  name=slug(name or prompt, "image"), params=params, model_label=label, variations=variations,
                  eta="about 40-90 seconds per image (the first one after other models takes longer)")


DOC_EDIT_IMAGE = """Edit an image, or combine reference images (instruction based).

prompt: say what to change and what to keep, e.g. "Change the jacket to red leather, keep the face and pose" /
  "Put the character from the first image into the forest from the second image, same art style" /
  "Make the person from the reference photo a medieval knight in a castle courtyard, keep their exact face".
  Refer to references as "the first image", "the second image", ...
images: list of image references (the first one is the main image): 1-4 for klein and ideogram, 1-10 for qwen.
model: "klein" (default; FLUX 3 Klein Edit), "qwen" (Qwen-Image 2.1 Turbo Edit - top open edit model, up to 10
  references, strongest at keeping a character the same), "qwen_hq" (Qwen-Image 2.1 Edit, 35 steps) or "ideogram"
  (Ideogram 4.6 Edit - changes lettering and design, keeps the rest of the picture exactly; needs ComfyUI 0.48).
aspect_ratio: leave empty to keep the first image's shape, or "1:1", "16:9", "9:16", "4:3", ... to change it.
megapixels: 0.25-2.0 (default 1.0).
enhance_prompt: a vision-language model rewrites the instruction while looking at the images (default true).
transparent_background: cut out the result (PNG with alpha).
variations: 1-4 (default 1; more only when the user asks for options).
quality_level: "best" (default, from the console setting) makes 3 candidates and keeps the one the vision judge rates
  best for the instruction and the references (the others come back as alt1-alt2); "standard" or "fast" make one.
  Leave it unset.
"""+LIBRARY_NOTE+"\nseed, name: optional.\n\n"+MEDIA_NOTE+"\n\n"+REMOTE_NOTE


@mcp.tool(description=DOC_EDIT_IMAGE)
def edit_image(
    prompt: str,
    images: list[str],
    library: str,
    model: Literal["klein", "qwen", "qwen_hq", "ideogram"] = "klein",
    aspect_ratio: Optional[str] = None,
    megapixels: float = 1.0,
    enhance_prompt: bool = True,
    transparent_background: bool = False,
    variations: int = 1,
    quality_level: Optional[Literal["best", "standard", "fast"]] = None,
    seed: Optional[int] = None,
    name: Optional[str] = None,
) -> str:
    prompt = _check_text("prompt", prompt, 4000)
    if isinstance(images, str):
        images = [images]
    most = 10 if model in ("qwen", "qwen_hq") else 4
    if not 1 <= len(images or []) <= most:
        raise ValueError(f"images must hold 1 to {most} image references for model {model!r}")
    if aspect_ratio:
        aspect_ratio, mp = _image_common(aspect_ratio, megapixels)
    else:
        mp = round(_check_range("megapixels", megapixels, 0.25, 2.0), 2)
    inputs = {f"image{i}": _media(ref, "image", f"images[{i}]") for i, ref in enumerate(images)}
    params = {"prompt": prompt, "aspect": aspect_ratio or None, "megapixels": mp, "enhance": bool(enhance_prompt),
              "cutout": bool(transparent_background), "seed": _seed(seed), "inputs": inputs,
              "quality_level": quality_for(quality_level), "quality_asked": quality_level}
    workflow, label = "klein_edit", "FLUX 3 Klein Edit (distilled)"
    if model in ("qwen", "qwen_hq"):
        params["variant"] = "base" if model == "qwen_hq" else "turbo"
        workflow, label = "qwen21_edit", "Qwen-Image 2.1 Edit" + ("" if model == "qwen_hq" else " (Turbo)")
    elif model == "ideogram":
        _need_comfy("ideogram46", "Ideogram 4.6")
        workflow, label = "ideogram", "Ideogram 4.6 Dev Edit"
    label += " + BiRefNet" if transparent_background else ""
    return submit(tool="edit_image", workflow=workflow, kind="image", library=_check_library(library),
                  name=slug(name or prompt, "edit"), params=params, model_label=label, variations=variations,
                  eta="about 40-90 seconds per image")


# 5.64.0: relighting. The gap research (2026-12-22) listed it as missing; the edit models already installed take a
# lighting instruction, so the tool is a set of worded lights on the edit path, not a new model. Qwen-Image-Edit's
# own relight LoRA is prompted "relight the image using <light> (<colour temperature, hardness, shadows>)"; the same
# wording is used here, with a sentence that holds everything else still.
RELIGHT = {
    "studio": "soft studio light from a large softbox (neutral white colour temperature, soft light, gentle shadows)",
    "golden_hour": "golden hour sunlight (warm colour temperature, low sun, long soft shadows)",
    "blue_hour": "twilight light (cool blue colour temperature, soft light, blurred shadows)",
    "overcast": "overcast daylight (neutral colour temperature, very soft even light, almost no shadows)",
    "hard_sun": "direct midday sunlight (neutral warm colour temperature, hard light, sharp dark shadows)",
    "moonlight": "moonlight (cold blue colour temperature, dim light, deep soft shadows)",
    "candle": "candlelight (very warm orange colour temperature, dim flickering light, soft dark shadows)",
    "neon": "neon signs (magenta and cyan coloured light, glowing highlights, dark surroundings)",
    "rim": "a strong rim light from behind (bright edge on the subject, the front in soft shadow)",
    "dramatic": "a single hard key light (neutral colour temperature, strong contrast, deep shadows)",
    "fire": "firelight (warm orange colour temperature, light flickering from below, dancing shadows)",
}
RELIGHT_FROM = {"left": "coming from the left", "right": "coming from the right", "above": "coming from above",
                "below": "coming from below", "behind": "coming from behind the subject",
                "front": "coming from the camera's side"}


def relight_prompt(light: str, direction: Optional[str] = None) -> str:
    """The instruction for the edit model: the named light (or the caller's own words), where it comes from, and what
    must not change."""
    words = RELIGHT.get(light) or _check_text("light", light, 400)
    where = f", {RELIGHT_FROM[direction]}" if direction in RELIGHT_FROM else ""
    # 5.65.0: the first live "candle" put a lit candle into the picture; the source stays out of frame
    return (f"Relight the image using {words}{where}. Change only the lighting, the shadows and the colour of the "
            "light. The source of the light is outside the picture: add no lamp, candle, flame, sign or any other "
            "object. Keep the subject, the face, the pose, the clothes, the objects, the background and the framing "
            "exactly as they are.")


@mcp.tool(description="""Relight a picture: the same subject and scene under another light (a product shot, a
character, a room). image: one image reference.
light: one of studio, golden_hour, blue_hour, overcast, hard_sun, moonlight, candle, neon, rim, dramatic, fire, or
    your own description of the light ("green light from a computer screen").
direction: optional: left, right, above, below, behind or front.
model: "qwen" (default, Qwen-Image 2.1 Edit: holds the subject best) or "klein" (FLUX 3 Klein Edit, faster).
It changes light and shadow only; to change what is in the picture use edit_image.
"""+LIBRARY_NOTE+"\nvariations (1-4), seed, name: optional.\n\n"+MEDIA_NOTE+"\n\n"+REMOTE_NOTE)
def relight_image(image: str, library: str, light: str = "studio",
                  direction: Optional[Literal["left", "right", "above", "below", "behind", "front"]] = None,
                  model: Literal["qwen", "klein"] = "qwen", variations: int = 1,
                  quality_level: Optional[Literal["best", "standard", "fast"]] = None,
                  seed: Optional[int] = None, name: Optional[str] = None) -> str:
    local = _media(image, "image", "image")
    prompt = relight_prompt(str(light or "studio").strip(), direction)
    # enhance off: the prompt rewriter is for descriptions of a picture, and would rewrite "keep everything" away
    params = {"prompt": prompt, "aspect": None, "megapixels": 1.0, "enhance": False, "cutout": False,
              "seed": _seed(seed), "inputs": {"image0": local}, "light": str(light)[:80], "direction": direction,
              "quality_level": quality_for(quality_level), "quality_asked": quality_level}
    workflow, label = "klein_edit", "FLUX 3 Klein Edit (relight)"
    if model == "qwen":
        params["variant"] = "turbo"
        workflow, label = "qwen21_edit", "Qwen-Image 2.1 Edit (relight)"
    return submit(tool="relight_image", workflow=workflow, kind="image", library=_check_library(library),
                  name=slug(name or f"{Path(local).stem}_{str(light)[:24]}", "relit"), params=params, model_label=label,
                  variations=variations, eta="about 40-90 seconds per image")


@mcp.tool(description="""Remove the background of an image and save it as a PNG with transparency.
Good for game icons, sprites, character cut-outs and UI art. image: one image reference.
engine: "birefnet" (default: BiRefNet v2, a few seconds, crisp edges) or "rmbg3" (RMBG 3.0, a soft alpha matte that
keeps hair, fur, glass and veils partly see-through; 10-30 s; needs ComfyUI 0.49).
"""+LIBRARY_NOTE+"\nname: optional.\n\n"+MEDIA_NOTE+"\n\n"+REMOTE_NOTE)
def remove_background(image: str, library: str, engine: Literal["birefnet", "rmbg3"] = "birefnet",
                      name: Optional[str] = None) -> str:
    local = _media(image, "image", "image")
    params = {"inputs": {"image": local}, "seed": 0}
    if engine == "rmbg3":
        if engines28 is None:
            raise ValueError('engine "rmbg3" is not available in this build')
        engines28._need_comfy('engine "rmbg3"')
        return submit(tool="remove_background", workflow="rmbg3", kind="image", library=_check_library(library),
                      name=slug(name or Path(local).stem + "_cutout", "cutout"), params=params, model_label="RMBG 3.0",
                      eta="10-30 seconds")
    return submit(tool="remove_background", workflow="birefnet", kind="image", library=_check_library(library),
                  name=slug(name or Path(local).stem + "_cutout", "cutout"), params=params, model_label="BiRefNet",
                  eta="a few seconds")


@mcp.tool(description="""Upscale and restore an image with SeedVR2 (adds real detail, not just bigger pixels).
image: one image reference. scale: 2 (default) or 4. The result may be at most 4096 px on its longest side.
model: "7b" (default, best quality) or "3b" (faster, lighter).
"""+LIBRARY_NOTE+"\nseed, name: optional.\n\n"+MEDIA_NOTE+"\n\n"+REMOTE_NOTE)
def upscale_image(
    image: str,
    library: str,
    scale: int = 2,
    model: Literal["7b", "3b"] = "7b",
    seed: Optional[int] = None,
    name: Optional[str] = None,
) -> str:
    local = _media(image, "image", "image")
    info = _probe(local)
    longest = max(info.get("width") or 0, info.get("height") or 0)
    if not longest:
        raise ValueError("could not read the image size")
    if int(scale) not in (2, 4):
        raise ValueError("scale must be 2 or 4")
    if longest * int(scale) > 4096:
        raise ValueError(f"the result would be {longest * int(scale)} px wide; the limit is 4096 px. Use scale 2 or a smaller image.")
    params = {"inputs": {"image": local}, "scale": int(scale), "model": model, "seed": _seed(seed)}
    return submit(tool="upscale_image", workflow="seedvr2", kind="image", library=_check_library(library),
                  name=slug(name or Path(local).stem + f"_x{scale}", "upscaled"), params=params,
                  model_label=f"SeedVR2 {model.upper()}", eta="about 30-120 seconds")


# ---------------------------------------------------------------- video tools

DOC_GENERATE_VIDEO = """Generate a video clip WITH matching sound (LTX: picture and audio are generated together,
so footsteps, ambience, speech and impacts are synced to the action).

Modes (chosen automatically):
  prompt only            -> text to video
  prompt + image         -> image to video (the image is the first frame; make it with generate_image/edit_image)
  prompt + image + audio -> performance / lip-sync: the person in the image sings or speaks the audio
                            (audio_start_seconds picks the part of the audio to use; the original audio is kept)
prompt: describe the action and camera in one flowing paragraph, in present tense: who/what, what happens in order,
  camera movement (slow dolly in, handheld tracking, static wide), lighting, and the sounds you want ("rain hitting the
  window, distant thunder"). Dialogue in quotes is spoken.
duration_seconds: 2-"""+f"{LTX_MAX_SECONDS:g}"+""" for one clip (default 5). Longer, up to """+f"{LONG_MAX_SECONDS:g}"+""": rendered as several clips, each continuing
  from the last frame of the one before, and joined into one video (not for lip-sync). Describe the whole action;
  the server splits it across the clips.
resolution: "720p" (1280x704, default), "720p_vertical" (704x1280), "square" (960x960), "480p" (832x448),
  "480p_vertical" (448x832). 480p renders about twice as fast. (LTX needs sides in multiples of 64.)
fps: 24 (default) or 25.
enhance_prompt: rewrite the prompt with the official LTX prompt guide before rendering. Done by the server's local
  LLM (seconds) when one is configured - then it is on by default. Without one it falls back to LTX's own Gemma 12B,
  which adds about 10 minutes on this card, so it is off by default. Either way, a detailed prompt helps.
negative_prompt: optional. It has NO effect on the LTX engines here: the distilled LTX-2.3 / LTX-2.5 graphs (and the
  best level's DFR graph) sample without guidance (cfg 1.0), where a negative prompt is never evaluated. Say what you
  want in the prompt instead ("an empty street" rather than negative "people"). The job's notes say so when one is passed.
engine: auto (default: LTX-2.5 for text/image to video when installed, LTX-2.3 for lip-sync), ltx2.5, ltx2.3, or
  "infinitetalk" (InfiniteTalk on Wan 2.1 14B: image + audio -> a singing or speaking performance of ANY length, up to
  10 minutes in one go, e.g. a whole song; 480p; roughly 1-2 minutes of rendering per second of video. The audio is
  not regenerated: the original track is the soundtrack).
  "longcat" (LongCat-Video-Avatar 1.6: image + speech -> a talking video that holds the face and lip-sync past 10
  minutes; 480p, 480p_vertical or square; duration_seconds left at its default takes the whole speech; for talking
  heads it is the better choice over infinitetalk).
multi_shot: optional, 2 to 4 shots for ONE clip with cuts in it (LTX-2.5): the same characters, light and voices
  across the cuts. prompt then says what stays the same (who is in it and what they wear, the place, the look), and
  each shot is a sentence or two that starts with its framing ("Close-up of ...", "Wide shot of ..."), names the
  characters the same way every time, and says what is heard. Keep a spoken line inside one shot. The clip is about
  3 s per shot unless duration_seconds is given; the prompt is used as written (not rewritten).
variations: 1-4 (default 1; more only when asked). About 3-7 minutes per 5 s clip at 720p (plus model loading the first time).
quality_level: best | standard | fast (default: the console's setting). Best image to video (one clip, up to 10 s)
  runs LTX-2.5 DFR when its files are installed: three passes (half size, x2 detail, x2 frames), 48 fps, one take,
  about 12-15 minutes per 5 s at 720p; otherwise best renders two takes and keeps the one the judge prefers.
  Best text to video (5.59) runs DFR too. At the best level the kept clip is then checked frame by frame and one
  faulty stretch (a melting face or hand, a morphing object) is rendered again with Retake when the judge prefers it.
  Standard and fast render one take.
"""+LIBRARY_NOTE+"\nseed, name: optional.\n\n"+MEDIA_NOTE+"\n\n"+REMOTE_NOTE


# 5.64.0: several shots in one clip. LTX-2.5 cuts inside one generation when the prompt says so, and holds the
# characters, the light and the voices across the cuts (read at the source 2026-12-23: the model card and Lightricks'
# prompting guide; it is a way of prompting, not a mode, a node or a file). The guide's rules: one chronological
# paragraph of prose, each cut named in words, framing and light restated at each shot, recurring characters named the
# same way every time, the sound said at every cut, a spoken line kept inside one shot, 2 to 4 shots; shot lists and
# numbered beats do worse. The guide's own prompt enhancer asks for "a single continuous take", so the rewriter is off.
MULTISHOT_CUTS = (" The view cuts hard to a new shot. ", " A hard cut follows. ", " The view cuts one last time. ")
MULTISHOT_SECONDS = 3.3


def multishot_prompt(prompt: str, shots: list) -> str:
    """One paragraph for LTX-2.5: what stays the same (prompt), then each shot in order with the cut said in words."""
    if not isinstance(shots, (list, tuple)) or not 2 <= len(shots) <= 4:
        raise ValueError("multi_shot takes 2 to 4 shots, each a sentence or two")
    done = lambda t: t if t[-1:] in ".!?\"'" else t + "."          # noqa: E731
    clean = [done(_check_text(f"multi_shot[{i}]", s, 900).strip()) for i, s in enumerate(shots)]
    text = done(prompt.strip()) + " " + clean[0]
    for i, shot in enumerate(clean[1:]):
        text += (MULTISHOT_CUTS[-1] if i == len(clean) - 2 and len(clean) > 2 else MULTISHOT_CUTS[min(i, 1)]) + shot
    return text


@mcp.tool(description=DOC_GENERATE_VIDEO)
def generate_video(
    prompt: str,
    library: str,
    image: Optional[str] = None,
    audio: Optional[str] = None,
    audio_start_seconds: float = 0.0,
    duration_seconds: float = 5.0,
    resolution: Literal["720p", "720p_vertical", "square", "480p", "480p_vertical"] = "720p",
    fps: int = 24,
    enhance_prompt: Optional[bool] = None,
    negative_prompt: Optional[str] = None,
    variations: int = 1,
    seed: Optional[int] = None,
    name: Optional[str] = None,
    engine: Literal["auto", "ltx2.5", "ltx2.3", "infinitetalk", "longcat"] = "auto",
    quality_level: Optional[Literal["best", "standard", "fast"]] = None,
    multi_shot: Optional[list[str]] = None,
) -> str:
    prompt = _check_text("prompt", prompt, 4000)
    if multi_shot:
        if audio or engine in ("longcat", "infinitetalk", "ltx2.3"):
            raise ValueError("multi_shot is for LTX-2.5 clips (text or image to video), not lip-sync or the talking engines")
        prompt = _check_text("prompt", multishot_prompt(prompt, multi_shot), 6000)
        if duration_seconds == 5.0:                      # left at its default: room for every shot
            duration_seconds = min(float(LTX_MAX_SECONDS), round(MULTISHOT_SECONDS * len(multi_shot), 1))
        enhance_prompt = False
    if engine == "longcat":
        if engines29 is None:
            raise ValueError("LongCat is not available in this build")
        return engines29.longcat_submit(prompt, library, image, audio, audio_start_seconds,
                                        duration_seconds if duration_seconds != 5.0 else None, resolution, seed, name)
    if engine == "infinitetalk":
        return _infinitetalk_submit(prompt, library, image, audio, audio_start_seconds,
                                    duration_seconds if duration_seconds != 5.0 else None, resolution,
                                    seed, name)
    duration = round(_check_range("duration_seconds", duration_seconds, 2.0, LONG_MAX_SECONDS), 2)
    long = duration > LTX_MAX_SECONDS
    if long and audio:
        raise ValueError(f"lip-sync clips (image + audio) are 2-{LTX_MAX_SECONDS:g} s. For a longer performance use "
                         "create_music_video (a song) or create_presenter_video (speech).")
    if engine not in ("auto", "ltx2.5", "ltx2.3"):
        raise ValueError("engine must be auto, ltx2.5 or ltx2.3")
    if engine == "ltx2.5" and audio:
        raise ValueError("lip-sync (image + audio) runs on LTX-2.3 only; leave engine on auto")
    if engine == "ltx2.5" and not ltx25_installed():
        raise ValueError(f"LTX-2.5 isn't set up on this server (workflow {LTX25_FILE} missing); use auto or ltx2.3")
    if resolution not in VIDEO_SIZES:
        raise ValueError(f"resolution must be one of: {', '.join(VIDEO_SIZES)}")
    if int(fps) not in (24, 25):
        raise ValueError("fps must be 24 or 25")
    if audio and not image:
        raise ValueError("audio needs an image too (the person who sings/speaks). Make one with generate_image first.")
    inputs = {}
    if image:
        inputs["image"] = _media(image, "image", "image")
    if audio:
        inputs["audio"] = _media(audio, "audio", "audio")
        alen = _probe(inputs["audio"]).get("duration") or 0
        start = _check_range("audio_start_seconds", audio_start_seconds, 0, max(0.0, alen - 0.5))
    mode = "ia2v" if audio else ("i2v" if image else "t2v")
    params = {"mode": mode, "prompt": prompt, "duration": duration, "resolution": resolution, "fps": int(fps),
              "enhance": _llm_ready() if enhance_prompt is None else bool(enhance_prompt),
              "negative": _check_text("negative_prompt", negative_prompt or "", 1000, required=False) or None,
              "seed": _seed(seed), "inputs": inputs}
    if audio:
        params.update(audio_start=round(start, 3), pad_audio=True, restore_audio=True)
    params["engine"] = video_engine(dict(params, engine=engine))
    params.update(quality_level=quality_for(quality_level), quality_asked=quality_level)
    family = "LTX-2.5" if params["engine"] == "ltx2.5" else "LTX-2.3"
    label = {"t2v": f"{family} text to video", "i2v": f"{family} image to video", "ia2v": "LTX-2.3 image+audio to video"}[mode]
    eta = "about 3-6 minutes per clip at 720p (longer for the first clip after other models)"
    if multi_shot:
        params["multi_shots"] = len(multi_shot)  # no DFR: its frame-doubling pass would blend across the cuts
        label += f", {len(multi_shot)} shots"
        if params["engine"] != "ltx2.5":
            raise ValueError("multi_shot needs LTX-2.5, which isn't set up on this server")
    elif engines29 is not None and engines29.dfr_wanted(params, params["quality_level"], long):
        params["dfr"] = True                     # 5.58: best-level image to video on the three-pass DFR graph
        label = f"LTX-2.5 DFR {'image' if mode == 'i2v' else 'text'} to video (3 passes, 48 fps)"
        eta = engines29.dfr_eta(params)
    job = dict(tool="generate_video", workflow="ltx", kind="video", library=_check_library(library),
               name=slug(name or prompt, "video"), params=params, model_label=label)
    if long:
        return long_submit(job, duration, variations)
    return submit(**job, variations=variations, eta=eta)


IT_MAX_SECONDS = 600


def _infinitetalk_submit(prompt, library, image, audio, audio_start_seconds, duration_seconds, resolution, seed,
                         name) -> str:
    """generate_video engine="infinitetalk": a performance of any length (up to IT_MAX_SECONDS) from one picture and
    an audio track, rendered in 81-frame windows that continue from each other (engines26.run_it_long)."""
    if engines26 is None:
        raise ValueError("InfiniteTalk is not available in this build")
    if not (image and audio):
        raise ValueError('engine="infinitetalk" needs an image (the performer) and audio (the song or speech)')
    resolution = {"720p": "480p", "720p_vertical": "480p_vertical"}.get(resolution, resolution)   # it renders at 480p
    if resolution not in engines26.IT_SIZES or resolution in engines26.IT_DUB_SIZES:
        raise ValueError("InfiniteTalk renders at 480p: resolution must be one of 480p, 480p_vertical, square")
    inputs = {"image": _media(image, "image", "image"), "audio": _media(audio, "audio", "audio")}
    alen = float(_probe(inputs["audio"]).get("duration") or 0)
    start = round(_check_range("audio_start_seconds", audio_start_seconds, 0, max(0.0, alen - 1.0)), 3)
    most = min(IT_MAX_SECONDS, max(2.0, alen - start))
    if duration_seconds is None:                            # 5.61: the whole speech (the default 5 s cut it short)
        duration_seconds = most
    try:
        if most < float(duration_seconds) <= most + 0.1:     # rounding overshoot at the audio's end (5.46.4)
            duration_seconds = most
    except (TypeError, ValueError):
        pass
    duration = round(_check_range("duration_seconds", duration_seconds, 2.0, most), 2)
    duration = min(duration, math.floor(most * 100) / 100)
    params = {"prompt": prompt, "duration": duration, "audio_start": start, "resolution": resolution,
              "seed": _seed(seed), "inputs": inputs}
    lo, hi = max(2, round(duration * 1.5)), max(3, round(duration * 2.2))   # 5.61.1: measured ~1.8 min per second
    return submit(tool="generate_video", workflow="it_long", kind="video", library=_check_library(library),
                  name=slug(name or prompt, "performance"), params=params,
                  model_label="InfiniteTalk (Wan 2.1 14B, 480p)",
                  eta=f"about {lo}-{hi} minutes (roughly 1.5-2 minutes of rendering per second of video)")


@mcp.tool(description="""Make a video smoother by generating in-between frames (FILM frame interpolation).
video: one video reference. multiplier: 2 (default, e.g. 24 -> 48 fps) to 4. Length and sound stay the same.
"""+LIBRARY_NOTE+"\nname: optional.\n\n"+MEDIA_NOTE+"\n\n"+REMOTE_NOTE)
def interpolate_video(video: str, library: str, multiplier: int = 2, name: Optional[str] = None) -> str:
    local = _media(video, "video", "video")
    if not 2 <= int(multiplier) <= 4:
        raise ValueError("multiplier must be 2, 3 or 4")
    params = {"inputs": {"video": local}, "multiplier": int(multiplier), "seed": 0}
    return submit(tool="interpolate_video", workflow="film", kind="video", library=_check_library(library),
                  name=slug(name or Path(local).stem + f"_x{multiplier}fps", "smooth"), params=params,
                  model_label="FILM", eta="about 1-3 minutes")


@mcp.tool(description="""Put music, a sound effect or a voice track onto a video (ffmpeg, no GPU).
video, audio: one reference each (e.g. job_ids from generate_video and generate_music/generate_sfx).
mode: "mix" (default) layers the audio over the video's own sound; "replace" swaps the soundtrack.
at_seconds: where in the video the audio starts (default 0). audio_start_seconds: skip into the audio file.
volume: 0-2 for the added audio (default 1). original_volume: 0-2 for the video's own sound when mixing (default 1).
loop: repeat the audio until the video ends. fade_out_seconds: fade the end (default 0).
Call it several times to layer several sounds. The video keeps its length.
"""+LIBRARY_NOTE+"\nname: optional.\n\n"+MEDIA_NOTE+"\n\n"+REMOTE_NOTE)
def add_audio_to_video(
    video: str,
    audio: str,
    library: str,
    mode: Literal["mix", "replace"] = "mix",
    at_seconds: float = 0.0,
    audio_start_seconds: float = 0.0,
    volume: float = 1.0,
    original_volume: float = 1.0,
    loop: bool = False,
    fade_out_seconds: float = 0.0,
    name: Optional[str] = None,
) -> str:
    v = _media(video, "video", "video")
    a = _media(audio, "audio", "audio")
    params = {"inputs": {"video": v, "audio": a}, "mode": mode,
              "at_seconds": _check_range("at_seconds", at_seconds, 0, 3600),
              "audio_start": _check_range("audio_start_seconds", audio_start_seconds, 0, 3600),
              "volume": _check_range("volume", volume, 0, 2), "original_volume": _check_range("original_volume", original_volume, 0, 2),
              "loop": bool(loop), "fade_out": _check_range("fade_out_seconds", fade_out_seconds, 0, 30), "seed": 0}
    return submit(tool="add_audio_to_video", workflow="add_audio", kind="video", library=_check_library(library),
                  name=slug(name or Path(v).stem + "_sound", "video"), params=params, model_label="ffmpeg",
                  eta="a few seconds")


@mcp.tool(description="""Join video clips into one longer video (ffmpeg, no GPU) - for long-form video made of
short generated clips. clips: 2-60 video references in playing order.
transition: "cut" (default) or "crossfade" (transition_seconds, default 0.5).
resolution: optional output size ("720p", "720p_vertical", "square", "480p", "480p_vertical"); default = first clip.
audio: optional soundtrack (music job_id etc.) laid over the result; keep_clip_audio: keep the clips' own sound
  (default true; mixed under the soundtrack). audio_volume 0-2, audio_start_seconds: skip into the soundtrack.
"""+LIBRARY_NOTE+"\nname: optional.\n\n"+MEDIA_NOTE+"\n\n"+REMOTE_NOTE)
def stitch_videos(
    clips: list[str],
    library: str,
    transition: Literal["cut", "crossfade"] = "cut",
    transition_seconds: float = 0.5,
    resolution: Optional[Literal["720p", "720p_vertical", "square", "480p", "480p_vertical"]] = None,
    audio: Optional[str] = None,
    keep_clip_audio: bool = True,
    audio_volume: float = 1.0,
    audio_start_seconds: float = 0.0,
    name: Optional[str] = None,
) -> str:
    if not 2 <= len(clips or []) <= 60:
        raise ValueError("clips must hold 2 to 60 video references")
    inputs: dict = {"clips": [_media(c, "video", f"clips[{i}]") for i, c in enumerate(clips)]}
    if transition == "crossfade":                    # catch a too-short clip now, not after queueing
        t2 = 2 * float(_check_range("transition_seconds", transition_seconds, 0.1, 3))
        short = [i + 1 for i, c in enumerate(inputs["clips"]) if 0 < (_probe(c).get("duration") or 0) <= t2]
        if short:
            raise ValueError(f"clip(s) {', '.join(map(str, short))} are {t2:g} s or shorter, too short for a "
                             f"{t2 / 2:g} s crossfade: use transition=\"cut\" or a shorter transition_seconds. "
                             "Nothing was queued.")
    if audio:
        inputs["audio"] = _media(audio, "audio", "audio")
    params = {"inputs": inputs, "transition": transition,
              "transition_seconds": _check_range("transition_seconds", transition_seconds, 0.1, 3),
              "resolution": resolution, "keep_clip_audio": bool(keep_clip_audio),
              "audio_volume": _check_range("audio_volume", audio_volume, 0, 2),
              "audio_start": _check_range("audio_start_seconds", audio_start_seconds, 0, 3600), "seed": 0}
    return submit(tool="stitch_videos", workflow="stitch", kind="video", library=_check_library(library),
                  name=slug(name or "stitched", "stitched"), params=params, model_label="ffmpeg",
                  eta="about 10-60 seconds per minute of video")


# ---------------------------------------------------------------- music video

DOC_MUSIC_VIDEO = """Make a complete music video for a song, with a lead singer who looks like the person in a photo.

The pipeline: 1) a keyframe per shot (FLUX 3 Klein; the singer's face comes from singer_image), 2) a video clip per
shot (LTX-2.3: "performance" shots lip-sync the singer to that part of the song, "broll" shots animate the scene),
3) every shot is cut to its exact length and the song is laid over the whole video. A 2-minute video takes roughly
1.5-3 hours. media_check_job shows progress. It resumes where it stopped if the server restarts.

song: an audio reference, usually the job_id of generate_music (make the song first, with lyrics, e.g. library
  "personal"). The video is as long as the shots (normally the whole song).
singer_image: a clear, front-facing photo of the person (upload at the upload page), or a generated image.
shots: the shot list YOU plan from the song's lyrics/structure. Each shot is an object:
  {"start": 0.0, "end": 7.5, "type": "performance" | "broll", "scene": "...", "motion": "...", "use_singer": true}
  - shots must be in order, back to back (each start = previous end), first start 0, 1-10 s each. Cut on the beat
    (one bar at 120 BPM = 2 s), change shot every 4-8 s, ~60-70% performance shots.
  - scene: what the frame looks like (place, outfit, lighting, shot size), e.g. "singing into a vintage microphone
    on a smoky neon-lit stage, close-up, teal and magenta light".
  - motion: what happens / camera move, e.g. "slow push-in while he sings the chorus with eyes closed".
  - use_singer: put the singer in this shot (default true for performance, false for broll).
  Leave shots empty to let the server cut the song into ~8 s shots from `concept` (less tailored).
concept: overall look/story used for automatic shots (and as a hint), e.g. "rainy cyberpunk city at night".
broll_concept: what the automatic b-roll shots show, when it differs from the singer's shots (default: concept).
vocals: the song's vocal track on its own, when you have it (e.g. generate_parody_song's vocal_only_flac); it drives
  the lip-sync instead of splitting the mix.
  Automatic shots follow the singing: lip-sync where the voice sings, b-roll and the singer listening (lips closed)
  over intros, solos and outros.
style: a style phrase added to every prompt, e.g. "35mm film look, shallow depth of field, moody color grade".
resolution: "720p" (default), "720p_vertical", "square", "480p", "480p_vertical" (480p renders about twice as fast).
fps: 24 (default) or 25.
library: "personal" (default) or "game" (e.g. a trailer).
seed, name: optional.

"""+MEDIA_NOTE+"\n\n"+REMOTE_NOTE


def _auto_shots(duration: float, concept: str) -> list[dict]:
    n = max(1, math.ceil(duration / 8.0))
    length = duration / n
    sizes = ["medium shot", "close-up", "wide shot", "medium close-up", "low-angle shot"]
    shots, t = [], 0.0
    for i in range(n):
        end = duration if i == n - 1 else round(t + length, 2)
        perf = i % 3 != 2
        scene = (f"singing passionately, {sizes[i % len(sizes)]}, {concept}" if perf
                 else f"{concept}, cinematic establishing shot, atmospheric details, no people")
        shots.append({"start": round(t, 2), "end": end, "type": "performance" if perf else "broll", "scene": scene,
                      "motion": None, "use_singer": perf})
        t = end
    return shots


def _vocal_activity(vocals: Path, step: float = 0.1, threshold_db: float = -32.0) -> Optional[list]:
    """5.51: True per `step` s where a split vocal track has a voice (louder than threshold_db below its loudest
    window, and above -55 dBFS); short gaps (breaths, under 0.6 s) count as singing. None when it can't be read or
    has no voice at all."""
    import numpy as _np
    res = subprocess.run(["ffmpeg", "-v", "error", "-i", str(vocals), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, timeout=300)
    a = _np.frombuffer(res.stdout or b"", _np.float32)
    w = int(16000 * step)
    n = len(a) // w
    if n < 5:
        return None
    db = 20 * _np.log10(_np.sqrt((a[: n * w].reshape(n, w).astype(_np.float64) ** 2).mean(axis=1)) + 1e-9)
    if db.max() < -50:
        return None
    on = (db > db.max() + threshold_db) & (db > -55)
    gap = int(round(0.6 / step))
    out = on.tolist()
    i = 0
    while i < n:                                   # fill breaths between sung phrases
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            if 0 < i and j < n and j - i <= gap:
                for k in range(i, j):
                    out[k] = True
            i = j
        else:
            i += 1
    return out


def _sung_share(active: list, start: float, end: float, step: float = 0.1) -> float:
    a, b = int(start / step), max(int(start / step) + 1, int(end / step))
    part = active[a:b]
    return sum(part) / len(part) if part else 0.0


def _runs(active: list, total: float, step: float = 0.1, min_len: float = 2.0) -> list[tuple]:
    """[(start, end, sung)] stretches of singing and instrumental; a stretch under min_len joins the one before."""
    runs: list[list] = []
    for i, v in enumerate(active):
        t = round(i * step, 2)
        if runs and runs[-1][2] == v:
            runs[-1][1] = round(t + step, 2)
        else:
            runs.append([t, round(t + step, 2), v])
    if runs:
        runs[-1][1] = round(total, 2)
    merged: list[list] = []
    for r in runs:
        if merged and (r[1] - r[0] < min_len or merged[-1][1] - merged[-1][0] < min_len):
            merged[-1][1] = r[1]
            # the joined stretch is "sung" when most of it is
            merged[-1][2] = _sung_share(active, merged[-1][0], merged[-1][1], step) >= 0.5
        elif merged and merged[-1][2] == r[2]:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    return [tuple(r) for r in merged]


def _vocal_shots(total: float, concept: str, active: list, broll: Optional[str] = None) -> list[dict]:
    """5.51: automatic shots that follow the singing. Sung stretches get performance shots (lip-synced; a long one
    gets an occasional b-roll cut), instrumental stretches (intros, solos, outros) get b-roll that acts out the
    concept and shots of the singer listening, lips closed, so the singer never mouths words over a part with no
    voice. The parody sweep's song sang only its last
    5 s; both 7.75 s shots were lip-sync, and the singer mouthed along to the ukulele intro."""
    sizes = ["medium shot", "close-up", "medium close-up", "wide shot", "low-angle shot"]
    shots: list[dict] = []
    k = 0
    for start, end, sung in _runs(active, total):
        n = max(1, math.ceil((end - start) / 8.0))
        length = (end - start) / n
        t = start
        for i in range(n):
            e = round(end if i == n - 1 else t + length, 2)
            perf = sung and not (n >= 3 and i % 3 == 2)
            listen = not sung and i % 2 == 1          # instrumental: b-roll, then the singer listening, in turn
            shot = {"start": round(t, 2), "end": e, "motion": None}
            if perf:
                shot.update(type="performance", use_singer=True,
                            scene=f"singing passionately, {sizes[k % len(sizes)]}, {concept}")
            elif listen:
                shot.update(type="performance", use_singer=True, quiet=True,
                            scene=f"listening to the music with lips closed, smiling, {sizes[k % len(sizes)]}, "
                                  f"{concept}")
            elif sung:
                shot.update(type="broll", use_singer=False,
                            scene=f"{broll or concept}, cinematic establishing shot, atmospheric details, no people")
            else:
                shot.update(type="broll", use_singer=False,
                            scene=f"{broll or concept}, cinematic scene that acts out the song, atmospheric details, "
                                  "no people")
            shots.append(shot)
            k += 1
            t = e
    return shots


QUIET_MOTION = ("The person listens to the music with lips gently closed, not singing, swaying softly to the beat, "
                "natural blinks")


def _check_shots(shots: list, song_len: float) -> list[dict]:
    if not isinstance(shots, list) or not 1 <= len(shots) <= 100:
        raise ValueError("shots must be a list of 1-100 shot objects")
    clean, t = [], 0.0
    for i, s in enumerate(shots):
        if not isinstance(s, dict):
            raise ValueError(f"shot {i + 1} must be an object with start, end, type, scene")
        try:
            start, end = float(s["start"]), float(s["end"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"shot {i + 1} needs numeric start and end (seconds)")
        if abs(start - t) > 0.05:
            raise ValueError(f"shot {i + 1} starts at {start:g} s but the previous shot ends at {t:g} s; shots must be back to back from 0")
        if not 1.0 <= end - start <= LTX_MAX_SECONDS:
            raise ValueError(f"shot {i + 1} is {end - start:.2f} s long; each shot must be 1-{LTX_MAX_SECONDS:g} s")
        typ = s.get("type", "performance")
        if typ not in ("performance", "broll"):
            raise ValueError(f'shot {i + 1}: type must be "performance" or "broll"')
        scene = _check_text(f"shot {i + 1} scene", s.get("scene", ""), 1200)
        use_singer = s.get("use_singer")
        use_singer = (typ == "performance") if use_singer is None else bool(use_singer)
        if typ == "performance" and not use_singer:
            raise ValueError(f"shot {i + 1}: performance shots need the singer (use_singer true)")
        clean.append({"start": round(t, 3), "end": round(end, 3), "type": typ, "scene": scene,
                      "motion": _check_text(f"shot {i + 1} motion", s.get("motion") or "", 1200, required=False) or None,
                      "use_singer": use_singer})
        t = end
    if t > song_len + 0.5:
        raise ValueError(f"the shots run to {t:g} s but the song is only {song_len:g} s long")
    return clean


def _mv_estimate(shots: list[dict], resolution: str) -> str:
    factor = 0.5 if resolution.startswith("480p") else 1.0
    secs = sum(45 + (60 + 30 * (s["end"] - s["start"])) * factor for s in shots) + 120
    return f"roughly {secs / 3600:.1f} hours" if secs > 5400 else f"roughly {secs / 60:.0f} minutes"


@mcp.tool(description=DOC_MUSIC_VIDEO)
def create_music_video(
    song: str,
    singer_image: str,
    shots: Optional[list[dict]] = None,
    concept: Optional[str] = None,
    style: Optional[str] = None,
    resolution: Literal["720p", "720p_vertical", "square", "480p", "480p_vertical"] = "720p",
    fps: int = 24,
    library: str = "personal",
    seed: Optional[int] = None,
    name: Optional[str] = None,
    broll_concept: Optional[str] = None,
    vocals: Optional[str] = None,
) -> str:
    song_path = _media(song, "audio", "song")
    vocals_path = _media(vocals, "audio", "vocals") if vocals else None
    singer_path = _media(singer_image, "image", "singer_image")
    song_len = _probe(song_path).get("duration") or 0
    if not 5 <= song_len <= 600:
        raise ValueError(f"the song must be 5-600 s long (got {song_len:g} s)")
    if resolution not in VIDEO_SIZES:
        raise ValueError(f"resolution must be one of: {', '.join(VIDEO_SIZES)}")
    if int(fps) not in (24, 25):
        raise ValueError("fps must be 24 or 25")
    if shots:
        plan = _check_shots(shots, song_len)
    else:
        concept_text = _check_text("concept", concept or "", 500, required=False)
        if not concept_text:
            raise ValueError("give either a shot list (shots) or a concept for automatic shots")
        plan = _auto_shots(round(song_len, 2), concept_text)
    params = {"inputs": {"song": song_path, "singer": singer_path, **({"vocals": vocals_path} if vocals_path else {})},
              "shots": plan, "enhance": _llm_ready(),
              "auto_plan": not shots,
              "broll_concept": _check_text("broll_concept", broll_concept or "", 500, required=False) or None,
              "style": _check_text("style", style or "", 500, required=False) or None,
              "concept": concept, "resolution": resolution, "fps": int(fps), "seed": _seed(seed)}
    perf = sum(1 for s in plan if s["type"] == "performance")
    jid = _enqueue(tool="create_music_video", workflow="music_video", kind="video", library=_check_library(library),
                   name=slug(name or concept or "music_video", "music_video"), params=params,
                   model_label="FLUX 3 Klein + LTX-2.3/2.5 + ffmpeg")
    return (f"job_id: {jid}  (queue position {_position(jid)})\nSTATUS: queued\n"
            f"Plan: {len(plan)} shots ({perf} performance, {len(plan) - perf} b-roll), {plan[-1]['end']:g} s, "
            f"{resolution} at {fps} fps. Estimated time: {_mv_estimate(plan, resolution)}.\n"
            "Tell the user the job_id and the estimate and STOP. media_check_job shows progress; call it once when the user asks.")



# ---------------------------------------------------------------- voice tools

VOICE_NOTE = ("Voices: engine 'voxcpm' (VoxCPM2, 30 languages), 'breeze' (Breeze TTS 2, English/Chinese), 'ming' "
              "(Ming-3.0: cloning, voice design, emotion) or 'drama' (Fish Audio Drama 3: the most expressive; slower than "
              "real time); every engine works in every library. "
              "Registered voices belong to one library; "
              "game lines can only use game voices. Only register voices for the game that you own or designed.")


def _is_media_ref(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{12}(#\d+|#[A-Za-z][\w-]*)?", value) or value.startswith(("upload:", "http://", "https://", "/files/", "data:")))


def _resolve_voice(voice: str, library: str, engine: str, reference_text: Optional[str], label: str) -> dict:
    """A registered voice name, or any audio reference for one-off cloning -> {voice_key, path, transcript}."""
    rec = _load_voice(library, voice)
    if rec:
        out = {"voice_key": f"voice_{rec['key']}", "path": rec["audio"], "transcript": reference_text or rec.get("transcript")}
    elif _is_media_ref(voice):
        path = _media(voice, "audio", label)
        out = {"voice_key": f"voice_{slug(Path(path).stem, 'ref')}", "path": path, "transcript": reference_text}
    else:
        other = next((lib for lib in library_names() if lib != library and _load_voice(lib, voice)), None)
        if other:
            raise ValueError(f"{label}: voice '{voice}' is registered in the {other} library, not {library}. "
                             "Each library keeps its own voices; register it in this library too if that is allowed.")
        known = sorted(p.stem for p in (VOICE_DIR / library).glob("*.json"))
        raise ValueError(f"{label}: no voice named '{voice}' in the {library} library"
                         + (f" (registered: {', '.join(known)})" if known else " (none registered yet; use register_voice)"))
    if engine == "breeze" and not out["transcript"]:
        raise ValueError(f"{label}: Breeze cloning needs the exact transcript of the reference clip. Register the voice "
                         "with register_voice (it transcribes automatically) or pass reference_text.")
    if engine == "drama" and not out["transcript"]:
        # Drama 3 prompts with the whole clip and Qwen3-ASR transcribes it: a long one-off clip costs VRAM and time,
        # and the pack's own loader stops at 20 s. Use the first DRAMA_REF_SECONDS (5.45.3).
        try:
            dur = float(_probe(out["path"]).get("duration") or 0)
        except Exception:  # noqa: BLE001
            dur = 0.0
        if dur > DRAMA_REF_SECONDS + 1:
            cut = UPLOAD_DIR / f"{Path(out['path']).stem}_first{int(DRAMA_REF_SECONDS)}s.wav"
            if not cut.is_file():
                _ffmpeg_ok("-i", out["path"], "-t", f"{DRAMA_REF_SECONDS:g}", "-af", "afade=t=out:st="
                           f"{DRAMA_REF_SECONDS - 0.3:g}:d=0.3", str(cut), what="trimming the reference clip")
            out = dict(out, path=str(cut))
    return out


DRAMA_REF_SECONDS = float(os.environ.get("DRAMA_REF_SECONDS", "20"))


def _check_engine(engine: str, library: str) -> None:
    if engine not in SPEECH_ENGINES:
        raise ValueError("engine must be one of " + ", ".join(f'"{e}"' for e in SPEECH_ENGINES))
    if engine in ("ming", "drama") and engines27 is None:
        raise ValueError(f'engine "{engine}" is not available in this build (engines27.py not loaded)')
    if engine == "breeze" and is_commercial(library) and COMMERCIAL_LIMITS:
        raise ValueError(f"Breeze TTS 2 is licensed for non-commercial use only, so it can't be used in the commercial "
                         f"'{library}' library. Use engine 'voxcpm', or a personal library.")


SPEECH_ENGINES = ("voxcpm", "breeze", "ming", "drama")
SPEECH_LABELS = {"voxcpm": "VoxCPM2", "breeze": "Breeze TTS 2", "ming": "Ming-3.0 TTS", "drama": "Fish Audio Drama 3"}


def _speech_common(engine: str, quality: str, cfg: float) -> dict:
    if quality not in VOX_QUALITY:
        raise ValueError('quality must be "standard" or "high"')
    return {"engine": engine, "quality": quality, "cfg": round(_check_range("cfg", cfg, 1.0, 5.0), 2),
            "asr": asr_engine()}             # 5.49: the words check (Qwen3-ASR) when installed


DOC_SPEECH = """Speak one line of text: game dialogue, narration, character barks, announcer lines, personal voice-overs.

text: what to say (max 2000 chars). Punctuation drives the delivery. VoxCPM: a leading "(style)" in the text also
  works, e.g. "(whispering, scared) Did you hear that?". Breeze: inline vocal events (laugh) (sigh) (cough)
  (clears throat).
voice: a registered voice name (see list_voices / register_voice) or any audio reference to clone for this one line.
voice_description: design a NEW voice from words instead, e.g. "an old grumpy badger, deep gravelly voice, slow".
  A designed voice changes a little every time; to keep a character consistent, make one good line, then
  register_voice it from that job_id and use voice=... afterwards.
style: delivery for this line, e.g. "angry, shouting", "slightly faster, cheerful tone", "whispering".
engine: "voxcpm" (default; fast, 30 languages), "breeze" (very natural English, needs a transcript for cloning),
  "ming" (Ming-3.0: top open voice cloning, voice design, emotion and free-form direction, inline [Laughter] [Sigh];
  quality "high" uses its 7.9B MoE model) or "drama" (Fish Audio Drama 3: the most expressive open voice, free-form
  stage directions like [sighs], [whispers] or <whisper>...</whisper> anywhere in the text; slower than real time,
  best for hero lines). With "ming"/"drama" and no voice or description, the model picks a voice.
reference_text: transcript of a one-off reference clip (improves cloning).
quality: "standard" or "high" (VoxCPM: 10 / 25 steps; Ming: the 0.5B / the 7.9B MoE model). cfg: 1-5 (default 2; higher = follows the
  description more, less natural).
variations: 1-4 takes with different seeds (default 1; more only when the user asks for takes).
Game copies are trimmed and loudness-normalised to -18 LUFS (OGG + MP3); the FLAC is the untouched master.
"""+LIBRARY_NOTE+"\n"+VOICE_NOTE+"\nseed, name: optional.\n\n"+MEDIA_NOTE+"\n\n"+REMOTE_NOTE


@mcp.tool(description=DOC_SPEECH)
def generate_speech(
    text: str,
    library: str,
    voice: Optional[str] = None,
    voice_description: Optional[str] = None,
    style: Optional[str] = None,
    engine: Literal["voxcpm", "breeze", "ming", "drama"] = "voxcpm",
    reference_text: Optional[str] = None,
    quality: Literal["standard", "high"] = "standard",
    cfg: float = 2.0,
    variations: int = 1,
    seed: Optional[int] = None,
    name: Optional[str] = None,
    quality_level: Optional[Literal["best", "standard", "fast"]] = None,
) -> str:
    library = _check_library(library)
    _check_engine(engine, library)
    line = {"text": _check_text("text", text, 2000),
            "description": _check_text("voice_description", voice_description or "", 500, required=False) or None,
            "style": _check_text("style", style or "", 300, required=False) or None}
    inputs = {}
    if voice:
        v = _resolve_voice(voice.strip(), library, engine, reference_text, "voice")
        line.update(voice_key=v["voice_key"], transcript=v["transcript"])
        inputs[v["voice_key"]] = v["path"]
    elif engine == "breeze" and not line["description"]:
        raise ValueError("Breeze needs either a voice to clone or a voice_description to design one")
    params = dict(_speech_common(engine, quality, cfg), lines=[line], seed=_seed(seed), inputs=inputs)
    label = SPEECH_LABELS.get(engine, engine)
    params.update(quality_level=quality_for(quality_level), quality_asked=quality_level)   # 5.60
    return submit(tool="generate_speech", workflow="speech", kind="speech", library=library,
                  name=slug(name or text, "speech"), params=params, model_label=label, variations=variations,
                  eta=("about 3-10 minutes (Drama 3 loads its 36 GB of experts first and speaks slower than real time)"
                       if engine == "drama" else
                       "about 10-40 seconds (the first voice job after other models loads the voice model)"))


def _parse_script(script) -> list[dict]:
    if isinstance(script, list):
        turns = [{"speaker": str(t.get("speaker", "")).strip(), "text": str(t.get("text", "")).strip()} for t in script]
    else:
        text = str(script or "").strip()
        if text.startswith("["):
            try:
                return _parse_script(json.loads(text))
            except json.JSONDecodeError:
                pass
        turns = []
        for raw in text.splitlines():
            raw = raw.strip()
            if not raw:
                continue
            m = re.match(r"^\[?([^\]:]{1,40})\]?\s*:\s*(.+)$", raw)
            if m:
                turns.append({"speaker": m.group(1).strip(), "text": m.group(2).strip()})
            elif turns:
                turns[-1]["text"] += " " + raw
            else:
                raise ValueError("the script must use one 'Name: line' per line (or a JSON list of {speaker, text})")
    turns = [t for t in turns if t["text"]]
    if not 1 <= len(turns) <= 60:
        raise ValueError("the script must have 1-60 lines")
    return turns


DOC_DIALOGUE = """Voice a whole scene: several characters, one consistent voice each, every line saved separately for
the game PLUS the full scene as one file with natural pauses.

script: one "Name: line" per line (lines without a name continue the previous speaker), or a JSON list of
  {"speaker": ..., "text": ...}. Max 60 lines. Per-line delivery: start the line with "(style)" for VoxCPM, e.g.
  "Baroness: (icy, slow) One star. Dreadful service."; Breeze uses inline (laugh) (sigh) events.
cast: who sounds like what, keyed by the names in the script. Each value is either a string (a registered voice
  name / audio reference, or else a voice description) or an object {"voice": ..., "description": ..., "style": ...}.
  Example: {"Baroness": "Baroness", "Piñata": {"description": "squeaky excitable little creature, fast"}}
pause_seconds: silence between lines in the scene file (default 0.35).
engine, quality, cfg: as in generate_speech.
"""+LIBRARY_NOTE+"\n"+VOICE_NOTE+"\nseed, name: optional.\n\n"+MEDIA_NOTE+"\n\n"+REMOTE_NOTE


@mcp.tool(description=DOC_DIALOGUE)
def generate_dialogue(
    script: str,
    cast: dict,
    library: str,
    engine: Literal["voxcpm", "breeze", "ming", "drama"] = "voxcpm",
    pause_seconds: float = 0.35,
    quality: Literal["standard", "high"] = "standard",
    cfg: float = 2.0,
    seed: Optional[int] = None,
    name: Optional[str] = None,
    quality_level: Optional[Literal["best", "standard", "fast"]] = None,
) -> str:
    library = _check_library(library)
    _check_engine(engine, library)
    turns = _parse_script(script)
    if not isinstance(cast, dict) or not cast:
        raise ValueError("cast must map every speaker name to a voice or a description")
    by_name = {str(k).strip().lower(): v for k, v in cast.items()}
    missing = sorted({t["speaker"] for t in turns if t["speaker"].lower() not in by_name})
    if missing:
        raise ValueError(f"no cast entry for: {', '.join(missing)}")
    if len({t['speaker'].lower() for t in turns}) > 12:
        raise ValueError("at most 12 different speakers per scene")
    inputs, voices, lines = {}, {}, []
    for t in turns:
        key = t["speaker"].lower()
        if key not in voices:
            spec = by_name[key]
            if isinstance(spec, str):
                spec = {"voice": spec} if (_load_voice(library, spec) or _is_media_ref(spec)) else {"description": spec}
            if not isinstance(spec, dict):
                raise ValueError(f"cast entry for {t['speaker']} must be a string or an object")
            v = {"description": _check_text(f"{t['speaker']} description", spec.get("description") or "", 500, required=False) or None,
                 "style": _check_text(f"{t['speaker']} style", spec.get("style") or "", 300, required=False) or None}
            if spec.get("voice"):
                r = _resolve_voice(str(spec["voice"]).strip(), library, engine, spec.get("reference_text"), f"cast[{t['speaker']}]")
                v.update(voice_key=r["voice_key"], transcript=r["transcript"])
                inputs[r["voice_key"]] = r["path"]
            elif engine == "breeze" and not v["description"]:
                raise ValueError(f"cast[{t['speaker']}]: Breeze needs a voice or a description")
            voices[key] = v
        lines.append(dict(voices[key], speaker=t["speaker"], text=_check_text("line", t["text"], 2000)))
    params = dict(_speech_common(engine, quality, cfg), lines=lines, seed=_seed(seed), inputs=inputs,
                  pause=_check_range("pause_seconds", pause_seconds, 0.0, 3.0))
    label = SPEECH_LABELS.get(engine, engine) + " dialogue"
    params.update(quality_level=quality_for(quality_level), quality_asked=quality_level)   # 5.60
    jid = _enqueue(tool="generate_dialogue", workflow="speech", kind="speech", library=library,
                   name=slug(name or "scene", "scene"), params=params, model_label=label)
    return (f"job_id: {jid}  (queue position {_position(jid)})\nSTATUS: queued\n"
            f"{len(lines)} lines, {len(voices)} voices. Usually takes about 5-15 seconds per line. "
            "Tell the user the job_id and STOP; call media_check_job once when the user asks.")


@mcp.tool(description="""Save a voice under a name so later lines can use voice="<name>" and every line of a character
sounds the same. audio: a clean 3-30 s clip of one person speaking (an upload:, a URL, or the job_id of a good
generate_speech take - the usual way to lock in a designed game voice). transcript: exact words of the clip; if
omitted it is transcribed automatically with Whisper (a short job). description: optional note about the voice.
replace: overwrite an existing voice with the same name.
"""+LIBRARY_NOTE+"\n"+VOICE_NOTE+"\n\n"+MEDIA_NOTE)
def register_voice(
    name: str,
    audio: str,
    library: str,
    transcript: Optional[str] = None,
    description: Optional[str] = None,
    replace: bool = False,
) -> str:
    library = _check_library(library)
    name = _check_text("name", name, 40)
    key = slug(name, "voice")
    if _load_voice(library, name) and not replace:
        raise ValueError(f"a voice named '{name}' already exists in the {library} library (pass replace=true to overwrite)")
    src_job = _get(audio.split("#")[0]) if re.fullmatch(r"[0-9a-f]{12}(#\d+|#[A-Za-z][\w-]*)?", audio.strip()) else None
    if src_job and src_job["library"] != library:
        raise ValueError(f"that job is in the {src_job['library']} library; voices can't move between libraries")
    local = _media(audio, "audio", "audio")
    if not transcript and src_job and src_job.get("tool") == "generate_speech":
        transcript = re.sub(r"^\s*\([^)]*\)\s*", "", src_job["params"]["lines"][0]["text"])   # the words it was asked to say
    dur = _probe(local).get("duration") or 0
    if not 1.5 <= dur <= 45:
        raise ValueError(f"the clip is {dur:g} s long; use a clean 3-30 s clip")
    folder = VOICE_DIR / library
    folder.mkdir(parents=True, exist_ok=True)
    wav = folder / f"{key}.wav"
    _ffmpeg_ok("-i", local, "-ac", "1", "-ar", "48000", str(wav), what="voice clip conversion")
    rec = {"name": name, "key": key, "library": library, "audio": str(wav), "seconds": round(dur, 2),
           "transcript": _check_text("transcript", transcript or "", 2000, required=False) or None,
           "description": description, "status": "ready" if transcript else "transcribing", "created": now(),
           "source": audio[:200]}
    _save_voice(rec)
    if rec["transcript"]:
        return f"Voice '{name}' saved in the {library} library ({dur:.1f} s clip). Use voice=\"{name}\"."
    asr = asr_engine()
    jid = _enqueue(tool="register_voice", workflow="transcribe", kind="transcribe", library=library, name=key,
                   params={"inputs": {"audio": str(wav)}, "voice_name": name, "seed": 0, "asr": asr},
                   model_label=ASR_LABELS[asr])
    return (f"Voice '{name}' saved in the {library} library. It can be used with engine 'voxcpm' right away; "
            f"the transcript (needed for 'breeze' and for best cloning) is being made by job {jid}.")


@mcp.tool()
def list_voices(library: Optional[str] = None) -> str:
    """List registered voices (name, library, clip length, transcript status) and saved characters."""
    out = []
    for lib in ([_check_library(library)] if library else [n for n in library_names() if not _hidden(n)]):
        for path in sorted((VOICE_DIR / lib).glob("*.json")):
            try:
                r = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            tr = "transcript ok" if r.get("transcript") else "transcribing"
            out.append(f"{r['name']:<20} {lib:<8} {r.get('seconds', '?')} s  {tr}  {r.get('description') or ''}".rstrip())
    chars = []
    st = sys.modules.get("story")
    if st and st.S:
        for c in st.list_characters(library):
            if _hidden(c.get("library")):
                continue
            chars.append(f"{c['name']:<20} {c['library']:<8} {'picture' if c.get('image') else 'no picture'}"
                         f"{', voice ' + c['voice'] if c.get('voice') else ''}  {(c.get('description') or '')[:80]}".rstrip())
    text = "\n".join(out) or "No voices registered yet. Use register_voice."
    if chars:
        text += "\n\nSaved characters (use their names in create_comic, create_short_film, create_presenter_video):\n" + "\n".join(chars)
    return text



# genre words that pull LeVo 2 (this build) to a male singer whatever the gender word says (5.45.7, measured: every
# "female ... country" take came out male, "female ... pop" female); timbre words "dark"/"alto" did the same
LEVO_MALE_PULL = {"country": "pop", "americana": "pop", "bluegrass": "folk pop", "honky-tonk": "pop",
                  "dark": "warm", "alto": "warm", "deep": "warm", "smoky": "warm"}


def levo_style(style: str) -> tuple[str, str]:
    """A female request with words that make this LeVo build sing male: swap them, keep the sound with instruments."""
    words = [w.strip() for w in style.split(",") if w.strip()]
    low = [w.lower() for w in words]
    if not any(re.search(r"\bfemale\b|\bwoman\b|\bgirl\b", w) for w in low):
        return style, ""
    out, swapped = [], []
    for w, lw in zip(words, low):
        hit = next((k for k in LEVO_MALE_PULL if re.search(rf"\b{re.escape(k)}\b", lw)), None)
        if hit:
            swapped.append(w)
            rep = re.sub(rf"(?i)\b{re.escape(hit)}\b", LEVO_MALE_PULL[hit], w)
            if rep.lower() not in [o.lower() for o in out]:
                out.append(rep)
        else:
            out.append(w)
    if not swapped:
        return style, ""
    if any(k in " ".join(low) for k in ("country", "honky", "americana", "bluegrass")):
        out += [x for x in ("fiddle", "steel guitar", "banjo") if x not in " ".join(low)]
    return ", ".join(dict.fromkeys(out)), ("style: " + ", ".join(swapped) + " made LeVo 2 sing with a man's voice even "
                                           "with \"female\"; changed to " + ", ".join(dict.fromkeys(out)))


DOC_SONG_PERSONAL = """Write-and-sing songs with LeVo 2 (Tencent SongGeneration 2): strong vocals and full arrangements,
up to 4.5 minutes. Every library works (the LeVo 2 weights are research/education licensed; the server's
COMMERCIAL_LIMITS is off by default, as everything here is private). Library defaults to personal.

lyrics: the words, with section tags on their own lines: [Intro], [Verse], [Pre-Chorus], [Chorus], [Bridge],
  [Instrumental]/[Solo]/[Break], [Outro]. Short lines, one sung phrase per line. (LeVo's own format
  "[verse] line. line. ; [chorus] line." is also accepted.) Keep it under ~1500 characters.
style: comma-separated keywords, NOT sentences: gender (male/female), timbre (warm, bright, dark, soft, magnetic),
  genre (pop, rock, R&B, jazz, folk, electronic, country, hip-hop, blues), emotion (sad, energetic, romantic,
  melancholic, inspirational), instruments (piano, acoustic guitar, synthesizer, drums, strings).
  Example: "female, warm, pop, romantic, piano, acoustic guitar".
bpm: optional tempo (added as "the bpm is N").
duration_seconds: 30-270 (default 150). Give the lyrics room: about 3-4 s per sung line plus intro/outro.
model: "large" (default, best; Q8_0) or "medium" (a little faster).
steps / cfg: renderer settings (default 50 / 1.5).
Takes about 3.5 minutes per minute of song (measured on the 4060 Ti). The result can be the song for create_music_video.
seed, name: optional.

"""+REMOTE_NOTE


@mcp.tool(description=DOC_SONG_PERSONAL)
def generate_song_personal(
    lyrics: str,
    style: str,
    duration_seconds: float = 150,
    bpm: Optional[int] = None,
    model: Literal["large", "medium"] = "large",
    steps: int = 50,
    cfg: float = 1.5,
    seed: Optional[int] = None,
    name: Optional[str] = None,
    library: str = "personal",
) -> str:
    if not LEVO_URL:
        raise ValueError("the LeVo 2 service is not set up on this server (LEVO_URL is empty)")
    levo_lyrics = _levo_lyrics(_check_text("lyrics", lyrics, 4000))
    if len(levo_lyrics) > 2500:
        raise ValueError("the lyrics are too long for LeVo 2 (keep them under ~1500 characters)")
    style = _check_text("style", style, 300)
    style, style_note = levo_style(style)
    if bpm is not None:
        if not 40 <= int(bpm) <= 220:
            raise ValueError("bpm must be between 40 and 220")
        style = f"{style}, the bpm is {int(bpm)}"
    params = {"lyrics": lyrics, "levo_lyrics": levo_lyrics, "prompt": style, "notes": [style_note] if style_note else [],
              "duration": round(_check_range("duration_seconds", duration_seconds, 30, 270), 1),
              "model": model, "steps": int(_check_range("steps", steps, 10, 100)),
              "cfg": round(_check_range("cfg", cfg, 0.5, 5.0), 2), "seed": _seed(seed)}
    jid = _enqueue(tool="generate_song_personal", workflow="levo", kind="music",
                   library=_check_library(library or "personal", personal_only=True),
                   name=slug(name or style, "song"), params=params, model_label=f"LeVo 2 {model}")
    return (f"job_id: {jid}  (queue position {_position(jid)})\nSTATUS: queued\n"
            + (style_note + "\n" if style_note else "") +
            f"LeVo 2 {model}, {params['duration']:g} s. Takes about {max(2, round(params['duration'] / 60 * 3.5 + 0.5))} minutes "
            "(measured: 60 s of song in 3.5 min on the 4060 Ti). Tell the user the job_id and STOP; "
            "call media_check_job once when the user asks.")


# ---------------------------------------------------------------- songs: stems, analysis, parody / cover (SoulX-Singer)

SINGER_NOTE = ("SoulX-Singer runs in its own container and shares the 4060 Ti; the first job downloads about 12.5 GB of "
               "models. Results are for the personal library: a song you upload keeps its own copyright.")


def _singer_check() -> None:
    if not SINGER_URL:
        raise ValueError("the singer service is not set up on this server (SINGER_URL is empty)")


PARODY_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|[\u4e00-\u9fff]")   # same word pattern as singer/parody_map.py


def _parse_parody_lines(text: str, count: int) -> dict[int, str]:
    """'12: new words' lines (any order), or one new line per sung line in order. '=' keeps a line, '-' mutes it."""
    raw = [ln.rstrip() for ln in text.strip("\n").splitlines()]
    numbered = [re.match(r"^\s*#?(\d{1,4})\s*[:.)\]]\s?(.*)$", ln) for ln in raw if ln.strip()]
    out: dict[int, str] = {}
    if numbered and all(numbered):
        for m in numbered:
            n = int(m[1])
            if not 1 <= n <= count:
                raise ValueError(f"line {n} does not exist (the song has {count} sung lines)")
            out[n] = m[2].strip() or "="
    else:
        lines = [ln.strip() for ln in raw if ln.strip()]     # blank lines between verses are layout, not sung lines
        if len(lines) > count:
            raise ValueError(f"{len(lines)} lyric lines given, but the song has only {count} sung lines; "
                             "number them ('12: new words') or merge some")
        for i, ln in enumerate(lines, 1):
            out[i] = ln
    for n, text in out.items():
        if text not in ("=", "-") and not PARODY_WORD_RE.search(text.replace("’", "'")):
            raise ValueError(f"line {n} has no singable words ({text!r}); write numbers and symbols as words, "
                             "or use '=' to keep the original line / '-' to mute it")
    return out


@mcp.tool()
def separate_stems(song: str, library: str = "personal", name: Optional[str] = None) -> str:
    """Split a song into its lead vocal and the instrumental (karaoke track), with Mel-Band RoFormer
    (lead-vocal karaoke model + de-reverb). Backing vocals stay in the instrumental.

    song: the audio (an upload:, a job_id, a URL).
    library: "personal" (default). Use "game" only for music you own (e.g. a generate_music result).
    Gives: instrumental (flac + mp3), lead vocal with its reverb (flac + mp3) and the dry lead vocal (flac).
    """
    _singer_check()
    path = _media(song, "audio", "song")
    length = _probe(path).get("duration") or 0
    if not 5 <= length <= 900:
        raise ValueError(f"the song must be 5-900 s long (got {length:g} s)")
    params = {"singer_kind": "separate", "inputs": {"song": path}, "duration": length}
    jid = _enqueue(tool="separate_stems", workflow="singer", kind="stems", library=_check_library(library),
                   name=slug(name or Path(path).stem, "stems"), params=params, model_label="Mel-Band RoFormer")
    return (f"job_id: {jid}  (queue position {_position(jid)})\nSTATUS: queued\nAbout {max(1, round(length / 60))} minute(s). "
            f"{SINGER_NOTE} Tell the user the job_id and STOP; call media_check_job once when the user asks.")


@mcp.tool()
def analyze_song(song: str, language: Literal["English", "Mandarin", "Cantonese"] = "English",
                 lyrics: Optional[str] = None, name: Optional[str] = None) -> str:
    """Step 1 of a parody or cover: take a song apart so it can be re-sung with new words or a new voice.

    Splits off the lead vocal and the instrumental, transcribes the words, finds every note of the melody and
    lists each sung line with its timing and syllable count, plus tempo and key. media_check_job then shows the
    numbered lines; write the new lyrics line by line with the SAME syllable count (+-1) so they fit the melody.
    Works best with one clear lead singer in English; rap, duets, heavy effects and live recordings are harder.

    song: the original song (an upload:, a job_id, a URL); 10 s to 10 minutes.
    lyrics: optional, the song's real words if known. They don't replace what is heard (the lines come from the
      notes and the recognised words), but the result then says how many of the real words were recognised, so an
      unclear vocal is caught before writing new words. A song made with generate_music brings its own lyrics.
    Results go to the personal library. Then use generate_parody_song with this job_id.
    """
    _singer_check()
    path = _media(song, "audio", "song")
    length = _probe(path).get("duration") or 0
    if not 10 <= length <= 600:
        raise ValueError(f"the song must be 10-600 s long (got {length:g} s)")
    known = (lyrics or "").strip()
    m = JOB_ID_RE.search((song or "").lower())
    if not known and m:                              # a generate_music / song job carries the words it was asked to sing
        src = _get(m.group(1)) or {}
        known = str((src.get("params") or {}).get("lyrics") or "").strip()
    params = {"singer_kind": "analyze", "inputs": {"song": path}, "language": language, "duration": length}
    if known and "[instrumental]" not in known.lower():
        params["known_lyrics"] = known[:6000]
    jid = _enqueue(tool="analyze_song", workflow="singer", kind="song_analysis", library="personal",
                   name=slug(name or Path(path).stem, "song"), params=params, model_label="SoulX-Singer preprocess")
    return (f"job_id: {jid}  (queue position {_position(jid)})\nSTATUS: queued\nAbout {max(2, round(length / 60 * 1.5))} minutes "
            f"({SINGER_NOTE}) Tell the user the job_id and STOP; call media_check_job once when the user asks: it lists the "
            "sung lines to write new words for.")


@mcp.tool()
def generate_parody_song(
    analysis: str,
    voice: str,
    lyrics: Optional[str] = None,
    mode: Literal["parody", "cover"] = "parody",
    section_start_seconds: Optional[float] = None,
    section_end_seconds: Optional[float] = None,
    pitch_shift: Optional[int] = None,
    vocal_volume_db: float = 0.0,
    reverb: bool = True,
    steps: int = 32,
    cfg: float = 3.0,
    voice_language: Literal["English", "Mandarin", "Cantonese"] = "English",
    voice_has_music: bool = False,
    control: Literal["score", "smooth", "melody"] = "score",
    tune: float = 0.0,
    legato: bool = True,
    polish: bool = True,
    word_check: bool = True,
    retries: int = 2,
    method: Literal["auto", "direct", "two_stage"] = "auto",
    seed: Optional[int] = None,
    name: Optional[str] = None,
) -> str:
    """Step 2: re-sing an analysed song in another voice on the original melody and beat, over the original
    instrumental (SoulX-Singer, zero-shot voice cloning).

    analysis: job_id of analyze_song.
    voice: a voice registered in the personal library (register_voice), or an audio reference of the voice:
      5-30 s of one person; a clip of them SINGING gives the most convincing result.
    mode: "parody" (default) sings NEW words (lyrics) on the original notes; "cover" keeps the original words and
      converts the original vocal into the voice (no lyrics needed).
    lyrics (parody): one line per sung line of the analysis, either in order or numbered "12: new words" (any order,
      only the lines you change). "=" keeps a line's original words, "-" mutes it. Match each line's syllable count
      (+-1); longer lines are squeezed onto the same notes and sound rushed. Write numbers as words.
    section_start_seconds / section_end_seconds: render only part (a quick ~30 s test); empty = whole song.
    pitch_shift: semitones (e.g. -12 for a male voice singing a female song); empty = automatic.
    vocal_volume_db: -12..12 relative to the original singer's level. reverb: light room on the new vocal.
    steps / cfg: 8-64 / 1-6 (defaults 32 / 3).
    voice_language: language spoken/sung in the voice clip. voice_has_music: true if the clip has music under the voice
      (it is separated first).
    control (parody): "score" (default) = clear words on the original notes; "smooth" = same notes with natural
      glides and vibrato; "melody" = the original singer's exact pitch curve, but new words get garbled (tiny changes only).
    tune: 0-1 pitch correction after singing (0.3-0.6 natural, 1 = hard auto-tune).
    legato: close tiny gaps inside phrases. polish: de-ess, compress, warmer reverb.
    word_check: speech recognition checks each new line and re-sings unclear ones (up to retries extra takes, 0-4).
    method (parody): "auto" (default) sings in two stages when the voice clip is speech: first in the ORIGINAL
      singer's voice (sung, the song's own style), then the voice conversion model turns it into the clip's voice.
      A spoken clip sung directly sounds spoken. "direct" always sings straight in the clip's voice (best with a
      clip of the voice singing); "two_stage" always uses the two stages.
    Gives the full mix (flac/mp3/ogg) and the new vocal on its own. Results go to the personal library. The result can be the
    song for create_music_video.
    """
    _singer_check()
    an = _get(str(analysis).strip())
    if not an or an.get("tool") != "analyze_song":
        raise ValueError("analysis must be the job_id of an analyze_song job")
    if an["status"] != "done":
        raise ValueError(f"that analysis is {an['status']}; wait until it is done")
    lines_info = (an.get("analysis") or {}).get("lines") or []
    if not lines_info:
        raise ValueError("that analysis found no sung lines, so there is nothing to re-sing")
    heard0 = (an.get("analysis") or {}).get("words_heard")
    if heard0 is not None and heard0 < 0.3:
        # 5.51.1: the sweep's parody re-sang this analysis' guesses ("Morning like treating down me lying left") and
        # sounded like gibberish; its new line didn't fit either, because the line splits were wrong too
        raise ValueError(f"that analysis heard only {heard0:.0%} of the song's real words, so its sung lines (where "
                         "each line starts, how many notes it has, and the words kept from the original) are guesses: "
                         "a parody or cover made from it re-sings gibberish. Analyse a song with clearer singing "
                         "(generate_music with quality \"high\", another seed, or a studio recording) and use that "
                         "analysis. Nothing was queued.")
    try:
        vpath = _resolve_voice(voice, "personal", "voxcpm", None, "voice")["path"]
    except ValueError as exc:
        raise ValueError(str(exc).replace("use register_voice", "use register_voice with library personal"))
    parsed: dict[int, str] = {}
    if mode == "parody":
        if not lyrics or not lyrics.strip():
            raise ValueError('parody needs lyrics (one line per sung line, or "12: new words"); use mode "cover" to keep the words')
        parsed = _parse_parody_lines(_check_text("lyrics", lyrics, 20000), len(lines_info))
        if not any(v not in ("=", "-") for v in parsed.values()):
            raise ValueError('no line has new words; use mode "cover" to re-sing the original words in the new voice')
    rng = None
    if section_start_seconds is not None or section_end_seconds is not None:
        total = (an.get("analysis") or {}).get("duration") or an["params"].get("duration") or 600
        a = _check_range("section_start_seconds", section_start_seconds or 0, 0, total)
        b = _check_range("section_end_seconds", section_end_seconds if section_end_seconds is not None else total, 0, total)
        if b - a < 3:
            raise ValueError("the section must be at least 3 s long")
        rng = [round(a, 2), round(b, 2)]
    if pitch_shift is not None:
        _check_range("pitch_shift", pitch_shift, -24, 24)
    params = {"singer_kind": "sing", "analysis": an["id"], "mode": mode, "lines": parsed, "range": rng,
              "inputs": {"voice": vpath}, "voice": voice, "pitch_shift": "auto" if pitch_shift is None else int(pitch_shift),
              "vocal_db": round(_check_range("vocal_volume_db", vocal_volume_db, -12, 12), 1), "reverb": bool(reverb),
              "steps": int(_check_range("steps", steps, 8, 64)), "cfg": round(_check_range("cfg", cfg, 1.0, 6.0), 2),
              "seed": _seed(seed), "language": (an.get("analysis") or {}).get("language", "English"),
              "voice_language": voice_language, "voice_has_music": bool(voice_has_music),
              "control": control, "word_check": bool(word_check), "retries": int(_check_range("retries", retries, 0, 4)),
              "tune": round(_check_range("tune", tune, 0, 1), 2), "legato": bool(legato), "polish": bool(polish),
              "method": method if mode == "parody" else "direct", "mix_version": 2}
    length = (rng[1] - rng[0]) if rng else ((an.get("analysis") or {}).get("duration") or 180)
    jid = _enqueue(tool="generate_parody_song", workflow="singer", kind="music", library="personal",
                   name=slug(name or f"{an['name']}_{mode}", "song"), params=params,
                   model_label=f"SoulX-Singer {'SVS' if mode == 'parody' else 'SVC'}")
    changed = sum(1 for v in parsed.values() if v not in ("=", "-"))
    what = f"{changed} of {len(lines_info)} lines with new words" if mode == "parody" else "original words, new voice"
    heard = (an.get("analysis") or {}).get("words_heard")
    if heard is not None and heard < 0.6:
        what += (f". Note: that analysis heard only {heard:.0%} of the song's real words, so its lines may not match "
                 "the singing")
    return (f"job_id: {jid}  (queue position {_position(jid)})\nSTATUS: queued\n{mode}: {what}"
            f"{f', section {rng[0]:g}-{rng[1]:g} s' if rng else ''}. Roughly {max(2, round(length / 60 * 2.5))} minutes "
            f"(estimate; first run downloads the models). {SINGER_NOTE} Tell the user the job_id and STOP; "
            "call media_check_job once when the user asks.")


# ---------------------------------------------------------------- job tools


def _file_gone(url) -> bool:
    """A job's file that this server made and that is no longer on disk (deleted on the Files page, or with
    its library). Anything that is not one of this server's /files/ links counts as still there."""
    try:
        path = _url_to_path(url) if isinstance(url, str) else None
        return path is not None and not path.is_file()
    except (OSError, ValueError):
        return False


def _describe(job: dict) -> str:
    lines = [f"job_id: {job['id']}", f"STATUS: {job['status']}", f"tool: {job['tool']} ({job['model']})",
             f"Media_Gen version: {job.get('version') or 'before 5.33.0 (not recorded)'}",
             f"library: {job.get('library')}" + (f", project: {job['project']}" if job.get("project") else "")]
    if job["status"] == "queued":
        lines.append(f"position in queue: {_position(job['id'])}")
    if job["status"] == "running" and job.get("started"):
        started = datetime.fromisoformat(job["started"])
        lines.append(f"running for {int((datetime.now(timezone.utc) - started).total_seconds())} s")
        if job.get("progress"):
            lines.append(f"progress: {job['progress']}"
                         + (f" ({job['step_progress']})" if job.get("step_progress") else ""))
    if job["status"] == "done":
        files = job.get("files", {})
        main = [k for k in ("ogg", "mp3", "flac", "png", "mp4", "glb") if k in files]
        order = main + [k for k in files if k not in main]
        # A job stays "done" after its files are deleted on the Files page. Its old links then answer
        # "not found", and a chat model handed them on as download links. Say what is gone instead.
        gone = [k for k in order if _file_gone(files[k])]
        kept = [k for k in order if k not in gone]
        if kept:
            lines.append("Files (URLs on the remote server; download with curl or open in a browser, do not read them). To "
                         f"use one as an input of another tool, pass {job['id']}#<name>, e.g. {job['id']}#{kept[0]}:")
            for k in kept:
                lines.append(f"  {k}: {files[k]}")
        if gone:
            lines.append(("Deleted from the library since this job ran (no link works any more): " if kept
                          else "FILES DELETED: every file of this job was deleted from the library since it ran: ")
                         + ", ".join(gone) + ".")
            if not kept or any(k in gone for k in main):
                lines.append("Tell the user the result is no longer on the server; run the tool again to make a new one.")
        lines.extend(job.get("notes") or [])          # tool-specific summary lines (studio tools)
        if job.get("comfy_restarts"):
            lines.append(f"ComfyUI went away {len(job['comfy_restarts'])} time(s) during this job (a crash or restart); "
                         "the job waited for it to come back and carried on.")
        if finisher is not None:
            lines.extend(finisher.describe_checks(job))
        if job["kind"] in AUDIO_KINDS:
            lv = job.get("levels") or {}
            if lv:
                lines.append(f"length: {lv.get('duration', '?')} s, seed: {job['params'].get('seed')}")
            lines.append("Use the .ogg or .mp3 in Roblox; the .flac is the lossless master." if job.get("library") == "game"
                         else "The .flac is the lossless master; the .mp3/.ogg are loudness-levelled copies.")
            if job.get("library") == "game" and (lv.get("duration") or 0) >= 420:
                lines.append("Roblox only takes audio under 7 minutes (and under 20 MB): cut or split this one before uploading.")
            rushed = [r["n"] for r in job.get("line_report") or []
                      if r.get("new_syllables") is not None and r["new_syllables"] - r.get("old_syllables", 0) >= 3]
            if rushed:
                lines.append(f"lines with 3+ extra syllables (may sound rushed; shorten them): {', '.join(map(str, rushed[:40]))}")
            bad = [f"{r['n']}: {r['error']}" for r in job.get("line_report") or [] if r.get("error")]
            if bad:
                lines.append("lines sung with their ORIGINAL words because the new words did not fit: " + "; ".join(bad[:10]))
            short = [f"{r['n']} ({', '.join(r['too_short'][:3])})" for r in job.get("line_report") or [] if r.get("too_short")]
            if short:
                lines.append("words on notes too short to be sung (probably missing; use shorter words there): " + "; ".join(short[:20]))
            checked = [r for r in job.get("line_report") or [] if r.get("clarity") is not None]
            if checked:
                unclear = [r for r in checked if r["clarity"] < 0.7]
                avg = sum(r["clarity"] for r in checked) / len(checked)
                retried = sum(1 for r in checked if (r.get("takes") or 1) > 1)
                lines.append(f"word check (speech recognition listening to the new vocal): {len(checked) - len(unclear)} of "
                             f"{len(checked)} new lines clear, average clarity {avg:.0%}"
                             + (f"; {retried} line(s) re-sung for a clearer take" if retried else ""))
                for r in unclear[:25]:
                    lines.append(f"  unclear line {r['n']} ({r['clarity']:.0%}): wanted \"{r.get('text', '')[:90]}\", heard \"{r.get('heard', '')[:90]}\"")
                if unclear:
                    lines.append("  Reword unclear lines with fewer, simpler, one-syllable-per-note words, or try another seed. "
                                 "The check hears even real singers imperfectly, so judge by ear too.")
            vc = job.get("voice_clip") or {}
            if vc.get("kind") == "speech" and job.get("params", {}).get("mode") == "parody":
                lines.append("The voice clip is SPEECH. SoulX-Singer copies a voice far more clearly from 10-30 s of that "
                             "person SINGING (anything, a cappella); register one with register_voice for better words.")
        elif job["kind"] == "image" and job.get("size"):
            lines.append(f"size: {job['size'][0]}x{job['size'][1]}, seed: {job['params'].get('seed')}")
        elif job["kind"] == "speech" and job.get("lines"):
            lines.append(f"{len(job['lines'])} line(s), {job.get('levels', {}).get('duration', '?')} s in total, seed {job['params'].get('seed')}")
            lines.append("Use the .ogg or .mp3 in Roblox; the .flac is the untouched master." if job.get("library") == "game"
                         else "The .flac is the untouched master; the .mp3/.ogg are levelled copies.")
        elif job["kind"] == "song_analysis" and job.get("analysis"):
            a = job["analysis"]
            lines.append(f"length {a.get('duration')} s, tempo ~{a.get('bpm', '?')} BPM, key {a.get('key', '?')}, "
                         f"{len(a.get('lines', []))} sung lines"
                         + (f", {a['words_heard']:.0%} of the real lyrics recognised" if a.get("words_heard") is not None else ""))
            if (a.get("checks") or {}).get("fast_lines"):
                lines.append(f"fast lines (hard to re-word): {', '.join(map(str, a['checks']['fast_lines'][:30]))}")
            lines.append("Sung lines (#, time, syllables, original words). New lyrics: same syllable count per line, "
                         "numbered '#: new words' or one per line in order; '=' keeps, '-' mutes:")
            for ln in a.get("lines", [])[:400]:
                m0, s0 = divmod(int(ln["start"]), 60)
                lines.append(f"  {ln['n']}: [{m0}:{s0:02d}] ({ln['syllables']} syl) {ln['text']}")
            lines.append(f"Next: generate_parody_song(analysis='{job['id']}', voice=..., lyrics=...).")
        elif job["kind"] == "transcribe" and job.get("transcript"):
            lines.append(f"transcript: {job['transcript'][:400]}")
        elif job["kind"] == "model3d":
            p3 = job.get("params") or {}
            bits = []
            if p3.get("game_faces"):
                bits.append(f"game version (.glb): about {p3['game_faces']} triangles"
                            + (f", {p3.get('texture_size')} px textures" if p3.get("texture") else ", untextured"))
            if job.get("depth_ratio") is not None:
                bits.append(f"depth {job['depth_ratio']:.0%} of its largest side")
            if bits:
                lines.append("; ".join(bits))
            if job.get("library") == "game":
                lines.append("For Roblox: import the .glb with Roblox Studio's 3D Importer (20,000 triangles per MeshPart; "
                             "PBR maps are used at up to 1024 px). The _detail.glb is for editing in Blender, not for the game.")
            if mesh_tools is not None:
                lines.append(f"Next (pass job_id '{job['id']}'): check_3d_model (Roblox and 3D-print checks), "
                             "preview_3d_model (turntable video), convert_3d_model (FBX, OBJ, STL)"
                             + (", rig_3d_model (adds a skeleton for animation), build_vehicle (a car: separate "
                                "wheels and a Roblox driving script)" if mesh_tools.RIG_URL else "")
                             + (", animate_3d_model (rigs and animates it from a motion prompt or a video; personal "
                                "libraries)" if animate3d is not None and animate3d.PUPPET_URL else "") + ".")
        elif job["kind"] == "print3d" and (job.get("print3d") or {}).get("size_mm"):
            lines.append("size: " + " x ".join(f"{x:g}" for x in job["print3d"]["size_mm"]) + " mm. To change it: edit_3d_print with "
                         f"model '{job['id']}' and what to change.")
        elif job.get("video"):
            v = job["video"]
            lines.append(f"video: {v.get('width')}x{v.get('height')}, {v.get('fps')} fps, {v.get('duration')} s, "
                         f"sound: {'yes' if v.get('has_audio') else 'no'}")
        if job.get("enhanced_prompt"):
            lines.append(f"enhanced prompt: {job['enhanced_prompt'][:400]}")
        if job.get("verdict"):
            names = ", ".join(dict.fromkeys(c["check"] for c in job.get("failed_checks") or []))
            lines.append(f"verdict: {job['verdict']}" + (f" (failed checks: {names})" if names else ""))
        if job.get("warning"):
            lines.append(f"WARNING: {job['warning']}")
        if job.get("kind") not in ("model3d", "model3d_check", "print3d") and (not files or any(not _file_gone(u) for u in files.values())):
            lines.append(f"To use this result in another tool, pass job_id '{job['id']}'.")   # model3d: its own Next line
    if job["status"] == "failed":
        lines.append(f"error: {job.get('error')}")
    return "\n".join(lines)


JOB_ID_RE = re.compile(r"\b([0-9a-f]{12})\b")


def _job_ref(job_id: Optional[str], allow_latest: bool) -> tuple[Optional[dict], str]:
    """A job from what a chat model passed: a bare id, 'job_id: <id>', a sentence containing it, or
    (when allowed) nothing / 'last' / 'latest' for the newest job."""
    raw = (job_id or "").strip()
    m = JOB_ID_RE.search(raw.lower())
    if m:
        job = _get(m.group(1))
        return (None if job and _hidden(job.get("library")) else job), m.group(1)
    if allow_latest and raw.lower() in ("", "last", "latest", "newest", "recent", "my last job", "null", "none"):
        with _lock:
            jobs = sorted(_jobs.values(), key=lambda j: (j["created"], j.get("seq", 0)), reverse=True)
        hide = set() if private_open() else private_names()
        jobs = [j for j in jobs if j.get("library") not in hide and not j.get("parent")]    # not a pipeline's own steps
        return (_get(jobs[0]["id"]) if jobs else None), "latest"
    job = _get(raw)
    return (None if job and _hidden(job.get("library")) else job), raw


_LAST_CHECK: dict = {}          # job_id -> (time of the last media_check_job, status, progress)
CHECK_REPEAT_S = 30            # a second check of an unchanged running job within this many seconds is a loop


@mcp.tool()
def media_check_job(job_id: str = "last", wait_seconds: int = 0) -> str:
    """Get the status and result of a media job (music, sound, speech, image, graphic, video, song, parody,
analysis, 3D model):
    queued / running (with progress) / done (with download links) / failed (with the reason).
    Use it when the user asks whether a job is done, to check on it, or to see the result.
    job_id: the 12-character id a generate tool returned; "last" (default) checks the newest job.
    Call it ONCE per user request and report what it says; never call it in a loop. If the job is still queued or
    running, tell the user and stop.
    The download links point at the GPU server: give them to the user as they are (agents with a shell can download
    them with curl), unless the reply says the files are already shown to the user. Never try to read, view or play
    the files yourself. A file that was deleted from the library is listed as deleted, without a link.
    wait_seconds: 0-45 (default 0). With a number, the server waits up to that long for the job to finish before it
    answers (one call instead of several): use it when a job should be about done."""
    job, ref = _job_ref(job_id, allow_latest=True)
    if not job:
        if ref != "latest" and not JOB_ID_RE.search((job_id or "").lower()):
            return (f"'{job_id}' is not a job id from this server (a job id is 12 letters and digits a generate tool "
                    "returned). Call media_list_jobs to find it; never make one up.")
        return (f"No job with id {ref}. Call media_list_jobs to see the job ids." if ref != "latest"
                else "No jobs yet.")
    wait = max(0, min(int(wait_seconds or 0), 45))      # under the ~60 s chat client timeout, with room to answer
    if wait and job["status"] in ("queued", "running"):
        end = time.time() + wait
        while time.time() < end:
            time.sleep(2)
            job = _get(job["id"]) or job
            if job["status"] not in ("queued", "running"):
                break
    text = _describe(job)
    now = time.time()
    prev = _LAST_CHECK.get(job["id"])
    state = (job["status"], job.get("progress"))
    _LAST_CHECK[job["id"]] = (now, *state)
    if len(_LAST_CHECK) > 500:
        for k in sorted(_LAST_CHECK, key=lambda k: _LAST_CHECK[k][0])[:250]:
            _LAST_CHECK.pop(k, None)
    if job["status"] in ("queued", "running") and prev and now - prev[0] < CHECK_REPEAT_S and prev[1:] == state:
        later = datetime.now(timezone.utc) + timedelta(minutes=5)
        text = (f"STOP: this job was checked {int(now - prev[0])} s ago and nothing has changed. Tell the user it is "
                f"still {job['status']} and end your turn; check again in about 5 minutes (after "
                f"{later.strftime('%H:%M')} UTC) or when the user asks.\n" + text)
    return text


@mcp.tool()
def media_list_jobs(limit: int = 10, before: Optional[str] = None) -> str:
    """List the most recent media jobs, newest first: job_id, status, tool, library, name and time.
    Use it to find the job_id the user means ("my last song", "that image") or to see what is queued or running.
    limit: 1-50 (default 10). before: a job_id or an ISO time; lists the jobs older than it (to page back past the
    newest 50). Older jobs can also be found by name or words with search_library."""
    hide = set() if private_open() else private_names()
    with _lock:
        alljobs = sorted((j for j in _jobs.values() if j.get("library") not in hide and not j.get("parent")),
                         key=lambda j: j["created"], reverse=True)
        cut = None
        if before:
            ref = _jobs.get(str(before).strip().lower())
            cut = ref["created"] if ref else str(before).strip()
            alljobs = [j for j in alljobs if j["created"] < cut]
        n = max(1, min(int(limit or 10), 50))
        jobs, more = alljobs[:n], len(alljobs) > n
    if not jobs:
        return "No jobs yet." if not before else f"No jobs older than {before}."
    out = "\n".join(f"{j['id']}  {j['status']:<9} {j['tool']:<18} {j.get('library', ''):<8} {j['name']}  ({j['created']}"
                    + (f", Media_Gen {j['version']}" if j.get("version") else "") + ")"
                    for j in jobs)
    if more:
        out += (f"\n(more, older jobs: media_list_jobs(before=\"{jobs[-1]['id']}\"), or search_library by name or "
                "words)")
    return out


@mcp.tool()
def media_cancel_job(job_id: str) -> str:
    """Cancel a queued or running media job so the GPU moves on to the next one. Files of finished jobs are kept.
    job_id: the 12-character id of the job (media_list_jobs shows them)."""
    job, ref = _job_ref(job_id, allow_latest=False)
    if not job:
        return f"No job with id {ref}. Call media_list_jobs to see the job ids."
    job_id = job["id"]
    if job["status"] not in ("queued", "running"):
        return f"Job {job_id} is already {job['status']}."
    if job.get("phase") == "finish":
        return f"Job {job_id} has finished rendering; only its brand kit and quality checks are still running."
    with _lock:                                 # every step under it, at any depth: a 3D rebuild is a job with
        by_parent: dict = {}                    # steps of its own, linked by "parent" (5.38.2)
        for j_ in _jobs.values():
            if j_.get("parent"):
                by_parent.setdefault(j_["parent"], []).append(j_["id"])
    targets, seen_, todo = [job], {job_id}, list(job.get("children") or []) + by_parent.get(job_id, [])
    while todo:
        c = _get(todo.pop())
        if not c or c["id"] in seen_:
            continue
        seen_.add(c["id"])
        todo += list(c.get("children") or []) + by_parent.get(c["id"], [])
        if c["status"] in ("queued", "running"):
            targets.append(c)
    for t in targets:                           # a pipeline job takes its running step with it
        _update(t["id"], status="cancelled", finished=now())   # a job that finished meanwhile stays done (_update)
        if t.get("prompt_id"):
            try:
                with httpx.Client(base_url=COMFY_URL, timeout=15) as c:
                    # interrupts it if running, dequeues it if pending; a no-op if already finished
                    c.post(f"/api/jobs/{t['prompt_id']}/cancel")
            except Exception as exc:  # noqa: BLE001
                log.warning("cancel of %s on ComfyUI failed: %s", t["id"], exc)
    return f"Job {job_id} cancelled."

# ---------------------------------------------------------------- plain HTTP routes


PRIVATE_FILE_GATE: dict = {"fn": None}      # set by the console: may this request read a private library's files?
HOST_GATE: dict = {"fn": None}              # set by the console: is this Host header one of this server's names?


def _host_refused(request: Request) -> bool:
    """5.63.0: /files and /upload had no Host check, so the console's guard against DNS rebinding (a hostile page that
    points its own name at this server) did not cover them. When ALLOWED_HOSTS is a list they now answer only on
    those names, the console's names (UI_HOSTS, PUBLIC_BASE_URL) and plain IP addresses. With ALLOWED_HOSTS unset
    or '*' nothing changes: chat clients fetch file links on whatever name they reach the server by."""
    gate = HOST_GATE.get("fn")
    if gate is None or os.environ.get("ALLOWED_HOSTS", "*").strip() in ("", "*", "off"):
        return False
    return not gate(request.headers.get("host", ""))

# The types of the files this server makes. A slim container has no /etc/mime.types, so .ogg, .flac and
# others were sent as application/octet-stream: a browser then downloads the file instead of playing it,
# and a chat program that shows media by its type shows nothing.
for _ext, _type in {".ogg": "audio/ogg", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".wav": "audio/wav",
                    ".m4a": "audio/mp4", ".opus": "audio/ogg", ".mp4": "video/mp4", ".m4v": "video/mp4",
                    ".mov": "video/quicktime", ".webm": "video/webm", ".png": "image/png", ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif", ".srt": "application/x-subrip",
                    ".vtt": "text/vtt", ".json": "application/json", ".txt": "text/plain",
                    ".glb": "model/gltf-binary", ".fbx": "application/octet-stream", ".obj": "model/obj",
                    ".stl": "model/stl", ".zip": "application/zip", ".lua": "text/plain"}.items():
    mimetypes.add_type(_type, _ext)


_INLINE_SAFE = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".avif", ".mp4", ".webm", ".mov", ".m4v", ".mkv",
                ".mp3", ".ogg", ".oga", ".opus", ".wav", ".flac", ".m4a", ".aac", ".glb", ".gltf", ".fbx", ".obj",
                ".srt", ".vtt", ".txt", ".json", ".csv", ".pdf", ".zip", ".blend", ".usdz", ".stl", ".ply"}


def safe_file_headers(path: Path, extra: Optional[dict] = None) -> dict:
    """Headers for serving a stored file from this server's own origin (5.45.2): never let the browser sniff a type,
    and anything that could run script here (HTML, SVG, XML and unknown types) is sandboxed and offered as a
    download, so an uploaded page can't act with the console's session."""
    h = {"X-Content-Type-Options": "nosniff", **(extra or {})}
    ext = path.suffix.lower()
    if ext not in _INLINE_SAFE:
        h["Content-Security-Policy"] = "sandbox; default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'"
        if ext != ".svg":                       # an SVG may still be shown, but sandboxed (no script)
            h["Content-Disposition"] = f'attachment; filename="{path.name}"'
    return h


@mcp.custom_route("/files/{path:path}", methods=["GET", "HEAD"])
async def files(request: Request):
    if _host_refused(request):
        return PlainTextResponse("unknown host name; add it to ALLOWED_HOSTS or UI_HOSTS", status_code=403)
    target = _url_to_path("/files/" + request.path_params["path"])
    if not target or not target.is_file():
        return PlainTextResponse("not found", status_code=404)
    if is_private(_path_library(target)):
        gate = PRIVATE_FILE_GATE.get("fn")
        if not private_chat() and (gate is None or not gate(request)):    # chat access: links work like any library's
            return PlainTextResponse("not found", status_code=404)
        return FileResponse(target, headers=safe_file_headers(target, {"Cache-Control": "private, no-store"}))
    return FileResponse(target, headers=safe_file_headers(target))


UPLOAD_PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>media-gen upload</title><style>
body{{font-family:system-ui,sans-serif;max-width:640px;margin:40px auto;padding:0 16px;background:#16161a;color:#e8e8ea}}
h1{{font-size:20px}} .box{{border:2px dashed #555;border-radius:10px;padding:28px;text-align:center}}
button{{margin-top:14px;padding:8px 18px;border-radius:6px;border:0;background:#e07a2f;color:#fff;font-size:15px}}
code{{background:#2a2a30;padding:3px 6px;border-radius:4px;user-select:all}} li{{margin:6px 0}} small{{color:#999}}
</style></head><body><h1>Upload pictures, video, audio or 3D files</h1>
<form class="box" method="post" enctype="multipart/form-data"><input type="file" name="file" multiple required><br>
<button type="submit">Upload files</button></form>
<form class="box" style="margin-top:12px" method="post" enctype="multipart/form-data">A whole folder (its sub-folders too;
the folder names stay in each file's name, other files are skipped):<br><input type="file" name="file" webkitdirectory
multiple required><br><button type="submit">Upload folder</button></form>{result}
<p><small>Give the <code>upload:...</code> reference to your chat assistant, e.g. "use upload:1a2b3c4d_me.jpg as the
singer". The same file always gets the same reference, and chat assistants can find uploads by name (search_library).
Files stay on the server (not in the game or personal library).</small></p></body></html>"""


def _upload_kind(name: str, content_type: str) -> Optional[str]:
    ext = Path(name).suffix.lower()
    for kind, exts in MEDIA_EXT.items():
        if ext in exts or (content_type or "").startswith(kind + "/"):
            return kind
    return None


UPLOAD_MAX_FILES = int(os.environ.get("UPLOAD_MAX_FILES", "200"))
UPLOAD_MAX_TOTAL_MB = int(os.environ.get("UPLOAD_MAX_TOTAL_MB", "4096"))


def _cross_site(request: Request) -> bool:
    """A browser POST from another site (its Origin header names another host): refused, so a web page can't plant
    files here. Tools and scripts send no Origin and are not affected."""
    origin = request.headers.get("origin")
    if not origin or origin == "null":
        return bool(origin)
    from urllib.parse import urlsplit
    host = (urlsplit(origin).netloc or "").lower()
    me = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip().lower()
    allowed = {me} | {h.strip().lower() for h in os.environ.get("ALLOWED_HOSTS", "").split(",") if h.strip()}
    return host not in allowed


@mcp.custom_route("/upload", methods=["GET", "POST"])
async def upload(request: Request):
    wants_html = "text/html" in request.headers.get("accept", "")
    if _host_refused(request):
        return JSONResponse({"uploads": [], "errors": ["unknown host name; add it to ALLOWED_HOSTS or UI_HOSTS"]},
                            status_code=403)
    if request.method == "GET":
        return HTMLResponse(UPLOAD_PAGE.format(result=""))
    if _cross_site(request):
        return JSONResponse({"uploads": [], "errors": ["uploads from other web sites are refused"]}, status_code=403)
    refs, errors = [], []
    if request.headers.get("content-type", "").startswith("application/json"):
        return await _upload_json(request)
    if int(request.headers.get("content-length") or 0) > UPLOAD_MAX_TOTAL_MB * 1024 * 1024:
        return JSONResponse({"uploads": [], "errors": [f"request larger than {UPLOAD_MAX_TOTAL_MB} MB"]}, status_code=413)
    try:
        form = await request.form(max_files=UPLOAD_MAX_FILES, max_part_size=MAX_UPLOAD_MB * 1024 * 1024)
    except TypeError:  # older Starlette without max_part_size
        form = await request.form()
    skipped = 0
    items = [i for i in form.getlist("file") if hasattr(i, "read")]
    for item in items:
        kind = _upload_kind(item.filename or "", item.content_type or "")
        if not kind:
            if len(items) > 3 and "/" in (item.filename or ""):      # a folder: notes and the like are skipped
                skipped += 1
            else:
                errors.append(f"{item.filename}: not an image, video, audio, 3D model or document file")
            continue
        size = getattr(item, "size", None)
        if size is not None and size > MAX_UPLOAD_MB * 1024 * 1024:        # checked before the file is read into memory
            errors.append(f"{item.filename}: larger than {MAX_UPLOAD_MB} MB")
            continue
        try:
            blob = await item.read()
            path = await anyio.to_thread.run_sync(_store_upload, blob, kind, item.filename or kind,
                                                  item.content_type or "")
            refs.append({"ref": f"upload:{path.name}", "kind": kind, "file": item.filename})
        except ValueError as exc:
            errors.append(f"{item.filename}: {exc}")
    if skipped:
        errors.append(f"{skipped} file(s) in the folder skipped: not pictures, video, audio, 3D models or documents")
    if wants_html:
        items = "".join(f"<li>{html.escape(r['file'] or '')}: <code>{html.escape(r['ref'])}</code></li>" for r in refs)
        items += "".join(f"<li>{html.escape(e)}</li>" for e in errors)
        return HTMLResponse(UPLOAD_PAGE.format(result=f"<ul>{items}</ul>"))
    return JSONResponse({"uploads": refs, "errors": errors}, status_code=200 if refs else 400)


async def _upload_json(request: Request):
    """POST /upload with JSON {"files": [{"name": "photo.png", "data": "<base64 or data: URL>", "type": "image/png"}]}
    -> {"uploads": [{"ref": "upload:...", "kind", "file", "sha256"}], "errors": [...]}. For chat front ends (Foundry
    Router) that receive attachments as base64. The same file sent twice gets the same reference back."""
    cap = int(os.environ.get("JSON_UPLOAD_MB", "64")) * 1024 * 1024        # base64 in memory: keep it modest
    if int(request.headers.get("content-length") or 0) > cap:
        return JSONResponse({"uploads": [], "errors": [f"request larger than {cap // 1048576} MB; use multipart for big files"]}, status_code=413)
    body = bytearray()
    async for chunk in request.stream():              # a chunked body has no Content-Length: stop at the cap
        body += chunk
        if len(body) > cap:
            return JSONResponse({"uploads": [], "errors": [f"request larger than {cap // 1048576} MB"]}, status_code=413)
    body = bytes(body)
    try:
        data = json.loads(body)
        items = data.get("files") if isinstance(data, dict) else None
        if not isinstance(items, list) or not 1 <= len(items) <= 20:
            raise ValueError
    except ValueError:
        return JSONResponse({"uploads": [], "errors": ['send {"files": [{"name", "data"}]} with 1-20 files']}, status_code=400)
    refs, errors = [], []
    for it in items:
        name = str((it or {}).get("name") or "file")[:120]
        raw = str((it or {}).get("data") or "")
        ctype = str((it or {}).get("type") or "")
        m = re.match(r"^data:([\w.+/-]+)?(;[^,]*)?,", raw)
        if m:
            ctype = ctype or (m.group(1) or "")
            raw = raw[m.end():]
        try:
            blob = base64.b64decode(raw, validate=False)
        except (binascii.Error, ValueError):
            errors.append(f"{name}: not valid base64")
            continue
        if not blob:
            errors.append(f"{name}: empty")
            continue
        if len(blob) > MAX_UPLOAD_MB * 1024 * 1024:
            errors.append(f"{name}: larger than {MAX_UPLOAD_MB} MB")
            continue
        if "." not in name and ctype:
            name += mimetypes.guess_extension(ctype.split(";")[0]) or ""
        kind = _upload_kind(name, ctype)
        if not kind:
            errors.append(f"{name}: not an image, video or audio file")
            continue
        import hashlib
        digest = hashlib.sha256(blob).hexdigest()
        try:
            path = await anyio.to_thread.run_sync(_store_upload, blob, kind, name, ctype)
            refs.append({"ref": f"upload:{path.name}", "kind": kind, "file": name, "sha256": digest})
        except ValueError as exc:
            errors.append(f"{name}: {exc}")
    return JSONResponse({"uploads": refs, "errors": errors}, status_code=200 if refs else 400)


_HEALTH_ANSWER: dict = {"t": 0.0, "res": None}
HEALTH_CACHE_SECONDS = float(os.environ.get("HEALTH_CACHE_SECONDS", "10"))


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request):
    # 5.63.0: one probe answers for HEALTH_CACHE_SECONDS. Every call ran the whole probe (about ten calls to ComfyUI,
    # twelve workflow files read and checked) on the event loop, with no login: a monitor polling every few seconds,
    # or anyone on the network, repeated all of it each time.
    if _HEALTH_ANSWER["res"] is None or time.time() - _HEALTH_ANSWER["t"] > HEALTH_CACHE_SECONDS:
        _HEALTH_ANSWER.update(res=await health_info(), t=time.time())
    info, healthy = _HEALTH_ANSWER["res"]
    return JSONResponse(info, status_code=200 if healthy else 503)


_LLM_PROBE: dict = {"at": 0.0, "state": None}


async def _llm_probe() -> Optional[str]:
    """5.51.4: is the prompt LLM answering with this key? None when fine. Asked at most once a minute. A changed or
    placeholder PROMPT_LLM_KEY made every prompt rewrite and dub translation fail with HTTP 401 while the health line
    still showed the model as set up."""
    if not _llm_ready():
        return None
    if time.time() - _LLM_PROBE["at"] < 60:
        return _LLM_PROBE["state"]
    state, t = None, llm_target()
    try:
        async with httpx.AsyncClient(timeout=5) as lc:
            r = await lc.get(t["url"] + "/models", headers=llm_headers(t["key"]))
        if r.status_code in (401, 403):
            state = f"wrong or missing API key (HTTP {r.status_code}): check the key on the console's Settings page"
        elif r.status_code >= 500:
            state = f"not answering (HTTP {r.status_code})"
    except Exception as exc:  # noqa: BLE001
        state = f"not reachable ({type(exc).__name__})"
    if t == llm_target():                      # not when the address was changed while this one was being asked
        _LLM_PROBE.update(at=time.time(), state=state)
    return state


async def health_info() -> tuple[dict, bool]:
    llm_problem = await _llm_probe()
    info: dict = {"comfyui": "unknown", "workflows": {}, "active_jobs": _active_count(),
                  "prompt_llm": (f"{PROMPT_LLM_MODEL}" + (f", pictures {PROMPT_LLM_VISION_MODEL}" if PROMPT_LLM_VISION_MODEL else "")
                                 + f" at {PROMPT_LLM_URL}" + (f" - {llm_problem}" if llm_problem else "")
                                 if _llm_ready() else "not configured"),
                  "picture_check": vision_status()}
    try:
        async with httpx.AsyncClient(base_url=COMFY_URL, timeout=5) as c:
            r = await c.get("/system_stats")
            info["comfyui"] = "ok" if r.status_code == 200 else f"HTTP {r.status_code}"
            try:                                    # 5.46.1: memory and the fast-attention option at a glance
                card = wrong_gpu(r.json() or {}) if r.status_code == 200 else None
                if card:
                    info["comfyui"] = wrong_gpu_message(card)
                sysd = (r.json() or {}).get("system") or {}
                free, total = float(sysd.get("ram_free") or 0) / 2 ** 30, float(sysd.get("ram_total") or 0) / 2 ** 30
                out_gb, mine_gb = vram_outside_gb(r.json() or {})
                if VRAM_OUTSIDE_WARN_GB > 0 and out_gb >= VRAM_OUTSIDE_WARN_GB:
                    info["graphics_card"] = (VRAM_NOTE.format(out=out_gb, mine=mine_gb) + " - jobs run slower, and "
                                             "prompt enhancement much slower; nvidia-smi on the host shows which one")
                if total:
                    low = free < max(4.0, COMFY_MIN_FREE_RAM_GB)
                    info["memory"] = (f"{free:.0f} of {total:.0f} GB free" + (
                        " - low: ComfyUI will drop its cached models before the next step (slower loads); check what "
                        "else runs on the host" if low else
                        " (ComfyUI keeps models cached down to its --cache-ram headroom; that is normal)"))
                ra = await c.get("/object_info/ModelAttentionBackend")
                spec = ((ra.json() or {}).get("ModelAttentionBackend") or {}) if ra.status_code == 200 else {}
                req_ = (spec.get("input") or {}).get("required") or {}
                at = req_.get("attention") if isinstance(req_.get("attention"), list) else [[]]
                opts = at[0] if isinstance(at[0], list) else (    # 5.51: ComfyUI 0.49 sends ["COMBO", {options}]
                    (at[1] or {}).get("options") if len(at) > 1 and isinstance(at[1], dict) else [])
                info["fast_attention"] = ("INT8 (Comfy Kitchen) on for the video models"
                                          if any("kitchen" in str(o).lower() for o in (opts or [])) else
                                          "not offered by this ComfyUI (video runs on PyTorch attention)" if spec else
                                          "this ComfyUI has no Model Attention Backend node")
            except Exception:  # noqa: BLE001
                pass
            missing = []
            for cls in VOICE_NODE_CLASSES:
                rr = await c.get(f"/object_info/{cls}")
                if rr.status_code != 200 or cls not in (rr.json() or {}):
                    missing.append(cls)
            info["voice_nodes"] = "ok" if not missing else f"missing: {', '.join(missing)}"
            if freevram is None or not freevram.enabled():
                info["free_vram_before_decode"] = "off (FREE_BEFORE_DECODE=0)"
            else:
                rr = await c.get(f"/object_info/{freevram.NODE}")
                info["free_vram_before_decode"] = ("on" if rr.status_code == 200 and freevram.NODE in (rr.json() or {})
                                                   else "off: ComfyUI has no MediaGenFreeVRAM node "
                                                        "(re-run comfyui/addons/install.sh, restart ComfyUI)")
    except Exception as exc:  # noqa: BLE001
        info["comfyui"] = f"unreachable: {exc}"
    for name in EXPECTED_NODES:
        try:
            load_workflow(name)
            info["workflows"][name] = "ok"
        except Exception as exc:  # noqa: BLE001
            info["workflows"][name] = str(exc)
    if LEVO_URL:
        try:
            async with httpx.AsyncClient(base_url=LEVO_URL, timeout=5) as c:
                r = await c.get("/health")
                d = r.json()
                info["levo"] = "ok" + (f" (busy: {d['busy']})" if d.get("busy") else "") + \
                    ("" if all(d.get("models", {}).values()) else " (models download on first song)")
        except Exception as exc:  # noqa: BLE001
            info["levo"] = f"unreachable: {exc}"
    else:
        info["levo"] = "not configured"
    if SINGER_URL:
        try:
            async with httpx.AsyncClient(base_url=SINGER_URL, timeout=5) as c:
                r = await c.get("/health")
                d = r.json()
                missing = [k for k, v in d.get("models", {}).items() if not v]
                info["singer"] = "ok" + (f" (busy: {d['busy']})" if d.get("busy") else "") + \
                    (f" (downloads on first use: {', '.join(missing)})" if missing else "")
        except Exception as exc:  # noqa: BLE001
            info["singer"] = f"unreachable: {exc}"
    else:
        info["singer"] = "not configured"
    for extra in HEALTH_EXTRA:
        try:
            await anyio.to_thread.run_sync(extra, info)
        except Exception as exc:  # noqa: BLE001
            log.warning("health check %s failed: %s", getattr(extra, "__name__", extra), exc)
    try:
        info["memory_compaction"] = compaction_note()
    except Exception as exc:  # noqa: BLE001
        log.debug("compaction note failed: %s", exc)
    healthy = info["comfyui"] == "ok" and all(v == "ok" for v in info["workflows"].values())
    return info, healthy


def compaction_note(vmstat: str | None = None, defrag: str | None = None, env: str | None = None) -> str:
    """5.62.3: the host's huge-page compaction, as it bears on media-mcp's NumPy work. With THP defrag "always" or
    "madvise", every large NumPy array (NumPy madvises them) waits for the kernel to compact memory into a 2 MB page;
    with pinned memory fragmenting RAM (Strata) those compactions mostly fail and stall: on 2026-12-21 the box showed
    1.2 million stalls, 98.5 % failed, and the 3D clean-up ran 20-50x slow (a k-d tree 20.5 s against 4.3 s, a 4k
    matmul 6.1 s against 0.15 s). NUMPY_MADVISE_HUGEPAGE=0 (set in the image) stops NumPy asking."""
    if vmstat is None:
        vmstat = Path("/proc/vmstat").read_text()
    if defrag is None:
        p = Path("/sys/kernel/mm/transparent_hugepage/defrag")
        defrag = p.read_text() if p.exists() else ""
    env = os.environ.get("NUMPY_MADVISE_HUGEPAGE", "") if env is None else env
    vals = dict(line.split() for line in vmstat.splitlines() if line.count(" ") == 1)
    stall, fail = int(vals.get("compact_stall", 0)), int(vals.get("compact_fail", 0))
    mode = next((w.strip("[]") for w in defrag.split() if w.startswith("[")), "unknown")
    counts = f"{stall:,} compaction stalls since boot, {fail / stall:.0%} failed" if stall else "no compaction stalls"
    if env == "0":
        return f"NumPy's huge-page requests are off in media-mcp, so its work does not wait on compaction ({counts})"
    if mode in ("always", "madvise", "defer+madvise") and stall >= 10000 and fail >= 0.5 * stall:
        return (f"slow: {counts} (THP defrag \"{mode}\"); NumPy work in media-mcp (3D clean-up) waits on them - set "
                "NUMPY_MADVISE_HUGEPAGE=0 on media-mcp, or THP defrag to defer on the host")
    return f"ok ({counts}; THP defrag \"{mode}\")"


STRUCTURED_FROM = "2025-06-18"      # the first MCP revision with structuredContent
URLS_FROM_REQUEST = os.environ.get("URLS_FROM_REQUEST", "true").lower() in ("1", "true", "yes")
_CLIENT_BASES: set = set()          # base URLs clients reached us at (their file links resolve as ours)


_MIME_FIX = {"ass": "text/x-ssa", "ssa": "text/x-ssa", "srt": "application/x-subrip", "vtt": "text/vtt",
             "glb": "model/gltf-binary", "gltf": "model/gltf+json", "fbx": "application/octet-stream",
             "obj": "model/obj", "stl": "model/stl", "lua": "text/x-lua", "json": "application/json",
             "md": "text/markdown", "txt": "text/plain"}


def _job_struct(job: dict) -> dict:
    """A job as structured data (MCP structuredContent): what a client program needs without reading the text."""
    out = {"job_id": job["id"], "status": job["status"], "tool": job.get("tool"), "library": job.get("library"),
           "name": job.get("name"), "media_gen_version": job.get("version"),
           **({"licence_note": job["licence_note"]} if job.get("licence_note") else {})}
    if job["status"] == "queued":
        out["queue_position"] = _position(job["id"])
    if job.get("progress") and job["status"] == "running":
        out["progress"] = job["progress"]
        if job.get("step_progress"):
            out["step_progress"] = job["step_progress"]
    if job.get("eta") and job["status"] in ("queued", "running"):
        out["eta"] = job["eta"]                       # seconds (the estimate's upper bound)
        if job.get("eta_text"):
            out["eta_text"] = job["eta_text"]
    if job["status"] == "done":
        files = []
        for key, url in (job.get("files") or {}).items():
            if not isinstance(url, str):
                continue
            ext = url.rsplit(".", 1)[-1].lower() if "." in url.rsplit("/", 1)[-1] else ""
            mime = _MIME_FIX.get(ext) or mimetypes.guess_type("x." + ext)[0] or "application/octet-stream"
            files.append({"key": key, "url": url, "mime": mime})
        out["files"] = files
    if job.get("error"):
        out["error"] = str(job["error"])[:1000]
    if job.get("warning"):
        out["warning"] = str(job["warning"])[:1000]
    if job.get("verdict"):                              # 3D models (5.66.0): pass | needs_review | fail
        out["verdict"] = job["verdict"]
        out["failed_checks"] = list(job.get("failed_checks") or [])[:20]
    if job.get("notes"):
        out["notes"] = [str(n)[:500] for n in job["notes"]][:30]
    return out


def _install_structured() -> None:
    """Tool results that name job ids also carry them as structuredContent ({"job_id", "status", "files": [...]},
    or {"jobs": [...]} for several), for clients on MCP 2025-06-18 or later. Older clients (the SDK 1.9 line speaks
    2025-03-26) get the text only, exactly as before. No outputSchema: chat clients would show the JSON instead of the
    text, and the tool listings would grow."""
    import mcp.types as mt
    srv = mcp._mcp_server
    orig = srv.request_handlers.get(mt.CallToolRequest)
    if orig is None:
        return

    def client_version() -> str:
        try:
            req = srv.request_context.request
            return (req.headers.get("mcp-protocol-version") or "") if req is not None else ""
        except (LookupError, AttributeError):
            return ""

    def client_base() -> str:
        """The base URL the client reached this server at (its Host header), when that differs from PUBLIC_BASE_URL
        and is allowed (batch 1: links named the server's LAN address, which clients on another network can't reach)."""
        if not URLS_FROM_REQUEST:
            return ""
        try:
            req = srv.request_context.request
            if req is None:
                return ""
            host = (req.headers.get("x-forwarded-host") or req.headers.get("host") or "").split(",")[0].strip()
            proto = (req.headers.get("x-forwarded-proto") or req.url.scheme or "http").split(",")[0].strip()
        except (LookupError, AttributeError):
            return ""
        if not host or not re.fullmatch(r"[A-Za-z0-9.\-]+(:\d{1,5})?|\[[0-9A-Fa-f:]+\](:\d{1,5})?", host):
            return ""
        if host.split(":")[0] in ("localhost", "127.0.0.1", "0.0.0.0", "media-mcp"):   # in-container calls
            return ""
        allowed = [h.strip() for h in os.environ.get("ALLOWED_HOSTS", "*").split(",") if h.strip()]
        if allowed and allowed != ["*"] and host not in allowed and host.split(":")[0] not in allowed:
            return ""
        base = f"{'https' if proto == 'https' else 'http'}://{host}"
        return "" if base == PUBLIC_BASE_URL else base

    def rebase(res, base: str):
        r = res.root
        if not isinstance(r, mt.CallToolResult):
            return
        for c in r.content:
            if getattr(c, "type", "") == "text" and PUBLIC_BASE_URL in (c.text or ""):
                c.text = c.text.replace(PUBLIC_BASE_URL, base)
        if r.structuredContent is not None:
            js = json.dumps(r.structuredContent)
            if PUBLIC_BASE_URL in js:
                r.structuredContent = json.loads(js.replace(json.dumps(PUBLIC_BASE_URL)[1:-1], base))

    async def handler(req):
        res = await orig(req)
        try:
            r = res.root
            if (isinstance(r, mt.CallToolResult) and not r.isError and r.structuredContent is None
                    and client_version() >= STRUCTURED_FROM):
                text = "\n".join(c.text for c in r.content if getattr(c, "type", "") == "text")
                ids = list(dict.fromkeys(m.group(1) for m in re.finditer(r"job_id:\s*'?([0-9a-f]{12})", text)))
                jobs = [_job_struct(j) for j in (_get(i) for i in ids[:50]) if j and not _hidden(j.get("library"))]
                if len(jobs) == 1:
                    r.structuredContent = jobs[0]
                elif jobs:
                    r.structuredContent = {"jobs": jobs}
        except Exception as exc:  # noqa: BLE001
            log.debug("structured result skipped: %s", exc)
        try:
            base = client_base()
            if base:
                _CLIENT_BASES.add(base)               # links given back to us at this host resolve as ours
                rebase(res, base)
        except Exception as exc:  # noqa: BLE001
            log.debug("link host rewrite skipped: %s", exc)
        return res
    srv.request_handlers[mt.CallToolRequest] = handler


def _retext(pairs: list) -> None:
    """5.67.0: tool descriptions and the server's instructions name a few settings (the upload address, clip lengths,
    licence limits). They are written once at start, so a change is carried into them here."""
    pairs = [(a, b) for a, b in pairs if a and a != b]
    if not pairs:
        return

    def put(x):
        if isinstance(x, str):
            for a, b in pairs:
                x = x.replace(a, b)
            return x
        if isinstance(x, dict):
            return {k: put(v) for k, v in x.items()}
        return [put(v) for v in x] if isinstance(x, list) else x
    mcp._mcp_server.instructions = put(mcp._mcp_server.instructions)
    for tool in mcp._tool_manager.list_tools():
        tool.description, tool.parameters = put(tool.description), put(tool.parameters)
    for mod, attr in (("mcp_compat", "FULL_DOCS"), ("mcp_compat", "FULL_SCHEMAS"), ("private", "CONSOLE_DOC")):
        d = getattr(sys.modules.get(mod), attr, None)
        if isinstance(d, dict):
            d.update(put(d))


_COMMERCIAL_TEXT = (("every model works in every library. ", "commercial ones only use commercially licensed models. "),
                    ("Every model works in every library (the game is a personal, in-house project).",
                     "Commercial libraries (game = Animal Uprising) only use commercially licensed models."))
_BAKED = {"base": PUBLIC_BASE_URL, "clip": LTX_MAX_SECONDS, "long": LONG_MAX_SECONDS, "limits": COMMERCIAL_LIMITS}


@livesettings.on_change
def _settings_changed(names: set, before: dict) -> None:
    """What a new value needs beyond being read: remembered answers forgotten, texts and lists that carry it redone."""
    if any(n.startswith("PROMPT_LLM_") for n in names):
        _LLM_PROBE.update(at=0.0, state=None)
        _VISION.update(state="not checked yet", at=0.0, busy=False, round=_VISION["round"] + 1)
        LLM_LAST.clear()
    if "COMFY_URL" in names:
        _MODEL_LIST_CACHE.clear()
        _ltx25_blank_name.clear()                 # the blank picture was uploaded to the other ComfyUI
    _HEALTH_ANSWER["t"] = 0.0
    if names & {"ALLOWED_HOSTS"} and mcp.settings.transport_security is not None:
        new = _security()                         # the MCP transport keeps this object, so it is filled in, not replaced
        for k in ("allowed_hosts", "allowed_origins", "enable_dns_rebinding_protection"):
            setattr(mcp.settings.transport_security, k, getattr(new, k))
    if "PUBLIC_BASE_URL" in names:
        _CLIENT_BASES.add(_BAKED["base"])         # links given out before still resolve as ours
    if "CAPTION_THREADS" in names and studio:
        with studio._whisper_lock:                # loaded models keep the thread count they were loaded with
            studio._whisper_models.clear()
            studio._whisper.update(model=None, name=None)
    was, _now = dict(_BAKED), {"base": PUBLIC_BASE_URL, "clip": LTX_MAX_SECONDS, "long": LONG_MAX_SECONDS, "limits": COMMERCIAL_LIMITS}
    _BAKED.update(_now)
    clip = "2-{:g} for one clip (default 5). Longer, up to {:g}"
    pairs = [(was["base"] + "/upload", _now["base"] + "/upload"),
             (clip.format(was["clip"], was["long"]), clip.format(_now["clip"], _now["long"]))]
    if was["limits"] != _now["limits"]:
        pairs += [(a, b) if _now["limits"] else (b, a) for a, b in _COMMERCIAL_TEXT]
    _retext(pairs)
    if was["limits"] != _now["limits"] and mcp_compat:
        mcp_compat.set_libraries(sys.modules[__name__])
    if (was["clip"], was["long"]) != (_now["clip"], _now["long"]) and private:
        private.refresh_listing()


class _TokenGate:
    """Optional bearer token for the MCP endpoints (/mcp, /sse, /messages/): set MCP_TOKEN and send
    'Authorization: Bearer <token>' (Foundry Router: the server's token field). Unset = open, as before. The console,
    /files, /upload and /health keep their own rules. 5.67.0: always there and read per call, so the token can be set,
    changed and removed while the server runs."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        token = os.environ.get("MCP_TOKEN", "").strip().encode()
        if not token:
            await self.app(scope, receive, send)
            return
        if scope.get("type") == "http" and (scope.get("path") or "").rstrip("/") in ("/mcp", "/sse") \
                or (scope.get("path") or "").startswith("/messages"):
            import hmac
            hdr = dict(scope.get("headers") or [])
            auth = hdr.get(b"authorization", b"")
            given = auth[7:].strip() if auth[:7].lower() == b"bearer " else hdr.get(b"x-api-key", b"")
            if not given or not hmac.compare_digest(given, token):
                body = b'{"error": "unauthorized: this media server needs its MCP token (Authorization: Bearer ...)"}'
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"application/json"), (b"www-authenticate", b"Bearer")]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


def build_app():
    """One app serving both transports: streamable HTTP at /mcp (recommended) and legacy SSE at /sse
    (SERVE_SSE=0 turns the legacy one off)."""
    app = mcp.streamable_http_app()          # /mcp + custom routes + the session manager lifespan
    if os.environ.get("SERVE_SSE", "1").strip().lower() not in ("0", "false", "no", "off"):
        have = {getattr(r, "path", None) for r in app.router.routes}
        for route in mcp.sse_app().routes:       # adds /sse and /messages/
            if getattr(route, "path", None) not in have:
                app.router.routes.append(route)
    _install_structured()
    app = mcp_compat.McpPathFix(app) if mcp_compat else app
    return _TokenGate(app)


# ---------------------------------------------------------------- studio: editing, captions, graphics (studio.py)
try:
    import studio  # noqa: E402
    studio.register(sys.modules[__name__])
except ImportError as exc:
    log.warning("studio.py not loaded (%s); editing, captions and graphics tools are off", exc)
else:
    # ------------------------------------------------------------ producer: explainer and tutorial videos (producer.py)
    try:
        import producer  # noqa: E402
        producer.register(sys.modules[__name__])
    except ImportError as exc:
        log.warning("producer.py not loaded (%s); explainer and tutorial tools are off", exc)
    else:
        # -------------------------------------------------------- kit: parody video, voice conversion, comics (kit.py)
        try:
            import kit  # noqa: E402
            kit.register(sys.modules[__name__])
        except ImportError as exc:
            log.warning("kit.py not loaded (%s); parody video, convert_voice and comics are off", exc)
        else:
            # ---------------------------------------------------- story: characters, presenter, short film (story.py)
            try:
                import story  # noqa: E402
                story.register(sys.modules[__name__])
            except ImportError as exc:
                log.warning("story.py not loaded (%s); presenter and short film tools are off", exc)

# ---------------------------------------------------------------- projects, brand kits, quality checks (finish.py)
try:
    import finish  # noqa: E402
    finish.register(sys.modules[__name__])
    finisher = finish
except ImportError as exc:
    log.warning("finish.py not loaded (%s); projects, brand kits and quality checks are off", exc)

# ---------------------------------------------------------------- private libraries and their tools (private.py)
try:
    import private  # noqa: E402
    private.register(sys.modules[__name__])
except ImportError as exc:
    private = None
    log.warning("private.py not loaded (%s); private libraries have no tools of their own", exc)

# ---------------------------------------------------------------- 3D models from a picture (mesh3d.py)
try:
    import mesh3d  # noqa: E402
    mesh3d.register(sys.modules[__name__])
except ImportError as exc:
    mesh3d = None
    log.warning("mesh3d.py not loaded (%s); generate_3d_model is off", exc)

# ---------------------------------------------------------------- 3D check, preview, convert and rig (mesh_tools.py)
try:
    import mesh_tools  # noqa: E402
    mesh_tools.register(sys.modules[__name__])
except ImportError as exc:
    mesh_tools = None
    log.warning("mesh_tools.py not loaded (%s); check_3d_model, preview_3d_model, convert_3d_model and rig_3d_model "
                "are off", exc)

# ---------------------------------------------------------------- things to print in four colours (print3d.py, 5.69.0)
try:
    import print3d  # noqa: E402
    print3d.register(sys.modules[__name__])
except ImportError as exc:
    print3d = None
    log.warning("print3d.py not loaded (%s); create_3d_print, edit_3d_print and check_3d_print are off", exc)

# ---------------------------------------------------------------- 3D animation from a video (animate3d.py, Puppeteer)
try:
    import animate3d  # noqa: E402
    if mesh_tools is None:
        raise ImportError("needs mesh_tools.py")
    animate3d.register(sys.modules[__name__])
except ImportError as exc:
    animate3d = None
    log.warning("animate3d.py not loaded (%s); animate_3d_model is off", exc)

# ---------------------------------------------------------------- game assets: textures, icons, sprites, sheets, video upscale
try:
    import gameassets  # noqa: E402
    gameassets.register(sys.modules[__name__])
except ImportError as exc:
    gameassets = None
    log.warning("gameassets.py not loaded (%s); generate_texture, generate_icon_set, generate_sprite_sheet, "
                "create_character_sheet and upscale_video are off", exc)

# ---------------------------------------------------------------- dubbing, podcasts, SVG, inpaint/outpaint (reuse.py)
try:
    import reuse  # noqa: E402
    reuse.register(sys.modules[__name__])
except ImportError as exc:
    reuse = None
    log.warning("reuse.py not loaded (%s); dub_video, create_podcast, image_to_svg and paint_image are off", exc)

# ---------------------------------------------------------------- checking the built-in graphs against ComfyUI (wfcheck.py)
try:
    import wfcheck  # noqa: E402
    wfcheck.register(sys.modules[__name__])
except ImportError as exc:
    wfcheck = None
    log.warning("wfcheck.py not loaded (%s); the workflow check is off", exc)

# ---------------------------------------------------------------- reading media, library search, status, notices (insight.py)
try:
    import insight  # noqa: E402
    insight.register(sys.modules[__name__])
except ImportError as exc:
    insight = None
    log.warning("insight.py not loaded (%s); transcribe_media, media_info, search_library, list_assets, media_status "
                "and completion notices are off", exc)

# ---------------------------------------------------------------- UltraTex texture painting (ultratex.py)
try:
    import ultratex  # noqa: E402
    ultratex.register(sys.modules[__name__])
except ImportError as exc:
    ultratex = None
    log.warning("ultratex.py not loaded (%s); generate_3d_model's texture_model=\"ultratex\" is off", exc)

# ---------------------------------------------------------------- December 2026 engines (engines26.py)
try:
    import engines26  # noqa: E402
    engines26.register(sys.modules[__name__])
except ImportError as exc:
    engines26 = None
    log.warning("engines26.py not loaded (%s); Qwen-Image 2.1, Ideogram 4.6, MiniMax Music 3, YuE2 and InfiniteTalk "
                "are off", exc)

# ---------------------------------------------------------------- tier-2 engines (engines27.py, 5.45.0)
try:
    import engines27  # noqa: E402
    engines27.register(sys.modules[__name__])
except ImportError as exc:
    engines27 = None
    log.warning("engines27.py not loaded (%s); Ming-3.0, Drama 3, generate_foley and the built-in Direct3D-V3 "
                "refiner are off", exc)

# ---------------------------------------------------------------- ComfyUI 0.49 engines (engines28.py, 5.49.0)
try:
    import engines28  # noqa: E402
    engines28.register(sys.modules[__name__])
except ImportError as exc:
    engines28 = None
    log.warning("engines28.py not loaded (%s); ACE-Music Flash, RMBG 3.0, segment_image and remove_object_from_video "
                "are off", exc)

# ---------------------------------------------------------------- library trash (libtrash.py, 5.57.0)
import libtrash  # noqa: E402
libtrash.init(sys.modules[__name__])
import bench  # noqa: E402
bench.init(sys.modules[__name__])

# ---------------------------------------------------------------- LongCat and Retake (engines29.py, 5.56.0)
try:
    import engines29  # noqa: E402
    engines29.register(sys.modules[__name__])
except ImportError as exc:
    engines29 = None
    log.warning("engines29.py not loaded (%s); LongCat talking videos and retake_video are off", exc)

# ---------------------------------------------------------------- ACE-Step repaint (engines30.py, 5.62.0)
try:
    import engines30  # noqa: E402
    engines30.register(sys.modules[__name__])
except ImportError as exc:
    engines30 = None
    log.warning("engines30.py not loaded (%s); repaint_music is off", exc)

# ---------------------------------------------------------------- whole-body dance and singing (bodymotion.py, 5.46.0)
try:
    import bodymotion  # noqa: E402
    bodymotion.register(sys.modules[__name__])
except ImportError as exc:
    bodymotion = None
    log.warning("bodymotion.py not loaded (%s); generate_dance_video and generate_singing_video are off", exc)

# ---------------------------------------------------------------- music videos of real people (clonevideo.py, 5.46.0)
if bodymotion is not None:
    try:
        import clonevideo  # noqa: E402
        clonevideo.register(sys.modules[__name__])
    except ImportError as exc:
        clonevideo = None
        log.warning("clonevideo.py not loaded (%s); create_clone_music_video is off", exc)

# ---------------------------------------------------------------- gap fills (gapfill.py, 5.65.0)
try:
    import gapfill  # noqa: E402
    gapfill.register(sys.modules[__name__])
except ImportError as exc:
    gapfill = None
    log.warning("gapfill.py not loaded (%s); remove_video_background and split_image_layers are off", exc)

# ---------------------------------------------------------------- articulated 3D assemblies (assembly3d.py, 5.48.0)
try:
    import assembly3d  # noqa: E402
    assembly3d.register(sys.modules[__name__])
except ImportError as exc:
    assembly3d = None
    log.warning("assembly3d.py not loaded (%s); create_3d_assembly is off", exc)

# ---------------------------------------------------------------- duets (duet.py, 5.45.8)
try:
    import duet  # noqa: E402
    duet.register(sys.modules[__name__])
except ImportError as exc:
    duet = None
    log.warning("duet.py not loaded (%s); make_duet_song is off", exc)

if engines27 is not None:
    @mcp.tool(description=engines27.DOC_FOLEY + "\n" + LIBRARY_NOTE + "\nseed, name: optional.\n\n" + MEDIA_NOTE
              + "\n\n" + REMOTE_NOTE)
    def generate_foley(video: str, library: str, prompt: Optional[str] = None, negative_prompt: Optional[str] = None,
                       mode: Literal["replace", "mix"] = "replace", volume: float = 1.0, original_volume: float = 1.0,
                       quality: Literal["standard", "high"] = "standard", seed: Optional[int] = None,
                       name: Optional[str] = None) -> str:
        lib = _check_library(library)
        local = _media(video, "video", "video")
        info = _probe(local)
        if not info.get("has_video"):
            raise ValueError("video: that file has no video stream. Nothing was queued.")
        dur = float(info.get("video_duration") or info.get("duration") or 0)   # the picture's length, not the sound's
        if dur < 1:
            raise ValueError("video: it is shorter than 1 second. Nothing was queued.")
        if dur > engines27.FOLEY_MAX_SECONDS:
            raise ValueError(f"video: {dur:.0f} s is longer than {engines27.FOLEY_MAX_SECONDS // 60} minutes; cut it "
                             "with edit_video first. Nothing was queued.")
        params = {"inputs": {"video": local}, "duration": round(dur, 3),
                  "prompt": _check_text("prompt", prompt or "", 500, required=False) or "",
                  "negative_prompt": _check_text("negative_prompt", negative_prompt or "", 300, required=False) or None,
                  "mode": mode, "volume": round(_check_range("volume", volume, 0, 2), 2),
                  "original_volume": round(_check_range("original_volume", original_volume, 0, 2), 2),
                  "quality": quality, "seed": _seed(seed)}
        passes = len(engines27.foley_windows(dur))
        return submit(tool="generate_foley", workflow="foley", kind="video", library=lib,
                      name=slug(name or prompt or Path(local).stem + "_foley", "foley"), params=params,
                      model_label="HunyuanVideo-Foley XXL",
                      eta=f"about {max(1, passes)}-{max(2, passes * 2)} minutes")

# ---------------------------------------------------------------- playthrough reviews (playthrough.py, pt_*.py)
try:
    import playthrough  # noqa: E402
    playthrough.register(sys.modules[__name__])
except ImportError as exc:
    playthrough = None
    log.warning("playthrough.py not loaded (%s); review_playthrough is off", exc)

# ---------------------------------------------------------------- what MCP clients see (mcp_compat.py)
try:
    import mcp_compat  # noqa: E402
    mcp_compat.register(sys.modules[__name__])
except ImportError:
    mcp_compat = None
    log.warning("mcp_compat.py not found; tools are listed with their raw schemas")


# ---------------------------------------------------------------- web console (/ui + /api)
try:
    import webui  # noqa: E402
    webui.register(sys.modules[__name__])
except ImportError:
    log.warning("webui.py not found; the web console is disabled")


# ---------------------------------------------------------------- ComfyUI model manager (models.py), console only
try:
    import models as model_manager  # noqa: E402
except ImportError:
    model_manager = None
    log.warning("models.py not found; the console's Models page is off")


def main() -> None:
    t0 = time.time()
    load_state()
    log.info("startup: modules loaded in %.1f s, jobs read in %.1f s", t0 - STARTED_AT, time.time() - t0)
    if model_manager:
        model_manager.init(sys.modules[__name__])
        try:
            import requirements  # noqa: E402      model files per tool, update checks (requirements.py)
            requirements.init(sys.modules[__name__], model_manager)
        except ImportError as exc:
            log.warning("requirements.py not loaded (%s); tool forms won't show missing models", exc)
    backfill_upload_text()
    threading.Thread(target=worker, name="job-worker", daemon=True).start()
    threading.Thread(target=worker, args=(_light_queue, "light"), name="light-worker", daemon=True).start()
    threading.Thread(target=worker, args=(_long_queue, "long"), name="long-worker", daemon=True).start()
    threading.Thread(target=idle_free_loop, name="comfy-idle-free", daemon=True).start()
    threading.Thread(target=work_sweep_loop, name="work-sweep", daemon=True).start()
    transport = os.environ.get("MCP_TRANSPORT", "both")
    log.info("media-mcp on port %d (%s), ComfyUI at %s", PORT, transport, COMFY_URL)
    if transport == "both":
        import uvicorn
        uvicorn.run(build_app(), host="0.0.0.0", port=PORT, log_level="info", timeout_keep_alive=75)
    else:
        mcp.run(transport=transport)


if __name__ == "__main__":
    main()
