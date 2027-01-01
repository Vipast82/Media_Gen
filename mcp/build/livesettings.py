"""5.67.0: the server's settings, changeable while it runs.

Every setting is still the environment variable it always was (the app's YAML). A value saved on the console's Settings
page is kept in STATE_DIR/settings.json and wins over the YAML, at start and while running:

- load() runs before any other module of the server is imported and puts the saved values into os.environ, so every
  module reads them as it reads the YAML;
- change() checks the new values, puts them into os.environ and runs again those module-level lines that read them
  (JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT_SECONDS", ...))). The line in the module stays the one place that says
  how a value is read, so a live change and a restart cannot give different results.

A new setting needs an entry in LIVE, or in FIXED with the reason it needs a restart: check_5670_settings.py fails
otherwise. Code must read a setting through its module name each time (S.JOB_TIMEOUT), not copy it at import.
Secrets are never given back or logged.
"""
from __future__ import annotations

import ast
import json
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit

log = logging.getLogger("media-mcp")
HERE = Path(__file__).resolve().parent
LOCK = threading.RLock()                 # held while values change; readers of values that belong together take it too
HOOKS: list = []                         # functions(changed names, {name: value before}) run after a change
_yaml: dict = {}                         # name -> what the app's YAML says (None = not there)
_saved: dict = {}                        # name -> value saved on the Settings page
_parsed: dict = {}                       # module file -> its lines that read the environment

GROUPS = [
    ("llm", "Language model", "Writes prompts, scripts and plans, and looks at pictures to check them. Point it at Foundry-Router and "
            "the model behind it is chosen there."),
    ("engines", "Models and engines", "Which model or build a tool uses when the job does not say."),
    ("quality", "Checks and retries", "What is checked after a job, and how often a step is tried again."),
    ("lengths", "Lengths and sizes", "How long and how large results may be."),
    ("sound", "Loudness", "The levels finished sound is brought to."),
    ("queue", "Queue and waiting", "How many jobs wait, and how long a step may take."),
    ("memory", "Memory and speed", "How the graphics card and the server's memory are used."),
    ("print", "3D printing", "What is loaded in the printer, for prints that do not say."),
    ("chat", "Tools for chat", "Every tool a chat program sees takes room in its model's memory: about 56,000 tokens for all of them. Switch off what you don't "
             "use from chat; the console keeps every tool. Chat programs see a change when they connect again."),
    ("uploads", "Uploads and links", "What may be uploaded, and the addresses in download links."),
    ("cleanup", "Clean-up", "How long deleted and unfinished files are kept."),
    ("services", "Addresses of the other services", "Where ComfyUI and the helper containers answer. These can only change while no job runs."),
    ("access", "Access", "Who may use the console and the chat connection. When a console password is on, a change here asks for it."),
]

LIVE: dict = {}


def _s(name: str, group: str, label: str, kind: str, dflt, help: str, **kw) -> None:  # noqa: A002
    """kind: text | url | secret | model | list | json | switch | choice | int | float. dflt: what the server does when
    the setting is nowhere set, as text (None = worked out by the server). choices: {value: label}."""
    LIVE[name] = {"name": name, "group": group, "label": label, "kind": kind, "default": dflt, "help": help, **kw}


# ------------------------------------------------------------------ language model
_s("PROMPT_LLM_URL", "llm", "Address", "url", "", "Any OpenAI-compatible server. For Foundry-Router: http://<router>:11435/v1.",
   private=True)
_s("PROMPT_LLM_KEY", "llm", "Key", "secret", "", "For Foundry-Router: a client key made there under Access, Clients & keys. A new address "
   "never gets the old key.", private=True)
_s("PROMPT_LLM_MODEL", "llm", "Model for writing", "model", "", "On Foundry-Router this is a persona: the model behind it can change "
   "there at any time and nothing has to change here.")
_s("PROMPT_LLM_VISION_MODEL", "llm", "Model for looking at pictures", "model", "", "Judges pictures, 3D views and the age check of "
   "private libraries. Blank uses the model for writing. It must be able to see pictures.")
_s("PROMPT_LLM_VISION", "llm", "Look at pictures", "switch", "1", "Off: nothing is judged by eye, and private libraries keep no "
   "pictures because the age check cannot run.")
_s("PROMPT_LLM_TIMEOUT", "llm", "Longest wait for an answer", "int", "240", "Raise it when the model has to load first. Long steps wait "
   "at least 2 to 5 minutes whatever is set here.", unit="seconds", min=10, max=3600)
_s("LLM_DOWN_WAIT", "llm", "Wait when it is not reachable", "int", "300", "A step that cannot go on without the language model waits this "
   "long for it to come back.", unit="seconds", min=0, max=7200)
_s("PROMPT_LLM_EXTRA", "llm", "Extra request fields", "json", '{"chat_template_kwargs": {"enable_thinking": false}}',
   "A JSON object sent with every request. The default turns thinking off, which Foundry-Router understands too.")

# ------------------------------------------------------------------ engines
_s("VIDEO_ENGINE", "engines", "Video model", "choice", "auto", "Clips without lip-sync.",
   choices={"auto": "Automatic", "ltx2.5": "LTX-2.5", "ltx2.3": "LTX-2.3"})
_s("SFX_DEFAULT_MODEL", "engines", "Sound effects model", "choice", "medium", "Stable Audio 3.", choices={"medium": "Medium", "small": "Small"})
_s("MUSIC_AUTO_MINIMAX", "engines", "MiniMax Music for songs", "switch", "1", "Lets a music job on automatic pick MiniMax Music 3 where it fits.")
_s("BREEZE_MODEL", "engines", "Breeze voice build", "text", "int8 hybrid (recommended)", "The name as ComfyUI's Breeze loader lists it.")
_s("CAPTION_MODEL", "engines", "Speech recognition for captions", "choice", "small", "faster-whisper. A larger one is slower and downloads on "
   "first use.", choices={"base": "Base", "small": "Small", "medium": "Medium", "large-v3": "Large v3"})
_s("ASR_ENGINE", "engines", "Speech recognition for transcripts", "choice", "auto", "Automatic uses Qwen3-ASR where it is installed.",
   choices={"auto": "Automatic", "whisper": "Whisper"})
_s("MEDIAGEN_SCAIL_UNET", "engines", "SCAIL-2 build", "choice", "wan2.1_14B_SCAIL_2_fp8_scaled.safetensors", "The model that copies a dance.",
   choices={"wan2.1_14B_SCAIL_2_fp8_scaled.safetensors": "fp8 scaled", "wan2.1_14B_SCAIL_2_int8_convrot.safetensors": "int8"})
_s("LONGCAT_VARIANT", "engines", "LongCat build", "choice", "auto", "Talking videos. Automatic takes the best installed build that fits.",
   choices={"auto": "Automatic", "w6a8": "W6A8", "w4a8": "W4A8", "int8": "int8"})
_s("WAN_WEIGHT_DTYPE", "engines", "Wan weights in memory", "choice", "fp8_e4m3fn", "8 bit keeps each 14B model at about 14 GB of RAM instead of 28.",
   choices={"fp8_e4m3fn": "8 bit", "default": "As the file is"})
_s("MINIMAX_COMPUTE", "engines", "MiniMax Music precision", "choice", "fp16", "", choices={"fp16": "fp16", "fp32": "fp32", "default": "ComfyUI's own"})
_s("MINIMAX_DECODE", "engines", "MiniMax Music decode", "choice", "full", "Tiled needs less memory and can leave seams.",
   choices={"full": "In one piece", "tiled": "Tiled"})
_s("MINIMAX_TILE", "engines", "MiniMax Music tile", "int", "2048", "Only for the tiled decode.", min=256, max=8192)
_s("MINIMAX_TILE_OVERLAP", "engines", "MiniMax Music tile overlap", "int", "384", "Only for the tiled decode.", min=0, max=4096)
_s("COMMERCIAL_LIMITS", "engines", "Licence limits on commercial libraries", "switch", "0", "On: commercial libraries only use models "
   "licensed for commercial use.")

# ------------------------------------------------------------------ checks and retries
_s("QUALITY_CHECKS", "quality", "Check finished files", "switch", "1", "Black or frozen video, silence, clipping and similar.")
_s("QUALITY_VOICE_CHECK", "quality", "Read voices back", "switch", "1", "Speech and singing are transcribed and compared with the script.")
_s("WORDS_WER_WARN", "quality", "Warn when words differ by", "float", "0.35", "Share of wrong words in a read-back (0.35 is 35 %).", min=0, max=2)
_s("IMAGE_TEXT_RETRIES", "quality", "Extra takes for lettering", "int", "2", "When text in a picture reads back wrong.", min=0, max=10)
_s("IMAGE_DETAIL", "quality", "Detail pass on pictures", "switch", "1", "")
_s("OUTLINE_KEEP", "quality", "Keep ink outlines when upscaling", "switch", "1", "")
_s("VIDEO_REPAIR", "quality", "Repair clips that fail a check", "switch", "1", "")
_s("MESH_REVIEW_RETRY", "quality", "Rebuild a 3D model that fails review", "switch", "1", "One rebuild, which doubles the time of a failed model.")
_s("AO_IN_COLOUR", "quality", "Shading baked into 3D colours", "float", "0.6", "0 is none, 1 is full.", min=0, max=1)
_s("PRIVATE_MIN_SCORE", "quality", "Score a private picture must reach", "float", "6.5", "Below it, one more round of candidates is made.", min=0, max=10)
_s("PROMPT_GUARD", "quality", "Guard against empty prompts", "switch", "1", "Uses your own words when a model's prompt writer returns nothing.")
_s("MODEL_CHECK", "quality", "Refuse a job whose model files are missing", "switch", "1", "Off: the job starts and ComfyUI reports the missing file.")
_s("IT_COLOR_ANCHOR", "quality", "Hold colours in long talking videos", "switch", "1", "InfiniteTalk.")
_s("IT_VOCAL_STEM", "quality", "Lip-sync to the voice alone", "choice", "auto", "InfiniteTalk. Automatic separates the voice from 15 s on.",
   choices={"auto": "Automatic", "on": "Always", "off": "Never"})
_s("SEEDVR2_COLOR", "quality", "Colour matching after upscaling", "choice", "lab", "",
   choices={"lab": "Lab", "wavelet": "Wavelet", "adain": "AdaIN", "none": "None"})
_s("START_EXTEND", "quality", "Widen a start picture that does not fit", "choice", "auto", "Off: it is cropped.", choices={"auto": "Automatic", "off": "Off"})
_s("EXTEND_TRIES", "quality", "Tries at widening a picture", "int", "3", "", min=1, max=10)
_s("QWEN21_HQ_STEPS", "quality", "Qwen-Image steps at high quality", "int", "35", "", min=20, max=50)

# ------------------------------------------------------------------ lengths and sizes
_s("VIDEO_MAX_SECONDS", "lengths", "Longest single clip", "float", "10", "10 s is what a 16 GB card manages at 720p.", unit="seconds", min=5, max=20)
_s("VIDEO_LONG_MAX_SECONDS", "lengths", "Longest joined video", "float", "60", "Made from several clips, each going on from the last frame.",
   unit="seconds", min=5, max=180)
_s("VIDEO_SEGMENT_SECONDS", "lengths", "Clip length in a joined video", "float", "8", "Never longer than the longest single clip.", unit="seconds", min=3, max=20)
_s("UPSCALE_VIDEO_MAX_SECONDS", "lengths", "Longest video to upscale", "float", "600", "", unit="seconds", min=10, max=7200)
_s("PIPELINE_IMAGE_MEGAPIXELS", "lengths", "Pictures in explainers and comics", "float", "2", "1 is faster and softer.", unit="megapixels", min=1, max=2)
_s("PIPELINE_SPEECH_QUALITY", "lengths", "Speech in finished videos", "choice", "high", "", choices={"high": "High", "standard": "Standard (faster)"})
_s("DRAMA_REF_SECONDS", "lengths", "Voice sample for Drama 3", "float", "20", "", unit="seconds", min=3, max=60)
_s("SA3_TAIL_PADDING_SECONDS", "lengths", "Extra tail for Stable Audio", "float", "6", "Made and cut off again, so endings are clean.", unit="seconds", min=0, max=30)
_s("KLEIN_UPSAMPLE_TOKENS", "lengths", "Longest prompt Klein writes", "int", "1024", "", unit="tokens", min=128, max=4096)

# ------------------------------------------------------------------ loudness
_s("MUSIC_TARGET_LUFS", "sound", "Music", "float", "-14", "", unit="LUFS", min=-40, max=-5)
_s("MUSIC_GAME_TARGET_LUFS", "sound", "Music in the game library", "float", "-16", "", unit="LUFS", min=-40, max=-5)
_s("BGM_TARGET_LUFS", "sound", "Background music", "float", "-17", "", unit="LUFS", min=-40, max=-5)
_s("SPEECH_TARGET_LUFS", "sound", "Speech", "float", "-18", "", unit="LUFS", min=-40, max=-5)
_s("TRUE_PEAK_DB", "sound", "Highest peak", "float", "-1", "", unit="dBTP", min=-12, max=0)
_s("SFX_TARGET_PEAK_DB", "sound", "Peak of sound effects", "float", "-1", "", unit="dB", min=-24, max=0)
_s("LTX_DRIVE_PEAK_DB", "sound", "Sound fed to LTX for lip-sync", "float", "-4", "", unit="dB", min=-24, max=0)

# ------------------------------------------------------------------ queue and waiting
_s("MAX_QUEUE", "queue", "Jobs that may wait", "int", "20", "", min=1, max=1000)
_s("JOB_TIMEOUT_SECONDS", "queue", "Longest ComfyUI run", "int", "1800", "For one step. Heavy steps have longer limits of their own.", unit="seconds", min=60, max=86400)
_s("SERVICE_BUSY_WAIT_SECONDS", "queue", "Wait for a busy song service", "int", "3600", "0 waits for ever.", unit="seconds", min=0, max=86400)
_s("COMFY_DOWN_WAIT", "queue", "Wait for ComfyUI to come back", "int", "900", "After a crash or restart in the middle of a job.", unit="seconds", min=10, max=7200)
_s("HEALTH_CACHE_SECONDS", "queue", "Reuse a health check for", "float", "10", "", unit="seconds", min=0, max=600)

# ------------------------------------------------------------------ memory and speed
_s("COMFY_IDLE_FREE_SECONDS", "memory", "Unload ComfyUI's models after idle", "int", "600", "0 never unloads.", unit="seconds", min=0, max=86400)
_s("COMFY_MIN_FREE_RAM_GB", "memory", "Release models below this much free RAM", "float", "5", "", unit="GB", min=0, max=256)
_s("VRAM_OUTSIDE_WARN_GB", "memory", "Warn when others hold this much of the card", "float", "3", "0 turns the warning off.", unit="GB", min=0, max=256)
_s("EXPECT_GPU", "memory", "Graphics card ComfyUI must be on", "text", "", "Part of its name, for example 4060. Blank checks nothing. This is "
   "media-gen's own check; ComfyUI has one with the same name in the app's YAML.")
_s("VOICE_FORCE_OFFLOAD", "memory", "Unload the voice model after each line", "switch", "0", "")
_s("FREE_BEFORE_DECODE", "memory", "Free the card before large decodes", "switch", "1", "")
_s("FREE_BEFORE_SAMPLING", "memory", "Free the card before sampling", "switch", "0", "Measured in 5.65.2: no gain.")
_s("FREE_BEFORE_SAMPLING_MODELS", "memory", "More models to free the card for", "list", "", "Starts of file names, separated by commas. Only with the "
   "setting above on.")
_s("ATTN_BACKEND", "memory", "Fast attention", "choice", "auto", "Comfy Kitchen INT8 attention.",
   choices={"auto": "Large video models", "all": "Every model", "off": "Off"})
_s("VAE_VIDEO_DTYPE", "memory", "Video decode precision", "choice", "bf16", "", choices={"bf16": "bf16", "fp16": "fp16", "fp32": "fp32", "default": "ComfyUI's own"})
_s("GRAPHICS_WORKERS", "memory", "Browsers that draw animations", "int", None, "", min=1, max=32)
_s("CAPTION_THREADS", "memory", "Processor threads for speech recognition", "int", "8", "", min=1, max=128)
_s("LOG_BUFFER_LINES", "memory", "Log lines kept for the Logs page", "int", "3000", "", min=100, max=100000)

# ------------------------------------------------------------------ uploads and links
_s("PUBLIC_BASE_URL", "uploads", "Address in download links", "url", "http://localhost:8190", "The address people and chat programs reach this "
   "server at. Links already given out keep the old one.", required=True, bare=True)
_s("URLS_FROM_REQUEST", "uploads", "Use the address a chat program came in on", "switch", "1", "Off: every link uses the address above.")
_s("MAX_UPLOAD_MB", "uploads", "Largest file", "int", "500", "", unit="MB", min=1, max=100000)
_s("UPLOAD_MAX_FILES", "uploads", "Files in one upload", "int", "200", "", min=1, max=10000)
_s("UPLOAD_MAX_TOTAL_MB", "uploads", "Largest upload in all", "int", "4096", "", unit="MB", min=1, max=1000000)
_s("JSON_UPLOAD_MB", "uploads", "Largest upload sent as JSON", "int", "64", "Held in memory while it is read.", unit="MB", min=1, max=4096)
_s("FETCH_TOTAL_SECONDS", "uploads", "Longest download of a link", "float", "300", "", unit="seconds", min=5, max=7200)
_s("COMFY_UI_URL", "uploads", "ComfyUI's page for people", "url", "", "Only a link in the console.")
_s("COMFY_HOST_DIR", "uploads", "ComfyUI's folder on the server", "text", "", "Only shown in the console's hints.")

# ------------------------------------------------------------------ clean-up
_s("LIB_TRASH_KEEP_DAYS", "cleanup", "Keep deleted library files", "float", "7", "0 keeps them until you empty the trash.", unit="days", min=0, max=3650)
_s("TRASH_KEEP_DAYS", "cleanup", "Keep removed model files", "float", "7", "0 keeps them until you empty the trash.", unit="days", min=0, max=3650)
_s("JOB_KEEP_DAYS", "cleanup", "Keep finished jobs in the list", "float", "0", "0 keeps them for good. Older jobs leave the list; their files stay. Jobs in a project "
   "and in private libraries are always kept. A job that left the list can't be retried or edited by its id.", unit="days", min=0, max=3650)
_s("WORK_KEEP_DAYS", "cleanup", "Keep parts of failed jobs", "float", "3", "A retry goes on from them.", unit="days", min=0, max=3650)
_s("MIN_FREE_GB", "cleanup", "Refuse jobs below this much free disk", "float", "5", "", unit="GB", min=0, max=10000)

# ------------------------------------------------------------------ services
for _n, _l, _d, _h in (("COMFY_URL", "ComfyUI", "http://comfyui:8188", ""),
                       ("LEVO_URL", "LeVo (songs)", "", "Blank turns its tools off."),
                       ("SINGER_URL", "Singer (stems, covers, parody)", "", "Blank turns its tools off."),
                       ("RIG_URL", "Rig (UniRig and Blender)", "", "Blank turns its tools off."),
                       ("PUPPET_URL", "Puppet (animation)", "", "Blank turns its tools off."),
                       ("SLICER_URL", "Slicer (3D prints)", "", "Blank: prints are made without the printer's settings and a test slice.")):
    _s(_n, "services", _l, "url", _d, _h, idle=True, private=True, required=_n == "COMFY_URL")

# ------------------------------------------------------------------ 3D printing
_s("PRINT_FILAMENTS", "print", "Filaments loaded in the printer", "list", "", "Up to four, in order, by colour and kind: white, black, red PETG, #1F4FC4. "
   "One can be the support: dissolvable support (PVA), BVOH, support for PLA. A chat can set this too: say what is loaded. Used when a print names none; blank picks colours that suit the object.")
_s("PRINT_OWNED", "print", "All filaments you own", "list", "", "By colour and kind, as many as you have (up to 40). Each print then picks the four that suit it best, and says what to load. "
   "A chat can set this too. Blank: prints use what is loaded.")
_s("PRINT_MATERIAL", "print", "Usual plastic", "choice", "PLA", "For filaments that name none.",
   choices={m: m for m in ("PLA", "PLA Matte", "PLA Silk", "PETG", "PETG HF", "TPU", "ABS", "ASA")})
_s("PRINT_GAP", "print", "Room between fitting parts", "float", "0.3", "On each side, for parts that slide into each other, threads, nuts and pins. Print the fit test (3D print, "
   "way: fit test) and enter the number of the first hole its pin slides through.", unit="mm", min=0.05, max=1)

# ------------------------------------------------------------------ tools for chat (mcp_compat.CHAT_GROUPS)
for _n, _l, _h in (("CHAT_TOOLS_FILMS", "Finished videos", "About 6,300 tokens."),
                   ("CHAT_TOOLS_PICTURES", "Pictures and graphics", "About 5,300 tokens."),
                   ("CHAT_TOOLS_VIDEO", "Video clips and editing", "About 8,700 tokens."),
                   ("CHAT_TOOLS_VOICE", "Voices and speech", "About 2,800 tokens."),
                   ("CHAT_TOOLS_MUSIC", "Music and sound", "About 4,000 tokens."),
                   ("CHAT_TOOLS_SONGS", "Songs and parody", "About 3,000 tokens."),
                   ("CHAT_TOOLS_GAME", "Game assets", "About 2,000 tokens."),
                   ("CHAT_TOOLS_MODELS3D", "3D models", "About 12,600 tokens."),
                   ("CHAT_TOOLS_PRINT", "3D printing", "About 6,900 tokens."),
                   ("CHAT_TOOLS_READ", "Transcribe and review", "About 2,000 tokens.")):
    _s(_n, "chat", _l, "switch", "1", _h)

# ------------------------------------------------------------------ access
_s("GUI_PASSWORD", "access", "Console password", "secret", "", "Changing it signs out every other browser.")
_s("MCP_TOKEN", "access", "Token for chat programs", "secret", "", "Give Foundry-Router the same token, or its tool calls are refused at once. "
   "Without a console password the console asks for this token.")
_s("CONSOLE_OPEN", "access", "Leave the console open when only the token is set", "switch", "0", "")
_s("ALLOWED_HOSTS", "access", "Host names chat programs may use", "list", "*", "With port, separated by commas. * allows every name.")
_s("UI_HOSTS", "access", "More host names for the console", "list", "", "Separated by commas. Addresses made of numbers always work.")
_s("TRUSTED_PROXY", "access", "Reverse proxy", "list", "", "Its address or network. Only it may then say which client a sign-in came from.")
_s("LOGIN_MAX_HOUR", "access", "Wrong passwords allowed an hour", "int", "60", "All clients together. 0 is no limit.", min=0, max=100000)
_s("FETCH_ALLOW_HOSTS", "access", "Inside hosts links may point to", "list", "", "For example a NAS with pictures. Links to other inside addresses are refused.")
_s("LOG_CONTAINERS", "access", "Containers on the Logs page", "list", "media-mcp,media-comfyui,media-levo", "Needs the Docker socket for all but media-mcp.")
_s("RESTART_CONTAINERS", "access", "Containers the console may restart", "list", "media-comfyui,media-levo", "Needs the Docker socket.")

# name -> why it cannot change while the server runs
_FOLDER = "a folder of the container; it changes together with the app's volumes"
_PROGRAM = "part of the image"
FIXED = {
    "PORT": "the server listens on it from the start; it changes together with the app's port mapping",
    "MCP_TRANSPORT": "decides how the server is started", "SERVE_SSE": "decides which addresses exist when the server starts",
    "NUMPY_MADVISE_HUGEPAGE": "NumPy reads it once, when it is loaded",
    "SELF_CONTAINER": "this container's own name in the YAML", "DOCKER_SOCK": "a mount of the container",
    **{k: _FOLDER for k in ("STATE_DIR", "OUTPUT_ROOT", "WORKFLOW_DIR", "COMFY_OUTPUT_SUBDIR", "COMFY_INPUT_DIR", "COMFY_MODELS_DIR",
                            "COMFY_CONTAINER_OUTPUT", "COMFY_APP_OUTPUT", "SINGER_DIR", "RIG_DIR", "PUPPET_DIR", "RECORDINGS_DIR")},
    **{k: _PROGRAM for k in ("FFMPEG_BIN", "FFPROBE_BIN", "FONT_DIR", "UI_DIR", "PYTHON")},
}
# read from the environment only as a starting value; changed on another page of the console, without a restart
ELSEWHERE = {"NOTIFY_NTFY_URL": "Connect", "NOTIFY_WEBHOOK_URL": "Connect"}


# ------------------------------------------------------------------ the saved file
def _file() -> Path:
    return Path(os.environ.get("STATE_DIR", "/state")) / "settings.json"


def load() -> None:
    """Put the saved values into the environment. Called once, before the server's other modules are imported. A value
    that is no longer valid is left out (the YAML's applies) and named in the log."""
    with LOCK:
        if not _yaml:
            _yaml.update({n: os.environ.get(n) for n in LIVE})
        try:
            data = json.loads(_file().read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log.warning("settings.json could not be read (%s); the app's YAML applies", type(exc).__name__)
            return
        for name, val in (data.items() if isinstance(data, dict) else ()):
            if name not in LIVE:
                continue
            try:
                _saved[name] = clean(name, val)
            except ValueError as exc:
                log.warning("saved setting left out: %s", exc)
                continue
            os.environ[name] = _saved[name]


def _write(data: dict) -> None:
    f = _file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)        # it holds keys
    with os.fdopen(fd, "w", encoding="utf-8") as h:
        json.dump(data, h, indent=1, sort_keys=True)
    os.chmod(tmp, 0o600)
    os.replace(tmp, f)


# ------------------------------------------------------------------ checking a value
def clean(name: str, val) -> str:
    """The value as the environment text the modules read, or ValueError with a sentence for the person."""
    d = LIVE[name]
    kind, label = d["kind"], d["label"]
    if isinstance(val, bool):
        val = "1" if val else "0"
    if not isinstance(val, (str, int, float)):
        raise ValueError(f"{label}: a single value is needed")
    v = str(val).strip()
    if any(ord(c) < 32 for c in v) and kind != "json" or "\0" in v:
        raise ValueError(f"{label}: line breaks and control characters are not allowed")
    if len(v) > 4000:
        raise ValueError(f"{label}: too long")
    if kind == "switch":
        low = v.lower()
        if low not in ("1", "0", "on", "off", "true", "false", "yes", "no"):
            raise ValueError(f"{label}: on or off")
        return "1" if low in ("1", "on", "true", "yes") else "0"
    if kind == "choice":
        if v not in d["choices"]:
            raise ValueError(f"{label}: pick one of {', '.join(d['choices'].values())}")
        return v
    if kind in ("int", "float"):
        try:
            num = float(v)
            if kind == "int" and num != int(num):
                raise ValueError
        except (ValueError, OverflowError):
            raise ValueError(f"{label}: a {'whole ' if kind == 'int' else ''}number is needed") from None
        if not d["min"] <= num <= d["max"]:                 # also refuses nan
            raise ValueError(f"{label}: between {d['min']:g} and {d['max']:g}")
        return str(int(num)) if kind == "int" else f"{num:.10g}"
    if kind == "url":
        if not v:
            if d.get("required"):
                raise ValueError(f"{label}: an address is needed")
            return ""
        try:
            u = urlsplit(v)
            good = u.scheme in ("http", "https") and u.hostname and (u.port or 1) and not any(c.isspace() for c in v)
        except ValueError:
            good = False
        if not good:
            raise ValueError(f"{label}: an address like http://name:port is needed")
        if u.username or u.password or u.query or u.fragment:
            raise ValueError(f"{label}: only the address, without a user name, ? or #")
        v = v.rstrip("/")
        if name == "PROMPT_LLM_URL":
            v = v.removesuffix("/chat/completions").rstrip("/")
            if not urlsplit(v).path:                        # Foundry-Router's address as its own pages show it
                v += "/v1"
        return v
    if kind == "json":
        if not v:
            return ""
        try:
            ok = isinstance(json.loads(v), dict)
        except ValueError:
            ok = False
        if not ok:
            raise ValueError(f"{label}: a JSON object is needed, like {{\"top_p\": 0.9}}")
        return v
    if kind == "list":
        v = ",".join(x.strip() for x in v.split(",") if x.strip())
        if name == "TRUSTED_PROXY":
            import ipaddress
            for x in filter(None, v.split(",")):
                try:
                    ipaddress.ip_network(x, strict=False)
                except ValueError:
                    raise ValueError(f"{label}: {x} is not an address or network") from None
        return v
    if kind == "secret" and not v.isascii():
        raise ValueError(f"{label}: only plain letters, digits and signs")   # it travels in a request header
    return v


def origin(url: str) -> tuple:
    u = urlsplit(url or "")
    return u.scheme.lower(), (u.hostname or "").lower(), u.port or (443 if u.scheme.lower() == "https" else 80)


# ------------------------------------------------------------------ changing values
def _env_lines(file: str) -> list:
    """The module-level assignments of a file that read the environment: [(node, words in it, names it reads, names it
    sets)], in order."""
    if file not in _parsed:
        out = []
        for node in ast.parse(Path(file).read_text(encoding="utf-8")).body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
                continue
            inner = list(ast.walk(node))
            if not any(isinstance(n, ast.Attribute) and n.attr == "environ"
                       or isinstance(n, ast.Name) and n.id.startswith("_env_") for n in inner):
                continue
            out.append((node, {n.value for n in inner if isinstance(n, ast.Constant) and isinstance(n.value, str)},
                        {n.id for n in inner if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)},
                        {n.id for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
                         for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}))
        _parsed[file] = out
    return _parsed[file]


def _apply(names: set) -> list:
    """Run again every module-level line that reads one of these settings, or a value such a line has just set.
    Returns [(module, name, value before)] to undo it with."""
    undo = []
    try:
        for mod in list(sys.modules.values()):
            file = getattr(mod, "__file__", None)
            if not file or Path(file).resolve().parent != HERE or not str(file).endswith(".py") or mod is sys.modules[__name__]:
                continue
            fresh: set = set()
            for node, words, reads, sets in _env_lines(file):
                if not (words & names or reads & fresh):
                    continue
                g = vars(mod)
                undo += [(mod, k, g[k]) for k in sets if k in g]
                exec(compile(ast.Module(body=[node], type_ignores=[]), file, "exec"), g)  # noqa: S102  our own source line
                fresh |= sets
    except Exception:
        _undo(undo)
        raise
    return undo


def _undo(done: list) -> None:
    for mod, key, val in reversed(done):
        setattr(mod, key, val)


def _put_env(name: str, val: Optional[str]) -> None:
    if val is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = val


def change(changes: dict) -> list:
    """Set settings now and for every later start. {name: value}; None goes back to the app's YAML. All or nothing.
    Returns the names whose value is now different."""
    unknown = [k for k in changes if k not in LIVE]
    if unknown:
        why = "; ".join(f"{k}: {FIXED[k]}" for k in unknown if k in FIXED)
        raise ValueError(f"these need a change in the app's YAML and a restart ({why})" if why else
                         f"no such setting: {', '.join(map(str, unknown))}")
    new = {k: None if v is None else clean(k, v) for k, v in changes.items()}
    with LOCK:
        before = {k: os.environ.get(k) for k in new}
        before_url = os.environ.get("PROMPT_LLM_URL")
        if "PROMPT_LLM_URL" in new and "PROMPT_LLM_KEY" not in new:
            target = new["PROMPT_LLM_URL"] if new["PROMPT_LLM_URL"] is not None else _yaml.get("PROMPT_LLM_URL")
            if origin(target or "") != origin(before["PROMPT_LLM_URL"] or ""):
                # the key belongs to the server it was given for: never send it to another one
                back = new["PROMPT_LLM_URL"] is None or origin(target or "") == origin(_yaml.get("PROMPT_LLM_URL") or "")
                new["PROMPT_LLM_KEY"] = None if back else ""
                before["PROMPT_LLM_KEY"] = os.environ.get("PROMPT_LLM_KEY")
        if new.get("PROMPT_LLM_KEY", "") is None:       # "undo": the YAML's key is for the YAML's address only
            target = new.get("PROMPT_LLM_URL") or (_yaml.get("PROMPT_LLM_URL") if "PROMPT_LLM_URL" in new else before_url)
            if origin(target or "") != origin(_yaml.get("PROMPT_LLM_URL") or ""):
                new["PROMPT_LLM_KEY"] = ""
        saved = {k: v for k, v in _saved.items() if k not in new}
        saved.update({k: v for k, v in new.items() if v is not None})
        after = {k: _yaml.get(k) if v is None else v for k, v in new.items()}
        changed = [k for k in new if (after[k] if after[k] is not None else LIVE[k]["default"])
                   != (before[k] if before[k] is not None else LIVE[k]["default"])]
        for k, v in after.items():
            _put_env(k, v)
        done: list = []
        try:
            done = _apply(set(new))
            _write(saved)
        except Exception:
            _undo(done)
            for k, v in before.items():
                _put_env(k, v)
            raise
        _saved.clear()
        _saved.update(saved)
        for hook in HOOKS:
            try:
                hook(set(changed), before)
            except Exception:  # noqa: BLE001        the value is set; one follow-up must not report it as failed
                log.exception("a follow-up to a settings change failed")
    if changed:
        log.info("settings changed on the console: %s", ", ".join(sorted(changed)))
    return changed


def current(name: str) -> Optional[str]:
    val = os.environ.get(name)
    return LIVE[name]["default"] if val is None else val


def _shown(d: dict, val: Optional[str]):
    if val is None or d["kind"] != "switch":
        return val
    on = val.strip().lower()
    # the modules read a switch in two ways; an odd word in the YAML counts as they count it
    return "1" if on in ("1", "on", "true", "yes") or (on not in ("0", "off", "false", "no", "") and d["default"] == "1") else "0"


def listing() -> dict:
    """What the Settings page shows. A secret only says whether it is set."""
    with LOCK:
        rows = []
        for name, d in LIVE.items():
            row = {k: v for k, v in d.items() if k not in ("private", "bare")}
            if "choices" in d:
                row["choices"] = [{"value": k, "label": v} for k, v in d["choices"].items()]
            row["source"] = "page" if name in _saved else "yaml" if _yaml.get(name) is not None else "default"
            if d["kind"] == "secret":
                row["set"], row["yaml_set"] = bool(current(name)), bool(_yaml.get(name))
            else:
                row["value"], row["yaml"] = _shown(d, current(name)), _shown(d, _yaml.get(name))
            rows.append(row)
        return {"groups": [{"key": k, "title": t, "help": h} for k, t, h in GROUPS], "settings": rows,
                "fixed": [{"name": k, "why": v, "value": os.environ.get(k)} for k, v in FIXED.items() if k != "PYTHON"]}


def on_change(fn: Callable) -> Callable:
    HOOKS.append(fn)
    return fn
