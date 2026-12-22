"""
studio: the editing side of media-gen (v5.5). Everything here runs on the CPU in the server's "light" lane, beside the
GPU queue, so captions or a thumbnail never wait behind a long video render.

  make_graphic (animate=true)      title cards, lower thirds, thumbnails, infographics, charts, memes, kinetic text
                                   (HTML templates in graphics.html, rendered by headless Chromium: real text, any size)
  add_captions                     word-timed captions burned in (Shorts-style pop, karaoke, clean, boxed) + .srt/.vtt;
                                   speech via faster-whisper, lyrics aligned to the audio, or exact parody line timing
  edit_video                       one timeline: clips and stills (pan/zoom), transitions, overlays, text, audio tracks
                                   with music ducked under speech, loudness for YouTube
  reformat_video                   16:9 <-> 9:16 / 1:1 / 4:5 with face-following crop, blurred fill or letterbox,
                                   platform presets (Shorts, Reels, TikTok, YouTube)
  check_text                       OCR an image (or a video frame) and compare it with the text it should show

Registered from server.py: register(S) receives the server module and uses its job queue, media resolver and file
helpers, so these tools behave exactly like the rest (job_id now, files later via media_check_job).
"""
from __future__ import annotations

import difflib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Literal, Optional

S = None  # the server module, set by register()

HERE = Path(__file__).resolve().parent
GRAPHICS_HTML = HERE / "graphics.html"
FONT_DIR = Path(os.environ.get("FONT_DIR", str(HERE / "fonts")))
CAPTION_MODEL = os.environ.get("CAPTION_MODEL", "small")        # faster-whisper size: base, small, medium, large-v3
CAPTION_THREADS = int(os.environ.get("CAPTION_THREADS", "8"))

SIZES = {"landscape": (1920, 1080), "vertical": (1080, 1920), "square": (1080, 1080), "portrait": (1080, 1350),
         "thumbnail": (1280, 720),
         "hd": (1280, 720), "hd_vertical": (720, 1280), "sd": (854, 480), "sd_vertical": (480, 854), "sd_square": (720, 720)}
TEMPLATES = ("title", "lower_third", "quote", "thumbnail", "list", "steps", "stats", "chart", "timeline", "comparison",
             "meme", "text", "kinetic", "code", "end_card", "caption_bar", "callout", "comic")
GRAPHICS_WORKERS = max(1, int(os.environ.get("GRAPHICS_WORKERS", str(min(4, max(1, (os.cpu_count() or 4) // 4))))))
TRANSITIONS = ("cut", "fade", "fadeblack", "fadewhite", "dissolve", "slideleft", "slideright", "slideup", "slidedown",
               "wipeleft", "wiperight", "circleopen", "smoothleft", "pixelize", "radial")
MOTIONS = ("zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down", "none")
POSITIONS = ("center", "top", "bottom", "left", "right", "top_left", "top_right", "bottom_left", "bottom_right", "full")
PLATFORMS = {   # size, fps, loudness target (LUFS), longest length the platform takes (s; check their current limits)
    "shorts": ("vertical", 30, -14, 180), "reels": ("vertical", 30, -14, 180), "tiktok": ("vertical", 30, -14, 600),
    "youtube": ("landscape", 30, -14, None), "none": (None, None, None, None),
}

# ffmpeg turns RGB pictures into video with the BT.601 matrix unless told otherwise, and players read untagged HD
# video as BT.709: greens come out darker and reds drift orange. Every picture and rendered graphic is therefore
# converted with BT.709 explicitly, and what is made from them is tagged as such.
TO709 = "scale=out_color_matrix=bt709:out_range=tv"
# 5.63.0: the range is tagged too (everything written here is limited-range yuv420p)
TAG709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
# 5.63.0: work files between the steps of a pipeline are lossless (x264 at qp 0, PCM sound in .mkv), so the picture is
# compressed once, in the delivered file, instead of once per step (a film shot went through 6-7 lossy encodes and its
# sound through up to 6 AAC encodes).
# 5.63.0: a clip made from PNG frames for or by a video model keeps ffmpeg's BT.601 matrix (ComfyUI reads an untagged
# or BT.601 clip that way with any PyAV; older ones ignore a BT.709 tag) and now says so, at any size. to709() converts
# it when it enters a timeline or is re-encoded for delivery.
TAG601 = ["-colorspace", "smpte170m", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
MEZZ_V = ["-c:v", "libx264", "-preset", "fast", "-qp", "0", "-pix_fmt", "yuv420p"]
MEZZ_A = ["-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2"]
MASTERS: set = set()     # 5.63.0: lossless masters written by render_timeline(master=True), see deliver()


def color_matrix(src) -> str:
    """The matrix a video file says it uses ("bt709", "smpte170m"...), or "" when it does not say."""
    try:
        res = subprocess.run([S.FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_space",
                              "-of", "csv=p=0", str(src)], capture_output=True, text=True, timeout=30)
        val = (res.stdout or "").strip().split("\n")[0].strip().lower()
        return "" if val in ("", "unknown", "unspecified", "n/a") else val
    except Exception:  # noqa: BLE001
        return ""


def color_info(src) -> dict:
    """5.63.0: {"matrix", "range", "height", "tagged", "codec", "pix_fmt"} of a video file's picture, read in one
    ffprobe call. tagged: the file says its matrix itself. matrix is what the
    file says ("bt709", "bt601" for smpte170m/bt470bg, ...); a file that does not say is taken as "bt601" below 720
    lines (what ffmpeg and older ComfyUI builds write from RGB frames when not told otherwise) and as "bt709" from 720
    lines up (what players assume)."""
    out = {"matrix": "bt709", "range": "tv", "height": 0, "tagged": True, "codec": "", "pix_fmt": ""}
    try:
        res = subprocess.run([S.FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=codec_name,height,color_space,color_range,pix_fmt", "-of", "json", str(src)],
                             capture_output=True, text=True, timeout=30)
        st = ((json.loads(res.stdout or "{}").get("streams") or [{}])[0])
        out["height"] = int(st.get("height") or 0)
        out["codec"] = str(st.get("codec_name") or "")
        out["pix_fmt"] = str(st.get("pix_fmt") or "")
        m = str(st.get("color_space") or "").lower()
        if m in ("smpte170m", "bt470bg"):
            out["matrix"] = "bt601"
        elif m in ("", "unknown", "unspecified", "n/a"):
            out["matrix"] = "bt601" if 0 < out["height"] < 720 else "bt709"
            out["tagged"] = False
        else:
            out["matrix"] = m
        if str(st.get("color_range") or "").lower() in ("pc", "jpeg") or str(st.get("pix_fmt") or "").startswith("yuvj"):
            out["range"] = "pc"
    except Exception:  # noqa: BLE001
        pass
    return out


def to709(src) -> tuple:
    """5.63.0: (filter step ending in a comma, or "", and the output colour tags) for re-encoding a video file's
    picture. A BT.601 clip (every SD clip made here from PNG frames before 5.63.0, and untagged SD video in general)
    was scaled into HD timelines as it was and then shown with the BT.709 matrix: green (40,180,60) came out as
    (28,158,56). It is converted to BT.709 here and the result is always tagged. Wide-gamut files are left alone."""
    ci = color_info(src)
    if ci["matrix"] == "bt601":
        return "scale=in_color_matrix=bt601:out_color_matrix=bt709:out_range=tv,format=yuv420p,", list(TAG709)
    if ci["matrix"] == "bt709":
        return ("scale=in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                if ci["range"] == "pc" else ""), list(TAG709)
    return "", []


def copy_tags(src) -> list:
    """5.63.0: for a stream copy (-c:v copy) of an H.264 file that does not say its colours: the bitstream filter
    arguments that write the tags without re-encoding (what color_info takes the file as, which is also what players
    assume: BT.601 below 720 lines, BT.709 from there up). [] when the file already says, or is not H.264."""
    ci = color_info(src)
    if ci["tagged"] or ci["codec"] != "h264" or ci["matrix"] not in ("bt601", "bt709"):
        return []
    return ["-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients="
            f"{6 if ci['matrix'] == 'bt601' else 1}:video_full_range_flag={1 if ci['range'] == 'pc' else 0}"]


def keep_tags(src) -> list:
    """5.63.0: the colour tags a video file carries, as encoder arguments, for a work copy whose picture is not
    converted (a part cut for a ComfyUI step): ffmpeg 5.1 does not carry them over by itself, and ComfyUI reads an
    untagged copy of a BT.709 clip as BT.601."""
    ci = color_info(src)
    if not ci["tagged"]:
        return []
    rng = ["-color_range", "pc" if ci["range"] == "pc" else "tv"]
    if ci["matrix"] == "bt601":
        return ["-colorspace", "smpte170m", *rng]
    if ci["matrix"] == "bt709":
        return ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", *rng]
    return []


def encode_delivery(src: Path, out: Path, what: str = "final encode") -> Path:
    """5.63.0: a lossless work file (picture) with its finished AAC sound -> the delivered .mp4: the one lossy picture
    encode, at the timeline's usual settings; the sound is copied."""
    pre, tags = to709(src)
    S._ffmpeg_ok("-i", str(src), "-map", "0:v:0", "-map", "0:a?", *(["-vf", pre.rstrip(",")] if pre else []),
                 "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", *(tags or TAG709),
                 "-c:a", "copy", "-movflags", "+faststart", str(out), what=what)
    return Path(out)


def deliver(raw: Path, out: Path, what: str = "final encode") -> Path:
    """5.63.0: a lossless master from render_timeline(master=True) becomes the delivered .mp4 (encode_delivery); any
    other file is only moved, as before."""
    raw, out = Path(raw), Path(out)
    if str(raw) not in MASTERS:
        shutil.move(str(raw), out)
        return out
    encode_delivery(raw, out, what)
    MASTERS.discard(str(raw))
    raw.unlink(missing_ok=True)
    return out



# ------------------------------------------------------------------ small helpers
def _hex(color: Optional[str], default: str) -> str:
    c = (color or "").strip().lstrip("#")
    if re.fullmatch(r"[0-9a-fA-F]{3}", c):
        c = "".join(ch * 2 for ch in c)
    return "#" + (c.lower() if re.fullmatch(r"[0-9a-fA-F]{6}", c) else default.lstrip("#"))


def _work(jid: str) -> Path:
    d = S.STATE_DIR / "work" / jid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cancelled(jid: str) -> bool:
    return (S._get(jid) or {}).get("status") == "cancelled"


def _media_any(ref, label: str, kinds=("video", "image")) -> tuple[str, str]:
    """Resolve a reference that may be a video or an image (or audio). Returns (path, kind)."""
    first_err = None
    for k in kinds:
        try:
            return S._media(ref, k, label), k
        except ValueError as exc:
            first_err = first_err or exc
            if "is required" in str(exc) or "not a reference I understand" in str(exc) or "no job with id" in str(exc) \
                    or "wait until it is done" in str(exc):
                raise
    raise first_err or ValueError(f"{label}: not found")


def _even(n: float) -> int:
    return max(2, int(round(n / 2)) * 2)


def _ts_ass(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _ts_srt(t: float, sep: str = ",") -> str:
    t = max(0.0, t)
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _done(jid: str, job: dict, files: dict, main: Path, notes: Optional[list] = None, **extra) -> None:
    notes = list(notes or []) + [n for n in (LEVEL_NOTES.get() or []) if n not in (notes or [])]
    # 5.51: keep the notes added while it ran (another process on the graphics card, text read-back...)
    notes = [n for n in ((S._get(jid) or {}).get("notes") or []) if n not in notes] + notes
    info = S._probe(main) if main.suffix.lower() in (".mp4", ".mov", ".webm") else {}
    S._sidecar(main, job, **({"video": info} if info else {}), **extra)
    S._update(jid, status="done", finished=S.now(), files=files, progress=None, notes=notes or [],
              **({"video": info} if info else {}), **extra)


# ------------------------------------------------------------------ graphics renderer (headless Chromium)
class Renderer:
    """One Chromium for the length of a job. Templates are pure functions of time (seek), so frames are exact."""

    def __init__(self):
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self.browser = self._pw.chromium.launch(args=["--disable-gpu", "--font-render-hinting=none", "--disable-dev-shm-usage",
                                                      "--allow-file-access-from-files"])

    def close(self):
        try:
            self.browser.close()
        finally:
            self._pw.stop()

    def open(self, spec: dict, work: Path):
        """Load the template page for spec (images copied next to it) and wait until fonts and images are ready."""
        spec = dict(spec)
        for key in ("image", "logo"):
            if spec.get(key):
                src = Path(spec[key])
                dst = work / f"{key}{src.suffix.lower()}"
                if src.resolve() != dst.resolve():
                    shutil.copyfile(src, dst)
                spec[key] = dst.name
        html = GRAPHICS_HTML.read_text().replace(
            "<script>\nconst SPEC", "<script>window.__SPEC__=" + json.dumps(spec) + ";</script>\n<script>\nconst SPEC", 1)
        page_path = work / f"page_{os.getpid()}_{threading.get_ident()}.html"
        page_path.write_text(html)
        page = self.browser.new_page(viewport={"width": spec["w"], "height": spec["h"]}, device_scale_factor=1)
        page.goto(page_path.as_uri())
        page.wait_for_function("window.__READY__ === true", timeout=30000)
        return page

    def still(self, spec: dict, work: Path, out: Path) -> Path:
        page = self.open(spec, work)
        try:
            page.evaluate("seek(0, true)")
            page.screenshot(path=str(out), type="png", omit_background=bool(spec.get("transparent")))
            try:                                        # layout notes the page left (e.g. a crowded comic panel)
                self.last_notes = list(page.evaluate("window.__NOTES__ || []"))
                self.last_tails = list(page.evaluate("window.__TAILS__ || []"))
                self.last_bubbles = list(page.evaluate("window.__BUBBLES__ || []"))
                self.last_taillog = list(page.evaluate("window.__TAILLOG__ || []"))
            except Exception:  # noqa: BLE001
                self.last_notes, self.last_tails, self.last_bubbles, self.last_taillog = [], [], [], []
        finally:
            page.close()
        return out

    def animation(self, spec: dict, work: Path, out: Path, fps: int, jid: Optional[str] = None,
                  progress=None, frames: Optional[int] = None) -> Path:
        """Capture spec frame by frame. Long animations are split over GRAPHICS_WORKERS Chromium processes."""
        frames = frames or max(1, int(round(spec["duration"] * fps)))
        if GRAPHICS_WORKERS > 1 and frames >= 90:
            return render_parallel(spec, work, out, fps, frames, jid, progress)
        return self._frames(spec, work, out, fps, 0, frames, jid, progress, frames)

    def _frames(self, spec: dict, work: Path, out: Path, fps: int, first: int, last: int, jid=None, progress=None,
                total: Optional[int] = None, tick=None) -> Path:
        transparent = bool(spec.get("transparent"))
        frames = last - first
        if transparent:
            enc = ["-vf", f"{TO709},format=yuva444p10le", "-c:v", "prores_ks", "-profile:v", "4444",
                   "-pix_fmt", "yuva444p10le", "-vendor", "apl0", *TAG709]
        elif spec.get("_mezz"):                  # 5.63.0: a scene inside a longer video: a lossless work file
            enc = ["-vf", f"{TO709},format=yuv420p", *MEZZ_V, *TAG709]
        else:
            enc = ["-vf", f"{TO709},format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                   "-pix_fmt", "yuv420p", *TAG709, "-movflags", "+faststart"]
        proc = subprocess.Popen([S.FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate",
                                 str(fps), "-i", "-", *enc, "-r", str(fps), str(out)], stdin=subprocess.PIPE,
                                stderr=subprocess.PIPE)
        page = self.open(spec, work)
        try:
            for i in range(first, last):
                if (jid or progress) and i % 30 == 0:
                    if jid and _cancelled(jid):
                        raise S.JobCancelled()
                    (progress or (lambda m: S._update(jid, progress=m)))(f"frame {i + 1} of {total or frames}")
                if tick:
                    tick(i)
                page.evaluate(f"seek({i / fps:.5f}, false)")
                proc.stdin.write(page.screenshot(type="png" if transparent else "jpeg",
                                                 **({} if transparent else {"quality": 95}),
                                                 omit_background=transparent))
        finally:
            page.close()
            try:
                proc.stdin.close()
            except OSError:
                pass
            err = proc.stderr.read().decode(errors="replace")
            proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"encoding the animation failed: {err[-400:]}")
        return out


def render_parallel(spec: dict, work: Path, out: Path, fps: int, frames: int, jid=None, progress=None) -> Path:
    """Split the frames over several worker processes (one Chromium each), then join the chunks without re-encoding."""
    n = max(1, min(GRAPHICS_WORKERS, frames // 45))
    transparent = bool(spec.get("transparent"))
    ext = out.suffix
    bounds = [round(frames * k / n) for k in range(n + 1)]
    spec = dict(spec)
    for key in ("image", "logo"):                 # copy once here, so the workers don't race to copy the same file
        if spec.get(key):
            src = Path(spec[key])
            dst = work / f"{key}{src.suffix.lower()}"
            if src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
            spec[key] = str(dst)
    spec_path = work / f"spec_{os.getpid()}_{threading.get_ident()}.json"
    spec_path.write_text(json.dumps(spec))
    procs, chunks = [], []
    for k in range(n):
        chunk = work / f"chunk_{threading.get_ident()}_{k:02d}{ext}"
        chunks.append(chunk)
        procs.append(subprocess.Popen(
            [os.environ.get("PYTHON") or sys.executable, str(Path(__file__).resolve()), "render-chunk", str(spec_path), str(work),
             str(chunk), str(fps), str(bounds[k]), str(bounds[k + 1]), S.FFMPEG if S else "ffmpeg"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    done = [0] * n

    def reader(k):
        for line in procs[k].stdout:
            if line.startswith("frame "):
                done[k] = int(line.split()[1])
    threads = [threading.Thread(target=reader, args=(k,), daemon=True) for k in range(n)]
    for t in threads:
        t.start()
    try:
        while any(p.poll() is None for p in procs):
            if jid and _cancelled(jid):
                raise S.JobCancelled()
            msg = f"frame {sum(done)} of {frames} ({n} renderers)"
            if progress:
                progress(msg)
            elif jid:
                S._update(jid, progress=msg)
            threading.Event().wait(1.0)
        for p in procs:
            if p.returncode != 0:
                raise RuntimeError("rendering the animation failed: " + (p.stderr.read() or "")[-400:])
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        spec_path.unlink(missing_ok=True)
    lst = work / f"chunks_{threading.get_ident()}.txt"
    lst.write_text("".join(f"file '{c.resolve().as_posix()}'\n" for c in chunks))
    ff = S.FFMPEG if S else "ffmpeg"
    res = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                          "-c", "copy", *([] if transparent else ["-movflags", "+faststart"]), str(out)],
                         capture_output=True, text=True)
    for c in chunks:
        c.unlink(missing_ok=True)
    lst.unlink(missing_ok=True)
    if res.returncode != 0:
        raise RuntimeError(f"joining the animation chunks failed: {res.stderr[-400:]}")
    return out


def _chunk_main(argv: list[str]) -> None:
    """python3 studio.py render-chunk SPEC.json WORKDIR OUT FPS FIRST LAST FFMPEG  (one worker of render_parallel)."""
    global S
    spec_path, work, out, fps, first, last, ff = argv
    import types
    S = types.SimpleNamespace(FFMPEG=ff, JobCancelled=RuntimeError)
    r = Renderer()
    try:
        r._frames(json.loads(Path(spec_path).read_text()), Path(work), Path(out), int(fps), int(first), int(last),
                  tick=lambda i: (i - int(first)) % 10 == 0 and print(f"frame {i - int(first) + 1}", flush=True))
    finally:
        r.close()


def _graphic_spec(p: dict, w: int, h: int) -> dict:
    keys = ("template", "title", "subtitle", "text", "footer", "items", "columns", "chart", "unit", "image_mode",
            "theme", "font", "accent", "align", "transparent", "meme_style", "duration", "outro", "boxes", "shape",
            "spotlight", "step", "safe_bottom", "panels", "cells", "single", "zoom", "page", "title_y", "title_h")
    spec = {k: p.get(k) for k in keys if p.get(k) is not None}
    spec.update(w=w, h=h)
    ins = p.get("inputs") or {}
    if ins.get("image"):
        spec["image"] = ins["image"]
    if ins.get("logo"):
        spec["logo"] = ins["logo"]
    return spec


def run_graphic(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=S.now(), progress="drawing")
    w, h = SIZES[p["size"]]
    work = _work(jid)
    r = Renderer()
    try:
        dest = S._dest(job["library"], "image")
        out = dest / f"{job['name']}_{jid[:8]}.png"
        r.still(_graphic_spec(p, w, h), work, out)
        files = {"png": S._url(out)}
        notes = [f"{p['template']} graphic, {w}x{h}" + (", transparent background" if p.get("transparent") else "")]
        if p["size"] == "thumbnail" or p["template"] == "thumbnail":
            jpg = out.with_suffix(".jpg")      # YouTube wants thumbnails under 2 MB; a JPEG always is
            S._ffmpeg_ok("-i", str(out), "-q:v", "3", str(jpg), what="thumbnail jpeg")
            files["jpg"] = S._url(jpg)
            notes.append("Use the .jpg as the YouTube thumbnail (under 2 MB).")
        _done(jid, job, files, out, notes=notes, size=[w, h])
    finally:
        r.close()
        shutil.rmtree(work, ignore_errors=True)


def run_animate(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=S.now(), progress="starting the renderer")
    w, h = SIZES[p["size"]]
    work = _work(jid)
    r = Renderer()
    try:
        dest = S._dest(job["library"], "video")
        transparent = bool(p.get("transparent"))
        out = dest / f"{job['name']}_{jid[:8]}.{'mov' if transparent else 'mp4'}"
        r.animation(_graphic_spec(p, w, h), work, out, int(p["fps"]), jid)
        files = {"mov" if transparent else "mp4": S._url(out)}
        notes = [f"{p['template']} animation, {w}x{h}, {p['duration']:g} s at {p['fps']} fps"
                 + (" with a transparent background (ProRes 4444 .mov: use it as an overlay in edit_video)" if transparent else "")]
        _done(jid, job, files, out, notes=notes, size=[w, h])
    finally:
        r.close()
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ captions
_whisper = {"model": None, "name": None}
_whisper_models: dict = {}
_whisper_lock = threading.Lock()
CAPTION_FONTS = {"bold": "Anton", "modern": "Archivo Black", "condensed": "Bebas Neue", "comic": "Bangers", "clean": "Inter"}


def _norm_word(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower().replace("’", "'")).strip("'")


def _syl(word: str) -> int:
    w = _norm_word(word)
    if not w:
        return 1
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups) - (1 if w.endswith("e") and not w.endswith(("le", "ee")) and len(groups) > 1 else 0)
    return max(1, n)


GAP_PASS_MAX_S = 20 * 60      # files up to this long get a second listen without the voice filter


def _whisper_model(name: str, progress=None):
    """One faster-whisper model per size, loaded on first use and kept (call with _whisper_lock held)."""
    from faster_whisper import WhisperModel
    if name not in _whisper_models:
        if progress:
            progress(f"loading the speech model ({name}; downloads on first use)")
        _whisper_models[name] = WhisperModel(name, device="cpu", compute_type="int8",
                                             download_root=str(S.STATE_DIR / "models" / "whisper"),
                                             cpu_threads=CAPTION_THREADS)
    _whisper["model"], _whisper["name"] = _whisper_models[name], name
    return _whisper_models[name]


def transcribe_words(media: str, work: Path, language: str = "auto", progress=None, vad: bool = True,
                     speech_only: bool = False, *, initial_prompt: Optional[str] = None,
                     hotwords: Optional[str] = None, model: Optional[str] = None, keep_prob: bool = False,
                     audio_stream: Optional[int] = None) -> list[dict]:
    """[{w, s, e}] with word timings, from the audio of a video or audio file (faster-whisper on the CPU).
    speech_only drops segments Whisper itself rates as probably not speech (it invents words over knocks, music and
    noise): a high no-speech probability with a weak decode, or words it is mostly unsure of.
    initial_prompt / hotwords steer it toward names it would mishear (a game's glossary); model picks the size
    (default CAPTION_MODEL); keep_prob adds each word's probability as "p"; audio_stream picks one audio track
    (0-based among the file's audio streams) instead of the default one."""
    name = model or CAPTION_MODEL
    wav = work / ("speech16k.wav" if audio_stream is None else f"speech16k_a{int(audio_stream)}.wav")
    pick = [] if audio_stream is None else ["-map", f"0:a:{int(audio_stream)}"]
    S._ffmpeg_ok("-i", media, *pick, "-vn", "-ac", "1", "-ar", "16000", str(wav), what="audio for captions")
    with _whisper_lock:
        model = _whisper_model(name, progress)
        if progress:
            progress("listening")
        import numpy as np
        # decode with ffmpeg ourselves and hand over samples: faster-whisper's own decoder (PyAV) breaks across versions
        pcm = subprocess.run([S.FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(wav), "-f", "s16le", "-ac", "1",
                              "-ar", "16000", "-"], capture_output=True, check=True).stdout
        audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
        def run(use_vad: bool) -> list:
            extra = {}
            if initial_prompt:
                extra["initial_prompt"] = initial_prompt
            if hotwords:
                extra["hotwords"] = hotwords
            segments, _info = model.transcribe(audio, language=None if language in ("", "auto") else language,
                                               word_timestamps=True, vad_filter=use_vad, beam_size=5,
                                               condition_on_previous_text=False, **extra)
            got = []
            for seg in segments:
                if speech_only:
                    probs = [float(getattr(w, "probability", 1.0)) for w in seg.words or []]
                    mean_p = sum(probs) / len(probs) if probs else 0.0
                    if (seg.no_speech_prob > 0.6 or (seg.no_speech_prob > 0.3 and seg.avg_logprob < -0.8)
                            or mean_p < 0.35):
                        continue
                for w in seg.words or []:
                    text = w.word.strip()
                    if text:
                        got.append({"w": text, "s": float(w.start), "e": float(w.end)})
                        if keep_prob:
                            got[-1]["p"] = round(float(getattr(w, "probability", 0.0) or 0.0), 3)
            return got
        words = run(vad)
        if vad and speech_only and len(audio) <= 16000 * GAP_PASS_MAX_S:
            # the voice filter skips some voices altogether (round 14: a high, squeaky cartoon voice; three clear
            # lines came out as "No speech found"): a second listen without it fills the gaps, keeping only what
            # Whisper itself rates as speech
            if progress:
                progress("listening again without the voice filter")
            extra = [w for w in run(False)
                     if not any(o["s"] - 0.2 < (w["s"] + w["e"]) / 2 < o["e"] + 0.2 for o in words)]
            if extra:
                S.log.info("transcription: %d word(s) found only without the voice filter", len(extra))
                words = drop_echoes(sorted(words + extra, key=lambda w: w["s"]))
    return words


def drop_echoes(words: list) -> list:
    """A word that overlaps the next one in time and is the same word is dropped (round 17: the second listen added a
    lowercase "the" spanning the pause before "The", so the transcript read "the The", "it It" and "there There")."""
    norm = lambda t: re.sub(r"[^\w']", "", t).lower()
    out = []
    for k, w in enumerate(words):
        nx = words[k + 1] if k + 1 < len(words) else None
        if nx and norm(w["w"]) and norm(w["w"]) == norm(nx["w"]) and w["e"] > nx["s"] + 0.02:
            continue
        out.append(w)
    return out


def voice_segments(media: str) -> list:
    """[(start, end)] seconds of voice-like sound (Silero VAD; see voice_seconds)."""
    import numpy as np
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    pcm = subprocess.run([S.FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(media), "-vn", "-f", "s16le",
                          "-ac", "1", "-ar", "16000", "-"], capture_output=True, check=True).stdout
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    if audio.size < 1600:
        return []
    ts = get_speech_timestamps(audio, VadOptions(threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=300,
                                                 speech_pad_ms=0))
    return [(t["start"] / 16000.0, t["end"] / 16000.0) for t in ts]


def cut_voices(media: str, work: Path, dest: Path) -> Optional[str]:
    """The file with its voice-like parts silenced (short fades at each edge), or None."""
    segs = voice_segments(media)
    if not segs:
        return None
    # volume 0 inside each segment (padded 80 ms), ramped over 40 ms
    expr = "+".join(f"between(t,{max(0.0, a - 0.08):.3f},{b + 0.08:.3f})" for a, b in segs)
    out = Path(dest).with_name(Path(dest).stem + "_cut" + Path(dest).suffix)
    r = S._ffmpeg("-y", "-loglevel", "error", "-i", str(media), "-af",
                  f"volume='if(gt({expr},0),0,1)':eval=frame,afade=t=in:d=0.02", str(out))
    return str(out) if r.returncode == 0 else None


def voice_seconds(media: str, work: Path) -> float:
    """Seconds of voice-like sound in a file's audio, by the speech detector Whisper uses (Silero VAD). It reacts to
    a human voice whether or not there are real words in it (babble), and mostly not to wind, water, fire or steps."""
    import numpy as np
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    pcm = subprocess.run([S.FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(media), "-vn", "-f", "s16le",
                          "-ac", "1", "-ar", "16000", "-"], capture_output=True, check=True).stdout
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    if audio.size < 1600:
        return 0.0
    ts = get_speech_timestamps(audio, VadOptions(threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=300,
                                                 speech_pad_ms=0))
    return sum(t["end"] - t["start"] for t in ts) / 16000.0


def align_lyrics(lyrics: str, heard: list[dict]) -> list[dict]:
    """Known words (the lyrics, as written) timed from what the speech model heard: matching words take its timings,
    the rest are spread between their timed neighbours by syllables. Line breaks in the lyrics are kept (key 'br')."""
    toks = []
    for li, line in enumerate(l for l in lyrics.splitlines() if l.strip()):
        line = re.sub(r"^\s*\d+\s*[:.)]\s*", "", line)               # "12: words" numbering from parody lyrics
        for k, w in enumerate(line.split()):
            toks.append({"w": w, "br": k == 0 and li > 0})
    if not toks:
        return []
    a = [_norm_word(t["w"]) for t in toks]
    b = [_norm_word(h["w"]) for h in heard]
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for k in range(i2 - i1):
                toks[i1 + k]["s"], toks[i1 + k]["e"] = heard[j1 + k]["s"], heard[j1 + k]["e"]
    # fill the untimed stretches between anchors
    start_all = heard[0]["s"] if heard else 0.0
    end_all = heard[-1]["e"] if heard else 0.0
    i = 0
    while i < len(toks):
        if "s" in toks[i]:
            i += 1
            continue
        j = i
        while j < len(toks) and "s" not in toks[j]:
            j += 1
        t0 = toks[i - 1]["e"] if i > 0 else start_all
        t1 = toks[j]["s"] if j < len(toks) else max(end_all, t0 + 0.4 * (j - i))
        weights = [_syl(toks[k]["w"]) for k in range(i, j)]
        total = sum(weights) or 1
        t = t0
        for k, wt in zip(range(i, j), weights):
            d = (t1 - t0) * wt / total
            toks[k]["s"], toks[k]["e"] = t, t + d
            t += d
        i = j
    return toks


def parody_words(parody_job: dict, video_len: float) -> list[dict]:
    """Exact line timing from a parody job: its analysis knows when every sung line starts and ends; words inside a
    line are spread by syllables. Times are shifted to the parody file's own start (a rendered section starts 0.5 s
    before its section_start)."""
    p = parody_job["params"]
    an = S._get(p.get("analysis") or "")
    if not an or not (an.get("analysis") or {}).get("lines"):
        raise ValueError("parody_job: its song analysis is gone, so the line timing is unknown")
    new = {int(k): v for k, v in (p.get("lines") or {}).items()}
    rng = p.get("range")
    offset = max(0.0, float(rng[0]) - 0.5) if rng else 0.0
    out = []
    for ln in an["analysis"]["lines"]:
        text = new.get(int(ln["n"]))
        if text is not None and text.strip() == "-":
            continue
        if text is None or text.strip() in ("", "="):
            text = ln.get("text", "")
        s0, e0 = float(ln["start"]) - offset, float(ln["end"]) - offset
        if e0 <= 0 or s0 >= video_len:
            continue
        words = text.split()
        weights = [_syl(w) for w in words]
        total = sum(weights) or 1
        t = s0
        for k, (w, wt) in enumerate(zip(words, weights)):
            d = (e0 - s0) * wt / total
            out.append({"w": w, "s": t, "e": t + d, "br": k == 0})
            t += d
    return out


def chunk_words(words: list[dict], max_words: int, max_chars: int, gap: float = 0.55) -> list[list[dict]]:
    """Caption groups: up to max_words / max_chars, breaking at lyric lines, sentence ends and pauses."""
    groups, cur = [], []
    for i, w in enumerate(words):
        if cur and (w.get("br") or len(cur) >= max_words or w["s"] - cur[-1]["e"] > gap
                    or sum(len(x["w"]) + 1 for x in cur) + len(w["w"]) > max_chars
                    or re.search(r"[.!?]$", cur[-1]["w"])):
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def _ass_color(hex_color: str, alpha: int = 0) -> str:
    h = hex_color.lstrip("#")
    return f"&H{alpha:02X}{h[4:6]}{h[2:4]}{h[0:2]}".upper()


def _ass_text(s: str) -> str:
    return s.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def build_ass(words: list[dict], w: int, h: int, style: str, font: str, color: str, highlight: str,
              position: str, uppercase: bool, max_words: int, end_limit: float) -> str:
    m = min(w, h)
    vertical = h > w * 1.1
    family = CAPTION_FONTS["clean"] if style == "clean" else CAPTION_FONTS.get(font, "Anton")
    size = {"pop": .105, "boxed": .095, "karaoke": .068, "clean": .056}[style] * m
    if family in ("Anton", "Bebas Neue"):
        size *= 1.12                                   # tall condensed faces read smaller at the same size
    if position == "auto":
        position = "middle" if vertical and style in ("pop", "boxed") else "bottom"
    align = {"bottom": 2, "middle": 5, "top": 8}[position]
    margin_v = int(h * (0.24 if vertical else 0.08)) if position == "bottom" else int(h * 0.08)
    if position == "middle" and vertical:
        align, margin_v = 2, int(h * 0.34)            # lower-middle: clear of faces and of the platform's buttons
    outline = max(2, round(m * (0.008 if style != "clean" else 0.0)))
    bold = -1 if family in ("Inter",) else 0
    base, hl = _ass_color(color), _ass_color(highlight)
    black = "&H00000000"
    if style == "clean":
        st = (f"Style: Main,{family},{size:.0f},{base},{base},&H99000000,&H99000000,{bold},0,0,0,100,100,0,0,3,"
              f"{max(4, round(m * .012))},0,{align},{int(w * .08)},{int(w * .08)},{margin_v},1")
    elif style == "karaoke":
        st = (f"Style: Main,{family},{size:.0f},{hl},{base},{black},&H80000000,{bold},0,0,0,100,100,0,0,1,"
              f"{outline},{max(1, outline // 2)},{align},{int(w * .07)},{int(w * .07)},{margin_v},1")
    else:
        st = (f"Style: Main,{family},{size:.0f},{base},{base},{black},&H80000000,{bold},0,0,0,100,100,0,0,1,"
              f"{outline},{max(1, outline // 2)},{align},{int(w * .07)},{int(w * .07)},{margin_v},1")
    head = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
            "MarginL, MarginR, MarginV, Encoding\n" + st + "\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    up = (lambda s: s.upper()) if uppercase else (lambda s: s)
    events = []
    max_chars = {"pop": 18 if vertical else 26, "boxed": 18 if vertical else 26, "karaoke": 34 if vertical else 52,
                 "clean": 64 if vertical else 84}[style]
    groups = chunk_words(words, max_words, max_chars)
    row = (26 if vertical else 42) if style == "clean" else (20 if vertical else 30)

    def split_at(texts):                     # index of the word that starts a balanced second line (or None)
        total = sum(len(t) + 1 for t in texts)
        if total <= row or len(texts) < 3:
            return None
        acc, best, best_d = 0, None, 1e9
        for q, t in enumerate(texts[:-1]):
            acc += len(t) + 1
            if abs(acc - total / 2) < best_d:
                best, best_d = q + 1, abs(acc - total / 2)
        return best

    for gi, g in enumerate(groups):
        g_end = min(g[-1]["e"] + 0.35, groups[gi + 1][0]["s"] if gi + 1 < len(groups) else end_limit, end_limit)
        texts = [_ass_text(up(x["w"])) for x in g]
        br = split_at(texts) if style in ("clean", "karaoke") else None
        if style == "clean":
            events.append((g[0]["s"], g_end, " ".join(texts[:br]) + ("\\N" + " ".join(texts[br:]) if br else "")))
        elif style == "karaoke":
            lead = max(0.0, min(0.25, g[0]["s"] - (groups[gi - 1][-1]["e"] if gi else 0)))
            parts = [f"{{\\k{int(lead * 100)}}}"] if lead > 0.02 else []
            for k, x in enumerate(g):
                nxt = g[k + 1]["s"] if k + 1 < len(g) else x["e"]
                parts.append(("\\N" if br and k == br else "") +
                             f"{{\\kf{max(1, int(round((nxt - x['s']) * 100)))}}}{texts[k]}" + ("" if br and k + 1 == br else " "))
            events.append((g[0]["s"] - lead, g_end, "".join(parts).rstrip()))
        else:
            for k, x in enumerate(g):
                s0 = x["s"] if k else min(x["s"], g[0]["s"])
                e0 = g[k + 1]["s"] if k + 1 < len(g) else g_end
                if e0 - s0 < 0.04:
                    continue
                parts = []
                for q, t in enumerate(texts):
                    if q == k and style == "pop":
                        parts.append(f"{{\\c{hl}\\fscx112\\fscy112}}{t}{{\\c{base}\\fscx100\\fscy100}}")
                    elif q == k:
                        parts.append(f"{{\\3c{hl}\\bord{max(6, round(m * .022))}\\c{_ass_color('#14171f') if _light(highlight) else base}}}"
                                     f"{t}{{\\3c{black}\\bord{outline}\\c{base}}}")
                    else:
                        parts.append(t)
                events.append((s0, e0, " ".join(parts)))
    body = "".join(f"Dialogue: 0,{_ts_ass(a)},{_ts_ass(b)},Main,,0,0,0,,{t}\n" for a, b, t in events if b > a)
    return head + body


def _light(hex_color: str) -> bool:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55


def subtitle_files(words: list[dict], base: Path, end_limit: float) -> tuple[Path, Path]:
    groups = chunk_words(words, 12, 84)
    srt, vtt = [], ["WEBVTT", ""]
    for i, g in enumerate(groups):
        s0 = g[0]["s"]
        e0 = min(g[-1]["e"] + 0.3, groups[i + 1][0]["s"] if i + 1 < len(groups) else end_limit, end_limit)
        text = " ".join(x["w"] for x in g)
        if len(text) > 42:                                     # two balanced lines
            mid = len(g) // 2
            text = " ".join(x["w"] for x in g[:mid]) + "\n" + " ".join(x["w"] for x in g[mid:])
        srt += [str(i + 1), f"{_ts_srt(s0)} --> {_ts_srt(e0)}", text, ""]
        vtt += [f"{_ts_srt(s0, '.')} --> {_ts_srt(e0, '.')}", text, ""]
    p_srt, p_vtt = base.with_suffix(".srt"), base.with_suffix(".vtt")
    p_srt.write_text("\n".join(srt))
    p_vtt.write_text("\n".join(vtt))
    return p_srt, p_vtt


def _filter_path(p: Path) -> str:
    """A path inside a quoted ffmpeg filter option (work and font paths are plain; only quotes need escaping)."""
    return str(p).replace("\\", "/").replace("'", "\\'")


def burn_captions(video: str, words: list[dict], base: Path, style: str, font: str = "bold", color: str = "#ffffff",
                  highlight: str = "#f5b700", position: str = "auto", uppercase: Optional[bool] = None,
                  words_per_line: Optional[int] = None) -> dict:
    """Burn word-timed captions into video -> {mp4, srt, vtt, ass} paths next to base (base has no extension)."""
    if getattr(S, "finisher", None) is not None:          # the running job's brand kit replaces the default colours
        color, highlight, font = S.finisher.caption_colours(color, highlight, font)
    info = S._probe(video)
    w, h, dur = int(info["width"]), int(info["height"]), float(info.get("duration") or 0)
    if uppercase is None:
        uppercase = style in ("pop", "boxed")
    vertical = h > w * 1.1
    per_line = int(words_per_line or {"pop": 3 if vertical else 4, "boxed": 3 if vertical else 4,
                                      "karaoke": 7, "clean": 12}[style])
    end = dur or words[-1]["e"] + 1
    ass = build_ass(words, w, h, style, font, color, highlight, position, bool(uppercase), per_line, end)
    ass_path = base.with_suffix(".ass")
    ass_path.write_text(ass)
    srt, vtt = subtitle_files(words, base, end)
    (base.parent / (base.name + "_words.json")).write_text(json.dumps(words, indent=0))
    out = base.with_suffix(".mp4")
    pre, tags = to709(video)                # 5.63.0: an untagged SD clip is converted; the result is always tagged
    S._ffmpeg_ok("-i", video, "-vf", f"{pre}ass='{_filter_path(ass_path)}':fontsdir='{_filter_path(FONT_DIR)}'",
                 "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                 "-pix_fmt", "yuv420p", *tags, "-c:a", "copy", "-movflags", "+faststart", str(out), what="caption burn-in")
    return {"mp4": out, "srt": srt, "vtt": vtt, "ass": ass_path}


def run_captions(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=S.now(), progress="reading the video")
    video = p["inputs"]["video"]
    info = S._probe(video)
    if not info.get("has_video"):
        raise RuntimeError("the input has no video stream")
    w, h, dur = int(info["width"]), int(info["height"]), float(info.get("duration") or 0)
    work = _work(jid)
    try:
        prog = lambda msg: S._update(jid, progress=msg)  # noqa: E731
        notes = []
        if p.get("parody_job"):
            words = parody_words(S._get(p["parody_job"]), dur)
            notes.append("timing: exact line times from the parody's song analysis")
        else:
            heard = transcribe_words(video, work, p.get("language") or "auto", prog)
            if p.get("lyrics"):
                words = align_lyrics(p["lyrics"], heard)
                matched = sum(1 for t in words if any(abs(t["s"] - x["s"]) < 1e-6 for x in heard))
                notes.append(f"timing: your lyrics aligned to the audio ({matched} of {len(words)} words heard directly, "
                             "the rest spread between them)")
            else:
                words = heard
                notes.append(f"timing: speech recognition ({CAPTION_MODEL} model)")
        if not words:
            raise RuntimeError("no words found (is there speech or singing in the audio?)")
        if _cancelled(jid):
            raise S.JobCancelled()
        style = p["style"]
        prog("burning in the captions")
        base = S._dest(job["library"], "video") / f"{job['name']}_{jid[:8]}"
        paths = burn_captions(video, words, base, style, p.get("font", "bold"), p["color"], p["highlight"],
                              p.get("position", "auto"), p.get("uppercase"), p.get("words_per_line"))
        out = paths["mp4"]
        files = {k: S._url(v) for k, v in paths.items()}
        notes.insert(0, f"{len(words)} words captioned, style {style}; the .srt/.vtt are for uploading as "
                        "closed captions (YouTube: Subtitles > Upload file)")
        _done(jid, job, files, out, notes=notes)
    finally:
        shutil.rmtree(work, ignore_errors=True)


import contextvars
LEVEL_NOTES: "contextvars.ContextVar[Optional[list]]" = contextvars.ContextVar("level_notes", default=None)
# the true-peak limit: format, rate and layout pinned on both sides (ffmpeg 5.1, the container's, can't negotiate a
# channel layout between aresample and alimiter: round 9's film failed at its last step)
TP_CHAIN = ("aformat=sample_fmts=dbl:sample_rates=192000:channel_layouts=stereo,"
            "alimiter=limit=0.79:attack=1:release=50:level=false,"
            "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo")


def _level_note(text: str) -> None:
    notes = LEVEL_NOTES.get()
    if notes is not None and text not in notes:
        notes.append(text)


def level_final(tmp: Path, out: Path, lufs: Optional[float], what: str = "final sound") -> Optional[float]:
    """tmp (video + uncompressed sound) -> out (.mp4, AAC). With lufs: levelled in two passes, so the whole programme
    gets one gain change (the one-pass mode rides the volume up and down as it goes), then a true-peak limit at
    -2 dBFS (4x oversampled; room for the AAC encoder's overshoot). If the limit can't run, the levelled sound is kept
    without it, and if levelling can't run, the sound as mixed: a long job never fails at its last step for this
    (the job's notes say which). Returns the measured loudness."""
    measured, plans = None, []
    if lufs is not None:
        probe = S._ffmpeg("-hide_banner", "-i", str(tmp), "-map", "0:a:0", "-af",
                          f"loudnorm=I={lufs}:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-")
        m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", probe.stderr or "")
        try:
            st = json.loads(m.group(0)) if m else {}
            measured = float(st["input_i"])
            if math.isfinite(measured) and measured > -70:
                lra = min(20.0, max(11.0, math.ceil(float(st["input_lra"]))))      # keep the mix's own dynamics
                def ln_for(target, tp):
                    return (f"loudnorm=I={target}:TP={tp}:LRA={lra:g}:measured_I={st['input_i']}:"
                            f"measured_TP={st['input_tp']}:measured_LRA={st['input_lra']}:"
                            f"measured_thresh={st['input_thresh']}:offset={st['target_offset']}:linear=true")
                ln = ln_for(lufs, -1.5)
                # with the limiter after it, levelling may go up to 0 dBTP: its own -1.5 ceiling made linear mode
                # give up gain (round 11's film: -15.1 LUFS for a -14 target); the limiter takes the peaks
                plans = [(["-af", f"{ln_for(lufs, 0)},{TP_CHAIN}"], None),
                         (["-af", f"{ln},aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"],
                          f"{what}: the true-peak limit couldn't run, so the levelled sound is kept without it "
                          "(peaks may go above -1 dBFS)")]
        except (KeyError, ValueError, TypeError):
            measured = None
    plans.append(([], None if not plans else f"{what}: the loudness levelling couldn't run, so the sound is kept as mixed"))
    err = None
    for af, note in plans:
        used = af[1] if af else ""           # 5.63.0: the filter chain the kept encode was made with
        try:
            S._ffmpeg_ok("-i", str(tmp), "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy", *af, "-c:a", "aac", "-b:a", "256k",
                         "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(out), what=what)
        except RuntimeError as exc:
            err = err or exc
            S.log.warning("%s: %s; trying the next way", what, str(exc)[-300:])
            continue
        if note:
            _level_note(note)
            if af == []:
                measured = None
        if af is plans[0][0] and lufs is not None and measured is not None:
            got = _integrated(out)
            if got is not None and lufs - got > 0.7:
                # still low after the limiter: one more pass, asking for the difference
                lift = min(3.0, lufs - got)
                again = out.with_name(out.stem + "_lvl" + out.suffix)
                try:
                    S._ffmpeg_ok("-i", str(tmp), "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy", "-af",
                                 f"{ln_for(round(lufs + lift, 2), 0)},{TP_CHAIN}", "-c:a", "aac", "-b:a", "256k",
                                 "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(again), what=what)
                    got2 = _integrated(again)
                    if got2 is not None and abs(lufs - got2) < abs(lufs - got):
                        again.replace(out)
                        used = f"{ln_for(round(lufs + lift, 2), 0)},{TP_CHAIN}"
                    else:
                        again.unlink(missing_ok=True)
                except RuntimeError as exc:
                    again.unlink(missing_ok=True)
                    S.log.warning("%s: the second levelling pass failed: %s", what, str(exc)[-200:])
        if af:
            _peak_guard(out, what, tmp, used)
        return measured
    raise err


def _true_peak(media: Path) -> Optional[float]:
    """True peak (dBFS, 4x oversampled) of a file's sound."""
    r = S._ffmpeg("-hide_banner", "-nostats", "-i", str(media), "-map", "0:a:0", "-af", "ebur128=peak=true", "-f",
                  "null", "-")
    m = re.findall(r"Peak:\s+(-?[\d.]+|-inf) dBFS", r.stderr or "")
    try:
        return float(m[-1]) if m and m[-1] != "-inf" else None
    except ValueError:
        return None


def _peak_guard(out: Path, what: str, mix: Optional[Path] = None, af: str = "") -> None:
    """The AAC encode can still overshoot the limiter by a dB or more (5.45.3 test: edit_video at -0.7 dBTP). When the
    delivered file peaks above -1 dBTP, encode it once more with the overshoot taken off the gain.
    5.63.0: from the uncompressed mix (mix, with the filter chain af the first encode used) when the caller still has
    it, so the delivered sound is one AAC generation; decoding the AAC and encoding it again made two."""
    tp = _true_peak(out)
    if tp is None or tp <= -1.0:
        return
    cut = round(tp + 1.3, 2)
    again = out.with_name(out.stem + "_tp" + out.suffix)
    from_mix = mix is not None and Path(mix).is_file()
    chain = (f"{af},volume=-{cut}dB,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo" if from_mix and af
             else f"volume=-{cut}dB")
    try:
        S._ffmpeg_ok("-i", str(mix if from_mix else out), "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy", "-af",
                     chain, "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2",
                     "-movflags", "+faststart", str(again), what=what)
        tp2 = _true_peak(again)
        if tp2 is not None and tp2 < tp:
            again.replace(out)
            S.log.info("%s: true peak %.1f -> %.1f dBTP after the AAC encode", what, tp, tp2)
        else:
            again.unlink(missing_ok=True)
    except RuntimeError as exc:
        again.unlink(missing_ok=True)
        S.log.warning("%s: the peak correction failed: %s", what, str(exc)[-200:])


def _integrated(media: Path) -> Optional[float]:
    """Integrated loudness (LUFS) of a file's sound."""
    r = S._ffmpeg("-hide_banner", "-nostats", "-i", str(media), "-map", "0:a:0", "-af", "ebur128", "-f", "null", "-")
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr or "")
    try:
        return float(m[-1]) if m else None
    except ValueError:
        return None


# ------------------------------------------------------------------ edit_video: one timeline
def _fit_filter(fit: str, w: int, h: int, bg: str) -> str:
    """Filter chain (input [in] -> [out] label-free) that fits any picture into w x h."""
    if fit == "contain":
        return (f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={bg},setsar=1")
    if fit == "blur":
        return (f"split=2[fg][bg];[bg]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=28:2,"
                f"eq=brightness=-0.06[bgb];[fg]scale={w}:{h}:force_original_aspect_ratio=decrease[fgs];"
                f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1")
    return f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1"


def zoom_graph(inp: str, out: str, w: int, h: int, z: str, x: str, y: str, fps: int, dur: float, tag: str = "z") -> str:
    """Filter graph [inp] -> [out]: scale every frame by the expression z (>= 1) and show the w x h window whose
    top-left corner is at pixel offsets x, y of the scaled frame. Expressions may use t, SW and SH (scaled size).
    Done by overlaying the scaled frame on a fixed canvas: a crop after a per-frame scale keeps the first frame's
    size and so pins the window to the top-left corner."""
    sw, sh = f"(2*trunc({w}*{z}/2))", f"(2*trunc({h}*{z}/2))"
    x = x.replace("SW", sw).replace("SH", sh)
    y = y.replace("SW", sw).replace("SH", sh)
    return (f"{inp}scale=w='{sw}':h='{sh}':eval=frame[{tag}s];"
            f"color=c=black:s={w}x{h}:r={fps}:d={dur + 1:.3f}[{tag}c];"
            f"[{tag}c][{tag}s]overlay=x='-clip({x},0,{sw}-{w})':y='-clip({y},0,{sh}-{h})':eval=frame:shortest=1,setsar=1{out}")


def _motion_graph(inp: str, out: str, motion: str, w: int, h: int, dur: float, fps: int) -> str:
    """Smooth pan/zoom over a still that already covers w x h."""
    d = max(0.1, dur)
    z = {"zoom_in": f"(1+0.14*t/{d:.3f})", "zoom_out": f"(1.14-0.14*t/{d:.3f})"}.get(motion, "1.14")
    px = {"pan_left": f"(1-t/{d:.3f})", "pan_right": f"(t/{d:.3f})"}.get(motion, "0.5")
    py = {"pan_up": f"(1-t/{d:.3f})", "pan_down": f"(t/{d:.3f})"}.get(motion, "0.5")
    return zoom_graph(inp, out, w, h, z, f"(SW-{w})*{px}", f"(SH-{h})*{py}", fps, dur, "mo")


def _atempo(speed: float) -> str:
    parts, s = [], speed
    while s > 2.0:
        parts.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        parts.append("atempo=0.5")
        s /= 0.5
    parts.append(f"atempo={s:.4f}")
    return ",".join(parts)


def _segment(c: dict, i: int, work: Path, w: int, h: int, fps: int, bg: str) -> tuple[Path, float]:
    """Render one timeline clip to a uniform segment (size, fps, 48 kHz stereo, exact length).
    5.63.0: a lossless work file (it was x264 CRF 17 + AAC, the first of three lossy encodes of every timeline); a
    video clip's picture is brought to BT.709 (see to709) and may carry a colour grade (c["grade"], from colormatch);
    its sound is kept at its own level, and the clip's volume is applied when the segments are joined, so a change
    of volume alone does not render the picture again."""
    out = work / f"seg{i:03d}.mkv"
    src, kind = c["src"], c["kind"]
    fit = c.get("fit") or "cover"
    tags = TAG709
    if kind == "image":
        dur = float(c.get("duration") or 4.0)
        motion = c.get("motion") or "zoom_in"
        args = ["-loop", "1", "-framerate", str(fps), "-t", f"{dur:.3f}", "-i", src,
                "-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        if fit == "cover" and motion != "none":
            fc = (f"[0:v]{TO709},format=yuv444p,{_fit_filter('cover', w, h, bg)}[cv0];"
                  + _motion_graph("[cv0]", "[mv]", motion, w, h, dur, fps) + f";[mv]fps={fps},format=yuv420p[v]")
        else:
            fc = f"[0:v]{TO709},format=yuv444p,{_fit_filter(fit, w, h, bg)},fps={fps},format=yuv420p[v]"
        amap = "1:a"
    else:
        info = S._probe(src)
        speed = float(c.get("speed") or 1.0)
        start = float(c.get("trim_start") or 0)
        full = float(info.get("duration") or 0)
        end = float(c["trim_end"]) if c.get("trim_end") is not None else full
        src_len = max(0.1, min(end, full or end) - start)
        dur = float(c["duration"]) if c.get("duration") else src_len / speed
        args = ["-ss", f"{start:.3f}", "-t", f"{dur * speed + 0.05:.3f}", "-i", src]
        pre, tags = to709(src)
        grade = ""
        if c.get("grade"):
            import colormatch
            grade = colormatch.grade_step(c["grade"])
        fc = (f"[0:v]setpts=PTS/{speed:.4f},{pre}{grade}{_fit_filter(fit, w, h, bg)},fps={fps},"
              f"tpad=stop_mode=clone:stop_duration=30,format=yuv420p[v]")
        if info.get("has_audio"):
            fc += f";[0:a]aresample=48000,aformat=channel_layouts=stereo,{_atempo(speed)},apad[a]"
            amap = "[a]"
        else:
            args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
            amap = "1:a"
    S._ffmpeg_ok(*args, "-filter_complex", fc, "-map", "[v]", "-map", amap, "-t", f"{dur:.3f}", *MEZZ_V, *tags,
                 "-r", str(fps), *MEZZ_A, str(out), what=f"clip {i + 1}")
    return out, dur


def _file_key(path) -> list:
    try:
        st = os.stat(path)
        return [str(path), st.st_size, st.st_mtime_ns]
    except OSError:
        return [str(path), 0, 0]


def _clip_key(c: dict, w: int, h: int, fps: int, bg: str) -> str:
    """5.63.0: what a segment's picture and unscaled sound depend on (not the clip's volume or its transition)."""
    d = {k: v for k, v in c.items() if k not in ("volume", "transition", "transition_seconds")}
    return json.dumps([d, _file_key(c.get("src")), w, h, fps, bg], sort_keys=True, default=str)


def _place(position: str, ow: str = "overlay_w", oh: str = "overlay_h") -> tuple[str, str]:
    m = "main_w*0.04"
    xs = {"left": m, "center": f"(main_w-{ow})/2", "right": f"main_w-{ow}-{m}"}
    ys = {"top": "main_h*0.06", "center": f"(main_h-{oh})/2", "bottom": f"main_h-{oh}-main_h*0.08"}
    pos = {"center": ("center", "center"), "full": ("center", "center"), "top": ("center", "top"),
           "bottom": ("center", "bottom"), "left": ("left", "center"), "right": ("right", "center"),
           "top_left": ("left", "top"), "top_right": ("right", "top"), "bottom_left": ("left", "bottom"),
           "bottom_right": ("right", "bottom")}.get(position, ("center", "center"))
    return xs[pos[0]], ys[pos[1]]


def render_timeline(p: dict, out: Path, work: Path, progress=lambda m: None, cancelled=lambda: False) -> dict:
    """Render an edit_video timeline (validated params) to out. Returns {"seconds", "layers", ...}.
    5.63.0: the segments and the join are lossless work files and the picture is compressed once (it was encoded
    three times: CRF 17, 17, 18). What is rendered is remembered in the work folder, so calling again with only the
    sound changed (clip volumes, audio tracks) mixes the sound again and copies the picture (a film was rendered up
    to four times for sound-only changes). p["master"]: the picture stays lossless in out, for a caller that burns
    captions next (burn_captions is then the one lossy encode; deliver() when it turns out there are none)."""
    w, h = SIZES[p["size"]]
    fps = int(p["fps"])
    bg = p.get("background") or "#000000"
    master = bool(p.get("master"))
    renderer = None
    memo_file = work / "timeline_memo.json"
    try:
        memo = json.loads(memo_file.read_text()) if memo_file.is_file() else {}
    except (OSError, ValueError):
        memo = {}
    try:
        # 1) every clip to a uniform segment
        segs, durs, keys, refit = [], [], [], []
        for i, c in enumerate(p["clips"]):
            if cancelled():
                raise S.JobCancelled()
            key = _clip_key(c, w, h, fps, bg)
            seg = work / f"seg{i:03d}.mkv"
            if memo.get(f"seg{i}") == key and seg.is_file() and memo.get(f"dur{i}"):
                d = float(memo[f"dur{i}"])
            else:
                progress(f"preparing clip {i + 1} of {len(p['clips'])}")
                memo.pop(f"seg{i}", None)
                seg, d = _segment(c, i, work, w, h, fps, bg)
                memo[f"seg{i}"], memo[f"dur{i}"] = key, d
                memo_file.write_text(json.dumps(memo))
            segs.append(seg)
            durs.append(d)
            keys.append(key)
            if c["kind"] == "video" and float(c.get("speed") or 1.0) == 1.0:
                cf = float(S._probe(c["src"]).get("fps") or 0)
                if cf and abs(cf - fps) > 0.05:
                    refit.append((i + 1, cf))
        # 2) join with per-cut transitions (xfade overlaps the clips by the transition length); the clips' volumes
        # are applied here, and the picture is only joined again when a segment or a transition changed
        vols = [float(c.get("volume", 1.0)) if c["kind"] == "video" else 1.0 for c in p["clips"]]
        join_key = json.dumps([keys, [[c.get("transition") or "cut", c.get("transition_seconds")] for c in p["clips"]]])
        joined = segs[0] if len(segs) == 1 else work / "joined.mkv"
        joined_a = work / "joined_a.mkv"
        have_join = len(segs) == 1 or (memo.get("join") == join_key and joined.is_file())
        progress("joining" if not have_join else "joining the sound")
        ins, fc = [], []
        for i, s_ in enumerate(segs):
            ins += ["-i", str(s_)]
            fc.append(f"[{i}:a]volume={vols[i]:.3f}[ja{i}]")
        v_prev, a_prev, total = "[0:v]", "[ja0]", durs[0]
        for i in range(1, len(segs)):
            c = p["clips"][i]
            tr = c.get("transition") or "cut"
            t = min(float(c.get("transition_seconds") or 0.5), durs[i - 1] / 2, durs[i] / 2)
            if tr == "cut" or t < 0.05:
                fc.append(f"{v_prev}{a_prev}[{i}:v][ja{i}]concat=n=2:v=1:a=1[v{i}][a{i}]")
                total += durs[i]
            else:
                off = total - t
                # 5.45.8: one time base on both sides (after a concat the stream is in 1/1000000 and xfade refused
                # it: "First input link main timebase (1/1000000) do not match ... (1/12800)")
                fc.append(f"{v_prev}settb=AVTB,fps={fps}[xa{i}];[{i}:v]settb=AVTB,fps={fps}[xb{i}];"
                          f"[xa{i}][xb{i}]xfade=transition={tr}:duration={t:.3f}:offset={off:.3f}[v{i}]")
                fc.append(f"{a_prev}[ja{i}]acrossfade=d={t:.3f}[a{i}]")
                total += durs[i] - t
            v_prev, a_prev = f"[v{i}]", f"[a{i}]"
        if len(segs) == 1:
            S._ffmpeg_ok(*ins, "-filter_complex", ";".join(fc), "-map", a_prev, *MEZZ_A, str(joined_a), what="clip sound")
        elif have_join:
            # the picture is decoded for the join's timing only (a cut pads each segment's sound to its picture)
            S._ffmpeg_ok(*ins, "-filter_complex", ";".join(fc) + f";{v_prev}nullsink", "-map", a_prev, *MEZZ_A,
                         str(joined_a), what="joining the sound")
        else:
            memo.pop("join", None)
            memo.pop("picture", None)
            S._ffmpeg_ok(*ins, "-filter_complex", ";".join(fc), "-map", v_prev, *MEZZ_V, *TAG709, "-r", str(fps), "-an",
                         str(joined), "-map", a_prev, *MEZZ_A, str(joined_a), what="joining clips")
            memo["join"] = join_key
            memo_file.write_text(json.dumps(memo))
        vtotal = S._probe(joined).get("duration")
        if not vtotal:                       # an .mkv video stream may not say its length; its container does
            vtotal = S._probe(joined_a).get("duration")
        total = float(vtotal or total)
        # 3) overlays and text layers: the one lossy picture encode (or lossless, for a master)
        picture = work / "picture.mkv"
        pic_key = json.dumps([join_key, [[o, _file_key(o.get("src"))] for o in (p.get("overlays") or [])],
                              p.get("texts") or [], p.get("font"), p.get("accent"), master, w, h, fps],
                             sort_keys=True, default=str)
        # 5.63.0: the first clip's transition is a fade-in from black (or white). Transitions were read for clips
        # 2..n only, so the opening fade a film asks for ("fadeblack" on its first shot) never happened.
        c0 = p["clips"][0]
        fade_in = ""
        if (c0.get("transition") or "cut") in ("fade", "fadeblack", "fadewhite"):
            t0 = min(float(c0.get("transition_seconds") or 0.5), durs[0] / 2)
            if t0 >= 0.05:
                fade_in = f"fade=t=in:st=0:d={t0:.3f}" + (":color=white" if c0["transition"] == "fadewhite" else "")
        plain_master = master and not (p.get("overlays") or p.get("texts") or fade_in)
        if plain_master:
            picture = joined                 # nothing to draw on a lossless join: it is the master's picture as it is
        have_picture = plain_master or (memo.get("picture") == pic_key and picture.is_file())
        layers = []                                  # (path, start, end, position, width_frac, fade, opacity, is_video)
        for o in p.get("overlays") or []:
            layers.append(dict(o))
        if p.get("texts") and not have_picture:
            renderer = Renderer()
            for k, t in enumerate(p["texts"]):
                progress(f"drawing text {k + 1} of {len(p['texts'])}")
                tpl = {"caption": "caption_bar", "title": "title", "lower_third": "lower_third", "label": "caption_bar",
                       "big": "kinetic"}.get(t.get("style") or "caption", "caption_bar")
                spec = {"template": tpl, "w": w, "h": h, "transparent": True, "title": t.get("text"),
                        "text": t.get("text"), "subtitle": t.get("subtitle"), "font": p.get("font") or "modern",
                        "accent": p.get("accent") or "#f5b700", "theme": "dark", "duration": 4,
                        "align": "center" if tpl == "title" else "left"}
                png = work / f"text{k:02d}.png"
                renderer.still(spec, work, png)
                layers.append({"src": str(png), "kind": "image", "start": t.get("start", 0), "end": t.get("end"),
                               "position": "full", "width": 1.0, "fade": t.get("fade", 0.25)})
        n_layers = len(p.get("overlays") or []) + len(p.get("texts") or [])
        if not have_picture:
            memo.pop("picture", None)
            inputs = ["-i", str(joined)]
            fc, v_cur, n_in = [], "[0:v]", 1
            if fade_in:
                fc.append(f"[0:v]{fade_in}[vfi]")
                v_cur = "[vfi]"
            for k, o in enumerate(layers):
                st = float(o.get("start") or 0)
                en = float(o["end"]) if o.get("end") is not None else total
                en = min(en, total)
                if en - st < 0.05:
                    continue
                fade = min(float(o.get("fade", 0.3) or 0), (en - st) / 2)
                if o["kind"] == "image":
                    inputs += ["-loop", "1", "-framerate", str(fps), "-t", f"{en:.3f}", "-i", o["src"]]
                else:
                    inputs += ["-i", o["src"]]
                if (o.get("position") or "auto") == "auto":
                    oi = S._probe(o["src"])
                    ow, oh = oi.get("width") or 0, oi.get("height") or 0
                    same = ow and oh and abs(ow / oh - w / h) < 0.02 and ow >= 0.9 * w
                    o["position"] = "full" if same else "center"
                full = o["position"] == "full"
                width = 1.0 if full else float(o.get("width") or 0.35)
                # 5.63.0: an overlay video's own matrix is read (untagged SD: BT.601), so it lands in BT.709 too
                om = "" if o["kind"] == "image" else color_info(o["src"])["matrix"]
                chain = f"[{n_in}:v]" + (f"scale=in_color_matrix={om}," if om in ("bt601", "bt709") else "") + "format=rgba,"
                chain += (f"scale={w}:{h}:force_original_aspect_ratio=decrease," if full
                          else f"scale={_even(w * width)}:-2,")
                if o["kind"] != "image":
                    chain += f"setpts=PTS-STARTPTS+{st:.3f}/TB,"
                if float(o.get("opacity", 1.0)) < 1:
                    chain += f"colorchannelmixer=aa={float(o['opacity']):.3f},"
                if fade > 0:
                    chain += f"fade=t=in:st={st:.3f}:d={fade:.3f}:alpha=1,fade=t=out:st={en - fade:.3f}:d={fade:.3f}:alpha=1,"
                if o["kind"] == "image" or om in ("bt601", "bt709"):
                    chain += f"{TO709},format=yuva420p,"          # a picture, or a graphic rendered here: keep its colours
                chain = chain.rstrip(",") + f"[ov{k}]"
                fc.append(chain)
                if o.get("x") is not None and o.get("y") is not None:
                    x, y = f"main_w*{float(o['x']):.4f}", f"main_h*{float(o['y']):.4f}"
                else:
                    x, y = _place("center" if full else (o.get("position") or "center"))
                fc.append(f"{v_cur}[ov{k}]overlay=x={x}:y={y}:enable='between(t,{st:.3f},{en:.3f})':eof_action=pass[vo{k}]")
                v_cur = f"[vo{k}]"
                n_in += 1
            progress("rendering the final video")
            enc = MEZZ_V if master else ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
            S._ffmpeg_ok(*inputs, *(["-filter_complex", ";".join(fc)] if fc else []), "-map", "0:v:0" if v_cur == "[0:v]" else v_cur,
                         "-t", f"{total:.3f}", *enc, *TAG709, "-r", str(fps), "-an", str(picture), what="final render")
            memo["picture"] = pic_key
            memo_file.write_text(json.dumps(memo))
        # 4) audio: clip sound + extra tracks; music marked duck=true dips under speech (voice tracks and the clips' sound)
        inputs = ["-i", str(picture), "-i", str(joined_a)]
        fc, n_in = [], 2
        tracks = [t for t in (p.get("audio") or []) if float(t.get("start") or 0) < total]
        ducking = any((t.get("role") or "music") == "music" and t.get("duck", True) for t in tracks)
        keep = p.get("keep_clip_audio", True)
        mix_in, sidechain, music = [], [], []
        if keep:
            if ducking:
                fc.append("[1:a]asplit=2[clipmix][clipsc]")
                mix_in.append("[clipmix]")
                sidechain.append("[clipsc]")
            else:
                mix_in.append("[1:a]")
        for k, t in enumerate(tracks):
            st = float(t.get("start") or 0)
            inputs += (["-stream_loop", "-1"] if t.get("loop") else []) + \
                      ["-ss", f"{float(t.get('trim_start') or 0):.3f}", "-i", t["src"]]
            length = min(float(t["duration"]) if t.get("duration") else total - st, total - st)
            role = t.get("role") or "music"
            fi = float(t.get("fade_in") or 0)
            fo = float(t["fade_out"]) if t.get("fade_out") is not None else (1.5 if role == "music" else 0.0)
            chain = (f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{length:.3f},asetpts=PTS-STARTPTS,"
                     f"volume={float(t.get('volume', 1.0)):.3f}")
            # dips: [[from, to], ...] in timeline seconds where this track is lowered to `dip_gain` (a film's sound
            # effects under its spoken lines)
            dips = [(float(a) - st, float(b) - st) for a, b in (t.get("dips") or []) if float(b) > st]
            if dips:
                expr = "+".join(f"between(t,{max(0.0, a):.3f},{b:.3f})" for a, b in dips)
                chain += f",volume='if(gt({expr},0),{float(t.get('dip_gain', 0.4)):.3f},1)':eval=frame"
            if fi > 0:
                chain += f",afade=t=in:st=0:d={fi:.3f}"
            if fo > 0:
                chain += f",afade=t=out:st={max(0.0, length - fo):.3f}:d={fo:.3f}"
            if st > 0:
                chain += f",adelay={int(st * 1000)}:all=1"
            if role == "voice" and ducking:
                fc.append(chain + f",asplit=2[t{k}][t{k}sc]")
                mix_in.append(f"[t{k}]")
                sidechain.append(f"[t{k}sc]")
            elif role == "music" and t.get("duck", True):
                fc.append(chain + f"[t{k}]")
                music.append(f"[t{k}]")
            else:
                fc.append(chain + f"[t{k}]")
                mix_in.append(f"[t{k}]")
            n_in += 1
        if music:
            mus = music[0]
            if len(music) > 1:
                fc.append("".join(music) + f"amix=inputs={len(music)}:normalize=0[mus]")
                mus = "[mus]"
            if sidechain:
                sc = sidechain[0]
                if len(sidechain) > 1:
                    fc.append("".join(sidechain) + f"amix=inputs={len(sidechain)}:normalize=0[sc]")
                    sc = "[sc]"
                fc.append(f"{mus}{sc}sidechaincompress=threshold=0.02:ratio=10:attack=15:release=450[ducked]")
                mix_in.append("[ducked]")
            else:
                mix_in.append(mus)
        if not mix_in:
            inputs += ["-f", "lavfi", "-t", f"{total:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
            mix_in.append(f"[{n_in}:a]")
            n_in += 1
        mix = mix_in[0]
        if len(mix_in) > 1:
            fc.append("".join(mix_in) + f"amix=inputs={len(mix_in)}:normalize=0:duration=longest[amixed]")
            mix = "[amixed]"
        lufs = {"youtube": -14, "broadcast": -23, "none": None}[p.get("loudness") or "youtube"]
        sound = tracks or (keep and any(c["kind"] == "video" and float(c.get("volume", 1.0)) > 0
                                        and S._probe(c["src"]).get("has_audio") for c in p["clips"]))
        if not sound:
            lufs = None                              # loudnorm turns pure silence into NaN; nothing to level anyway
        # end in one fixed format: ffmpeg 5.1 rebuilds the graph when an input's layout looks different mid-stream
        # (mono WAV) and then fails to match the already-open AAC encoder unless the last link is pinned
        fc.append(f"{mix}apad,atrim=0:{total:.3f}"
                  + ",aresample=48000,aformat=sample_fmts=s32:sample_rates=48000:channel_layouts=stereo[aout]")
        progress("mixing the sound")
        mixed = out.with_name(out.stem + "_mix.mkv")          # picture + uncompressed sound; the sound is levelled next
        try:
            S._ffmpeg_ok(*inputs, "-filter_complex", ";".join(fc), "-map", "0:v:0", "-map", "[aout]",
                         "-t", f"{total:.3f}", "-c:v", "copy", "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2", str(mixed),
                         what="final mix")
            progress("levelling the sound")
            level_final(mixed, out, lufs)
        finally:
            mixed.unlink(missing_ok=True)
        if master:
            MASTERS.add(str(out))
        else:
            MASTERS.discard(str(out))
        notes = []
        if refit:
            # 5.63.0: said, not silent: these clips had frames repeated or dropped to fit the timeline's rate
            notes.append("clip(s) " + ", ".join(f"{i} ({cf:g} fps)" for i, cf in refit[:8])
                         + f" do not run at the timeline's {fps} fps and were fitted to it by repeating or dropping "
                         "frames; leave fps out (edit_video then takes it from the clips) or pass the clips' own rate")
        return {"seconds": total, "layers": n_layers, "lufs": lufs, "size": [w, h], "fps": fps, "notes": notes}
    finally:
        if renderer:
            renderer.close()


def run_edit(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=S.now())
    work = _work(jid)
    try:
        out = S._dest(job["library"], "video") / f"{job['name']}_{jid[:8]}.mp4"
        r = render_timeline(p, out, work, lambda m: S._update(jid, progress=m), lambda: _cancelled(jid))
        w, h = r["size"]
        notes = [f"{len(p['clips'])} clip(s), {r['layers']} overlay/text layer(s), {len(p.get('audio') or [])} audio track(s); "
                 f"{w}x{h} {r['fps']} fps, {r['seconds']:.1f} s" + (f", loudness {r['lufs']} LUFS" if r["lufs"] else "")]
        notes += r.get("notes") or []          # 5.63.0: e.g. clips fitted to another frame rate
        _done(jid, job, {"mp4": S._url(out)}, out, notes=notes)
    finally:
        shutil.rmtree(work, ignore_errors=True)




# ------------------------------------------------------------------ reformat_video
def _object_x(img, prev=None) -> Optional[float]:
    """Centre x (fraction of the width) of the busiest part of a grey frame: edge strength plus, when the frame before
    is given, twice the motion; the columns over 60 % of the peak, weighted. None for a flat frame."""
    import cv2
    import numpy as np
    f = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)
    e = np.abs(cv2.Sobel(f, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(f, cv2.CV_32F, 0, 1))
    if prev is not None:
        e += 2.0 * np.abs(f - cv2.GaussianBlur(prev, (5, 5), 0).astype(np.float32))
    col = e.sum(0)
    w = max(3, int(len(col) * 0.15)) | 1
    col = np.convolve(col, np.ones(w) / w, mode="same")
    if col.max() <= 1e-6 or col.max() < 1.2 * float(np.mean(col)):
        return None
    sel = col >= 0.6 * col.max()
    idx = np.nonzero(sel)[0]
    return float((idx * col[idx]).sum() / col[idx].sum() / len(col))


def _face_track(video: str, work: Path, src_w: int, src_h: int, dur: float) -> list[tuple[float, float]]:
    """(time, centre x as a fraction of the width) about 4 times a second, from the largest face (OpenCV), smoothed so
    the crop glides instead of jumping. With no face in the whole video it follows the main object (edges and
    motion, 5.45.8); with neither it keeps the centre."""
    import cv2
    import numpy as np
    sw = 480
    sh = max(2, int(round(src_h * sw / src_w / 2)) * 2)
    rate = 4.0
    proc = subprocess.Popen([S.FFMPEG, "-hide_banner", "-loglevel", "error", "-i", video, "-vf", f"fps={rate},scale={sw}:{sh}",
                             "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    cascade = None
    if not hasattr(cv2, "CascadeClassifier"):     # OpenCV 5 moved it out of the main build: follow the main object
        S.log.warning("reformat_video: this OpenCV (%s) has no CascadeClassifier; smart fit follows the main object",
                      cv2.__version__)
    else:
        cascade = cv2.CascadeClassifier(os.path.join(getattr(getattr(cv2, "data", None), "haarcascades", ""),
                                                     "haarcascade_frontalface_default.xml"))
        if cascade.empty():                         # no face model in this OpenCV build: follow the main object
            cascade = None
    xs, k = [], 0
    objs: list = []                                 # 5.45.8: the main object's centre, for videos with no face
    prev = None
    while True:
        buf = proc.stdout.read(sw * sh)
        if len(buf) < sw * sh:
            break
        img = np.frombuffer(buf, np.uint8).reshape(sh, sw)
        faces = cascade.detectMultiScale(img, scaleFactor=1.15, minNeighbors=5, minSize=(sh // 12, sh // 12)) \
            if cascade is not None else ()
        if len(faces):
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            xs.append((k / rate, (x + fw / 2) / sw))
        else:
            xs.append((k / rate, None))
        objs.append((k / rate, _object_x(img, prev)))
        prev = img
        k += 1
    proc.wait()
    if not xs:
        return [(0.0, 0.5), (dur, 0.5)]
    if all(v is None for _, v in xs):                 # no face anywhere: follow the main object (edges + motion)
        xs = objs
        if all(v is None for _, v in xs):
            return [(0.0, 0.5), (dur, 0.5)]
    # fill gaps with the nearest seen face, then smooth: rolling median, then a gentle follow (no snapping)
    vals = [v for _, v in xs]
    last = next(v for v in vals if v is not None)
    for i, v in enumerate(vals):
        if v is None:
            vals[i] = last
        else:
            last = v
    med = [float(np.median(vals[max(0, i - 3):i + 4])) for i in range(len(vals))]
    out, cur = [], med[0]
    for (t, _), v in zip(xs, med):
        if abs(v - cur) > 0.04:                       # dead zone: small moves don't move the camera
            cur += (v - cur) * 0.35
        out.append((t, cur))
    return out


def run_reformat(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=S.now(), progress="reading the video")
    video = p["inputs"]["video"]
    info = S._probe(video)
    sw, sh, dur = int(info["width"]), int(info["height"]), float(info.get("duration") or 0)
    w, h = SIZES[p["format"]]
    fps = int(p.get("fps") or round(info.get("fps") or 30))
    work = _work(jid)
    try:
        fit = p["fit"]
        target_ratio, src_ratio = w / h, sw / sh
        notes = []
        if fit == "smart" and src_ratio <= target_ratio * 1.02:
            fit = "blur"                             # nothing to crop sideways: fill instead
            notes.append("the source is not wider than the new format, so it was placed on a blurred fill")
        if fit == "smart":
            S._update(jid, progress="following faces")
            track = _face_track(video, work, sw, sh, dur)
            cw = _even(sh * target_ratio)
            cmds = []
            for t, cx in track:
                x = int(min(max(cx * sw - cw / 2, 0), sw - cw))
                cmds.append(f"{t:.3f} crop x {x};")
            cmd_file = work / "crop.cmd"
            cmd_file.write_text("\n".join(cmds))
            x0 = int(min(max(track[0][1] * sw - cw / 2, 0), sw - cw))
            vf = (f"sendcmd=f='{_filter_path(cmd_file)}',crop={cw}:{sh}:{x0}:0,scale={w}:{h}:flags=lanczos,setsar=1,fps={fps}")
            notes.append(f"crop follows the main face ({len(track)} checkpoints)")
        elif fit == "center":
            vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,fps={fps}"
        elif fit == "fit":
            vf = _fit_filter("contain", w, h, p.get("background") or "#000000") + f",fps={fps}"
        else:
            vf = _fit_filter("blur", w, h, "#000000") + f",fps={fps}"
        lufs = PLATFORMS[p.get("platform") or "none"][2]
        limit = p.get("max_seconds")
        dest = S._dest(job["library"], "video")
        out = dest / f"{job['name']}_{jid[:8]}.mp4"
        pre, tags = to709(video)             # 5.63.0: an untagged SD source is BT.601; the result is BT.709 and says so
        vf = pre + vf
        S._update(jid, progress="rendering")
        if lufs and info.get("has_audio"):                    # levelled in two passes (see level_final)
            mixed = out.with_name(out.stem + "_mix.mkv")
            try:
                S._ffmpeg_ok("-i", video, *(["-t", f"{float(limit):.3f}"] if limit else []), "-filter_complex", f"[0:v]{vf}[v]",
                             "-map", "[v]", "-map", "0:a:0", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                             "-pix_fmt", "yuv420p", *tags, "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2", str(mixed),
                             what="reformat")
                level_final(mixed, out, lufs, what="reformat sound")
            finally:
                mixed.unlink(missing_ok=True)
        else:
            S._ffmpeg_ok("-i", video, *(["-t", f"{float(limit):.3f}"] if limit else []), "-filter_complex", f"[0:v]{vf}[v]",
                         "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                         "-pix_fmt", "yuv420p", *tags, "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(out),
                         what="reformat")
        plat = p.get("platform") or "none"
        longest = PLATFORMS[plat][3]
        length = min(dur, float(limit)) if limit else dur
        if longest and length > longest:
            notes.append(f"WARNING: {length:.0f} s is longer than {plat} usually allows ({longest} s); trim it "
                         "(max_seconds) or check the platform's current limit")
        notes.insert(0, f"{sw}x{sh} -> {w}x{h} ({fit})" + (f", loudness {lufs} LUFS for {plat}" if lufs and info.get("has_audio") else ""))
        _done(jid, job, {"mp4": S._url(out)}, out, notes=notes)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ check_text (OCR)
_ocr = {"engine": None}
_ocr_lock = threading.Lock()


def ocr_lines(image_path: str) -> list[dict]:
    with _ocr_lock:
        if _ocr["engine"] is None:
            from rapidocr_onnxruntime import RapidOCR
            _ocr["engine"] = RapidOCR()
        result, _ = _ocr["engine"](image_path)
    lines = []
    for box, text, score in result or []:
        ys = [pt[1] for pt in box]
        xs = [pt[0] for pt in box]
        lines.append({"text": text, "score": round(float(score), 3), "x": min(xs), "y": min(ys), "w": max(xs) - min(xs),
                      "h": max(ys) - min(ys)})
    lines.sort(key=lambda l: (round(l["y"] / max(8.0, l["h"] * 0.6)), l["x"]))
    return lines


def text_match(expected: str, found: str) -> float:
    """How much of the expected text is in what was read, 0-1.
    5.63.0: also counted word by word in any order. Lettering that wraps ("Fresh bread" / "7 am" on a chalkboard) is
    read line by line, and the lines of hand lettering do not always come back in reading order, so a correct sign read
    as "Fresh 7am bread" scored 77 % and cost two more renders. A word counts when it was read as a word, when it is
    part of a longer read word and has 4+ letters, or when it was read joined to its neighbour ("7 am" as "7am")."""
    def n(s):
        return re.sub(r"[^a-z0-9]+", "", s.lower())
    a, b = n(expected), n(found)
    if not a:
        return 1.0
    if a in b:
        return 1.0
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    in_order = sum(m.size for m in sm.get_matching_blocks()) / len(a)
    want = re.findall(r"[a-z0-9]+", expected.lower())
    read = set(re.findall(r"[a-z0-9]+", found.lower()))
    got = 0
    for i, w in enumerate(want):
        joined = [want[i - 1] + w] if i else []
        joined += [w + want[i + 1]] if i + 1 < len(want) else []
        if w in read or (len(w) >= 4 and w in b) or any(j in read for j in joined):
            got += len(w)
    return round(max(in_order, got / max(1, sum(len(w) for w in want))), 3)


# ------------------------------------------------------------------ tool definitions
GRAPHIC_FIELDS = """template: what to draw.
  title (title card), lower_third (name + role bar over video; use transparent=true), quote, thumbnail (huge words +
  subject image; use size "thumbnail"), list, steps (numbered), stats (big numbers), chart, timeline, comparison (two
  columns), meme (image + top/bottom text), text (headline + paragraph slide), kinetic (words pop one by one), code
  (code panel), end_card, caption_bar (one subtitle-style line).
title: the headline (name for lower_third, top line for meme). *word* = accent colour, **word** = highlight block.
  Shrinks to fit.
subtitle: second line (role for lower_third, tag for thumbnail, centre text for donut charts).
text: body text (quote, paragraph, kinetic words, code, meme top text).
footer: small last line (source, author, handle, meme bottom text).
items: list entries. list/steps: "Short title: detail". stats: "42%: of voters". chart: "Label: 42". timeline:
  "2024: what happened". comparison: "Row label | left | right".
columns: two column headings for comparison, e.g. ["Before", "After"].
chart: "bar" (default up to 7 items), "column", "line", "pie" or "donut". unit: appended to values, e.g. "%".
image: a photo for the background (or the subject, with image_mode "side"; the meme picture).
logo: a small logo image in the corner.
size: landscape 1920x1080, vertical 1080x1920 (Shorts/Reels), square, portrait 1080x1350, thumbnail 1280x720.
theme: bold = accent colour background. font: bold = tall uppercase, elegant = serif. accent: hex colour.
transparent: no background (for overlays on video). meme_style: classic (outlined text on the image) or caption
  (text bar above it)."""


def _timeline_fps(clips: list) -> int:
    """edit_video without fps (5.45.2): the frame rate most of its video clips have (24 / 25 / 30), so generated 24 fps
    clips aren't pulled onto a 30 fps timeline and judder; 30 for stills only.
    5.63.0: a whole-number rate from 12 to 60 is kept as it is (32 fps FILM-smoothed body shots and 48 fps DFR clips
    were snapped to 30, which drops frames unevenly); only other rates snap to 24 / 25 / 30."""
    from collections import Counter
    seen = Counter()
    for c in clips:
        try:
            info = S._probe(c.get("src") or "") if c.get("kind") == "video" else {}
        except Exception:  # noqa: BLE001
            info = {}
        f = info.get("fps")
        if f:
            f = float(f)
            rate = round(f) if 12 <= round(f) <= 60 and abs(f - round(f)) < 0.05 else min((24, 25, 30), key=lambda x: abs(x - f))
            seen[rate] += float(info.get("duration") or 1)
    return seen.most_common(1)[0][0] if seen else 30


def register(server) -> None:
    global S
    S = server
    S.LIGHT_WORKFLOWS.update({"graphic", "animate", "captions", "edit", "reformat"})
    S.LOCAL_RUNNERS.update({"graphic": run_graphic, "animate": run_animate, "captions": run_captions,
                            "edit": run_edit, "reformat": run_reformat})
    S.MODEL_LICENSES.update({"Chromium templates": "media-gen templates; fonts SIL OFL 1.1",
                             "faster-whisper": "MIT (Whisper weights MIT)", "OpenCV": "Apache-2.0",
                             "RapidOCR": "Apache-2.0"})
    mcp = S.mcp

    def graphic_params(template, title, subtitle, text, footer, items, columns, chart, unit, image, image_mode, logo,
                       size, theme, font, accent, align, transparent, meme_style) -> dict:
        if template not in TEMPLATES:
            raise ValueError(f"template must be one of {', '.join(TEMPLATES)}")
        if not any([title, subtitle, text, footer, items]):
            raise ValueError("give the graphic some content: title, text or items")
        if template in ("list", "steps", "stats", "chart", "timeline", "comparison") and not items:
            raise ValueError(f"template {template} needs items (one entry per line, e.g. \"Label: value\")")
        items = [str(x) for x in (items or [])][:12]
        if template == "chart" and not any(re.search(r"\d", x.split(":", 1)[-1].split("|", 1)[-1]) for x in items):
            raise ValueError('chart items need numbers, e.g. ["Jan: 12", "Feb: 30"]')
        inputs = {}
        if image:
            inputs["image"] = S._media(image, "image", "image")
        if logo:
            inputs["logo"] = S._media(logo, "image", "logo")
        if template == "meme" and not image:
            raise ValueError("meme needs an image")
        return {"inputs": inputs, "template": template, "title": title, "subtitle": subtitle, "text": text,
                "footer": footer, "items": items, "columns": list(columns or [])[:2] or None, "chart": chart,
                "unit": unit, "image_mode": image_mode, "size": size, "theme": theme, "font": font,
                "accent": _hex(accent, "#f5b700"), "align": align, "transparent": bool(transparent),
                "meme_style": meme_style, "seed": 0}

    @mcp.tool(description="""Draw a graphic with exact, crisp text (browser-rendered templates, no GPU): title cards, lower thirds,
thumbnails, infographics, quote cards, memes, slides; or animate it into a clip (titles slide in, charts grow,
counters count, words pop). Output: PNG (+ JPEG for thumbnails), or with animate=true an MP4 (a transparent .mov with
transparent=true, for edit_video overlays). Make pictures with generate_image and pass them as image.
""" + GRAPHIC_FIELDS + """
animate: true = video clip. duration_seconds: 2-60. outro: fade/slide out at the end.
""" + S.LIBRARY_NOTE + "\nname: optional.")
    def make_graphic(
        template: Literal["title", "lower_third", "quote", "thumbnail", "list", "steps", "stats", "chart", "timeline",
                          "comparison", "meme", "text", "kinetic", "code", "end_card", "caption_bar"],
        library: str,
        title: Optional[str] = None, subtitle: Optional[str] = None, text: Optional[str] = None,
        footer: Optional[str] = None, items: Optional[list[str]] = None, columns: Optional[list[str]] = None,
        chart: Optional[Literal["bar", "column", "line", "pie", "donut"]] = None, unit: Optional[str] = None,
        image: Optional[str] = None, image_mode: Literal["background", "side"] = "background", logo: Optional[str] = None,
        size: Literal["landscape", "vertical", "square", "portrait", "thumbnail"] = "landscape",
        theme: Literal["dark", "light", "bold"] = "dark",
        font: Literal["modern", "bold", "condensed", "elegant", "tech", "comic"] = "modern",
        accent: str = "#f5b700", align: Literal["left", "center"] = "left", transparent: bool = False,
        meme_style: Literal["classic", "caption"] = "classic", animate: bool = False, duration_seconds: float = 6.0,
        fps: Literal[24, 25, 30, 60] = 30, outro: bool = True, name: Optional[str] = None,
    ) -> str:
        params = graphic_params(template, title, subtitle, text, footer, items, columns, chart, unit, image, image_mode,
                                logo, size, theme, font, accent, align, transparent, meme_style)
        if animate:
            params.update(duration=S._check_range("duration_seconds", duration_seconds, 2, 60), fps=int(fps),
                          outro=bool(outro))
            return S.submit(tool="make_graphic", workflow="animate", kind="video", library=S._check_library(library),
                            name=S.slug(name or title or text or template, "animation"), params=params,
                            model_label="Chromium templates",
                            eta=f"about {max(10, int(params['duration'] * 6))} seconds")
        return S.submit(tool="make_graphic", workflow="graphic", kind="image", library=S._check_library(library),
                        name=S.slug(name or title or text or template, "graphic"), params=params,
                        model_label="Chromium templates", eta="a few seconds")

    @mcp.tool(description="""Add captions to a video: word-timed, burned into the picture, plus .srt/.vtt files for YouTube's
caption upload. Runs on the CPU beside other jobs.
video: the video to caption.
style: "pop" (default; Shorts/Reels style, 2-4 big words at a time, the spoken word lights up), "karaoke" (a whole line
  that fills with colour as it is sung: lyric videos), "clean" (classic two-line subtitles on a dark box), "boxed"
  (like pop, the current word in a colour box).
lyrics: the exact words (song lyrics or a script, one line per sung/spoken line); they are timed against the audio,
  so the captions read exactly as written. Without lyrics, the words are transcribed (speech recognition).
parody_job: a generate_parody_song job_id: captions its new lyrics with the exact line timing from the song analysis
  (for the parody song itself, or a music video made from it).
words_per_line: words shown at once (default 3 vertical / 4 landscape for pop, 7 karaoke, 12 clean).
position: "auto" (default: lower middle on vertical video, bottom on landscape), "bottom", "middle", "top".
font: "bold" (default, tall), "modern", "condensed", "comic". color: text colour (default white).
highlight: colour of the current word (default "#f5b700"). uppercase: default true for pop/boxed.
language: "auto" (default) or a code like "en", "es".
""" + S.LIBRARY_NOTE + "\nname: optional.")
    def add_captions(
        video: str,
        library: str,
        style: Literal["pop", "karaoke", "clean", "boxed"] = "pop",
        lyrics: Optional[str] = None, parody_job: Optional[str] = None,
        words_per_line: Optional[int] = None,
        position: Literal["auto", "bottom", "middle", "top"] = "auto",
        font: Literal["bold", "modern", "condensed", "comic"] = "bold",
        color: str = "#ffffff", highlight: str = "#f5b700", uppercase: Optional[bool] = None,
        language: str = "auto", name: Optional[str] = None,
    ) -> str:
        v = S._media(video, "video", "video")
        if parody_job:
            pj = S._get(parody_job.strip())
            if not pj or pj.get("tool") != "generate_parody_song":
                raise ValueError("parody_job must be the job_id of a generate_parody_song job")
            parody_job = pj["id"]
        if words_per_line is not None:
            words_per_line = int(S._check_range("words_per_line", words_per_line, 1, 16))
        params = {"inputs": {"video": v}, "style": style, "lyrics": (lyrics or "").strip() or None,
                  "parody_job": parody_job, "words_per_line": words_per_line, "position": position, "font": font,
                  "color": _hex(color, "#ffffff"), "highlight": _hex(highlight, "#f5b700"), "uppercase": uppercase,
                  "language": (language or "auto").strip().lower(), "seed": 0}
        return S.submit(tool="add_captions", workflow="captions", kind="video", library=S._check_library(library),
                        name=S.slug(name or Path(v).stem + "_captions", "captions"), params=params,
                        model_label="faster-whisper + libass", eta="about 20-60 s per minute of video (CPU)")

    @mcp.tool(description="""Edit a video on one timeline: clips and stills in order (stills pan or zoom), a transition per cut,
graphics/videos/text on top, music, voice-over and sound effects, loudness levelled for YouTube. Assembles explainers,
Shorts and montages from other tools' parts. Runs on the CPU.
clips: the main track, in order. Each: {"src": video or image, "duration": seconds (images: default 4; videos:
  default their length), "trim_start": s, "trim_end": s, "speed": 0.25-4, "volume": 0-2 (the clip's own sound),
  "motion" (images): "zoom_in" (default), "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down", "none",
  "fit": "cover" (default, fill and crop), "contain" (whole picture, bars), "blur" (whole picture on a blurred fill),
  "transition" (into this clip): "cut" (default), "fade", "fadeblack", "fadewhite", "dissolve", "slide|wipe" +
  left/right (slide also up/down), "circleopen", "smoothleft", "pixelize", "radial"; "transition_seconds": 0.5}.
overlays: pictures or videos on top (logos, animated make_graphic clips, transparent lower thirds, picture-in-picture). Each:
  {"src", "start", "end", "position": "full", "center", or top/bottom/left/right and corners like "top_left",
  "width": 0.05-1 of the frame (0.35), "x"/"y": fractions instead, "fade": s (0.3), "opacity": 0-1}.
texts: quick text on screen, drawn as real type. Each: {"text", "start", "end", "style": "caption" (a subtitle bar,
  default), "title" (big centred title), "lower_third" (with "subtitle" for the second line), "big" (huge words)}.
audio: extra tracks. Each: {"src", "start": where on the timeline (s), "trim_start", "duration", "volume" (default 1),
  "role": "music" (default; dips automatically under speech when "duck" is true, the default), "voice" (narration:
  music ducks under it) or "sfx", "fade_in", "fade_out" (music default 1.5), "loop": repeat to fill}.
keep_clip_audio: keep the clips' own sound (music ducks under it).
fps: 24, 25 or 30 (default: the frame rate most of the video clips have, kept as it is when it is a whole number
  such as 24, 25, 30, 32 or 48; 30 for stills only). A clip at another rate has frames repeated or dropped to fit, and
  the job's notes name it.
loudness: youtube = -14 LUFS (also Shorts/Reels/TikTok), broadcast = -23.
font, accent: style for texts (as make_graphic). background: bar/pad colour (default black).
""" + S.LIBRARY_NOTE + "\nname: optional.\n\n" + S.MEDIA_NOTE)
    def edit_video(
        clips: list[dict | str],
        library: str,
        overlays: Optional[list[dict | str]] = None, texts: Optional[list[dict | str]] = None,
        audio: Optional[list[dict | str]] = None,
        size: Literal["landscape", "vertical", "square", "portrait"] = "landscape",
        fps: Optional[Literal[24, 25, 30]] = None, keep_clip_audio: bool = True,
        loudness: Literal["youtube", "broadcast", "none"] = "youtube",
        font: Literal["modern", "bold", "condensed", "elegant", "tech", "comic"] = "modern",
        accent: str = "#f5b700", background: str = "#000000", name: Optional[str] = None,
    ) -> str:
        if not 1 <= len(clips or []) <= 120:
            raise ValueError("clips must hold 1 to 120 entries")
        out_clips = []
        for i, c in enumerate(clips):
            if isinstance(c, str):
                c = {"src": c}
            if not isinstance(c, dict) or not c.get("src"):
                raise ValueError(f"clips[{i}] needs a src (a video or image reference)")
            path, kind = _media_any(c["src"], f"clips[{i}].src")
            item = {"src": path, "kind": kind}
            for k in ("duration", "trim_start", "trim_end"):
                if c.get(k) is not None:
                    item[k] = S._check_range(f"clips[{i}].{k}", c[k], 0, 7200)
            if item.get("duration") is not None and item["duration"] < 0.2:
                raise ValueError(f"clips[{i}].duration must be at least 0.2 s")
            item["speed"] = S._check_range(f"clips[{i}].speed", c.get("speed", 1), 0.25, 4)
            item["volume"] = S._check_range(f"clips[{i}].volume", c.get("volume", 1), 0, 2)
            item["motion"] = c.get("motion") or ("zoom_in" if kind == "image" else "none")
            if item["motion"] not in MOTIONS:
                raise ValueError(f"clips[{i}].motion must be one of {', '.join(MOTIONS)}")
            item["fit"] = c.get("fit") or "cover"
            if item["fit"] not in ("cover", "contain", "blur"):
                raise ValueError(f"clips[{i}].fit must be cover, contain or blur")
            item["transition"] = c.get("transition") or "cut"
            if item["transition"] not in TRANSITIONS:
                raise ValueError(f"clips[{i}].transition must be one of {', '.join(TRANSITIONS)}")
            item["transition_seconds"] = S._check_range(f"clips[{i}].transition_seconds", c.get("transition_seconds", 0.5), 0.1, 3)
            out_clips.append(item)
        out_ov = []
        for i, o in enumerate(overlays or []):
            if isinstance(o, str):
                o = {"src": o}
            if not isinstance(o, dict) or not o.get("src"):
                raise ValueError(f"overlays[{i}] needs a src")
            path, kind = _media_any(o["src"], f"overlays[{i}].src")
            pos = o.get("position") or "auto"           # auto: full frame for frame-sized graphics, else centred
            if pos not in POSITIONS + ("auto",):
                raise ValueError(f"overlays[{i}].position must be one of {', '.join(POSITIONS)}")
            item = {"src": path, "kind": kind, "position": pos,
                    "start": S._check_range(f"overlays[{i}].start", o.get("start", 0), 0, 7200),
                    "width": S._check_range(f"overlays[{i}].width", o.get("width", 0.35), 0.05, 1),
                    "fade": S._check_range(f"overlays[{i}].fade", o.get("fade", 0.3), 0, 5),
                    "opacity": S._check_range(f"overlays[{i}].opacity", o.get("opacity", 1), 0, 1)}
            if o.get("end") is not None:
                item["end"] = S._check_range(f"overlays[{i}].end", o["end"], 0, 7200)
            for k in ("x", "y"):
                if o.get(k) is not None:
                    item[k] = S._check_range(f"overlays[{i}].{k}", o[k], -1, 2)
            out_ov.append(item)
        out_tx = []
        for i, t in enumerate(texts or []):
            if isinstance(t, str):
                t = {"text": t}
            if not isinstance(t, dict) or not str(t.get("text") or "").strip():
                raise ValueError(f"texts[{i}] needs text")
            style = t.get("style") or "caption"
            if style not in ("caption", "title", "lower_third", "label", "big"):
                raise ValueError(f"texts[{i}].style must be caption, title, lower_third or big")
            item = {"text": str(t["text"])[:300], "style": style, "subtitle": t.get("subtitle"),
                    "start": S._check_range(f"texts[{i}].start", t.get("start", 0), 0, 7200),
                    "fade": S._check_range(f"texts[{i}].fade", t.get("fade", 0.25), 0, 3)}
            if t.get("end") is not None:
                item["end"] = S._check_range(f"texts[{i}].end", t["end"], 0, 7200)
            out_tx.append(item)
        out_au = []
        for i, a in enumerate(audio or []):
            if isinstance(a, str):
                a = {"src": a}
            if not isinstance(a, dict) or not a.get("src"):
                raise ValueError(f"audio[{i}] needs a src")
            path, _ = _media_any(a["src"], f"audio[{i}].src", kinds=("audio", "video"))
            role = a.get("role") or "music"
            if role not in ("music", "voice", "sfx"):
                raise ValueError(f"audio[{i}].role must be music, voice or sfx")
            item = {"src": path, "role": role, "duck": bool(a.get("duck", True)), "loop": bool(a.get("loop", False)),
                    "start": S._check_range(f"audio[{i}].start", a.get("start", 0), 0, 7200),
                    "trim_start": S._check_range(f"audio[{i}].trim_start", a.get("trim_start", 0), 0, 7200),
                    "volume": S._check_range(f"audio[{i}].volume", a.get("volume", 1), 0, 3),
                    "fade_in": S._check_range(f"audio[{i}].fade_in", a.get("fade_in", 0), 0, 30)}
            if a.get("fade_out") is not None:
                item["fade_out"] = S._check_range(f"audio[{i}].fade_out", a["fade_out"], 0, 30)
            if a.get("duration") is not None:
                item["duration"] = S._check_range(f"audio[{i}].duration", a["duration"], 0.1, 7200)
            out_au.append(item)
        params = {"inputs": {"files": sorted({c["src"] for c in out_clips} | {o["src"] for o in out_ov} | {a["src"] for a in out_au})},
                  "clips": out_clips, "overlays": out_ov, "texts": out_tx, "audio": out_au, "size": size,
                  "fps": int(fps or _timeline_fps(out_clips)),
                  "keep_clip_audio": bool(keep_clip_audio), "loudness": loudness, "font": font,
                  "accent": _hex(accent, "#f5b700"), "background": _hex(background, "#000000"), "seed": 0}
        est = sum(c.get("duration") or 6 for c in out_clips)
        return S.submit(tool="edit_video", workflow="edit", kind="video", library=S._check_library(library),
                        name=S.slug(name or "edit", "edit"), params=params, model_label="ffmpeg",
                        eta=f"about {max(15, int(est * 1.5))} seconds (CPU)")

    @mcp.tool(description="""Reformat a video for another screen: landscape to vertical (Shorts, Reels, TikTok), square,
4:5 portrait, or back to landscape, with the loudness each platform expects. Runs on the CPU beside other jobs.
video: the video to reformat.
format: "vertical" 1080x1920 (default), "square" 1080x1080, "portrait" 1080x1350, "landscape" 1920x1080.
fit: "smart" (default: the crop follows the main face so the speaker stays in frame), "blur" (the whole picture on a
  blurred copy of itself; nothing cut off), "center" (centre crop), "fit" (whole picture with bars).
platform: "shorts", "reels", "tiktok" or "youtube" sets -14 LUFS loudness and warns when the video is longer than
  the platform usually takes; "none" (default) leaves the sound alone.
max_seconds: cut the video at this length. fps: optional output frame rate (default: the source's).
""" + S.LIBRARY_NOTE + "\nname: optional.")
    def reformat_video(
        video: str,
        library: str,
        format: Literal["vertical", "square", "portrait", "landscape"] = "vertical",
        fit: Literal["smart", "blur", "center", "fit"] = "smart",
        platform: Literal["shorts", "reels", "tiktok", "youtube", "none"] = "none",
        max_seconds: Optional[float] = None, fps: Optional[Literal[24, 25, 30, 60]] = None,
        name: Optional[str] = None,
    ) -> str:
        v = S._media(video, "video", "video")
        params = {"inputs": {"video": v}, "format": format, "fit": fit, "platform": platform,
                  "max_seconds": S._check_range("max_seconds", max_seconds, 1, 7200) if max_seconds else None,
                  "fps": int(fps) if fps else None, "seed": 0}
        return S.submit(tool="reformat_video", workflow="reformat", kind="video", library=S._check_library(library),
                        name=S.slug(name or Path(v).stem + "_" + format, "reformat"), params=params,
                        model_label="ffmpeg + OpenCV", eta="about 20-60 s per minute of video (CPU)")

    @mcp.tool(description="""Read the text in an image (or a video frame) and check it against the text it should show. Use it
after generate_image when the picture must contain words (a sign, a poster): if the words are wrong, regenerate with
another seed or put the text on with make_graphic / edit_video instead. Answers at once (no job).
image: an image, or a video with at_seconds to check one frame.
expected: the wanted text; several pieces separated by "|" or new lines are checked one by one.
at_seconds: for a video, the moment to check (default 1.0).""")
    def check_text(image: str, expected: Optional[str] = None, at_seconds: float = 1.0) -> str:
        try:
            path, kind = _media_any(image, "image", kinds=("image", "video"))
        except ValueError as exc:
            return f"check_text: {exc}"
        tmp = None
        if kind == "video":
            tmp = S.STATE_DIR / "work" / f"ocr_{os.getpid()}_{threading.get_ident()}.png"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            S._ffmpeg_ok("-ss", f"{max(0.0, float(at_seconds)):.3f}", "-i", path, "-frames:v", "1", str(tmp), what="frame grab")
            path = str(tmp)
        try:
            lines = ocr_lines(path)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
        found = " ".join(l["text"] for l in lines)
        out = ["Text found (top to bottom):"] + [f"  {l['text']}  (confidence {l['score']:.0%})" for l in lines[:40]]
        if not lines:
            out = ["No readable text found."]
        if expected:
            wanted = [x.strip() for x in re.split(r"[|\n]", expected) if x.strip()]
            scores = [(w, text_match(w, found)) for w in wanted]
            ok = all(sc >= 0.9 for _, sc in scores)
            out.append("Check: " + ("PASS, the wanted text is there." if ok else "FAIL, some wanted text is missing or misspelt."))
            out += [f"  {'ok ' if sc >= 0.9 else 'BAD'} {sc:.0%}  \"{w}\"" for w, sc in scores]
            if not ok:
                out.append("Fix: regenerate with another seed and simpler/shorter wording, or draw the words with "
                           "make_graphic (exact type) and lay them over the picture.")
        return "\n".join(out)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "render-chunk":
        _chunk_main(sys.argv[2:])
