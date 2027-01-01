"""Evidence for review_playthrough: frames, bursts, strips, clips and on-screen text per issue, findings the player
didn't mention, and a rough map of the session.

Everything works in timestamps read from the file (showinfo pts with -copyts), never in frame numbers, so 24-120 fps
and variable frame rate recordings line up. Each issue window is decoded on its own (a fast seek to the keyframe
before it, then forward), never the whole file frame by frame. The whole-file scans (black, frozen, hitches, scene
cuts, game-track loudness, on-screen error text) read low-resolution frames in chunks of at most CHUNK_S seconds so
no ffmpeg call comes near the server's 1800 s limit.

OCR and the vision model are passed in as callables (either may be None): ocr(path) -> list of str or of dicts with
"text"; vision(image_paths, prompt) -> str. Nothing here calls the network.

Public:
  window(issue, lookback, after) -> (t0, t1); anchor_time(issue) -> t
  motion_curve(path, t0, t1, scale=160) -> {"times", "energy", "dup", "gaps", "black", "sharp", "fps"}
  capture(path, info, issue, out_dir, opts) -> evidence dict (paths relative to out_dir)
  scan_file(path, info, work, opts) -> {"black", "freeze", "silence", "loud", "clip", "hitches", "cuts", "ocr", ...}
  auto_findings(path, info, work, spoken_windows, opts) -> list of findings (issue shape, detected_by "auto")
  timeline(info, cuts, black_ranges, words, ocr_titles) -> segments; assign(issue, segments) -> segment id
"""
from __future__ import annotations

import json
import logging
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional

import numpy as np

log = logging.getLogger("media-mcp.pt_evidence")

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
CHUNK_S = 900.0              # whole-file scans read at most this many seconds per ffmpeg call
CALL_TIMEOUT = 1700          # seconds, under the server's 1800 s per-call limit
DUP_DIFF = 0.35              # mean absolute grey difference (0-255, 160 px) under which two frames are the same
BLACK_LUMA = 18.0            # a frame darker than this on average is black
BURST_JPEG_W = 960
DEICTIC = re.compile(r"(?i)\b(this|here|that|right now|just now|there|see that|look)\b")
GLITCHY = re.compile(r"(?i)\b(flicker\w*|flash\w*|snap\w*|pop\w*|glitch\w*|clip\w*|jitter\w*|stutter\w*|"
                     r"animation\w*|t-?pose|slid\w*|teleport\w*|z-?fight\w*|blink\w*|frame|twitch\w*|jump\w*)\b")
SHORT_GLITCH = re.compile(r"(?i)\b(flicker\w*|flash\w*|one frame|for a frame|pop\w*|blink\w*|z-?fight\w*|twitch\w*)\b")
ERROR_WORDS = re.compile(r"(?i)(error|failed|disconnected|lost connection|exception|script|\bnil\b|attempt to|"
                         r"error code)")
MENU_WORDS = re.compile(r"(?i)\b(play|start|options|settings|menu|continue|new game|quit|loading)\b")
AREA_RX = re.compile(r"(?i)\b((?:level|area|map|zone|stage|world|chapter)\s+\w+|[a-z]+ (?:screen|menu|room|"
                     r"door|village|forest|cave|castle|shop))\b")


# ------------------------------------------------------------------------------------------------ small helpers

def _ff(*args, timeout: int = CALL_TIMEOUT, binary: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run([FFMPEG, "-hide_banner", "-nostdin", *args], capture_output=True, timeout=timeout,
                          text=not binary)


def mmss(t: float) -> str:
    t = max(0.0, float(t))
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    frac = t - int(t)
    base = f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
    return base + (f".{int(frac * 10)}" if frac >= 0.05 else "")


def _vinfo(info: Optional[dict], path=None) -> dict:
    """Video facts from pt_ingest.probe() or S._probe()-style dicts (or probed here): w, h, fps, vfr, duration."""
    info = dict(info or {})
    v = info.get("video") or {}
    out = {"w": v.get("w") or info.get("width"), "h": v.get("h") or info.get("height"),
           "fps": v.get("fps") or v.get("fps_avg") or info.get("fps"), "vfr": bool(v.get("vfr")),
           "duration": float(info.get("duration") or 0), "audio": info.get("audio")}
    if (not out["w"] or not out["duration"]) and path:
        try:
            r = subprocess.run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                               capture_output=True, text=True, timeout=120)
            d = json.loads(r.stdout or "{}")
            vs = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
            out["w"] = out["w"] or vs.get("width")
            out["h"] = out["h"] or vs.get("height")
            num, _, den = (vs.get("avg_frame_rate") or "0/1").partition("/")
            if not out["fps"] and float(den or 1):
                out["fps"] = float(num) / float(den or 1)
            out["duration"] = out["duration"] or float((d.get("format") or {}).get("duration") or 0)
            if out["audio"] is None:
                out["audio"] = [{"n": i} for i, s in enumerate(s for s in d.get("streams", [])
                                                              if s.get("codec_type") == "audio")]
        except Exception as exc:  # noqa: BLE001
            log.info("probe failed: %s", exc)
    out["w"], out["h"] = int(out["w"] or 1280), int(out["h"] or 720)
    out["fps"] = float(out["fps"] or 30.0)
    return out


def _even(n: int) -> int:
    return max(2, int(n) // 2 * 2)


def anchor_time(issue: dict) -> float:
    """Where the moment most likely is: at the start of the utterance when the player points ("this", "here", "right
    now"), else a little before it (players usually speak a moment after the thing happens)."""
    st = float(issue.get("start") or 0)
    said = (issue.get("said") or "") + " " + (issue.get("raw") or "")
    return max(0.0, st - (0.3 if DEICTIC.search(said) else 1.5))


def window(issue: dict, lookback: float = 6.0, after: float = 3.0) -> tuple:
    """The span of the recording to look at for one issue: from lookback before the utterance to after its end. A
    pointing word ("this", "here") keeps the far end of the lookback short of the full length."""
    st, en = float(issue.get("start") or 0), float(issue.get("end") or issue.get("start") or 0)
    said = (issue.get("said") or "") + " " + (issue.get("raw") or "")
    lb = float(lookback) * (0.6 if DEICTIC.search(said) else 1.0)
    return max(0.0, st - lb), max(st + 0.5, en + float(after))


# ------------------------------------------------------------------------------------------------ motion

def motion_curve(path, t0: float, t1: float, scale: int = 160, info: Optional[dict] = None,
                 keep_frames: bool = False) -> dict:
    """Grey, downscaled frames of [t0, t1] at the file's own frame times: energy (mean absolute difference to the
    previous frame), dup (identical to the previous frame: a dropped or repeated frame), gaps (frame-time steps over
    1.5x the median: missing time), black (very dark frames), sharp (Laplacian variance). One decode."""
    import cv2
    vi = _vinfo(info, path)
    w = int(scale)
    h = _even(round(vi["h"] * w / max(1, vi["w"])))
    dur = max(0.05, float(t1) - float(t0))
    r = _ff("-ss", f"{max(0.0, t0):.3f}", "-copyts", "-t", f"{dur:.3f}", "-i", str(path), "-an", "-sn",
            "-vf", f"scale={w}:{h},format=gray,showinfo", "-fps_mode", "passthrough", "-f", "rawvideo", "-",
            binary=True, timeout=max(120, int(dur * 20)))
    err = r.stderr.decode("utf-8", "replace") if isinstance(r.stderr, bytes) else (r.stderr or "")
    times = [float(x) for x in re.findall(r"pts_time:\s*([-\d.]+)", err)]
    raw = r.stdout or b""
    n = min(len(raw) // (w * h), len(times))
    frames = np.frombuffer(raw[:n * w * h], dtype=np.uint8).reshape(n, h, w) if n else np.zeros((0, h, w), np.uint8)
    times = times[:n]
    energy, dup, black, sharp = [], [], [], []
    prev = None
    for f in frames:
        ff = f.astype(np.float32)
        d = float(np.abs(ff - prev).mean()) if prev is not None else 0.0
        energy.append(d)
        dup.append(prev is not None and d < DUP_DIFF)
        black.append(float(ff.mean()) < BLACK_LUMA)
        sharp.append(float(cv2.Laplacian(f, cv2.CV_32F).var()))
        prev = ff
    gaps = []
    if len(times) > 3:
        steps = np.diff(times)
        med = float(np.median(steps)) or (1.0 / vi["fps"])
        for i, s in enumerate(steps):
            if s > 1.5 * med:
                gaps.append([round(times[i], 3), round(float(s), 4)])
    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 2 and times[-1] > times[0] else vi["fps"]
    out = {"times": times, "energy": energy, "dup": dup, "gaps": gaps, "black": black, "sharp": sharp,
           "fps": round(fps, 3), "size": (w, h)}
    if keep_frames:
        out["frames"] = frames
    return out


def _peaks(mc: dict, anchor: float) -> tuple:
    """(peak time or None, onsets): the motion peak nearest the anchor among clear peaks, and the times motion
    starts (energy rising over the threshold after being under it)."""
    e = np.array(mc["energy"], dtype=float)
    t = mc["times"]
    if len(e) < 3:
        return None, []
    base = float(np.median(e))
    thr = max(2.0, base * 3.0, float(np.percentile(e, 90)) * 0.8 if len(e) > 10 else 0)
    cands = [i for i in range(1, len(e)) if e[i] >= thr and e[i] >= e[i - 1] and (i + 1 >= len(e) or e[i] >= e[i + 1])]
    if not cands:
        return None, []
    best = max(cands, key=lambda i: e[i] / (1.0 + abs(t[i] - anchor) / 2.0))
    if best - 1 >= 1 and e[best - 1] >= thr:      # a flash changes twice (on and off): report the frame it starts
        best -= 1
    onsets = [round(t[i], 3) for i in range(1, len(e)) if e[i] >= thr and e[i - 1] < thr]
    return round(t[best], 3), onsets[:20]


# ------------------------------------------------------------------------------------------------ frame files

def _grab(path, t: float, out: Path, width: Optional[int] = None) -> Optional[Path]:
    """One frame at time t (accurate seek), full size or scaled to width."""
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = ["-vf", f"scale={width}:-2"] if width else []
    q = ["-q:v", "3"] if out.suffix.lower() in (".jpg", ".jpeg") else []
    _ff("-ss", f"{max(0.0, t):.3f}", "-i", str(path), "-frames:v", "1", "-an", *vf, *q, "-y", str(out), timeout=120)
    return out if out.is_file() and out.stat().st_size else None


def _burst_files(path, times: list, dups: list, out_dir: Path, rel: str, t0: float, t1: float) -> list:
    """The chosen frames of [t0, t1], written in order as f01_t12.433.jpg (960 px wide); one decode of the span with a
    select by frame time."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not times:
        return []
    tmp = out_dir / "_tmp"
    tmp.mkdir(exist_ok=True)
    want = sorted(set(round(x, 4) for x in times))
    # select by pts (exact, with -copyts) - frames whose time is within half a frame of a wanted time
    span = max(0.05, t1 - t0)
    half = 0.4 / max(1.0, len(times) / span) if len(times) > 1 else 0.02
    half = min(half, 0.012)
    expr = "+".join(f"between(t\\,{x - half:.4f}\\,{x + half:.4f})" for x in want)
    r = _ff("-ss", f"{max(0.0, t0 - 0.001):.3f}", "-copyts", "-t", f"{span + 0.05:.3f}", "-i", str(path), "-an",
            "-vf", f"select='{expr}',scale={BURST_JPEG_W}:-2,showinfo", "-fps_mode", "passthrough", "-q:v", "4",
            "-y", str(tmp / "b%04d.jpg"), timeout=max(120, int(span * 30)))
    got_t = [float(x) for x in re.findall(r"pts_time:\s*([-\d.]+)", r.stderr or "")]
    files = sorted(tmp.glob("b*.jpg"))
    res = []
    dmap = {round(x, 4): d for x, d in zip(times, dups)}
    for k, (f, tt) in enumerate(zip(files, got_t), start=1):
        name = f"f{k:02d}_t{tt:.3f}.jpg"
        f.rename(out_dir / name)
        near = min(dmap, key=lambda x: abs(x - tt)) if dmap else None
        res.append({"t": round(tt, 3), "path": f"{rel}/{name}", "dup": bool(dmap.get(near, False))})
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def _label_tile(img, text: str):
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 16], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return img


def _strip(paths: list, labels: list, out: Path, cols: int = 4, tile_w: int = 320) -> Optional[Path]:
    from PIL import Image
    if not paths:
        return None
    ims = []
    for p, lb in zip(paths, labels):
        im = Image.open(p).convert("RGB")
        im = im.resize((tile_w, max(1, round(im.height * tile_w / im.width))))
        ims.append(_label_tile(im, lb))
    rows = math.ceil(len(ims) / cols)
    th = max(i.height for i in ims)
    sheet = Image.new("RGB", (cols * tile_w + (cols + 1) * 4, rows * th + (rows + 1) * 4), (22, 22, 26))
    for k, im in enumerate(ims):
        sheet.paste(im, (4 + (k % cols) * (tile_w + 4), 4 + (k // cols) * (th + 4)))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    return out


def _diffstrip(paths: list, labels: list, out: Path) -> Optional[Path]:
    """Frame-to-frame differences of consecutive strip frames, brightened: flicker and snapping show as bright
    tiles."""
    from PIL import Image
    if len(paths) < 2:
        return None
    tmp = []
    prev = None
    for p in paths:
        a = np.asarray(Image.open(p).convert("RGB").resize((320, 180)), dtype=np.int16)
        if prev is not None:
            d = np.clip(np.abs(a - prev) * 4, 0, 255).astype(np.uint8)
            q = out.parent / f"_d{len(tmp):02d}.png"
            Image.fromarray(d).save(q)
            tmp.append(q)
        prev = a
    res = _strip(tmp, labels[1:len(tmp) + 1], out)
    for q in tmp:
        q.unlink(missing_ok=True)
    return res


# ------------------------------------------------------------------------------------------------ clips

def _clip(path, c0: float, dur: float, out: Path, n_audio: int, height: int) -> Optional[Path]:
    """Short MP4 with the commentary: H.264 at up to 720p, every audio track mixed in (mic and game)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    hh = min(720, _even(height))
    args = ["-ss", f"{max(0.0, c0):.3f}", "-t", f"{dur:.3f}", "-i", str(path)]
    if n_audio > 1:
        mix = "".join(f"[0:a:{i}]" for i in range(n_audio)) + f"amix=inputs={n_audio}:normalize=0[a]"
        args += ["-filter_complex", f"[0:v]scale=-2:{hh}[v];{mix}", "-map", "[v]", "-map", "[a]"]
    else:
        args += ["-vf", f"scale=-2:{hh}", "-map", "0:v:0"] + (["-map", "0:a:0?"] if n_audio else [])
    args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p"]
    args += (["-c:a", "aac", "-b:a", "96k"] if n_audio else ["-an"]) + ["-movflags", "+faststart", "-y", str(out)]
    r = _ff(*args, timeout=600)
    if not (out.is_file() and out.stat().st_size):
        log.info("clip failed: %s", (r.stderr or "")[-300:])
        return None
    return out


def _slowmo(path, c0: float, dur: float, out: Path, speed: float = 0.25) -> Optional[Path]:
    """Slow-motion copy of a short span, no sound, every real frame kept (setpts only, nothing interpolated)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    _ff("-ss", f"{max(0.0, c0):.3f}", "-t", f"{dur:.3f}", "-i", str(path), "-an",
        "-vf", f"setpts=PTS/{speed},scale=-2:'min(720,ih)'", "-fps_mode", "passthrough", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-y", str(out),
        timeout=600)
    return out if out.is_file() and out.stat().st_size else None


def _loudness(path, audio_n: int, t0: float, t1: float, step: float = 0.5) -> tuple:
    """Momentary loudness of one audio track over [t0, t1] in step-second samples, and whether it stays silent."""
    r = _ff("-ss", f"{max(0.0, t0):.3f}", "-t", f"{max(0.2, t1 - t0):.3f}", "-i", str(path), "-map", f"0:a:{audio_n}",
            "-af", "ebur128=metadata=0", "-f", "null", "-", timeout=300)
    pts = [(float(a), float(b)) for a, b in re.findall(r"t:\s*([\d.]+)\s+TARGET:[^\n]*?M:\s*(-?[\d.]+)", r.stderr or "")]
    if not pts:
        return None, None
    series, nxt = [], 0.0
    for tt, m in pts:
        if tt >= nxt:
            series.append({"t": round(t0 + tt, 2), "lufs": round(m, 1)})
            nxt = tt + step
    silent = all(s["lufs"] < -50 for s in series)
    return series, silent


# ------------------------------------------------------------------------------------------------ capture

def _ocr_text(ocr: Optional[Callable], path) -> str:
    if ocr is None or not path:
        return ""
    try:
        res = ocr(str(path)) or []
    except Exception as exc:  # noqa: BLE001
        log.info("OCR failed on %s: %s", path, exc)
        return ""
    lines = [(x.get("text") if isinstance(x, dict) else str(x)) for x in res]
    return " | ".join(s.strip() for s in lines if s and s.strip())


def _in_ranges(t: float, ranges) -> bool:
    return any(a - 0.05 <= t <= b + 0.05 for a, b in (ranges or []))


def capture(path, info: Optional[dict], issue: dict, out_dir, opts: Optional[dict] = None) -> dict:
    """Evidence for one issue, written under out_dir/<id>/ and out_dir/<id>_burst/ (paths in the result are relative
    to out_dir). opts: lookback_seconds (6), after_seconds (3), clip_seconds (10), frames_per_issue (3),
    max_burst_frames (30, 1-60), burst_mode auto|every_frame|even, slowmo (True), key_frames_full_size (True),
    read_text (True), game_track (audio index or None), ocr, vision (callables or None), bad_ranges ([(t0, t1)]
    black/frozen spans to avoid)."""
    o = {"lookback_seconds": 6.0, "after_seconds": 3.0, "clip_seconds": 10.0, "frames_per_issue": 3,
         "max_burst_frames": 30, "burst_mode": "auto", "slowmo": True, "key_frames_full_size": True,
         "read_text": True, "game_track": None, "ocr": None, "vision": None, "bad_ranges": [], **(opts or {})}
    out_dir = Path(out_dir)
    vi = _vinfo(info, path)
    iid = issue.get("id") or "P-000"
    rel, brel = iid, f"{iid}_burst"
    notes: list = []
    t0, t1 = window(issue, o["lookback_seconds"], o["after_seconds"])
    if vi["duration"]:
        t1 = min(t1, vi["duration"])
        t0 = min(t0, max(0.0, t1 - 0.5))
    anchor = min(max(anchor_time(issue), t0), t1)
    mc = motion_curve(path, t0, t1, info=info)
    times = mc["times"]
    said = " ".join(str(issue.get(k) or "") for k in ("said", "raw", "title", "observed"))
    peak, onsets = _peaks(mc, anchor)
    # burst
    nmax = int(min(60, max(1, int(o["max_burst_frames"]))))
    mode = o["burst_mode"]
    if mode not in ("every_frame", "even"):
        mode = "every_frame" if GLITCHY.search(said) else "even"
    centre = peak if peak is not None else anchor
    fps = mc["fps"] or vi["fps"]
    if not times:
        burst_idx = []
    elif mode == "every_frame":
        ci = int(np.argmin([abs(x - centre) for x in times]))
        lo = max(0, min(ci - nmax // 2, len(times) - nmax))
        burst_idx = list(range(lo, min(len(times), lo + nmax)))
    else:
        k = min(nmax, len(times))
        burst_idx = sorted(set(int(round(x)) for x in np.linspace(0, len(times) - 1, k)))
    btimes = [times[i] for i in burst_idx]
    bdups = [mc["dup"][i] for i in burst_idx]
    burst_frames = _burst_files(path, btimes, bdups, out_dir / brel, brel,
                                btimes[0] if btimes else t0, (btimes[-1] if btimes else t1) + 0.02)
    bw = (btimes[-1] - btimes[0]) if len(btimes) > 1 else 0.0
    if mode == "every_frame":
        bnote = (f"{len(burst_frames)} frames in a row = {len(burst_frames) / fps:.2f} s at {fps:.0f} fps, around "
                 f"{mmss(centre)} ({'the motion peak' if peak is not None else 'the spoken moment'})")
    else:
        bnote = f"{len(burst_frames)} frames spread over {bw:.1f} s ({mmss(t0)}-{mmss(t1)}) at {fps:.0f} fps"
    if vi["vfr"]:
        bnote += "; variable frame rate recording, frame times are the file's own"
    # key frames: utterance moment and motion peak first, then spread; never black, frozen, blurry or near-same
    cand = []
    sh = np.array(mc["sharp"] or [0.0])
    sharp_ok = float(np.percentile(sh, 25)) if len(sh) > 4 else 0.0
    for i, tt in enumerate(times):
        if mc["black"][i] or _in_ranges(tt, o["bad_ranges"]):
            continue
        cand.append(i)
    if not cand and times:
        cand = list(range(len(times)))
        notes.append("every frame in this window is black or frozen; key frames taken anyway")
    picks: list = []

    def best_near(t, why):
        pool = [i for i in cand if i not in [p[0] for p in picks]]
        if not pool:
            return
        i = min(pool, key=lambda j: abs(times[j] - t) * (1.0 if mc["sharp"][j] >= sharp_ok else 2.5))
        picks.append((i, why))

    best_near(anchor, "the moment the player speaks about")
    if peak is not None and abs(peak - anchor) > 0.15:
        best_near(peak, "the biggest change on screen")
    k = int(max(1, o["frames_per_issue"]))
    for tt in np.linspace(t0, t1, k + 2)[1:-1]:
        if len(picks) >= k:
            break
        # skip near-duplicates: at least half a second from what is already picked
        if all(abs(times[p[0]] - tt) > 0.5 for p in picks):
            best_near(float(tt), "spread across the window")
    picks = sorted(picks[:k], key=lambda p: times[p[0]])
    frames_out = []
    for n, (i, why) in enumerate(picks, start=1):
        full = bool(o["key_frames_full_size"])
        name = f"frame_{n}.png" if full else f"frame_{n}.jpg"
        got = _grab(path, times[i], out_dir / rel / name, None if full else BURST_JPEG_W)
        if got:
            frames_out.append({"t": round(times[i], 3), "path": f"{rel}/{name}", "full": full, "why": why})
    # strips (duplicates left out of the filmstrip; they stay in the burst as evidence of stutter)
    strip_src = [b for b in burst_frames if not b["dup"]]
    if len(strip_src) > 12:
        strip_src = [strip_src[int(round(x))] for x in np.linspace(0, len(strip_src) - 1, 12)]
    pos = {b["path"]: k for k, b in enumerate(burst_frames, start=1)}
    labels = [f"{mmss(b['t'])}  #{pos[b['path']]}/{len(burst_frames)}" for b in strip_src]
    paths = [out_dir / b["path"] for b in strip_src]
    film = _strip(paths, labels, out_dir / rel / "filmstrip.jpg")
    diff = _diffstrip(paths, labels, out_dir / rel / "diffstrip.jpg")
    # clip centred slightly before the utterance, with the commentary
    cs = float(o["clip_seconds"])
    c0 = max(0.0, anchor - cs * 0.6)
    if vi["duration"]:
        c0 = max(0.0, min(c0, vi["duration"] - cs))
    n_audio = len(vi["audio"] or [])
    clip = _clip(path, c0, min(cs, max(0.5, (vi["duration"] or cs) - c0)), out_dir / rel / "clip.mp4", n_audio, vi["h"])
    slow = None
    if mode == "every_frame" and o["slowmo"] and btimes:
        s0 = btimes[0]
        slow = _slowmo(path, s0, max(0.2, btimes[-1] - s0 + 1.0 / fps), out_dir / rel / "slowmo.mp4")
    # on-screen text: the key frames and a frame just after the utterance (error toasts come a moment later)
    screen = []
    if o["read_text"] and o["ocr"] is not None:
        for f in frames_out:
            txt = _ocr_text(o["ocr"], out_dir / f["path"])
            if txt:
                screen.append({"t": f["t"], "text": txt})
        ta = min(float(issue.get("end") or issue.get("start") or 0) + 1.5, max(0.0, (vi["duration"] or 1e9) - 0.05))
        late = _grab(path, ta, out_dir / rel / "after.jpg", BURST_JPEG_W)
        if late:
            txt = _ocr_text(o["ocr"], late)
            if txt and all(txt != s["text"] for s in screen):
                screen.append({"t": round(ta, 3), "text": txt})
    # game-track loudness (sound problems leave nothing in the picture)
    series, silent = (None, None)
    if o.get("game_track") is not None:
        series, silent = _loudness(path, int(o["game_track"]), t0, t1)
    # vision description of the strip and key frames, kept apart from what was said
    desc = ""
    if o["vision"] is not None:
        imgs = [str(film)] if film else []
        imgs += [str(out_dir / f["path"]) for f in frames_out[:3]]
        try:
            desc = str(o["vision"](imgs[:4], "Describe what is on screen in these frames from a game recording, "
                                             "and anything that looks wrong. Say only what you can see.") or "")
        except Exception as exc:  # noqa: BLE001
            log.info("vision failed: %s", exc)
    if SHORT_GLITCH.search(said) and peak is None:
        notes.append(f"recorded at {fps:.0f} fps and nothing changes sharply in this window: a one-frame glitch may "
                     "be missing from the recording; record that part at 60 fps")
    dups = sum(mc["dup"])
    return {"frames": frames_out,
            "clip": f"{rel}/clip.mp4" if clip else None,
            "slowmo": f"{rel}/slowmo.mp4" if slow else None,
            "filmstrip": f"{rel}/filmstrip.jpg" if film else None,
            "diffstrip": f"{rel}/diffstrip.jpg" if diff else None,
            "burst": {"dir": brel, "mode": mode, "frames": burst_frames,
                      "window": [round(btimes[0], 3), round(btimes[-1], 3)] if btimes else [round(t0, 3), round(t1, 3)],
                      "note": bnote},
            "window": [round(t0, 3), round(t1, 3)],
            "motion_peak": peak, "onsets": onsets,
            "duplicate_frame_ratio": round(dups / max(1, len(times)), 3),
            "gaps": mc["gaps"],
            "fps": fps, "vfr": vi["vfr"],
            "screen_text": screen,
            "scene_description": desc,
            "audio_series": series, "audio_silent": silent,
            "notes": notes}


# ------------------------------------------------------------------------------------------------ whole-file scans

def _chunks(dur: float, size: float = CHUNK_S) -> list:
    out, t = [], 0.0
    while t < dur - 0.01:
        out.append((t, min(size, dur - t)))
        t += size
    return out or [(0.0, max(0.1, dur))]


def scan_file(path, info: Optional[dict], work, opts: Optional[dict] = None) -> dict:
    """The cheap whole-file passes, chunk by chunk: black and frozen stretches, scene cuts, hitches (repeated frames
    while the picture is moving, and missing frame time), the game track's loudness, peaks and silence, and OCR of one
    frame every scan_text_every seconds (only frames that changed). opts: game_track, ocr, scan_text_every (5),
    scene_threshold (0.3)."""
    o = {"game_track": None, "ocr": None, "scan_text_every": 5.0, "scene_threshold": 0.3, **(opts or {})}
    vi = _vinfo(info, path)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    res = {"black": [], "freeze": [], "cuts": [], "hitches": [], "gaps": [], "silence": [], "loud": [], "clip": [],
           "ocr": [], "fps": vi["fps"], "duplicate_frame_ratio": 0.0}
    tw, th = 64, _even(round(vi["h"] * 64 / max(1, vi["w"])))
    total, dups_all = 0, 0
    step_med = 1.0 / vi["fps"]
    for c0, cd in _chunks(vi["duration"]):
        fg = (f"[0:v]split[a][b];[a]scale=320:-2,blackdetect=d=1.0:pix_th=0.04,freezedetect=n=0.005:d=2.5,"
              f"select='gt(scene\\,{o['scene_threshold']})',showinfo@cut[ao];[b]scale={tw}:{th},format=gray,"
              f"showinfo@mot[bo]")
        r = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-ss", f"{c0:.3f}", "-copyts", "-t", f"{cd:.3f}",
                            "-i", str(path), "-an", "-filter_complex", fg, "-map", "[ao]", "-f", "null", "-",
                            "-map", "[bo]", "-fps_mode", "passthrough", "-f", "rawvideo", "-"],
                           capture_output=True, timeout=CALL_TIMEOUT)
        err = r.stderr.decode("utf-8", "replace")
        for m in re.finditer(r"black_start:([\d.]+) black_end:([\d.]+)", err):
            res["black"].append((float(m[1]), float(m[2])))
        fs = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", err)]
        fe = [float(x) for x in re.findall(r"freeze_end: ([\d.]+)", err)]
        res["freeze"] += list(zip(fs, fe + [c0 + cd] * (len(fs) - len(fe))))
        res["cuts"] += [float(x) for x in re.findall(r"showinfo@cut[^\n]*pts_time:\s*([\d.]+)", err)]
        mt = [float(x) for x in re.findall(r"showinfo@mot[^\n]*pts_time:\s*([\d.]+)", err)]
        raw = r.stdout or b""
        n = min(len(raw) // (tw * th), len(mt))
        if n > 3:
            fr = np.frombuffer(raw[:n * tw * th], dtype=np.uint8).reshape(n, th, tw).astype(np.int16)
            d = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))
            mt = mt[:n]
            step_med = float(np.median(np.diff(mt))) or step_med
            total += n - 1
            dup = d < DUP_DIFF * 1.5
            dups_all += int(dup.sum())
            # a hitch: a run of 2+ repeated frames (up to 2 s) with motion on both sides
            i = 0
            while i < len(d):
                if dup[i]:
                    j = i
                    while j < len(d) and dup[j]:
                        j += 1
                    run_t0, run_t1 = mt[i], mt[min(j, len(mt) - 1)]
                    before = d[max(0, i - 5):i]
                    after = d[j:j + 5]
                    if (j - i) >= 2 and (run_t1 - run_t0) <= 2.0 and len(before) and len(after) \
                            and before.mean() > 1.0 and after.mean() > 1.0:
                        res["hitches"].append((round(run_t0, 3), round(run_t1, 3), j - i))
                    i = j
                else:
                    i += 1
            steps = np.diff(mt)
            for k, s in enumerate(steps):
                if s > 2.5 * step_med:
                    res["gaps"].append((round(mt[k], 3), round(float(s), 3)))
        # game track
        if o["game_track"] is not None:
            ra = _ff("-ss", f"{c0:.3f}", "-t", f"{cd:.3f}", "-i", str(path), "-map", f"0:a:{int(o['game_track'])}",
                     "-af", "ebur128=peak=true,silencedetect=n=-50dB:d=3", "-f", "null", "-")
            ea = ra.stderr or ""
            ss = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", ea)]
            se = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", ea)]
            res["silence"] += [(c0 + a, c0 + b) for a, b in zip(ss, se + [cd] * (len(ss) - len(se)))]
            for tt, m, tp in re.findall(r"t:\s*([\d.]+)\s+TARGET:[^\n]*?M:\s*(-?[\d.]+)[^\n]*?FTPK:\s*(-?[\d.]+)", ea):
                tt, m, tp = float(tt), float(m), float(tp)
                if m > -5.0:
                    res["loud"].append((round(c0 + tt, 2), m))
                if tp >= -0.1:
                    res["clip"].append((round(c0 + tt, 2), tp))
        # on-screen text, one frame every scan_text_every seconds, only frames that changed
        if o["ocr"] is not None and o["scan_text_every"]:
            od = work / f"ocr_{int(c0)}"
            od.mkdir(exist_ok=True)
            every = float(o["scan_text_every"])
            r2 = _ff("-ss", f"{c0:.3f}", "-copyts", "-t", f"{cd:.3f}", "-i", str(path), "-an",
                     "-vf", f"fps=1/{every:g},scale=960:-2,showinfo", "-q:v", "4", "-y", str(od / "o%05d.jpg"))
            ot = [float(x) for x in re.findall(r"pts_time:\s*([\d.]+)", r2.stderr or "")]
            prev = None
            from PIL import Image
            for f, tt in zip(sorted(od.glob("o*.jpg")), ot):
                small = np.asarray(Image.open(f).convert("L").resize((48, 27)), dtype=np.int16)
                if prev is not None and np.abs(small - prev).mean() < 2.0:
                    continue
                prev = small
                txt = _ocr_text(o["ocr"], f)
                if txt:
                    res["ocr"].append({"t": round(tt, 2), "text": txt, "path": str(f)})
    # merge loud / clip samples into stretches
    res["loud"] = _merge_points(res["loud"], 1.0)
    res["clip"] = _merge_points(res["clip"], 1.0)
    res["duplicate_frame_ratio"] = round(dups_all / max(1, total), 4)
    res["cuts"] = sorted(set(round(c, 2) for c in res["cuts"]))
    return res


def _merge_points(pts: list, gap: float) -> list:
    out = []
    for t, v in sorted(pts):
        if out and t - out[-1][1] <= gap:
            out[-1] = (out[-1][0], t, max(out[-1][2], v))
        else:
            out.append((t, t, v))
    return out


def _overlaps(a0: float, a1: float, wins) -> bool:
    return any(a0 <= w1 and a1 >= w0 for w0, w1 in (wins or []))


def auto_findings(path, info: Optional[dict], work, spoken_windows, opts: Optional[dict] = None) -> list:
    """Findings the player didn't mention: black, frozen and loading stretches, hitches and missing frame time,
    failure-looking text on screen, and loud peaks, clipping or silence on the game track. Spans that overlap a spoken
    issue are left out; the strongest `max_auto` (20) are kept. Each has one frame as evidence. opts: as scan_file,
    plus scan (a scan_file result to reuse), loading_seconds (8), max_auto (20), out_dir (where frames go; default
    work)."""
    o = {"loading_seconds": 8.0, "max_auto": 20, "scan": None, "out_dir": None, **(opts or {})}
    sc = o["scan"] or scan_file(path, info, work, o)
    out_dir = Path(o["out_dir"] or work)
    found = []

    def add(kind, t0, t1, title, observed, weight, severity="minor", text=None):
        if _overlaps(t0 - 0.5, t1 + 0.5, spoken_windows):
            return
        found.append({"kind": kind, "start": round(t0, 2), "end": round(t1, 2), "title": title, "observed": observed,
                      "score": weight * (1.0 + min(30.0, t1 - t0) / 10.0), "severity": severity,
                      "screen_text": text})

    for a, b in sc["black"]:
        if b - a >= o["loading_seconds"]:
            add("loading", a, b, f"Loading or black screen for {b - a:.0f} s", f"the screen is black from {mmss(a)} to "
                f"{mmss(b)} ({b - a:.1f} s)", 1.5)
        else:
            add("black", a, b, "Black screen", f"the picture goes black for {b - a:.1f} s at {mmss(a)}", 1.2)
    for a, b in sc["freeze"]:
        if _overlaps(a, b, sc["black"]):
            continue
        add("frozen", a, b, f"Picture frozen for {b - a:.1f} s", f"the picture doesn't change from {mmss(a)} to "
            f"{mmss(b)}", 2.0 if b - a < o["loading_seconds"] else 1.4, "major" if b - a >= 4 else "minor")
    for a, b, n in sc["hitches"]:
        add("hitch", a, b, f"Hitch: {n} repeated frames", f"{n} frames repeat at {mmss(a)} while the picture is "
            f"moving ({b - a:.2f} s): a stutter or dropped frames", 1.0 + 0.1 * n)
    for t, dt in sc["gaps"]:
        add("hitch", t, t + dt, f"Missing frame time ({dt:.2f} s)", f"no frames for {dt:.2f} s after {mmss(t)}", 1.0)
    for item in sc["ocr"]:
        m = ERROR_WORDS.search(item["text"])
        if m:
            add("error_text", item["t"], item["t"] + 0.5, f"On-screen text: {item['text'][:60]}",
                f"text on screen at {mmss(item['t'])}: {item['text']}", 3.0, "major", item["text"])
    for a, b, v in sc["loud"]:
        add("loud", a, b, "Very loud game sound", f"the game track is very loud ({v:.0f} LUFS) at {mmss(a)}", 0.8)
    for a, b, v in sc["clip"]:
        add("clip", a, b, "Game sound clipping", f"the game track clips (peak {v:.1f} dBFS) at {mmss(a)}", 0.9)
    for a, b in sc["silence"]:
        if _overlaps(a, b, sc["black"]):
            continue
        add("silence", a, b, f"No game sound for {b - a:.0f} s", f"the game track is silent from {mmss(a)} to "
            f"{mmss(b)} while the picture plays", 1.1)
    found.sort(key=lambda f: -f["score"])
    found = sorted(found[:int(o["max_auto"])], key=lambda f: f["start"])
    res = []
    for k, f in enumerate(found, start=1):
        fid = f"A-{k:03d}"
        tmid = f["start"] if f["kind"] == "error_text" else (f["start"] + f["end"]) / 2
        if f["kind"] in ("black", "loading"):
            tmid = f["start"] + 0.2
        frame = _grab(path, tmid, out_dir / fid / "frame.jpg", BURST_JPEG_W)
        res.append({"id": fid, "type": "bug", "severity": f["severity"], "severity_source": "guessed",
                    "title": f["title"], "start": f["start"], "end": f["end"], "start_mmss": mmss(f["start"]),
                    "end_mmss": mmss(f["end"]), "said": "", "raw": "", "expected": "", "observed": f["observed"],
                    "suggestion": "", "area": "", "area_source": "guess", "detected_by": "auto", "kind": f["kind"],
                    "accepted": False, "confidence": round(min(1.0, f["score"] / 4.0), 2), "repeats": [],
                    "retracted": False, "unattributed": False, "context_before": "", "low_confidence": [],
                    "segment": None,
                    "evidence": {"frames": [{"t": round(tmid, 3), "path": f"{fid}/frame.jpg", "full": False,
                                             "why": "the moment found by the scan"}] if frame else [],
                                 "screen_text": [{"t": f["start"], "text": f["screen_text"]}] if f["screen_text"] else [],
                                 "notes": []}})
    return res


# ------------------------------------------------------------------------------------------------ timeline

def timeline(info: Optional[dict], cuts, black_ranges, words=None, ocr_titles=None) -> list:
    """A rough map of the session (a guess): loading stretches from long black spans, menu where the first minutes'
    text reads like a menu, paused where the text says so, gameplay elsewhere; areas from what the player says
    ("level 2", "inventory screen") or what OCR reads. Short pieces are merged into their neighbours."""
    vi = _vinfo(info)
    dur = vi["duration"] or max([b for _a, b in (black_ranges or [])] + list(cuts or []) + [0.0])
    bounds = {0.0, round(dur, 2)}
    for a, b in black_ranges or []:
        if b - a >= 2.0:
            bounds |= {round(a, 2), round(b, 2)}
    big_cuts = [c for c in sorted(cuts or [])]
    segs = []
    pts = sorted(bounds)
    for a, b in zip(pts, pts[1:]):
        if b - a < 0.05:
            continue
        label = "loading" if any(abs(a - x) < 0.1 and abs(b - y) < 0.1 for x, y in (black_ranges or [])) else "gameplay"
        segs.append({"start": a, "end": b, "label": label, "area": ""})
    # split long gameplay at scene cuts that are far apart (a new area); keep it coarse
    out = []
    for s in segs:
        inner = [c for c in big_cuts if s["start"] + 20 < c < s["end"] - 20] if s["label"] == "gameplay" else []
        keep, last = [], s["start"]
        for c in inner:
            if c - last >= 60:
                keep.append(c)
                last = c
        edges = [s["start"]] + keep + [s["end"]]
        for a, b in zip(edges, edges[1:]):
            out.append({**s, "start": a, "end": b})
    texts = list(ocr_titles or [])
    for s in out:
        here = [x["text"] for x in texts if s["start"] <= float(x["t"]) < s["end"]]
        if s["label"] == "gameplay" and any(re.search(r"(?i)\bpaused?\b", t) for t in here):
            s["label"] = "paused"
        elif s["label"] == "gameplay" and s["start"] < 180 and here and \
                sum(bool(MENU_WORDS.search(t)) for t in here) >= max(1, len(here) // 2):
            s["label"] = "menu"
        area = ""
        said = " ".join(w.get("w", "") for w in (words or []) if s["start"] <= float(w.get("s", -1)) < s["end"])
        m = AREA_RX.search(said) or next((AREA_RX.search(t) for t in here if AREA_RX.search(t)), None)
        if m:
            area = m.group(1).strip()
        s["area"] = area
    merged = []
    for s in out:
        if merged and (s["end"] - s["start"] < 5.0 or merged[-1]["label"] == s["label"] and
                       (not s["area"] or s["area"] == merged[-1]["area"])) and s["label"] != "loading" \
                and merged[-1]["label"] != "loading":
            merged[-1]["end"] = s["end"]
            merged[-1]["area"] = merged[-1]["area"] or s["area"]
        else:
            merged.append(dict(s))
    for k, s in enumerate(merged, start=1):
        s["id"] = f"S-{k:02d}"
        s["start"], s["end"] = round(s["start"], 2), round(s["end"], 2)
        s["guess"] = True
    return [{"id": s["id"], "start": s["start"], "end": s["end"], "label": s["label"], "area": s["area"],
             "guess": True} for s in merged]


def assign(issue: dict, segments: list) -> Optional[str]:
    t = float(issue.get("start") or 0)
    for s in segments or []:
        if s["start"] <= t < s["end"] or (s is segments[-1] and t >= s["start"]):
            return s["id"]
    return None
