"""Chat helpers (v5.23): read media (transcribe_media, media_info), find and reuse earlier results (search_library,
list_assets), see what the server can do right now (media_status), and completion notices (ntfy / webhook).

Everything here runs on the CPU: the read tools are CPU-lane jobs, the rest answer at once."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import httpx

S = None
log = logging.getLogger("media-mcp")

TESTED_COMFYUI = "0.42.0"            # the ComfyUI release every built-in graph was last validated against
EXT_KIND = {".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image", ".gif": "image",
            ".mp4": "video", ".mov": "video", ".webm": "video", ".mkv": "video",
            ".flac": "audio", ".mp3": "audio", ".ogg": "audio", ".wav": "audio", ".opus": "audio", ".m4a": "audio",
            ".glb": "3d", ".gltf": "3d", ".fbx": "3d", ".obj": "3d", ".stl": "3d", ".3mf": "3d",
            ".txt": "text", ".srt": "text", ".vtt": "text"}
KINDS = ("image", "video", "audio", "3d", "text")


def _studio():
    import studio
    return studio


# ================================================================== transcribe_media
def _segments(words: list[dict], max_words: int = 14, gap: float = 0.8) -> list[dict]:
    """Words -> subtitle-sized lines: a new line after a sentence end, a pause, or max_words words."""
    segs, cur = [], []
    for w in words:
        if cur and (w["s"] - cur[-1]["e"] > gap or len(cur) >= max_words):
            segs.append(cur)
            cur = []
        cur.append(w)
        if re.search(r"[.!?]$", w["w"]) and len(cur) >= 3:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return [{"start": round(c[0]["s"], 2), "end": round(c[-1]["e"], 2), "text": " ".join(x["w"] for x in c).strip()}
            for c in segs]


def _clock(t: float) -> str:
    t = int(max(0, t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def _paragraphs(segs: list[dict], gap: float = 2.0) -> list[tuple[float, str]]:
    out, cur, start, last = [], [], 0.0, None
    for s in segs:
        if cur and (s["start"] - last > gap or len(cur) >= 6):
            out.append((start, " ".join(cur)))
            cur = []
        if not cur:
            start = s["start"]
        cur.append(s["text"])
        last = s["end"]
    if cur:
        out.append((start, " ".join(cur)))
    return out


def run_transcribe(client, jid: str) -> None:
    st = _studio()
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=S.now(), progress="reading the audio")
    src = p["inputs"]["media"]
    info = S._probe(src)
    if not info.get("has_audio"):
        raise RuntimeError("the file has no sound to transcribe")
    work = st._work(jid)
    try:
        words = st.transcribe_words(src, work, p.get("language") or "auto", lambda m: S._update(jid, progress=m),
                                    speech_only=True)
        if st._cancelled(jid):
            raise S.JobCancelled()
        if not words:
            # nothing went wrong: there is just nothing to transcribe (done, with an empty transcript and why)
            base = S._dest(job["library"], "text") / f"{job['name']}_{jid[:8]}"
            txt = base.with_suffix(".txt")
            txt.write_text("(no speech found)\n", encoding="utf-8")
            st._done(jid, job, {"txt": S._url(txt)}, txt, transcript="",
                     notes=["No speech found: the file has sound, but nothing in it was clear speech or singing "
                            "(sound effects, music or noise only). The transcript is empty."])
            return
        S._update(jid, progress="writing the transcript")
        segs = _segments(words)
        paras = _paragraphs(segs)
        base = S._dest(job["library"], "text") / f"{job['name']}_{jid[:8]}"
        txt = base.with_suffix(".txt")
        txt.write_text("\n\n".join(f"[{_clock(t)}] {para}" for t, para in paras) + "\n", encoding="utf-8")
        srt = base.with_suffix(".srt")
        srt.write_text("".join(f"{i}\n{st._ts_srt(s['start'])} --> {st._ts_srt(s['end'])}\n{s['text']}\n\n"
                               for i, s in enumerate(segs, 1)), encoding="utf-8")
        vtt = base.with_suffix(".vtt")
        vtt.write_text("WEBVTT\n\n" + "".join(f"{st._ts_srt(s['start'], '.')} --> {st._ts_srt(s['end'], '.')}\n{s['text']}\n\n"
                                              for s in segs), encoding="utf-8")
        words_json = base.parent / f"{base.name}_words.json"
        words_json.write_text(json.dumps({"duration": info.get("duration"), "lines": segs, "words": words},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
        plain = " ".join(s["text"] for s in segs)
        dur = float(info.get("duration") or 0)
        accurate_note = None
        if p.get("accurate", True) and S.asr_engine() == "qwen3":
            # 5.49: the words again from Qwen3-ASR (more accurate than the CPU Whisper that times the lines)
            try:
                S._update(jid, progress="checking the words with Qwen3-ASR")
                wav = work / "asr.wav"
                S._ffmpeg_ok("-i", src, "-vn", "-ac", "1", "-ar", "16000", str(wav), what="audio for Qwen3-ASR")
                better = S.asr_text(client, jid, wav, p.get("language") or "auto")
                if better:
                    acc = base.parent / f"{base.name}_accurate.txt"
                    acc.write_text(better + "\n", encoding="utf-8")
                    plain = better
                    accurate_note = ("accurate_txt: the words from Qwen3-ASR 1.7B (more accurate, no timestamps); the "
                                     "srt/vtt timings come from faster-whisper")
            except S.JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                accurate_note = f"the Qwen3-ASR check was skipped ({str(exc)[:120]})"
        excerpt = "\n".join(f"[{_clock(t)}] {para}" for t, para in paras)
        if len(excerpt) > 3000:
            excerpt = excerpt[:3000].rsplit(" ", 1)[0] + " … (the rest is in the txt file)"
        notes = [f"{len(words)} words in {len(segs)} lines from {dur:.0f} s of audio "
                 f"(speech recognition: faster-whisper {st.CAPTION_MODEL}); txt has timestamps per paragraph, srt/vtt per "
                 "line, words_json has every word with its time",
                 "TRANSCRIPT:\n" + excerpt]
        files = {"txt": S._url(txt), "srt": S._url(srt), "vtt": S._url(vtt), "words_json": S._url(words_json)}
        acc = base.parent / f"{base.name}_accurate.txt"
        if acc.is_file():
            files["accurate_txt"] = S._url(acc)
        if accurate_note:
            notes.insert(1, accurate_note)
        st._done(jid, job, files, txt, notes=notes, transcript=plain[:20000])
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ================================================================== media_info
def _ffprobe_full(path: str) -> dict:
    res = subprocess.run([S.FFPROBE, "-v", "error", "-show_entries",
                          "format=format_name,duration,size,bit_rate:stream=codec_type,codec_name,width,height,"
                          "r_frame_rate,sample_rate,channels,pix_fmt",
                          "-of", "json", path], capture_output=True, text=True, timeout=60)
    try:
        return json.loads(res.stdout or "{}")
    except json.JSONDecodeError:
        return {}


def _scene_cuts(path: str, threshold: float, dur: float) -> list[float]:
    res = S._ffmpeg("-hide_banner", "-i", path, "-an", "-vf",
                    f"scale=320:-2,select='gt(scene,{threshold:g})',showinfo", "-f", "null", "-", timeout=1800)
    cuts = sorted({round(float(m), 2) for m in re.findall(r"pts_time:([\d.]+)", res.stderr or "")})
    out = []
    for t in cuts:                                 # cuts closer than 0.5 s are one flash or fade, not two scenes
        if 0.3 < t < dur - 0.2 and (not out or t - out[-1] >= 0.5):
            out.append(t)
    return out


def run_media_info(client, jid: str) -> None:
    st = _studio()
    fin = __import__("finish")
    job = S._get(jid)
    p = job["params"]
    src = p["inputs"]["media"]
    S._update(jid, status="running", started=S.now(), progress="reading the file")
    raw = _ffprobe_full(src)
    info = S._probe(src)
    fmt = raw.get("format") or {}
    streams = raw.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    a = next((s for s in streams if s.get("codec_type") == "audio"), {})
    dur = float(info.get("duration") or 0)
    is_image = bool(v) and (dur < 0.1 or fmt.get("format_name", "").startswith(("png", "image2", "jpeg", "webp")))
    folder = S._dest(job["library"], "info") / f"{job['name']}_{jid[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    report: dict = {"file": Path(src).name, "format": fmt.get("format_name"), "bytes": int(fmt.get("size") or 0) or None}
    lines, files = [], {}
    if v:
        report["picture"] = {"width": v.get("width"), "height": v.get("height"), "codec": v.get("codec_name"),
                             "pixel_format": v.get("pix_fmt")}
        if not is_image:
            report["picture"]["fps"] = info.get("fps")
    if a:
        report["sound"] = {"codec": a.get("codec_name"), "sample_rate": int(a.get("sample_rate") or 0) or None,
                           "channels": a.get("channels")}
    if is_image:
        lines.append(f"picture: {v.get('width')}x{v.get('height')} {v.get('codec_name')}")
    else:
        report["duration"] = dur
        bits = [f"{dur:.1f} s"]
        if v:
            bits.append(f"{v.get('width')}x{v.get('height')} at {info.get('fps')} fps ({v.get('codec_name')})")
        if a:
            bits.append(f"sound {a.get('codec_name')} {report['sound']['sample_rate']} Hz, {a.get('channels')} ch")
        else:
            bits.append("no sound")
        lines.append(", ".join(bits))
        S._update(jid, progress="measuring loudness, silence and black or frozen picture")
        scan = fin._scan_av(Path(src), info, bool(v))
        report["levels"] = {k: scan.get(k) for k in ("lufs", "true_peak")}
        report["silence_seconds"] = round(sum(scan.get("silence", [])), 1)
        report["black"] = scan.get("black", [])
        report["frozen"] = scan.get("freeze", [])
        if a:
            lines.append(f"loudness {scan.get('lufs', '?')} LUFS, true peak {scan.get('true_peak', '?')} dBFS, "
                         f"{report['silence_seconds']} s of silence")
        if report["black"]:
            lines.append("black picture at " + ", ".join(f"{x:.1f}-{y:.1f} s" for x, y in report["black"][:6]))
        if report["frozen"]:
            lines.append("picture doesn't move at " + ", ".join(f"{x:.1f}-{y:.1f} s" for x, y in report["frozen"][:6]))
    frames: list[tuple[float, Path]] = []
    if v and not is_image:
        if st._cancelled(jid):
            raise S.JobCancelled()
        scenes = [0.0]
        if p.get("scenes", True) and dur >= 2:
            S._update(jid, progress="finding the scene cuts")
            scenes += _scene_cuts(src, float(p.get("scene_threshold") or 0.3), dur)
        bounds = list(zip(scenes, scenes[1:] + [dur]))
        report["scenes"] = [{"n": i + 1, "start": round(x, 2), "end": round(y, 2)} for i, (x, y) in enumerate(bounds)]
        lines.append(f"{len(bounds)} scene(s)" + (": " + "; ".join(f"{i + 1}) {x:.1f}-{y:.1f} s" for i, (x, y)
                                                                     in enumerate(bounds[:30])) if len(bounds) > 1 else ""))
        want = max(1, min(int(p.get("key_frames") or 12), 24))
        if len(bounds) <= want:
            times = [x + min(1.0, (y - x) / 2) for x, y in bounds]           # just inside each scene
        elif want == 1:
            times = [bounds[0][0] + min(1.0, (bounds[0][1] - bounds[0][0]) / 2)]
        else:                                                                # more scenes than frames: spread out
            chosen = [bounds[round(i * (len(bounds) - 1) / (want - 1))] for i in range(want)]
            times = [x + min(1.0, (y - x) / 2) for x, y in chosen]
        if len(times) < min(want, 4) and dur > 4:                           # few long scenes: a few more frames
            n = min(want, 4)
            times = sorted(set(round(t, 2) for t in times) | {round(dur * (i + 0.5) / n, 2) for i in range(n)})[:want]
        S._update(jid, progress=f"saving {len(times)} key frame(s)")
        for k, t in enumerate(times, 1):
            out = folder / f"frame{k:02d}_at_{int(t)}s.jpg"
            S._ffmpeg_ok("-y", "-ss", f"{t:.3f}", "-i", src, "-frames:v", "1", "-vf", "scale='min(1280,iw)':-2",
                         "-q:v", "3", str(out), what="key frame")
            if out.is_file():
                frames.append((t, out))
                files[f"frame{k:02d}_jpg"] = S._url(out)
        sheet = fin._contact_sheet(Path(src), info)
        if sheet and sheet.is_file():
            dst = folder / "contact_sheet.jpg"
            shutil.move(str(sheet), dst)
            files = {"contact_sheet": S._url(dst), **files}
    elif is_image:
        frames.append((0.0, Path(src)))
    if p.get("read_text") and frames:
        S._update(jid, progress="reading text on screen")
        texts = []
        for t, f in frames:
            words = " ".join(l["text"] for l in st.ocr_lines(str(f))).strip()
            if words:
                texts.append({"at": round(t, 2), "text": words})
        report["text_on_screen"] = texts
        lines.append("text on screen: " + ("; ".join((f"{x['at']:.1f} s: " if not is_image else "") + f"\"{x['text'][:160]}\""
                                                     for x in texts[:12]) if texts else "none found"))
    rep = folder / "media_info.json"
    rep.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    files["report_json"] = S._url(rep)
    if a and not is_image and p.get("transcribe_hint", True):
        lines.append("For the words that are spoken or sung, use transcribe_media on the same file.")
    st._done(jid, job, files, rep, notes=lines, media_info=report)


# ================================================================== search_library / list_assets
def _file_kinds(files: dict) -> list[str]:
    kinds = []
    for u in (files or {}).values():
        if isinstance(u, str):
            k = EXT_KIND.get(Path(u.split("?", 1)[0]).suffix.lower())
            if k and k not in kinds:
                kinds.append(k)
    return kinds


def _strings(v, out: list, depth: int = 0) -> None:
    if depth > 4:
        return
    if isinstance(v, str):
        if len(v) <= 4000 and not v.startswith(("/", "upload:", "http")):
            out.append(v)
    elif isinstance(v, dict):
        for k, x in v.items():
            if k not in ("inputs", "seed", "prod", "steps"):
                _strings(x, out, depth + 1)
    elif isinstance(v, list):
        for x in v[:60]:
            _strings(x, out, depth + 1)


def _snippet(job: dict) -> str:
    p = job.get("params") or {}
    for k in ("prompt", "caption", "text", "topic", "story", "title", "instruction", "concept", "lyrics", "script"):
        if isinstance(p.get(k), str) and p[k].strip():
            return " ".join(p[k].split())[:90]
    return ""


def _when(iso: str) -> str:
    return (iso or "")[:16].replace("T", " ")


def search_jobs(query: str = "", tool: Optional[str] = None, kind: Optional[str] = None, library: Optional[str] = None,
                project: Optional[str] = None, days: Optional[float] = None, limit: int = 10) -> list[dict]:
    terms = [t for t in re.findall(r"[a-z0-9']+", (query or "").lower()) if len(t) > 1]
    hide = set() if S.private_open() else S.private_names()
    cutoff = time.time() - float(days) * 86400 if days else None
    with S._lock:
        # 5.74.0: only finished jobs that may be seen are copied, not every record on every search
        jobs = [json.loads(json.dumps(j)) for j in S._jobs.values()
                if j.get("status") == "done" and not j.get("parent") and j.get("library") not in hide
                and (not library or j.get("library") == library) and (not tool or j.get("tool") == tool)]
    hits = []
    for j in jobs:
        if j.get("status") != "done" or j.get("parent") or j.get("library") in hide:
            continue
        if library and j.get("library") != library:
            continue
        if tool and j.get("tool") != tool:
            continue
        if project and (j.get("project") or "").lower() != project.lower():
            continue
        if cutoff:
            try:
                if datetime.fromisoformat(j["created"]).timestamp() < cutoff:
                    continue
            except (KeyError, ValueError):
                pass
        files = {k: u for k, u in (j.get("files") or {}).items() if not S._file_gone(u)}
        if not files:
            continue
        kinds = _file_kinds(files)
        if kind and kind not in kinds:
            continue
        score = 0.0
        if terms:
            name = f"{j.get('name', '')} {j.get('tool', '')} {j.get('model', '')} {j.get('project') or ''}".lower()
            body: list[str] = []
            _strings(j.get("params") or {}, body)
            _strings(j.get("notes") or [], body)
            text = " ".join(body).lower()
            ok = True
            for t in terms:
                if t in name.replace("_", " ") or t in name:
                    score += 3
                elif t in text:
                    score += 1
                else:
                    ok = False
                    break
            if not ok:
                continue
        hits.append({"job": j, "kinds": kinds, "score": score})
    hits.sort(key=lambda h: (h["score"], h["job"].get("created", "")), reverse=True)
    return hits[:max(1, min(int(limit or 10), 50))]


def list_files(library: str, kind: Optional[str] = None, contains: Optional[str] = None, limit: int = 30) -> list[dict]:
    root = S.OUTPUT_ROOT / library
    if not root.is_dir():
        return []
    want = (contains or "").lower().strip()
    by_prefix: dict[str, str] = {}
    with S._lock:
        for j in S._jobs.values():
            by_prefix.setdefault(j["id"][:8], j["id"])
    out = []
    for f in root.rglob("*"):
        if not f.is_file() or any(x.endswith("_parts") for x in f.parts) or f.name.startswith(".") \
                or f.suffix.lower() == ".json":
            continue
        k = EXT_KIND.get(f.suffix.lower())
        if not k or (kind and k != kind):
            continue
        if want and want not in f.name.lower():
            continue
        m = re.search(r"_([0-9a-f]{8})(?:_|\.|$)", f.name)
        st = f.stat()
        out.append({"path": f, "kind": k, "mtime": st.st_mtime, "size": st.st_size,
                    "job": by_prefix.get(m.group(1)) if m else None})
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out[:max(1, min(int(limit or 30), 100))]


# ================================================================== media_status
VARIANTS = [  # (tool, args, what the option is called in chat)
    ("generate_image", {}, None), ("generate_image", {"model": "krea"}, 'model="krea"'),
    ("edit_image", {}, None), ("remove_background", {}, None),
    ("upscale_image", {}, None), ("upscale_image", {"model": "3b"}, 'model="3b"'),
    ("generate_music", {"engine": "ace"}, None), ("generate_music", {"quality": "high"}, 'quality="high"'),
    ("generate_bgm", {}, None), ("generate_sfx", {}, None), ("generate_sfx", {"model": "small"}, 'model="small"'),
    ("generate_video", {}, None), ("generate_video", {"engine": "ltx2.3"}, "lip-sync / engine=\"ltx2.3\""),
    ("interpolate_video", {}, None), ("create_music_video", {}, None), ("generate_3d_model", {}, None),
    ("generate_3d_model", {"model": "pixal3d"}, 'model="pixal3d"'),
    ("create_explainer_video", {}, None), ("create_tutorial_video", {}, None), ("create_presenter_video", {}, None),
    ("create_short_film", {}, None), ("create_comic", {}, None), ("create_parody_music_video", {}, None),
    ("generate_speech", {}, None), ("generate_dialogue", {}, None), ("convert_voice", {}, None),
    ("generate_song_personal", {}, None), ("paint_image", {}, None), ("image_to_svg", {}, None),
    ("upscale_video", {}, None), ("upscale_video", {"engine": "relayvsr"}, 'engine="relayvsr"'),
    ("dub_video", {}, None), ("create_podcast", {}, None), ("generate_texture", {}, None),
    ("generate_icon_set", {}, None), ("generate_sprite_sheet", {}, None), ("create_character_sheet", {}, None),
    ("create_character_sheet", {"engine": "qwen"}, 'engine="qwen"'), ("animate_3d_model", {}, None),
]
# answer at once or only read: never listed as "ready"
NO_STATUS = {"media_check_job", "media_list_jobs", "media_cancel_job", "media_status", "list_voices", "search_library",
             "list_assets", "get_3d_print_guide", "set_3d_print_filaments"}
SERVICE_TOOLS = {"check_3d_model", "preview_3d_model", "convert_3d_model", "rig_3d_model", "build_vehicle",
                 "animate_3d_model", "edit_3d_print", "check_3d_print"}


def _typical(tool: str) -> Optional[dict]:
    with S._lock:
        runs = []
        for j in S._jobs.values():
            if j.get("tool") == tool and j.get("status") == "done" and not j.get("parent") and j.get("started") \
                    and j.get("finished"):
                try:
                    runs.append((j["finished"], (datetime.fromisoformat(j["finished"]) -
                                                 datetime.fromisoformat(j["started"])).total_seconds()))
                except ValueError:
                    pass
    if not runs:
        return None
    secs = [s for _, s in sorted(runs)[-12:] if s > 0]
    if not secs:
        return None
    return {"runs": len(secs), "median": statistics.median(secs), "low": min(secs), "high": max(secs)}


def _dur(s: float) -> str:
    s = int(round(s))
    if s < 90:
        return f"{s} s"
    if s < 5400:
        return f"{round(s / 60)} min"
    return f"{s / 3600:.1f} h"


_LATEST: dict = {"t": 0.0, "v": None}


def comfy_versions() -> dict:
    out: dict = {"tested": TESTED_COMFYUI}
    out["running"], out["reachable"] = None, False
    try:
        r = httpx.get(f"{S.COMFY_URL}/system_stats", timeout=5)
        out["reachable"] = r.status_code == 200
        out["running"] = ((r.json() or {}).get("system") or {}).get("comfyui_version")
    except Exception:  # noqa: BLE001
        pass
    if time.time() - _LATEST["t"] > 6 * 3600:
        _LATEST["t"] = time.time()
        found = []
        # ComfyUI's patch versions (0.46.1-0.46.3) are git tags without a GitHub "release" (the releases page stops
        # at 0.46.0), so read the tags; the releases list is only a fallback
        for url, key in (("https://api.github.com/repos/Comfy-Org/ComfyUI/tags?per_page=100", "name"),
                         ("https://api.github.com/repos/Comfy-Org/ComfyUI/releases?per_page=30", "tag_name")):
            try:
                r = httpx.get(url, timeout=8, headers={"Accept": "application/vnd.github+json"},
                              follow_redirects=True)
                if r.status_code == 200 and isinstance(r.json(), list):
                    found = [str(x.get(key) or "") for x in r.json() if isinstance(x, dict)
                             and not x.get("draft") and not x.get("prerelease")]
                    found = [t.lstrip("v") for t in found if re.fullmatch(r"v?\d+\.\d+\.\d+", t)]
                    if found:
                        break
            except Exception:  # noqa: BLE001
                continue
        if found:
            _LATEST["v"] = max(found, key=_ver)
    out["latest"] = _LATEST["v"]
    return out


def _ver(v: str) -> tuple:
    import re
    return tuple(int(x) for x in re.findall(r"\d+", str(v))[:3])


def _queue_lines() -> list[str]:
    with S._lock:
        jobs = [json.loads(json.dumps(j)) for j in S._jobs.values() if j.get("status") in ("queued", "running")]
    hide = set() if S.private_open() else S.private_names()
    out = []
    for lane, light in (("GPU", False), ("CPU", True)):
        mine = [j for j in jobs if (j.get("workflow") in S.LIGHT_WORKFLOWS or j.get("phase") == "finish") == light
                and not j.get("parent")]
        running = [j for j in mine if j["status"] == "running"]
        queued = [j for j in mine if j["status"] == "queued"]
        if not mine:
            out.append(f"{lane} lane: idle")
            continue
        parts = []
        for j in running:
            label = "a private job" if j.get("library") in hide else f"{j['tool']} {j['id']}"
            since = ""
            if j.get("started"):
                since = f", running {_dur((datetime.now(timezone.utc) - datetime.fromisoformat(j['started'])).total_seconds())}"
            parts.append(f"{label}{since}" + (f" ({j['progress'][:80]})" if j.get("progress") and j.get("library") not in hide else ""))
        wait = 0.0
        for j in running + queued:
            t = _typical(j["tool"])
            wait += t["median"] if t else 120
        out.append(f"{lane} lane: " + ("; ".join(parts) if parts else "nothing running") +
                   f"; {len(queued)} waiting" + (f"; a new {lane} job would start in roughly {_dur(wait)}" if mine else ""))
    return out


def status_text(tool: Optional[str] = None) -> str:
    rq = __import__("sys").modules.get("requirements")
    lines = [f"Media_Gen {S.SERVER_VERSION}"]
    v = comfy_versions()
    if v.get("reachable"):
        note = f"ComfyUI {v.get('running') or '(version not reported)'}"
        if v.get("latest") and v.get("running") and _ver(v["latest"]) > _ver(v["running"]):
            note += f" (newest version {v['latest']})"
        note += f"; built-in workflows last validated on {v['tested']}"
        lines.append(note)
    else:
        lines.append("ComfyUI: not reachable right now (GPU tools will wait or fail until it is back)")
    vs = S.vision_status(wait=True)
    lines.append("Picture check (the local vision model, used by comics for where characters are, twice-drawn "
                 f"characters and extra figures): {vs}")
    lines += _queue_lines()
    if tool:
        tool = tool.strip()
        st = rq.status(tool, {}) if rq else {"known": False}
        t = _typical(tool)
        if st.get("known"):
            if st.get("ready"):
                lines.append(f"{tool}: ready (uses {', '.join(st.get('uses') or []) or 'no extra models'})")
            else:
                miss = [f"{e['folder']}/{e['file']}" for e in st.get("files", []) if not e.get("installed")]
                lines.append(f"{tool}: NOT READY. Missing: {', '.join(miss) or 'node packs ' + ', '.join(st.get('missing_nodes') or [])}"
                             f" ({st.get('download_bytes', 0) / 1e9:.1f} GB). They install from the media-gen console "
                             "(the tool's form has a 'Download the missing files' button).")
            opt = [f"{e['file']}" for e in st.get("optional", []) if not e.get("installed")]
            if opt:
                lines.append(f"optional, not installed: {', '.join(opt)}")
            for n in st.get("notes") or []:
                lines.append(n)
        elif tool in ("check_3d_model", "preview_3d_model", "convert_3d_model", "rig_3d_model",
                      "build_vehicle") and S.mesh_tools:
            lines.append(S.mesh_tools.status_line())
        elif tool in ("edit_3d_print", "check_3d_print") and getattr(S, "print3d", None):
            lines.append(S.print3d.status_line())
        elif tool == "animate_3d_model" and getattr(S, "animate3d", None):
            lines.append(S.animate3d.status_line())
        else:
            lines.append(f"{tool}: no model files to check (CPU tool or a separate service).")
        if t:
            lines.append(f"recent runs of {tool}: typically {_dur(t['median'])} (range {_dur(t['low'])}-{_dur(t['high'])}, "
                         f"last {t['runs']})")
        return "\n".join(lines)
    if rq:
        ready, missing, options = [], [], []
        listed = {t.name for t in S.mcp._tool_manager.list_tools()}
        checked = set()
        for name, args, opt in VARIANTS:
            if name not in listed:
                continue
            checked.add(name)
            try:
                st = rq.status(name, args)
            except Exception:  # noqa: BLE001
                st = {}
            if not st.get("known"):
                # no file list to check (voice node packs, the LeVo service, CPU tracing): listed means usable
                if not opt:
                    ready.append(name)
                continue
            miss = [e["file"] for e in st.get("files", []) if not e.get("installed")] + list(st.get("missing_nodes") or [])
            if opt:
                if miss:
                    options.append(f"{name} {opt}")
            elif miss:
                missing.append(f"{name} (needs {', '.join(st.get('uses') or [])}: {len(miss)} file(s), "
                               f"{st.get('download_bytes', 0) / 1e9:.1f} GB)")
            else:
                ready.append(name)
        lines.append("Ready: " + (", ".join(dict.fromkeys(ready)) or "none"))
        plain = sorted(n for n in listed - checked - NO_STATUS - SERVICE_TOOLS
                       if not (n.startswith("private_") or n.startswith("create_private_")))
        if plain:
            lines.append("Also ready (no model files to install): " + ", ".join(plain))
        if missing:
            lines.append("Not installed (calls will be refused until installed in the console): " + "; ".join(missing))
        if options:
            lines.append("Options not installed (use the default instead, or install them): " + "; ".join(options))
    if getattr(S, "mesh_tools", None):
        lines.append(S.mesh_tools.status_line())
    if getattr(S, "animate3d", None):
        lines.append(S.animate3d.status_line())
    if getattr(S, "wfcheck", None):
        lines.append(S.wfcheck.summary())
    lines.append("CPU tools (graphics, captions, editing, reformat, transcribe_media, media_info) and the job tools are "
                 "always available. media_status(tool=...) gives one tool's details and its usual run time.")
    return "\n".join(lines)


# ================================================================== completion notices
NOTIFY_DEFAULTS = {"enabled": False, "ntfy_url": "", "ntfy_token": "", "webhook_url": "", "webhook_secret": "",
                   "min_seconds": 120, "on_done": True, "on_failed": True, "private_details": False}


def _notify_file() -> Path:
    return S.STATE_DIR / "notify.json"


def notify_settings() -> dict:
    cfg = dict(NOTIFY_DEFAULTS)
    cfg["ntfy_url"] = os.environ.get("NOTIFY_NTFY_URL", "")
    cfg["webhook_url"] = os.environ.get("NOTIFY_WEBHOOK_URL", "")
    cfg["enabled"] = bool(cfg["ntfy_url"] or cfg["webhook_url"])
    try:
        cfg.update(json.loads(_notify_file().read_text()))
    except (OSError, ValueError):
        pass
    return cfg


def notify_public(cfg: Optional[dict] = None) -> dict:
    cfg = cfg or notify_settings()
    return {k: (bool(v) if k in ("ntfy_token", "webhook_secret") else v) for k, v in cfg.items()}


def save_notify(body: dict) -> dict:
    cfg = notify_settings()
    for k in ("ntfy_url", "webhook_url"):
        if k in body:
            u = str(body[k] or "").strip()
            if u and not re.match(r"^https?://[^\s]+$", u):
                raise ValueError(f"{k} must start with http:// or https://")
            cfg[k] = u
    for k in ("ntfy_token", "webhook_secret"):
        if body.get(k) is not None and body.get(k) != "":           # empty keeps the saved secret; "-" clears it
            cfg[k] = "" if body[k] == "-" else str(body[k]).strip()
    for k in ("enabled", "on_done", "on_failed", "private_details"):
        if k in body:
            cfg[k] = bool(body[k])
    if "min_seconds" in body:
        cfg["min_seconds"] = max(0, min(int(float(body["min_seconds"] or 0)), 86400))
    tmp = _notify_file().with_suffix(".tmp")         # 5.74.0: it holds a token and a secret, so only this server may read it
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(cfg, indent=1))
    os.chmod(tmp, 0o600)
    tmp.replace(_notify_file())
    return notify_public(cfg)


def _job_seconds(job: dict) -> float:
    try:
        return (datetime.fromisoformat(job.get("finished") or S.now()) - datetime.fromisoformat(job["created"])).total_seconds()
    except (KeyError, ValueError):
        return 0.0


def _message(job: dict, cfg: dict) -> tuple[str, str, dict]:
    private = S.is_private(job.get("library")) and not cfg.get("private_details")
    secs = _job_seconds(job)
    ok = job.get("status") == "done"
    if private:
        title = "Private job finished" if ok else "Private job failed"
        body = f"A job in a private library {'finished' if ok else 'failed'} after {_dur(secs)}."
        payload = {"id": job["id"], "status": job.get("status"), "private": True, "seconds": round(secs)}
    else:
        title = f"{job['tool']} {'done' if ok else 'failed'}: {job.get('name', '')}"[:120]
        body = (f"{job.get('library')} library, {_dur(secs)}."
                + (f" {len(job.get('files') or {})} file(s)." if ok else f" Error: {str(job.get('error') or '')[:300]}")
                + (f" Warning: {str(job.get('warning'))[:200]}" if ok and job.get("warning") else ""))
        payload = {k: job.get(k) for k in ("id", "tool", "name", "library", "project", "status", "error", "warning",
                                           "created", "started", "finished", "files")}
        payload["seconds"] = round(secs)
    return title, body, payload


def _send(cfg: dict, title: str, body: str, payload: dict, ok: bool, event: str) -> list[str]:
    errors = []
    link = f"{S.PUBLIC_BASE_URL}/#/job/{payload.get('id')}" if payload.get("id") else S.PUBLIC_BASE_URL
    if cfg.get("ntfy_url"):
        headers = {"Title": title.encode("utf-8").decode("latin-1", "replace"), "Tags": "white_check_mark" if ok else "x",
                   "Priority": "default" if ok else "high", "Click": link}
        if cfg.get("ntfy_token"):
            headers["Authorization"] = f"Bearer {cfg['ntfy_token']}"
        try:
            r = httpx.post(cfg["ntfy_url"], content=body.encode("utf-8"), headers=headers, timeout=15)
            if r.status_code >= 300:
                errors.append(f"ntfy answered {r.status_code}: {r.text[:200]}")
        except httpx.HTTPError as exc:
            errors.append(f"ntfy: {exc}")
    if cfg.get("webhook_url"):
        data = json.dumps({"event": event, "title": title, "message": body, "link": link, "job": payload,
                           "server": "media-gen", "version": S.SERVER_VERSION}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if cfg.get("webhook_secret"):
            key = cfg["webhook_secret"].encode()
            headers["X-MediaGen-Signature"] = "sha256=" + hmac.new(key, data, hashlib.sha256).hexdigest()
            # v2 signs "<unix time>.<body>", so a receiver can refuse old (replayed) deliveries
            ts = str(int(time.time()))
            headers["X-MediaGen-Timestamp"] = ts
            headers["X-MediaGen-Signature-V2"] = "sha256=" + hmac.new(key, ts.encode() + b"." + data,
                                                                     hashlib.sha256).hexdigest()
        try:
            r = httpx.post(cfg["webhook_url"], content=data, headers=headers, timeout=15)
            if r.status_code >= 300:
                errors.append(f"webhook answered {r.status_code}: {r.text[:200]}")
        except httpx.HTTPError as exc:
            errors.append(f"webhook: {exc}")
    return errors


def on_job_end(job: dict) -> None:
    cfg = notify_settings()
    if not cfg.get("enabled") or not (cfg.get("ntfy_url") or cfg.get("webhook_url")):
        return
    status = job.get("status")
    if status == "cancelled" or (status == "done" and not cfg.get("on_done")) or (status == "failed" and not cfg.get("on_failed")):
        return
    if _job_seconds(job) < float(cfg.get("min_seconds") or 0):
        return
    title, body, payload = _message(job, cfg)

    def go():
        for attempt in range(3):
            errs = _send(cfg, title, body, payload, status == "done", f"job.{status}")
            if not errs:
                return
            time.sleep(5 * (attempt + 1))
        log.warning("job %s: completion notice not delivered: %s", job.get("id"), "; ".join(errs))
    threading.Thread(target=go, daemon=True, name=f"notify-{job.get('id')}").start()


def send_test(cfg: Optional[dict] = None) -> list[str]:
    cfg = cfg or notify_settings()
    if not (cfg.get("ntfy_url") or cfg.get("webhook_url")):
        return ["no ntfy topic URL or webhook URL is set"]
    fake = {"id": "000000000000", "tool": "media_status", "name": "test notice", "library": "personal", "status": "done",
            "created": S.now(), "finished": S.now(), "files": {}}
    return _send(cfg, "Media_Gen test notice", "Completion notices work. Long jobs will report here when they end.",
                 {k: fake.get(k) for k in ("id", "tool", "name", "library", "status")}, True, "test")


# ================================================================== tools
DOC_TRANSCRIBE = """Transcribe the speech or singing in any audio or video file, with word timings (faster-whisper on
the CPU, beside GPU jobs). Use it to read what a recording, a video or a voice memo says, to quote it, summarise it,
translate it or build a guide from it.
media: the audio or video (an upload:, a job_id, a /files/ link or a URL).
language: "auto" (default) or a code like "en", "es".
Gives: txt (paragraphs with [mm:ss] times), srt and vtt (subtitle lines), words_json (every word with its start and end).
media_check_job shows the transcript itself (the first ~3000 characters), so you can read it without downloading."""

DOC_INFO = """Describe a video, audio file or picture: length, size, codecs, loudness, silence, black or frozen stretches,
the scene cuts with their times, a key frame from each scene and a contact sheet, and optionally the text on screen
(OCR). Runs on the CPU. Use it to see what is in a video before editing it, to pick shots, or to check a file.
media: the file (an upload:, a job_id, a /files/ link or a URL).
scenes: find the scene cuts (default true). scene_threshold: 0.15-0.6 (default 0.3; lower finds more, softer cuts).
key_frames: how many frames to save, 1-24 (default 12; one per scene, spread out when there are more scenes).
read_text: also read the words shown on screen in each key frame (default false).
Gives: report_json, contact_sheet, frameNN_jpg (the key frames, which other tools accept as pictures)."""

DOC_SEARCH = """Find earlier results and uploaded files to reuse them: search by words in the name, prompt, lyrics or text, and
filter by tool, kind of file, library, project or age. Answers at once with job_ids, and with upload:... references for
uploaded files (found by their file and folder name, e.g. "BS-KING concept", or by the words printed on a picture,
e.g. "King Coon"); pass either as the input of another tool (image="<job_id>", "<job_id>#1" for its second file,
sheet="upload:..."). Use it when the user means something made or uploaded before ("the logo from last week", "my fox
song", "the King Coon concept sheet") and the job_id or reference isn't in the chat.
query: words to look for (all must match; empty lists the newest).
tool: only this tool's results (e.g. "generate_image"). kind: "image", "video", "audio", "3d" or "text".
library: only this library. project: only this project. days: only the last N days. limit: 1-50 (default 10)."""

DOC_ASSETS = """List the files in a library folder, newest first, with a link that every tool accepts as an input
(and the job_id that made each file, when known). Answers at once. Use it to browse what exists, including files
added to the library by hand.
library: which library. kind: "image", "video", "audio", "3d" or "text" (default all).
contains: only file names containing this text. limit: 1-100 (default 30)."""

DOC_STATUS = """What the media server can do right now, before you queue anything: which tools and options are installed
or missing, how busy the GPU and CPU lanes are and roughly when a new job would start, how long a tool's recent runs
took, and the ComfyUI version. Answers at once; read-only.
tool: optional; one tool's details (its model files, what is missing and the size to download, its usual run time).
Use it when a tool or option might not be installed (offer the installed default instead), or when the user asks
how long something will take or why nothing has started."""


def register(server) -> None:
    global S
    S = server
    S.LIGHT_WORKFLOWS.update({"transcribe_media", "media_info"})
    S.LOCAL_RUNNERS.update({"transcribe_media": run_transcribe, "media_info": run_media_info})
    S.JOB_END_HOOKS.append(on_job_end)
    mcp = S.mcp

    @mcp.tool(description=DOC_TRANSCRIBE + "\n" + S.LIBRARY_NOTE + "\nname: optional.")
    def transcribe_media(media: str, library: str, language: str = "auto", name: Optional[str] = None) -> str:
        st = _studio()
        path, _ = st._media_any(media, "media", kinds=("audio", "video"))
        info = S._probe(path)
        if not info.get("has_audio"):
            raise ValueError("media: that file has no sound to transcribe")
        dur = float(info.get("duration") or 0)
        lang = (language or "auto").strip().lower()
        if lang != "auto" and not re.fullmatch(r"[a-z]{2,3}", lang):
            raise ValueError('language must be "auto" or a code like "en", "es", "de"')
        return S.submit(tool="transcribe_media", workflow="transcribe_media", kind="text", library=S._check_library(library),
                        name=S.slug(name or Path(path).stem + "_transcript", "transcript"),
                        params={"inputs": {"media": path}, "language": lang, "seed": 0},
                        model_label=f"faster-whisper {st.CAPTION_MODEL}",
                        eta=f"about {max(15, int(dur * 0.4))} seconds on the CPU")

    @mcp.tool(description=DOC_INFO + "\n" + S.LIBRARY_NOTE + "\nname: optional.")
    def media_info(media: str, library: str, scenes: bool = True, scene_threshold: float = 0.3, key_frames: int = 12,
                   read_text: bool = False, name: Optional[str] = None) -> str:
        st = _studio()
        path, _ = st._media_any(media, "media", kinds=("video", "image", "audio"))
        params = {"inputs": {"media": path}, "scenes": bool(scenes),
                  "scene_threshold": float(S._check_range("scene_threshold", scene_threshold, 0.15, 0.6)),
                  "key_frames": int(S._check_range("key_frames", key_frames, 1, 24)), "read_text": bool(read_text), "seed": 0}
        dur = float(S._probe(path).get("duration") or 0)
        return S.submit(tool="media_info", workflow="media_info", kind="info", library=S._check_library(library),
                        name=S.slug(name or Path(path).stem + "_info", "info"), params=params,
                        model_label="ffmpeg + OpenCV" + (" + RapidOCR" if read_text else ""),
                        eta=f"about {max(10, int(dur * 0.15) + (20 if read_text else 0))} seconds on the CPU")

    @mcp.tool(description=DOC_SEARCH)
    def search_library(query: str = "", tool: Optional[str] = None,
                       kind: Optional[Literal["image", "video", "audio", "3d", "text"]] = None,
                       library: Optional[str] = None, project: Optional[str] = None, days: Optional[float] = None,
                       limit: int = 10) -> str:
        if library:
            library = S._check_library(library)
        hits = search_jobs(query, tool, kind, library, project, days, limit)
        # uploaded files (pictures, sheets, clips): found by their name, folder or the words printed on them
        ups = [] if (tool or library or project) else S.find_uploads(
            query, {"3d": "model", "text": "document"}.get(kind or "", kind), limit)
        if days:
            cutoff = datetime.now(timezone.utc).timestamp() - float(days) * 86400
            ups = [u for u in ups if u["mtime"] >= cutoff]
        if not hits and not ups:
            return ("Nothing matches." + (" Try fewer or other words, or leave out the filters." if query or tool or kind
                                          or project or days else " The library has no finished results yet."))
        rows = []
        for u in ups:
            txt = (u["text"] or "")[:90]
            rows.append(f"upload:{u['file']}  {_when(u['uploaded'])}  uploaded {u['kind']:<6} {u['name']}"
                        + (f'  "{txt}"' if txt else ""))
        if ups:
            rows.append("(uploads: pass the upload:... reference as a tool's input, e.g. sheet= or image=)")
        for h in hits:
            j = h["job"]
            snip = _snippet(j)
            rows.append(f"{j['id']}  {_when(j.get('created'))}  {j['tool']:<22} {j.get('library', ''):<9} {j.get('name', '')}"
                        f"  [{', '.join(h['kinds']) or 'files'}]" + (f'  "{snip}"' if snip else ""))
        return "\n".join(rows) + ("\nPass a job_id as another tool's input (\"<job_id>#1\" = its second file); "
                                  "media_check_job(job_id) shows that job's files and details.")

    @mcp.tool(description=DOC_ASSETS)
    def list_assets(library: str, kind: Optional[Literal["image", "video", "audio", "3d", "text"]] = None,
                    contains: Optional[str] = None, limit: int = 30) -> str:
        library = S._check_library(library)
        items = list_files(library, kind, contains, limit)
        if not items:
            return f"No {kind + ' ' if kind else ''}files in the {library} library" + (f" with '{contains}' in the name." if contains else ".")
        rows = [f"{datetime.fromtimestamp(x['mtime'], timezone.utc).strftime('%Y-%m-%d %H:%M')}  {x['kind']:<5} "
                f"{x['size'] / 1e6:7.1f} MB  {S._url(x['path'])}" + (f"  (job {x['job']})" if x["job"] else "")
                for x in items]
        return "\n".join(rows) + "\nThe links work as inputs to any tool; a job_id works too."

    @mcp.tool(description=DOC_STATUS)
    def media_status(tool: Optional[str] = None) -> str:
        if tool and tool.strip() not in {t.name for t in S.mcp._tool_manager.list_tools()}:
            raise ValueError(f"tool: there is no tool called '{tool}'")
        return status_text(tool)
