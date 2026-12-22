"""
Projects, brand kits, finishing and quality checks for media-gen.

- Projects group jobs (and so their files and characters) under one name inside a library. A tool call can name a
  project; its jobs carry it, pipeline steps inherit it, the console filters by it.
- A brand kit (colours, fonts, caption style, logo, intro, outro) belongs to a project. Its colours and fonts fill in
  tool settings the caller left out; finished videos get the logo watermark and the intro/outro; captions burned
  while the job runs pick up the caption colours.
- Every finished top-level job then gets quality checks on the CPU lane: a key-frame contact sheet, loudness, black
  and frozen stretches, silence, clipping, and an OCR check of text that should appear in a picture.

The job stays "running" (phase "finish") until that is done, so its files are final when it says done.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import shutil
import threading
from pathlib import Path
from typing import Optional

log = logging.getLogger("media-mcp.finish")
S = None
_lock = threading.RLock()

QC_ENABLED = os.environ.get("QUALITY_CHECKS", "on").lower() not in ("0", "off", "false", "no")
PROJECT_TOOLS = ["create_explainer_video", "create_tutorial_video", "create_presenter_video", "create_short_film",
                 "create_music_video", "create_parody_music_video", "create_comic", "make_graphic", "edit_video",
                 "generate_image", "generate_video"]
BRAND_VIDEO_TOOLS = {"create_explainer_video", "create_tutorial_video", "create_presenter_video", "create_short_film",
                     "create_music_video", "create_parody_music_video", "create_comic", "edit_video"}
LEVELLED_TOOLS = {"create_explainer_video", "create_tutorial_video", "create_short_film", "create_comic", "edit_video"}
MOTION_TOOLS = {"generate_video", "create_short_film", "create_music_video", "create_presenter_video",
                "create_parody_music_video", "animate_image"}
NO_CHECK_TOOLS = {"analyze_song", "transcribe", "separate_stems", "register_voice"}
PICTURE_CHECK_TOOLS = {"generate_image", "edit_image", "remove_background", "upscale_image"}      # 5.63.0
FONTS = ["modern", "bold", "condensed", "elegant", "tech", "comic"]
CAPTION_FONTS = ["bold", "modern", "condensed", "comic"]
CAPTION_STYLES = ["pop", "clean", "boxed", "karaoke"]
POSITIONS = ["top_right", "top_left", "bottom_right", "bottom_left"]
NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")
HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


class FinishError(Exception):
    pass


# ================================================================== projects
def _pfile() -> Path:
    return S.STATE_DIR / "projects.json"


def projects() -> list[dict]:
    try:
        data = json.loads(_pfile().read_text())
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def project(name: Optional[str]) -> Optional[dict]:
    if not name:
        return None
    return next((p for p in projects() if p["name"] == name), None)


def _save_projects(items: list[dict]) -> None:
    tmp = _pfile().with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=1))
    tmp.replace(_pfile())
    _refresh_schemas()


def _refresh_schemas():
    mc = sys_module("mcp_compat")
    if mc is not None and hasattr(mc, "set_projects"):
        mc.set_projects(S)


def sys_module(name):
    import sys
    return sys.modules.get(name)


def _clean_name(name: str) -> str:
    name = (name or "").strip().lower().replace(" ", "-")
    if not NAME_RE.match(name):
        raise FinishError("name: 2-32 characters, lower-case letters, digits, - and _, starting with a letter")
    return name


def _project_library(library: str) -> str:
    library = S._check_library(library)
    if S.is_private(library):          # project names are offered to chat clients; private libraries never are
        raise FinishError("projects aren't available in private libraries")
    return library


def create_project(name: str, title: str = "", library: str = "personal", brand: Optional[str] = None,
                   description: str = "") -> dict:
    name = _clean_name(name)
    with _lock:
        items = projects()
        if any(p["name"] == name for p in items):
            raise FinishError(f"a project called {name} already exists")
        library = _project_library(library)
        if brand and not get_brand(brand):
            raise FinishError(f"no brand kit called {brand}")
        rec = {"name": name, "title": (title or name).strip()[:80], "library": library, "brand": brand or None,
               "description": (description or "").strip()[:300], "created": S.now()}
        items.append(rec)
        _save_projects(items)
    log.info("project %s created in %s", name, library)
    return rec


def update_project(name: str, **fields) -> dict:
    with _lock:
        items = projects()
        rec = next((p for p in items if p["name"] == name), None)
        if not rec:
            raise FinishError(f"no project called {name}")
        if "title" in fields and fields["title"] is not None:
            rec["title"] = str(fields["title"]).strip()[:80] or name
        if "description" in fields and fields["description"] is not None:
            rec["description"] = str(fields["description"]).strip()[:300]
        if "brand" in fields:
            b = fields["brand"] or None
            if b and not get_brand(b):
                raise FinishError(f"no brand kit called {b}")
            rec["brand"] = b
        if "library" in fields and fields["library"] and fields["library"] != rec["library"]:
            if any(j.get("project") == name for j in S._jobs.values()):
                raise FinishError("a project with jobs can't move to another library")
            rec["library"] = _project_library(fields["library"])
        _save_projects(items)
    return rec


def delete_project(name: str) -> dict:
    """Removes the grouping only: jobs and files stay where they are."""
    with _lock:
        items = projects()
        if not any(p["name"] == name for p in items):
            raise FinishError(f"no project called {name}")
        busy = [j for j in S._jobs.values() if j.get("project") == name and j["status"] in ("queued", "running")]
        if busy:
            raise FinishError(f"{len(busy)} job(s) of this project are still queued or running")
        _save_projects([p for p in items if p["name"] != name])
        n = 0
        with S._lock:
            for j in S._jobs.values():
                if j.get("project") == name:
                    j.pop("project", None)
                    S._save(j)
                    n += 1
    log.info("project %s removed (%d jobs ungrouped)", name, n)
    return {"removed": name, "jobs_ungrouped": n}


def project_stats() -> dict:
    out: dict = {}
    with S._lock:
        for j in S._jobs.values():
            pn = j.get("project")
            if not pn or j.get("parent"):
                continue
            st = out.setdefault(pn, {"jobs": 0, "done": 0, "active": 0, "last": None})
            st["jobs"] += 1
            st["done"] += j["status"] == "done"
            st["active"] += j["status"] in ("queued", "running")
            st["last"] = max(filter(None, [st["last"], j.get("finished") or j.get("created")]))
    return out


# ================================================================== brand kits
def _bdir() -> Path:
    d = S.STATE_DIR / "brands"
    d.mkdir(parents=True, exist_ok=True)
    return d


def brands() -> list[dict]:
    out = []
    for f in sorted(_bdir().glob("*.json")):
        try:
            out.append(json.loads(f.read_text()))
        except (OSError, ValueError):
            pass
    return out


def get_brand(name: Optional[str]) -> Optional[dict]:
    if not name or not NAME_RE.match(name):
        return None
    try:
        return json.loads((_bdir() / f"{name}.json").read_text())
    except (OSError, ValueError):
        return None


def asset_path(brand: dict, key: str) -> Optional[Path]:
    a = (brand or {}).get(key) or {}
    f = a.get("file")
    p = S.UPLOAD_DIR / f if f else None
    return p if p and p.is_file() else None


DEFAULT_BRAND = {"accent": "#f5b700", "font": "modern", "theme": "dark", "caption_style": "pop", "caption_font": "bold",
                 "caption_color": "#ffffff", "caption_highlight": None,
                 "watermark": {"videos": True, "graphics": True, "position": "top_right", "size": 0.12, "opacity": 0.85}}


def save_brand(name: str, data: dict, create: bool = False) -> dict:
    """Create or change a brand kit. data may carry logo / intro / outro as media references (job id, upload:...,
    URL); "" removes one."""
    name = _clean_name(name)
    with _lock:
        cur = get_brand(name)
        if create and cur:
            raise FinishError(f"a brand kit called {name} already exists")
        if not create and not cur:
            raise FinishError(f"no brand kit called {name}")
        rec = json.loads(json.dumps(cur or {"name": name, "created": S.now(), **DEFAULT_BRAND}))
        if "title" in data:
            rec["title"] = str(data.get("title") or name).strip()[:80]
        rec.setdefault("title", name)
        for k in ("accent", "caption_color", "caption_highlight"):
            if k in data:
                v = data[k]
                if v in (None, "") and k == "caption_highlight":
                    rec[k] = None
                elif not HEX_RE.match(str(v or "")):
                    raise FinishError(f"{k}: a colour like #f5b700")
                else:
                    rec[k] = str(v).lower()
        for k, allowed in (("font", FONTS), ("caption_font", CAPTION_FONTS), ("caption_style", CAPTION_STYLES),
                           ("theme", ["dark", "light", "bold"])):
            if k in data and data[k]:
                if data[k] not in allowed:
                    raise FinishError(f"{k} must be one of {', '.join(allowed)}")
                rec[k] = data[k]
        if isinstance(data.get("watermark"), dict):
            w = dict(rec.get("watermark") or DEFAULT_BRAND["watermark"])
            wd = data["watermark"]
            for k in ("videos", "graphics"):
                if k in wd:
                    w[k] = bool(wd[k])
            if wd.get("position") in POSITIONS:
                w["position"] = wd["position"]
            if "size" in wd:
                w["size"] = min(0.4, max(0.04, float(wd["size"])))
            if "opacity" in wd:
                w["opacity"] = min(1.0, max(0.1, float(wd["opacity"])))
            rec["watermark"] = w
        for key, kinds in (("logo", ("image",)), ("intro", ("video", "image")), ("outro", ("video", "image"))):
            if key in data:
                ref = data[key]
                old = asset_path(rec, key)
                if ref in (None, ""):
                    rec[key] = None
                elif ref == "keep":
                    pass
                else:
                    src = None
                    for kind in kinds:
                        try:
                            src = Path(S._media(str(ref), kind, key))
                            break
                        except ValueError as exc:
                            err = exc
                    if src is None:
                        raise FinishError(f"{key}: {err}")
                    ext = src.suffix.lower() or ".png"
                    dest = S.UPLOAD_DIR / f"brand-{name}-{key}{ext}"
                    S.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                    if src.resolve() != dest.resolve():
                        if old and old.resolve() != dest.resolve():
                            old.unlink(missing_ok=True)
                        shutil.copyfile(src, dest)
                    info = S._probe(dest)
                    is_video = bool(info.get("duration") and info.get("duration", 0) > 0.2 and ext not in (".png", ".jpg", ".jpeg", ".webp"))
                    rec[key] = {"file": dest.name, "kind": "video" if is_video else "image",
                                "seconds": round(float(info.get("duration") or 0), 2) if is_video else None}
            if key in ("intro", "outro") and rec.get(key) and f"{key}_seconds" in data and rec[key]["kind"] == "image":
                rec[key]["seconds"] = min(8.0, max(0.5, float(data[f"{key}_seconds"] or 2.5)))
            if key in ("intro", "outro") and rec.get(key) and rec[key]["kind"] == "image" and not rec[key].get("seconds"):
                rec[key]["seconds"] = 2.5
        rec["updated"] = S.now()
        tmp = _bdir() / f"{name}.tmp"
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(_bdir() / f"{name}.json")
    log.info("brand kit %s saved", name)
    return rec


def delete_brand(name: str) -> dict:
    b = get_brand(name)
    if not b:
        raise FinishError(f"no brand kit called {name}")
    used = [p["name"] for p in projects() if p.get("brand") == name]
    if used:
        raise FinishError(f"used by project(s) {', '.join(used)}; pick another brand kit there first")
    for key in ("logo", "intro", "outro"):
        p = asset_path(b, key)
        if p:
            p.unlink(missing_ok=True)
    (_bdir() / f"{name}.json").unlink(missing_ok=True)
    return {"removed": name}


def brand_for_job(job: dict) -> Optional[dict]:
    pr = project((job or {}).get("project"))
    return get_brand(pr.get("brand")) if pr else None


def brand_defaults(tool: str, props: dict, args: dict, brand: dict) -> dict:
    """Tool settings the caller left out that the brand kit fills in (only fields the tool has)."""
    fill = {}

    def put(key, val, allowed=None):
        if key in props and key not in args and val not in (None, ""):
            enum = props[key].get("enum")
            if (allowed is None or val in allowed) and (not enum or val in enum):
                fill[key] = val
    put("accent", brand.get("accent"))
    put("theme", brand.get("theme"))
    if tool == "add_captions":
        put("font", brand.get("caption_font"))
        put("style", brand.get("caption_style"))
        put("color", brand.get("caption_color"))
        put("highlight", brand.get("caption_highlight") or brand.get("accent"))
    else:
        put("font", brand.get("font"))
        put("caption_font", brand.get("caption_font"))
        if tool in ("create_explainer_video", "create_tutorial_video", "create_presenter_video", "create_short_film"):
            put("captions", brand.get("caption_style"))
    if tool == "make_graphic" and (brand.get("watermark") or {}).get("graphics") and asset_path(brand, "logo"):
        put("logo", f"upload:{brand['logo']['file']}")
    return fill


def caption_colours(color: str, highlight: str, font: str) -> tuple[str, str, str]:
    """Called by studio.burn_captions: the running job's brand kit replaces the built-in default colours."""
    b = getattr(S._RUN_BRAND, "brand", None)
    if not b:
        return color, highlight, font
    if color.lower() == "#ffffff" and b.get("caption_color"):
        color = b["caption_color"]
    if highlight.lower() == "#f5b700":
        highlight = b.get("caption_highlight") or b.get("accent") or highlight
    if font == "bold" and b.get("caption_font"):
        font = b["caption_font"]
    return color, highlight, font


# ================================================================== the finishing step
def wants(job: dict) -> bool:
    if job.get("tool") in NO_CHECK_TOOLS or not job.get("files"):
        return False
    if brand_for_job(job) and job.get("tool") in BRAND_VIDEO_TOOLS:
        return True
    return QC_ENABLED and job.get("kind") in ("video", "image", "music", "bgm", "sfx", "speech")


def _path(url: Optional[str]) -> Optional[Path]:
    if not url:
        return None
    p = S._url_to_path(url)
    return p if p and p.is_file() else None


def run(client, jid: str) -> None:
    job = S._get(jid)
    files = dict(job.get("files") or {})
    notes = list(job.get("notes") or [])
    brand = brand_for_job(job)
    if brand and job["tool"] in BRAND_VIDEO_TOOLS and _path(files.get("mp4")):
        try:
            S._update(jid, progress="finishing: adding the brand kit (logo, intro, outro)")
            # 5.63.0: only videos that are levelled get their loudness target back after an intro or outro. Music,
            # parody and presenter videos are deliberately not levelled (the song sets the level), and branding pulled
            # them to -14 LUFS anyway: a song at -9 came down 5 dB, a quiet one was pushed into the limiter. They
            # get the loudness they had before the branding instead.
            import studio as _studio
            jp = job.get("params") or {}
            levelled = job["tool"] in LEVELLED_TOOLS or bool(jp.get("loudness"))

            def target_for(path):
                if levelled:
                    return {"youtube": -14.0, "broadcast": -23.0}.get(jp.get("loudness") or "youtube")
                return _studio._integrated(path)
            target = target_for(_path(files["mp4"]))
            shift = apply_brand_video(_path(files["mp4"]), brand, files, target, "unbranded_mp4", ("srt", "vtt"))
            if _path(files.get("vertical_mp4")):       # the 9:16 copy of a "both formats" job gets the same treatment
                apply_brand_video(_path(files["vertical_mp4"]), brand, files, target_for(_path(files["vertical_mp4"])),
                                  "unbranded_vertical_mp4", ("vertical_srt", "vertical_vtt"))
            notes.append(f"brand kit {brand['name']} applied" + (f" (intro adds {shift:.1f} s)" if shift else "")
                         + "; the original is unbranded_mp4")
        except Exception as exc:  # noqa: BLE001
            log.exception("job %s: branding failed", jid)
            notes.append(f"brand kit not applied: {str(exc)[:200]}")
    checks = None
    if QC_ENABLED:
        try:
            S._update(jid, progress="finishing: quality checks")
            checks = run_checks(dict(job, files=files), files)
        except Exception as exc:  # noqa: BLE001
            log.exception("job %s: quality checks failed", jid)
            checks = {"summary": "skipped", "items": [{"check": "checks", "level": "info",
                                                        "text": f"couldn't run: {str(exc)[:200]}"}]}
    S._update(jid, status="done", phase=None, finish="done", progress=None, files=files, notes=notes or None,
              checks=checks, finished=S.now())


def rerun_checks(jid: str) -> dict:
    job = S._get(jid)
    if not job or job["status"] != "done":
        raise FinishError("checks run on finished jobs")
    files = dict(job.get("files") or {})
    checks = run_checks(job, files)
    S._update(jid, checks=checks, files=files)
    return checks


# ------------------------------------------------------------------ branding
def _shift_subs(path: Path, seconds: float) -> None:
    if not path or not seconds:
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    srt = path.suffix.lower() == ".srt"
    pat = re.compile(r"(\d{2}):(\d{2}):(\d{2})([,.])(\d{3})")

    def sh(m):
        t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[5]) / 1000 + seconds
        h, rem = divmod(t, 3600)
        mi, se = divmod(rem, 60)
        ms = int(round((se - int(se)) * 1000))
        if ms == 1000:
            se, ms = se + 1, 0
        return f"{int(h):02d}:{int(mi):02d}:{int(se):02d}{',' if srt else '.'}{ms:03d}"
    path.write_text(pat.sub(sh, text), encoding="utf-8")


def apply_brand_video(video: Path, brand: dict, files: dict, lufs: Optional[float] = -14.0,
                      keep_key: str = "unbranded_mp4", sub_keys: tuple = ("srt", "vtt")) -> float:
    """Logo watermark on the video itself, then intro and outro around it. Returns the seconds the intro adds.
    Safe to run again after a restart (5.45.2): a marker records a finished branding, and an existing _unbranded copy
    is always the source, so nothing is branded twice and the clean original is never overwritten."""
    keep = video.with_name(video.stem + "_unbranded.mp4")
    import hashlib
    marker = S.STATE_DIR / "branded" / (hashlib.sha1(str(video).encode()).hexdigest()[:20] + ".json")
    if marker.is_file() and keep.is_file():
        files[keep_key] = S._url(keep)
        try:
            return float(json.loads(marker.read_text()).get("shift") or 0.0)
        except (OSError, ValueError):
            return 0.0
    src = keep if keep.is_file() else video
    info = S._probe(src)
    if not info.get("has_video"):
        raise FinishError("not a video")
    W, H = int(info["width"]), int(info["height"])
    fps = info.get("fps") or 24
    dur = float(info.get("duration") or 0)
    wm = brand.get("watermark") or {}
    logo = asset_path(brand, "logo") if wm.get("videos", True) else None
    intro, outro = asset_path(brand, "intro"), asset_path(brand, "outro")
    if not (logo or intro or outro):
        return 0.0
    args, chains, idx = ["-y", "-i", str(src)], [], 1
    std = (f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,"
           f"setsar=1,fps={fps},format=yuv420p")
    afmt = "aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    import studio
    cpre, tags = studio.to709(src)               # 5.63.0: an untagged SD video is BT.601; the branded one is BT.709
    chains.append(f"[0:v]{cpre}setsar=1,fps={fps},format=yuv420p[m0]")
    if logo:
        args += ["-i", str(logo)]
        lw = max(16, int(W * float(wm.get("size") or 0.12)) // 2 * 2)
        margin = int(0.03 * min(W, H))
        pos = {"top_left": f"{margin}:{margin}", "top_right": f"main_w-overlay_w-{margin}:{margin}",
               "bottom_left": f"{margin}:main_h-overlay_h-{margin}",
               "bottom_right": f"main_w-overlay_w-{margin}:main_h-overlay_h-{margin}"}[wm.get("position") or "top_right"]
        chains.append(f"[{idx}:v]scale={lw}:-1,format=rgba,colorchannelmixer=aa={float(wm.get('opacity') or 0.85):.2f},"
                      "scale=out_color_matrix=bt709:out_range=tv,format=yuva420p[lg]")     # ffmpeg's default would be BT.601
        chains.append(f"[m0][lg]overlay={pos}:format=auto,format=yuv420p[mv]")
        idx += 1
    else:
        chains.append("[m0]null[mv]")
    chains.append(f"[0:a]{afmt}[ma]" if info.get("has_audio") else f"anullsrc=r=48000:cl=stereo,atrim=0:{dur:.3f}[ma]")
    segs, shift = [], 0.0

    def clip(asset: Path, meta: dict, tag: str) -> tuple[str, str, float]:
        nonlocal idx
        if meta.get("kind") == "video":
            ai = S._probe(asset)
            d = float(ai.get("duration") or meta.get("seconds") or 2)
            args.extend(["-i", str(asset)])
            chains.append(f"[{idx}:v]{std}[{tag}v]")
            chains.append(f"[{idx}:a]{afmt}[{tag}a]" if ai.get("has_audio")
                          else f"anullsrc=r=48000:cl=stereo,atrim=0:{d:.3f}[{tag}a]")
        else:
            d = float(meta.get("seconds") or 2.5)
            args.extend(["-loop", "1", "-t", f"{d:.3f}", "-i", str(asset)])
            fo = max(0.0, d - 0.35)
            chains.append(f"[{idx}:v]scale=out_color_matrix=bt709:out_range=tv,format=yuv444p,{std},"
                          f"fade=t=in:st=0:d=0.35,fade=t=out:st={fo:.2f}:d=0.35[{tag}v]")
            chains.append(f"anullsrc=r=48000:cl=stereo,atrim=0:{d:.3f}[{tag}a]")
        idx += 1
        return f"[{tag}v]", f"[{tag}a]", d
    if intro:
        v, a, shift = clip(intro, brand["intro"], "in")
        segs.append(v + a)
    segs.append("[mv][ma]")
    if outro:
        v, a, _ = clip(outro, brand["outro"], "out")
        segs.append(v + a)
    chains.append(f"{''.join(segs)}concat=n={len(segs)}:v=1:a=1[vc][ac]")
    chains.append(f"[ac]{afmt}[aout]")
    tmp = video.with_name(video.stem + "_branding.mp4")
    S._ffmpeg_ok(*args, "-filter_complex", ";".join(chains), "-map", "[vc]", "-map", "[aout]",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", *tags,
                 "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(tmp),
                 what="branding")
    if lufs is not None and (intro or outro):
        _relevel(tmp, lufs)
    if src == video:
        os.replace(video, keep)
    os.replace(tmp, video)
    files[keep_key] = S._url(keep)
    for k in sub_keys:
        p = _path(files.get(k))
        if p and shift:
            _shift_subs(p, shift)
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"shift": shift, "video": str(video)}))
    except OSError:
        pass
    return shift


def _relevel(path: Path, target: float) -> None:
    """The intro/outro change the overall loudness: bring it back to the target with a plain gain (peaks limited)."""
    res = S._ffmpeg("-i", str(path), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-", timeout=600)
    tail = (res.stderr or "")[(res.stderr or "").rfind("Summary:"):]
    m = re.search(r"I:\s+(-?[\d.]+) LUFS", tail)
    if not m:
        return
    gain = target - float(m[1])
    if abs(gain) < 0.7:
        return
    out = path.with_name(path.stem + "_lvl.mp4")
    S._ffmpeg_ok("-y", "-i", str(path), "-map", "0:v", "-map", "0:a", "-c:v", "copy",
                 "-af", f"volume={gain:.2f}dB,alimiter=limit=0.84:level=false,"
                 "aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo",
                 "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", str(out),
                 what="loudness after branding")        # 5.63.0: 256k as the branding pass wrote it (was 192k)
    os.replace(out, path)


# ------------------------------------------------------------------ quality checks
def _item(check: str, level: str, text: str) -> dict:
    return {"check": check, "level": level, "text": text}


def _contact_sheet(video: Path, info: dict) -> Optional[Path]:
    dur = float(info.get("duration") or 0)
    if dur < 1.5 or not info.get("has_video"):
        return None
    n = 8 if dur <= 20 else 12
    cols = 4
    rows = math.ceil(n / cols)
    vertical = (info.get("height") or 0) > (info.get("width") or 1)
    tw = 240 if vertical else 360
    out = video.with_name(video.stem + "_contact.jpg")
    S._ffmpeg_ok("-y", "-i", str(video), "-vf",
                 f"fps={n / dur:.5f},scale={tw}:-2,tile={cols}x{rows}:padding=6:margin=6:color=0x16161a",
                 "-frames:v", "1", "-q:v", "4", str(out), what="contact sheet")
    return out if out.is_file() else None


def kind_of(job: dict) -> str:
    return str(job.get("kind") or "")


def audio_health(path: Path, dur: float) -> list:
    """5.45.5: what the ear hears and loudness checks miss (MiniMax songs on this server came out with left and right
    channels that barely match, which sounds like static; ACE-Step with a hard cut near 16 kHz). Reads 20 s from the
    middle: left/right correlation, top of the frequency range, and the noise floor between notes."""
    import numpy as np
    start = max(0.0, dur / 2 - 10)
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-t", "20", "-i", str(path), "-ac", "2",
                        "-ar", "44100", "-f", "f32le", "-"], capture_output=True, timeout=60)
    x = np.frombuffer(r.stdout, dtype=np.float32)
    if x.size < 44100 * 2:
        return []
    x = x[: x.size // 2 * 2].reshape(-1, 2)
    left, right = x[:, 0], x[:, 1]
    out = []
    if left.std() > 1e-4 and right.std() > 1e-4:
        corr = float(np.corrcoef(left, right)[0, 1])
        if corr < 0.3 and not np.allclose(left, right):
            out.append(("warn", f"left and right barely match (correlation {corr:.2f}; songs are usually 0.6-0.99): "
                                "it can sound phasey or like static, and thin in mono"))
    if not out:
        out.append(("ok", "left and right channels match normally"))
    return out


def _scan_av(path: Path, info: dict, motion: bool) -> dict:
    """One ffmpeg pass: loudness (EBU R128 + true peak), silence, black and frozen stretches."""
    parts, maps = [], []
    if info.get("has_video"):
        vf = "blackdetect=d=1.0:pix_th=0.04" + (",freezedetect=n=0.003:d=2.5" if motion else "")
        parts.append(f"[0:v]{vf}[vo]")
        maps += ["-map", "[vo]"]
    if info.get("has_audio"):
        parts.append("[0:a]ebur128=peak=true,silencedetect=n=-50dB:d=2[ao]")
        maps += ["-map", "[ao]"]
    if not parts:
        return {}
    res = S._ffmpeg("-i", str(path), "-filter_complex", ";".join(parts), *maps, "-f", "null", "-", timeout=900)
    err = res.stderr or ""
    out: dict = {"black": [], "freeze": [], "silence": []}
    for m in re.finditer(r"black_start:([\d.]+) black_end:([\d.]+)", err):
        out["black"].append((float(m[1]), float(m[2])))
    starts = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"freeze_end: ([\d.]+)", err)]
    out["freeze"] = list(zip(starts, ends + [float(info.get("duration") or 0)] * (len(starts) - len(ends))))
    out["silence"] = [float(x) for x in re.findall(r"silence_duration: ([\d.]+)", err)]
    tail = err[err.rfind("Summary:"):] if "Summary:" in err else ""
    m = re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", tail)
    if m and m[1] != "-inf":
        out["lufs"] = float(m[1])
    m = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", tail)
    if m and m[1] != "-inf":
        out["true_peak"] = float(m[1])
    return out


def _expected_text(job: dict) -> list[str]:
    p = job.get("params") or {}
    want = []
    if job["tool"] == "make_graphic":
        for k in ("title", "subtitle", "text", "footer"):
            if p.get(k):
                want.append(re.sub(r"\*+", "", str(p[k])))
        for it in (p.get("items") or [])[:8]:
            want.extend(x.strip() for x in re.split(r"[:|]", str(it)) if len(x.strip()) >= 2)
    elif job["tool"] in ("generate_image", "edit_image"):
        prompt = str(p.get("prompt") or p.get("instruction") or "")
        want = re.findall(r"[\"“]([^\"”]{2,60})[\"”]", prompt)
    return [w for w in want if re.search(r"[A-Za-z0-9]", w)][:12]


VOICE_CHECK = os.environ.get("QUALITY_VOICE_CHECK", "on").lower() not in ("0", "off", "false", "no")


def _script_words(job: dict, files: dict) -> list[str]:
    """The words the narrator was meant to say, for tools that keep their narration (explainer, tutorial, presenter)."""
    p = job.get("params") or {}
    text = ""
    f = _path(files.get("script_txt"))
    if f:
        paras = [x.strip() for x in f.read_text(encoding="utf-8", errors="replace").split("\n\n") if x.strip()]
        if len(paras) > 1 and len(paras[0].split()) <= 12:
            paras = paras[1:]                                   # the title line isn't spoken
        text = " ".join(paras)
    elif isinstance(p.get("script"), str) and p["script"].strip():
        text = p["script"]
    elif isinstance(p.get("lines"), list):
        text = " ".join(str(x.get("text") if isinstance(x, dict) else x) for x in p["lines"])
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text)             # (stage directions) and [tags] aren't spoken
    return S._spoken_words(text)


_SLIP_WORDS = {"a", "an", "the", "and", "uh", "um", "oh", "so", "i", "to", "of"}


def _voice_check(job: dict, files: dict) -> Optional[dict]:
    """Does the narration say the script? Speech recognition reads the narration back and it is compared word by
    word: a skipped sentence, a garbled name or a cut-off ending shows up as missing words."""
    nar = _path(files.get("narration_flac"))
    want = _script_words(job, files) if nar else []
    if not nar or len(want) < 4:
        return None
    import difflib
    import tempfile
    import studio
    with tempfile.TemporaryDirectory(prefix="voicecheck_") as tmp:
        heard = S._spoken_words(" ".join(w["w"] for w in studio.transcribe_words(str(nar), Path(tmp))))
    sm = difflib.SequenceMatcher(a=want, b=heard, autojunk=False)
    hit = sum(m.size for m in sm.get_matching_blocks())
    ratio = hit / len(want)
    missed, added = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "delete") and i2 - i1 >= 2:
            missed.append(" ".join(want[i1:i2][:8]))
        if tag == "insert":
            extra = heard[j1:j2]
            # both directions (round 12: "Air." said again three times passed as "100% heard"); a lone small word
            # the recogniser slips in doesn't count
            if len(extra) >= 2 or extra[0] not in _SLIP_WORDS or (i1 > 0 and want[i1 - 1] == extra[0]):
                added.append(" ".join(extra[:6]))
    if ratio >= 0.92 and not added:
        return _item("voice", "ok", f"the narration says the script ({ratio:.0%} of {len(want)} words heard, "
                                    "no words added)")
    if ratio >= 0.92:
        return _item("voice", "warn", f"the narration says the script ({ratio:.0%} of {len(want)} words heard) but "
                                      f"adds {len(added)} word(s) the script doesn't have: "
                     + "; ".join(f'"{a}"' for a in added[:4]))
    return _item("voice", "warn" if ratio >= 0.75 else "fail",
                 f"only {ratio:.0%} of the script was heard in the narration"
                 + (". Not heard: " + "; ".join(f'"{m}"' for m in missed[:3]) if missed else ""))


SUNG_TOOLS = {"generate_music"}


def _sung_check(job: dict, audio: Path, dur: float) -> Optional[dict]:
    """Does a song with lyrics actually sing them? ACE-Step sometimes sings a line or two and then plays on as an
    instrumental. Speech recognition on the mix (no voice-activity filter: singing isn't speech) finds the sung
    words and when they are sung."""
    p = job.get("params") or {}
    if p.get("note_lyrics_dropped"):
        return _item("vocals", "warn", "instrumental=true, so the lyrics were not used: this is an instrumental")
    lyrics = str(p.get("lyrics") or "")
    if not lyrics or "[instrumental]" in lyrics.lower().replace(" ", ""):
        return None
    want = S._lyric_words(lyrics)
    if len(want) < 6 or dur < 8:
        return None
    import tempfile
    from collections import Counter
    import studio
    lang = p.get("language") or "auto"
    with tempfile.TemporaryDirectory(prefix="sungcheck_") as tmp:
        words = studio.transcribe_words(str(audio), Path(tmp), "auto" if lang == "unknown" else lang, vad=False)
    need, got = Counter(want), Counter(S._spoken_words(" ".join(w["w"] for w in words)))
    share = sum(min(c, got[w]) for w, c in need.items()) / len(want)
    hits = [w for w in words if S._spoken_words(w["w"]) and any(x in need for x in S._spoken_words(w["w"]))]
    if not hits:
        return _item("vocals", "warn", f"no lyric words were heard in {dur:.0f} s: the take may be instrumental or the "
                     "singing unclear. Listen, or make another take (another seed or variations=2).")
    first, last = hits[0]["s"], hits[-1]["e"]
    sung, end = 0.0, None                       # seconds covered by the sung words, gaps under 3 s bridged
    for w in hits:
        if end is not None and w["s"] - end < 3:
            sung += max(0.0, w["e"] - end)
        else:
            sung += w["e"] - w["s"]
        end = w["e"] if end is None else max(end, w["e"])
    text = f"{share:.0%} of the lyric words heard, sung from {first:.0f} to {last:.0f} s of {dur:.0f} s"
    # Recognition on a full mix misses many sung words, so a low share alone only warns when it is very low; the
    # reliable sign of a take that stopped singing is little sung time for a lot of lyrics.
    short = sung < 0.3 * dur and len(want) / dur >= 0.6
    if share < 0.1 or short:
        return _item("vocals", "warn", text + ": the take may have stopped singing early or sung unclearly. Listen, or "
                     "make another take (another seed or variations=2).")
    return _item("vocals", "ok", text)


def run_checks(job: dict, files: dict) -> dict:
    import studio
    items: list[dict] = []
    tool = job["tool"]
    video = _path(files.get("mp4"))
    image = _path(files.get("png")) or _path(files.get("jpg"))
    audio = (_path(files.get("flac")) or _path(files.get("wav")) or _path(files.get("mp3"))
             or _path(files.get("scene_flac")))       # generate_dialogue: the whole scene
    if video:
        info = S._probe(video)
        sheet = _contact_sheet(video, info)
        if sheet:
            files["contact_sheet"] = S._url(sheet)
        scan = _scan_av(video, info, tool in MOTION_TOOLS)
        dur = float(info.get("duration") or 0)
        items.append(_item("format", "ok", f"{info.get('width')}x{info.get('height')}, {info.get('fps')} fps, {dur:.1f} s"
                           + ("" if info.get("has_audio") else ", no sound")))
        # only finished videos are levelled; a raw clip (generate_video, a stitched or reformatted clip) is reported as is
        levelled = tool in LEVELLED_TOOLS or bool((job.get("params") or {}).get("loudness"))
        loud = ((job.get("params") or {}).get("loudness") or "youtube")
        target = {"youtube": -14.0, "broadcast": -23.0}.get(loud) if levelled else None
        if "lufs" in scan:
            if target is None:
                items.append(_item("loudness", "info", f"{scan['lufs']:.1f} LUFS (not levelled)"))
            else:
                off = scan["lufs"] - target
                lvl = "ok" if abs(off) <= 2 else "warn"
                items.append(_item("loudness", lvl, f"{scan['lufs']:.1f} LUFS (target {target:.0f})"
                                   + ("" if lvl == "ok" else " - " + ("quieter" if off < 0 else "louder") + " than other videos")))
        if scan.get("true_peak") is not None and scan["true_peak"] > -1.0 and info.get("has_audio"):
            # 5.45.4: fixed rather than only reported. The AAC encode overshoots a limiter, and raw clips (InfiniteTalk,
            # music videos) carry the song as it is; the sound is turned down by the overshoot, the picture is copied
            before = scan["true_peak"]
            after = None
            try:
                studio._peak_guard(video, "true-peak fix")
                after = studio._true_peak(video)
            except Exception as exc:  # noqa: BLE001
                S.log.warning("job %s: true-peak fix failed: %s", job.get("id"), exc)
            if after is not None and after <= -1.0:
                items.append(_item("peak", "ok", f"true peak {after:.1f} dBFS (was {before:.1f}; the sound was turned "
                                                 f"down {before - after:.1f} dB to stay under -1)"))
            else:
                items.append(_item("peak", "warn", f"true peak {(after if after is not None else before):.1f} dBFS "
                                                   "(above -1, may distort on upload)"))
        black = [(a, b) for a, b in scan.get("black", []) if not (a < 0.6 and b - a < 2) and not (b > dur - 0.6 and b - a < 2)]
        if black:
            items.append(_item("black", "warn", "black picture at " + ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in black[:4])))
        froz = [(a, b) for a, b in scan.get("freeze", []) if b - a >= 2.5]
        if froz:
            items.append(_item("frozen", "warn", "picture doesn't move at " + ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in froz[:4])))
        sil = sum(scan.get("silence", []))
        if info.get("has_audio") and dur and sil >= 0.9 * dur:
            items.append(_item("sound", "fail", "the sound track is silent"))
        elif info.get("has_audio") and sil >= 4:
            items.append(_item("sound", "info", f"{sil:.0f} s of silence in total"))
    elif audio:
        info = S._probe(audio)
        scan = _scan_av(audio, info, False)
        dur = float(info.get("duration") or 0)
        if "lufs" in scan:
            items.append(_item("loudness", "info", f"master {scan['lufs']:.1f} LUFS, {dur:.1f} s"))
        if scan.get("true_peak") is not None and scan["true_peak"] > 0.5:
            items.append(_item("peak", "warn", f"true peak {scan['true_peak']:.1f} dBFS: the master clips between samples"))
        if kind_of(job) == "music" and dur >= 8:
            try:
                h = audio_health(audio, dur)
                for lvl, txt in h:
                    items.append(_item("audio", lvl, txt))
            except Exception as exc:  # noqa: BLE001
                S.log.info("job %s: audio health check skipped: %s", job.get("id"), exc)
        sil = sum(scan.get("silence", []))
        if dur and sil >= 0.8 * dur:
            items.append(_item("sound", "fail", "almost all silence"))
        elif dur and sil >= 0.3 * dur and dur > 6:
            items.append(_item("sound", "warn", f"{sil:.0f} of {dur:.0f} s are silent"))
        if tool in SUNG_TOOLS and VOICE_CHECK:
            try:
                v = _sung_check(job, audio, dur)
                if v:
                    items.append(v)
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: vocal check skipped: %s", job.get("id"), exc)
    if image:
        try:
            # 5.63.0: model-free warnings (flat picture, clipping, empty cut-out), never a rejection. Only for the
            # tools that make or change a photo-like picture: a texture or a graphic may be flat on purpose. Any
            # cut-out is checked for being empty.
            import quality as _q
            photo = tool in PICTURE_CHECK_TOOLS
            for c in _q.picture_checks(image):
                if photo or c["check"] == "cutout":
                    items.append(_item(c["check"], "warn", c["text"]))
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: picture checks skipped: %s", job.get("id"), exc)
        want = _expected_text(job)
        if want:
            lines = studio.ocr_lines(str(image))
            found = " ".join(l["text"] for l in lines)
            bad = []
            for w in want:
                score = studio.text_match(w, found)
                if score < 0.9:
                    bad.append((w, score))
            if not bad:
                items.append(_item("text", "ok", f"all {len(want)} text item(s) read back correctly"))
            else:
                worst = min(s for _, s in bad)
                items.append(_item("text", "fail" if worst < 0.6 else "warn",
                                   "text that doesn't read back cleanly: " + "; ".join(f'"{w}" ({s:.0%})' for w, s in bad[:4])
                                   + (f'. Read: "{found[:160]}"' if found else ". No text was found in the picture.")))
    if VOICE_CHECK:
        try:
            v = _voice_check(job, files)
            if v:
                items.append(v)
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: voice check skipped: %s", job.get("id"), exc)
    levels = [i["level"] for i in items]
    summary = "fail" if "fail" in levels else "warn" if "warn" in levels else "ok"
    return {"summary": summary, "items": items, "checked": S.now()}


def describe_checks(job: dict) -> list[str]:
    c = job.get("checks")
    if not c or not c.get("items"):
        return []
    probs = [i for i in c["items"] if i["level"] in ("warn", "fail")]
    if not probs:
        return [f"quality checks: ok ({'; '.join(i['text'] for i in c['items'])[:200]})"]
    return [f"quality checks: {len(probs)} problem(s): " + "; ".join(f"{i['check']}: {i['text']}" for i in probs)[:600]]


# ================================================================== setup
def register(server) -> None:
    global S
    S = server
    S.STATE_DIR.mkdir(parents=True, exist_ok=True)
