"""review_playthrough (5.35.0): a recorded playthrough with the player's spoken commentary -> a bug and feedback report a
coding agent can act on without watching the video (transcript, timestamped issues, frames, clips, on-screen text,
a task list), plus a console page to review and correct it.

Stages, each saved in the job's work folder so a re-run (reuse_job, or the console's "re-analyse") skips what didn't
change: probe and pick the audio tracks (pt_ingest) -> transcribe the mic track (cached per audio + model + glossary)
-> group the speech into issues (pt_issues; the text model when one is set up, else marker words) -> frames, bursts,
clips and on-screen text per issue, scans for things nobody mentioned, the session map (pt_evidence) -> the report,
issues.json, tasks.md and bundle.zip (pt_report).

Everything runs on this server's CPU in a lane of its own (a 90-minute recording doesn't hold up captions or edits).
The only call that leaves the server is to the configured local text / vision model. Nothing is invented: no speech
means no issues, and the vision model's descriptions are labelled unverified."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import time
from pathlib import Path
from typing import Literal, Optional

S = None
log = logging.getLogger("media-mcp.playthrough")
WORKFLOW = "review_playthrough"
SCHEMA_VERSION = 1

DOC = """Turn a recorded playthrough (a game recording with the player's spoken commentary) into a bug and feedback
report a coding agent can act on without watching the video: transcript, timestamped issues (bug, expectation,
suggestion, note) with what was said, expected, observed and suggested, key frames, a frame burst and filmstrip around
each moment, a short clip with the commentary, on-screen text (OCR), things the commentary didn't mention (freezes,
black screens, hitches, error text, long loading), a session map, tasks.md and bundle.zip. A console page lets you
correct issues before handing the report on. Runs on the server's CPU in its own lane; everything stays on the
server (only the local text / vision model is called).
media: the recording (MKV or MP4, OBS is fine; separate mic and game audio tracks work best): a job_id, an upload:,
recordings:<path> for a file in the server's recordings folder (list_recordings; use this for files over the upload
limit), a /files/ link or a URL.
game, build: optional names for the report. notes: optional "mm:ss text" lines (one per line) merged as extra issues.
glossary: optional game words, one per line, "heard as -> correct" for fixes ("animal up rising -> Animal Uprising");
they guide the transcription and the issue finder. markers: optional words that start an issue (default: issue, bug,
wrong, broken, expected, should, shouldn't, recommend, suggestion, note, glitch, crash).
mic_track / game_track: audio track numbers (0 = first) when the file has several; by default the track with most
speech is the mic. audio_offset: seconds to shift the speech against the picture (OBS sync).
lookback_seconds (6), after_seconds (3): the window captured around each issue. clip_seconds (10). frames_per_issue (3).
max_burst_frames (1-60, default 30; 30 frames = 1.0 s at 30 fps, 0.5 s at 60 fps), burst_mode auto | every_frame
(fast animation) | even (spread over the window), slowmo (true: a 0.25x clip for every_frame bursts).
vision auto | on | off: describe key frames with the vision model (labelled unverified). read_text: OCR on frames.
whisper_model: small (default, about 0.4x the recording's length), medium (about 1x), large-v3 (about 2.5x).
reuse_job: a previous review_playthrough job_id: its transcript is reused and only the later steps run again."""


def _studio():
    import studio
    return studio


def _mods():
    import pt_evidence
    import pt_ingest
    import pt_issues
    import pt_report
    for m in (pt_ingest, pt_issues, pt_evidence, pt_report):
        if hasattr(m, "bind"):
            m.bind(S)
        elif hasattr(m, "S"):
            m.S = S
    return pt_ingest, pt_issues, pt_evidence, pt_report


def _clock(t: float) -> str:
    t = int(max(0, t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def _stage(work: Path, name: str, key: dict, make):
    """A cached stage: work/<name>.json holds {"key", "value"}; recomputed when the key changed."""
    f = work / f"stage_{name}.json"
    try:
        old = json.loads(f.read_text())
        if old.get("key") == key:
            return old["value"], True
    except Exception:  # noqa: BLE001
        pass
    val = make()
    f.write_text(json.dumps({"key": key, "value": val}, indent=1, default=str))
    return val, False


def _vision_fn(mode: str):
    """A callable(images, prompt) -> str for the vision model, or None."""
    if mode == "off":
        return None
    ok = str(S.vision_status() if hasattr(S, "vision_status") else "").startswith("ok")
    if not ok:
        return None
    import base64
    import io
    from PIL import Image

    def ask(images, prompt):
        content = []
        for p in list(images)[:4]:
            im = Image.open(p).convert("RGB")
            im.thumbnail((1024, 1024))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=88)
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
        content.append({"type": "text", "text": prompt})
        data = S._llm_json("You describe game screenshots for a bug report: what is on screen, plainly and briefly. "
                           "Say only what you can see; don't guess causes. Answer only with JSON: {\"description\": "
                           "\"...\"}", content, 400, 0.2)
        return str((data or {}).get("description") or "").strip()
    return ask


def _llm_fn():
    if not (hasattr(S, "_llm_ready") and S._llm_ready()):
        return None
    return lambda system, user, max_tokens=4000, temperature=0.2: S._llm_json(system, user, max_tokens, temperature)


def run_playthrough(client, jid: str) -> None:
    st = _studio()
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=S.now(), progress="reading the recording")
    ing, iss, evi, rep = _mods()
    src = Path(p["inputs"]["media"])
    base = f"{job['name']}_{jid[:8]}"
    out_dir = S._dest(job["library"], "playthrough") / base
    out_dir.mkdir(parents=True, exist_ok=True)
    # the work folder is kept (it is the cache for re-runs); a reused job lends its folder's cached stages
    work = S.STATE_DIR / "playthrough" / jid
    work.mkdir(parents=True, exist_ok=True)
    reuse = p.get("reuse_job")
    if reuse:
        old = S.STATE_DIR / "playthrough" / reuse
        for f in old.glob("*"):
            if f.is_file() and not (work / f.name).exists():
                shutil.copy2(f, work / f.name)
    mode_notes: list = []

    def cancelled():
        if st._cancelled(jid):
            raise S.JobCancelled()

    fid = {"path": str(src), "size": src.stat().st_size, "mtime": int(src.stat().st_mtime)}
    # 1. probe and tracks
    info, _ = _stage(work, "probe", fid, lambda: ing.probe(str(src)))
    if not info.get("audio"):
        raise ValueError("the recording has no audio track, so there is no commentary to read")
    tracks, _ = _stage(work, "tracks", {**fid, "mic": p.get("mic_track"), "game": p.get("game_track")},
                       lambda: ing.pick_tracks(str(src), info, p.get("mic_track"), p.get("game_track"), work))
    mode_notes.append(tracks.get("how") or "")
    v = info.get("video") or {}
    if v:
        mode_notes.append(f"video: {v.get('w')}x{v.get('h')}, {float(v.get('fps') or 0):.2f} fps"
                          + (" (variable frame rate)" if v.get("vfr") else "")
                          + (f"; the file's tail is damaged (crash-safe MKV), read up to {_clock(info['duration'])}"
                             if info.get("damaged_tail") else ""))
    cancelled()
    # 2. transcribe
    glossary = ing.parse_glossary(p.get("glossary") or "")
    model = p.get("whisper_model") or None
    S._update(jid, progress=f"transcribing the commentary (track {tracks['mic']}, "
                            f"about {int(ing.whisper_cost(model, info['duration']) / 60) + 1} min)")
    wav = ing.extract_audio(str(src), tracks["mic"], work, float(p.get("audio_offset") or 0.0))
    cancelled()
    words = ing.transcribe(wav, work, p.get("language") or "auto", model, glossary,
                           lambda f: S._update(jid, progress=(f"transcribing the commentary: {int(f * 100)}%"
                                                              if isinstance(f, (int, float)) else
                                                              f"transcribing the commentary: {f}")))
    words = ing.apply_glossary(words, glossary)
    cancelled()
    # 3. issues
    S._update(jid, progress="finding the issues in the commentary")
    utts = iss.utterances(words)
    notes_items = iss.parse_notes(p.get("notes") or "")
    markers = [m.strip() for m in re.split(r"[,\n]", p.get("markers") or "") if m.strip()] or None
    issues, how = iss.find_issues(utts, markers=markers, llm=_llm_fn(), mixed_audio=bool(tracks.get("mixed")),
                                  glossary_terms=glossary.get("terms") or (), notes_items=notes_items)
    mode_notes.append(how)
    low = iss.low_confidence_stretches(words) if hasattr(iss, "low_confidence_stretches") else []
    if not words:
        mode_notes.append("no speech found in the commentary track: no spoken issues (only the automatic scans below)")
    cancelled()
    # 4. evidence
    ocr = st.ocr_lines if p.get("read_text", True) else None
    vision = _vision_fn(p.get("vision") or "auto")
    if (p.get("vision") or "auto") != "off" and vision is None:
        mode_notes.append("no vision model available: frames are described by their on-screen text only")
    S._update(jid, progress="scanning the whole recording (black and frozen stretches, cuts, hitches, sound, text)")
    scan, _ = _stage(work, "scan", {**fid, "game": tracks.get("game"), "ocr": bool(ocr)},
                     lambda: evi.scan_file(str(src), info, work, {"game_track": tracks.get("game"), "ocr": ocr,
                                                                  "scan_text_every": 5}))
    bad = [tuple(r) for r in (scan.get("black") or []) + (scan.get("freeze") or [])]
    cancelled()
    opts = {k: p.get(k) for k in ("lookback_seconds", "after_seconds", "clip_seconds", "frames_per_issue",
                                  "max_burst_frames", "burst_mode", "slowmo", "read_text")}
    opts.update(game_track=tracks.get("game"), ocr=ocr, vision=vision, bad_ranges=bad, key_frames_full_size=True)
    live = [i for i in issues if not i.get("retracted")]
    for k, it in enumerate(live, start=1):
        cancelled()
        S._update(jid, progress=f"frames and clips: issue {k} of {len(live)} ({it['id']} at {_clock(it['start'])})")
        try:
            it["evidence"] = evi.capture(str(src), info, it, out_dir, opts)
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: evidence for %s failed: %s", jid, it["id"], exc)
            it["evidence"] = {"notes": [f"frames and clip could not be made ({type(exc).__name__}: {str(exc)[:120]})"]}
    S._update(jid, progress="listing what the commentary didn't mention (freezes, hitches, error text, long loading)")
    spoken = [(i["start"], i["end"]) for i in live]
    try:
        auto = evi.auto_findings(str(src), info, work, spoken, {**opts, "scan": scan, "out_dir": out_dir})
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: automatic scans failed: %s", jid, exc)
        auto = []
        mode_notes.append(f"the automatic scans failed ({type(exc).__name__}); spoken issues are complete")
    try:
        segments = evi.timeline(info, scan.get("cuts"), scan.get("black"), words, scan.get("ocr"))
        for it in issues:
            it["segment"] = evi.assign(it, segments)
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: session map failed: %s", jid, exc)
        segments = []
    cancelled()
    # 5. outputs
    S._update(jid, progress="writing the report")
    meta = {"game": p.get("game"), "build": p.get("build"), "media": src.name, "job_id": jid,
            "duration": info.get("duration"), "video": v, "tracks": tracks, "audio_offset": p.get("audio_offset"),
            "whisper_model": model or st.CAPTION_MODEL, "media_gen_version": S.SERVER_VERSION,
            "settings": {k: p.get(k) for k in opts if k not in ("ocr", "vision", "bad_ranges")},
            "notes": p.get("notes") or "", "mode_notes": [n for n in mode_notes if n],
            "schema_version": SCHEMA_VERSION, "low_confidence": low}
    rel = rep.write_outputs(out_dir, meta, issues, auto, segments, words)
    files = {}
    for key, name in rel.items():
        fp = out_dir / name
        if fp.is_file():
            files[key] = S._url(fp)
    notes = rep.summary_notes(meta, issues, auto, (), files)
    main = out_dir / rel.get("report_md", "playthrough_report.md")
    st._done(jid, job, files, main, notes=notes, playthrough={"issues": len(live), "auto": len(auto),
                                                              "dir": str(out_dir)})


def register(server) -> None:
    global S
    S = server
    S.LONG_WORKFLOWS.add(WORKFLOW)
    S.LOCAL_RUNNERS[WORKFLOW] = run_playthrough
    mcp = S.mcp

    @mcp.tool(description=DOC + "\n" + S.LIBRARY_NOTE + "\nproject, name: optional.")
    def review_playthrough(media: str, library: str, game: Optional[str] = None, build: Optional[str] = None,
                           notes: Optional[str] = None, glossary: Optional[str] = None, markers: Optional[str] = None,
                           language: str = "auto", mic_track: Optional[int] = None, game_track: Optional[int] = None,
                           audio_offset: float = 0.0, lookback_seconds: float = 6, after_seconds: float = 3,
                           clip_seconds: float = 10, frames_per_issue: int = 3, max_burst_frames: int = 30,
                           burst_mode: Literal["auto", "every_frame", "even"] = "auto", slowmo: bool = True,
                           vision: Literal["auto", "on", "off"] = "auto", read_text: bool = True,
                           whisper_model: Optional[Literal["small", "medium", "large-v3"]] = None,
                           reuse_job: Optional[str] = None, project: Optional[str] = None,
                           name: Optional[str] = None) -> str:
        st = _studio()
        ing = _mods()[0]
        if reuse_job:
            old = S._get(str(reuse_job).strip()[:12])
            if not old or old.get("tool") != WORKFLOW:
                raise ValueError("reuse_job: not a review_playthrough job id")
            if not media or media == old["params"].get("media_ref"):
                media = old["params"].get("media_ref") or old["params"]["inputs"]["media"]
        if reuse_job and Path(str(old["params"]["inputs"]["media"])).is_file() and \
                media == (old["params"].get("media_ref") or old["params"]["inputs"]["media"]):
            path = old["params"]["inputs"]["media"]       # the same recording: not fetched or resolved again
        else:
            path, _kind = st._media_any(media, "media", kinds=("video", "audio"))
        info = ing.probe(path)
        if not info.get("audio"):
            raise ValueError("media: that recording has no audio track, so there is no commentary to read")
        n_audio = len(info["audio"])
        for label, t in (("mic_track", mic_track), ("game_track", game_track)):
            if t is not None and not 0 <= int(t) < n_audio:
                raise ValueError(f"{label}: the file has {n_audio} audio track(s), numbered 0 to {n_audio - 1}")
        lang = (language or "auto").strip().lower()
        if lang != "auto" and not re.fullmatch(r"[a-z]{2,3}", lang):
            raise ValueError('language must be "auto" or a code like "en"')
        params = {"inputs": {"media": path}, "media_ref": media, "game": game, "build": build, "notes": notes, "glossary": glossary,
                  "markers": markers, "language": lang, "mic_track": mic_track, "game_track": game_track,
                  "audio_offset": float(S._check_range("audio_offset", audio_offset, -30, 30)),
                  "lookback_seconds": float(S._check_range("lookback_seconds", lookback_seconds, 0, 60)),
                  "after_seconds": float(S._check_range("after_seconds", after_seconds, 0, 30)),
                  "clip_seconds": float(S._check_range("clip_seconds", clip_seconds, 2, 60)),
                  "frames_per_issue": int(S._check_range("frames_per_issue", frames_per_issue, 1, 8)),
                  "max_burst_frames": int(S._check_range("max_burst_frames", max_burst_frames, 1, 60)),
                  "burst_mode": burst_mode, "slowmo": bool(slowmo), "vision": vision, "read_text": bool(read_text),
                  "whisper_model": whisper_model, "reuse_job": (str(reuse_job).strip()[:12] if reuse_job else None),
                  "seed": 0}
        dur = float(info.get("duration") or 0)
        cached = bool(reuse_job)
        secs = (0 if cached else ing.whisper_cost(whisper_model, dur)) + dur * 0.08 + 60
        tracks = ", ".join(f"{a['n']}: {a.get('title') or a.get('codec')} ({a.get('channels')} ch)" for a in info["audio"])
        res = S.submit(tool=WORKFLOW, workflow=WORKFLOW, kind="report", library=S._check_library(library),
                       name=S.slug(name or Path(path).stem + "_review", "playthrough"), params=params,
                       model_label=f"faster-whisper {whisper_model or st.CAPTION_MODEL} + issue finder + ffmpeg/OpenCV",
                       eta=f"about {max(2, int(secs / 60))} minutes on the CPU")
        return (res + f"\nRecording: {_clock(dur)}, audio tracks {tracks}"
                + ("; the transcript of the earlier job is reused" if cached else "")
                + ". It runs in its own CPU lane, beside the other jobs.")

    @mcp.tool(description="List the recordings in the media server's recordings folder (long files used in place, "
                          "without uploading): their recordings:<path> references for review_playthrough, sizes and "
                          "dates. query: optional words to filter by name.")
    def list_recordings(query: str = "", limit: int = 30) -> str:
        if S.RECORDINGS_DIR is None:
            return ("No recordings folder is set up on the media server (RECORDINGS_DIR). Upload the recording, or ask "
                    "the server's owner to mount one.")
        rows = S.list_recordings(500)
        q = [w for w in re.findall(r"\w+", (query or "").lower())]
        if q:
            rows = [r for r in rows if all(w in r["ref"].lower() for w in q)]
        if not rows:
            return "No recordings found" + (" matching that." if q else " in the recordings folder.")
        from datetime import datetime
        out = [f"{r['ref']}  {r['bytes'] / 1e9:.2f} GB  {datetime.fromtimestamp(r['mtime']).strftime('%Y-%m-%d %H:%M')}"
               for r in rows[:max(1, min(int(limit), 200))]]
        return "\n".join(out)
