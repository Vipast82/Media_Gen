"""Outputs of review_playthrough: the report, issues.json, tasks.md, the session timeline, the transcript files and
bundle.zip, written into one folder so the relative links keep working once the bundle is unzipped into a repo.

The report is written for a coding agent that may not see pictures: every image has its on-screen text (OCR) and the
vision model's description next to it in plain text, and the three kinds of evidence stay apart - what the player
said (transcript), what the screen showed (OCR, fairly reliable) and what the vision model thinks it sees ("model
description, unverified").

write_outputs(out_dir, meta, issues, auto, segments, transcript) -> {file key: relative name}
summary_notes(meta, issues, auto, mode_notes, files_urls) -> [str]   (the job notes media_check_job shows)
load(out_dir) -> the issues.json content
save_edits(out_dir, edits) -> {file key: relative name}   (the review page: edit, delete, merge, split, accept)
"""
from __future__ import annotations

import copy
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = 1
SEVERITIES = ("blocker", "major", "minor", "nit")
TYPES = ("bug", "expectation", "suggestion", "note")
# issues.json keys, in this order, in every version (new keys go at the end)
ISSUE_KEYS = ("id", "type", "severity", "severity_source", "title", "start", "end", "start_mmss", "end_mmss", "said",
              "raw", "expected", "observed", "suggestion", "area", "area_source", "detected_by", "confidence",
              "repeats", "retracted", "unattributed", "context_before", "low_confidence", "segment", "evidence")
EDITABLE = ("type", "severity", "title", "said", "expected", "observed", "suggestion", "area", "retracted")
FILES = {"report_md": "playthrough_report.md", "issues_json": "issues.json", "tasks_md": "tasks.md",
         "timeline_md": "session_timeline.md", "transcript_txt": "transcript.txt", "transcript_srt": "transcript.srt",
         "transcript_vtt": "transcript.vtt", "words_json": "words.json", "bundle_zip": "bundle.zip"}
NOTE_MAX = 480
NOTES_MAX = 28


def mmss(t) -> str:
    """12.4 -> "0:12", 3725 -> "1:02:05"."""
    try:
        t = max(0.0, float(t))
    except (TypeError, ValueError):
        return ""
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _ms(t) -> str:
    """12.433 -> "0:12.4" (frame times)."""
    try:
        t = float(t)
    except (TypeError, ValueError):
        return ""
    return f"{mmss(t)}.{int((t % 1) * 10)}"


def _sev(i: dict) -> int:
    return SEVERITIES.index(i.get("severity")) if i.get("severity") in SEVERITIES else len(SEVERITIES)


def rank(issues: list) -> list:
    """Most severe first, then by time."""
    return sorted(issues, key=lambda i: (_sev(i), float(i.get("start") or 0)))


def _cell(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).replace("|", "\\|").strip()


def _norm_issue(i: dict) -> dict:
    """An issue with every stable key, in order (missing ones filled with empties)."""
    out = {}
    for k in ISSUE_KEYS:
        v = i.get(k)
        if v is None:
            v = {"repeats": [], "low_confidence": [], "evidence": {}, "retracted": False, "unattributed": False,
                 "confidence": None, "segment": None, "start": 0.0, "end": 0.0}.get(k, "")
        out[k] = v
    out["start_mmss"] = mmss(out["start"])
    out["end_mmss"] = mmss(out["end"])
    for k, v in i.items():                       # keys a later stage added (kind, accepted, merged_from, ...)
        if k not in out:
            out[k] = v
    return out


def _title(i: dict) -> str:
    t = (i.get("title") or "").strip()
    if t:
        return t
    s = re.sub(r"\s+", " ", i.get("said") or i.get("observed") or i.get("kind") or "").strip()
    return (s[:70] + "…") if len(s) > 72 else s


def visible(issues: list) -> list:
    return [i for i in issues if not i.get("retracted")]


# ------------------------------------------------------------------ transcript files

def _cues(words: list, gap: float = 0.8, max_words: int = 12, max_len: float = 6.0) -> list:
    cues, cur = [], []
    for w in words or []:
        if cur and (float(w["s"]) - float(cur[-1]["e"]) > gap or len(cur) >= max_words
                    or float(w["e"]) - float(cur[0]["s"]) > max_len):
            cues.append(cur)
            cur = []
        cur.append(w)
    if cur:
        cues.append(cur)
    return [{"s": float(c[0]["s"]), "e": float(c[-1]["e"]), "text": " ".join(str(x["w"]).strip() for x in c).strip()}
            for c in cues]


def _stamp(t: float, sep: str) -> str:
    t = max(0.0, float(t))
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{int(round((t % 1) * 1000)) % 1000:03d}"


def write_transcript(out: Path, words: list) -> dict:
    cues = _cues(words)
    (out / FILES["transcript_txt"]).write_text("".join(f"[{mmss(c['s'])}] {c['text']}\n" for c in cues) or "(no speech)\n")
    (out / FILES["transcript_srt"]).write_text("".join(
        f"{n}\n{_stamp(c['s'], ',')} --> {_stamp(c['e'], ',')}\n{c['text']}\n\n" for n, c in enumerate(cues, 1)))
    (out / FILES["transcript_vtt"]).write_text("WEBVTT\n\n" + "".join(
        f"{_stamp(c['s'], '.')} --> {_stamp(c['e'], '.')}\n{c['text']}\n\n" for c in cues))
    (out / FILES["words_json"]).write_text(json.dumps(words or [], indent=0))
    return {k: FILES[k] for k in ("transcript_txt", "transcript_srt", "transcript_vtt", "words_json")}


# ------------------------------------------------------------------ the report

def _header(meta: dict, issues: list, auto: list, reviewed: bool, reviewed_at: Optional[str]) -> list:
    v = visible(issues)
    game = " ".join(x for x in (meta.get("game"), meta.get("build") and f"build {meta['build']}") if x)
    L = [f"# Playthrough review{': ' + game if game else ''}", ""]
    L.append(f"- Status: **reviewed by the user** ({reviewed_at})" if reviewed else
             "- Status: automatic review, **not checked by the user yet** (speech recognition can mis-hear game "
             "words, and some issues may be wrong)")
    if meta.get("media"):
        L.append(f"- Recording: {meta['media']}" + (f", {mmss(meta['duration'])} long" if meta.get("duration") else ""))
    vid = meta.get("video") or {}
    if vid:
        L.append(f"- Video: {vid.get('w')}x{vid.get('h')}, {vid.get('fps')} fps"
                 + (", variable frame rate" if vid.get("vfr") else ""))
    if meta.get("tracks_note"):
        L.append(f"- Audio: {meta['tracks_note']}")
    if meta.get("mixed_audio"):
        L.append("- **Only one mixed audio track**: game dialogue and NPC voices may be transcribed as if the player "
                 "said them; only speech near a marker word was treated as an issue, the rest is marked unattributed.")
    if meta.get("notes"):
        pn = meta["notes"]
        n_pn = len([x for x in pn.splitlines() if x.strip()]) if isinstance(pn, str) else len(pn)
        L.append(f"- Player's timestamped notes: {n_pn} line{'s' if n_pn != 1 else ''} (added as issues found by notes)")
    for n in meta.get("mode_notes") or []:
        L.append(f"- {n}")
    L.append(f"- Made by Media_Gen {meta.get('media_gen_version') or '?'}"
             + (f", job {meta['job_id']}" if meta.get("job_id") else ""))
    L.append(f"- {len(v)} issue(s) from the commentary, {len(auto)} not mentioned in it (listed separately)")
    return L + [""]


def _timeline_lines(segments: list) -> list:
    if not segments:
        return ["No session map (no scene changes or loading stretches were found).", ""]
    L = ["Segments are a guess from scene changes, loading screens and the area names said or shown.", "",
         "| Segment | Start | End | Label | Area |", "|---|---|---|---|---|"]
    for s in segments:
        L.append(f"| {_cell(s.get('id'))} | {mmss(s.get('start'))} | {mmss(s.get('end'))} | {_cell(s.get('label'))} "
                 f"| {_cell(s.get('area'))} |")
    return L + [""]


def _summary_table(issues: list) -> list:
    L = ["| ID | Type | Severity | Time | Title | Area |", "|---|---|---|---|---|---|"]
    for i in rank(visible(issues)):
        area = _cell(i.get("area")) + (" (guess)" if i.get("area") and i.get("area_source") == "guess" else "")
        L.append(f"| {i['id']} | {_cell(i.get('type'))} | {_cell(i.get('severity'))}"
                 f"{'*' if i.get('severity_source') in (None, '', 'guessed') else ''} | {mmss(i.get('start'))} | "
                 f"{_cell(_title(i))} | {area} |")
    L.append("")
    L.append("\\* severity guessed (not said by the player)")
    return L + [""]


def _evidence_lines(i: dict) -> list:
    ev = i.get("evidence") or {}
    L = []
    st = ev.get("screen_text") or []
    if st:
        L.append("**On-screen text (OCR, verbatim):**")
        L.append("")
        L.append("```")
        L += [f"[{_ms(x.get('t'))}] {x.get('text')}" for x in st if str(x.get("text") or "").strip()]
        L.append("```")
        L.append("")
    if ev.get("scene_description"):
        L.append(f"**Model description, unverified:** {ev['scene_description']}")
        L.append("")
    frames = ev.get("frames") or []
    for n, f in enumerate(frames, 1):
        alt = f"{i['id']} frame {n} at {_ms(f.get('t'))}"
        L.append(f"![{alt}]({f.get('path')})")
        txt = [x.get("text") for x in st if abs(float(x.get("t") or -99) - float(f.get("t") or 0)) < 0.05]
        L.append(f"Frame {n}: {_ms(f.get('t'))}" + (f" ({f['why']})" if f.get("why") else "")
                 + (f"; on screen: \"{' / '.join(t for t in txt if t)}\"" if any(txt) else ""))
        L.append("")
    for key, label in (("filmstrip", "Filmstrip (frames across the window, each labelled with its time)"),
                       ("diffstrip", "Frame-to-frame differences (flicker, snapping)")):
        if ev.get(key):
            L.append(f"{label}: ![{i['id']} {key}]({ev[key]})")
            L.append("")
    b = ev.get("burst") or {}
    if b.get("frames"):
        dups = sum(1 for f in b["frames"] if f.get("dup"))
        L.append(f"Burst: {len(b['frames'])} frames in `{b.get('dir')}` ({b.get('mode')}, "
                 f"{_ms((b.get('window') or [0, 0])[0])}-{_ms((b.get('window') or [0, 0])[1])})"
                 + (f"; {b['note']}" if b.get("note") else "") + (f"; {dups} repeated frame(s)" if dups else ""))
        L.append("")
    clips = [f"[clip with commentary]({ev['clip']})"] if ev.get("clip") else []
    if ev.get("slowmo"):
        clips.append(f"[slow motion]({ev['slowmo']})")
    if clips:
        L.append("Video: " + ", ".join(clips))
        L.append("")
    motion = []
    if ev.get("motion_peak") is not None:
        motion.append(f"strongest motion at {_ms(ev['motion_peak'])}")
    if ev.get("onsets"):
        motion.append("motion starts at " + ", ".join(_ms(t) for t in ev["onsets"][:5]))
    if ev.get("duplicate_frame_ratio"):
        motion.append(f"{float(ev['duplicate_frame_ratio']):.0%} repeated frames (stutter or dropped frames)")
    if ev.get("gaps"):
        motion.append("timestamp gaps: " + ", ".join(f"{_ms(g[0])} (+{float(g[1]) * 1000:.0f} ms)" for g in ev["gaps"][:5]))
    if motion:
        L.append("Motion: " + "; ".join(motion))
        L.append("")
    if ev.get("audio_series"):
        ser = ev["audio_series"]
        L.append("Game audio loudness (LUFS): " + ", ".join(f"{_ms(x.get('t'))} {x.get('lufs')}" for x in ser[:16])
                 + (" … " if len(ser) > 16 else "") + ("; **silent**" if ev.get("audio_silent") else ""))
        L.append("")
    for n in ev.get("notes") or []:
        L.append(f"- {n}")
    if ev.get("notes"):
        L.append("")
    return L


def _issue_lines(i: dict) -> list:
    L = [f"### {i['id']} · {i.get('type')} · {i.get('severity')} · {mmss(i.get('start'))}-{mmss(i.get('end'))}: "
         f"{_title(i)}", ""]
    if i.get("said"):
        L.append(f"- **Said:** \"{i['said']}\"")
    for k, lab in (("expected", "Expected"), ("observed", "Observed"), ("suggestion", "Suggestion")):
        if i.get(k):
            L.append(f"- **{lab}:** {i[k]}")
    if i.get("area"):
        L.append(f"- **Area:** {i['area']}" + (f" ({i.get('area_source')})" if i.get("area_source") else ""))
    L.append(f"- Severity {i.get('severity')} ({ {'spoken': 'said by the player', 'user': 'set by the user'}.get(i.get('severity_source'), 'guessed')})"
             f"; found by {i.get('detected_by') or 'spoken'}"
             + (f"; confidence {float(i['confidence']):.2f}" if i.get("confidence") not in (None, "") else "")
             + (f"; segment {i['segment']}" if i.get("segment") else ""))
    if i.get("repeats"):
        L.append(f"- Said again at {', '.join(mmss(t) for t in i['repeats'])} ({len(i['repeats']) + 1} times in all)")
    if i.get("merged_from"):
        L.append(f"- Merged from {', '.join(i['merged_from'])}")
    if i.get("unattributed"):
        L.append("- Unattributed: the only audio track is mixed, so this may be game dialogue")
    for t in i.get("low_confidence") or []:
        L.append(f"- Check the audio at {t} (the transcript is unsure there)")
    L.append("")
    L += _evidence_lines(i)
    if i.get("context_before"):
        L.append("Said before it (for how to get there):")
        L.append("")
        L.append("> " + re.sub(r"\s+", " ", i["context_before"]).strip())
        L.append("")
    return L


def _auto_lines(auto: list) -> list:
    if not auto:
        return []
    L = ["## Not mentioned in the commentary", "",
         "Found by scanning the recording, not said by the player. They are not in the task list until accepted on "
         "the review page.", "", "| ID | Kind | Time | What | Evidence |", "|---|---|---|---|---|"]
    for a in auto:
        fr = ((a.get("evidence") or {}).get("frames") or [{}])[0]
        L.append(f"| {a['id']} | {_cell(a.get('kind'))} | {mmss(a.get('start'))}-{mmss(a.get('end'))} | "
                 f"{_cell(_title(a))} | {_cell(fr.get('path'))} |")
    L.append("")
    for a in auto:
        st = (a.get("evidence") or {}).get("screen_text") or []
        fr = (a.get("evidence") or {}).get("frames") or []
        if st or fr:
            L.append(f"**{a['id']}** ({a.get('kind')}, {mmss(a.get('start'))}):" +
                     (f" on screen \"{' / '.join(str(x.get('text')) for x in st)}\"" if st else ""))
            for f in fr[:1]:
                L.append(f"![{a['id']} at {_ms(f.get('t'))}]({f.get('path')})")
            L.append("")
    return L


def render_report(meta: dict, issues: list, auto: list, segments: list, reviewed: bool = False,
                  reviewed_at: Optional[str] = None) -> str:
    L = _header(meta, issues, auto, reviewed, reviewed_at)
    L += ["## Session timeline", ""] + _timeline_lines(segments)
    L += ["## Summary", ""] + _summary_table(issues)
    L += ["## Issues", ""]
    for i in rank(visible(issues)):
        L += _issue_lines(i)
    if not visible(issues):
        L += ["No issues were found in the commentary.", ""]
    L += _auto_lines(auto)
    low = sorted({t for i in visible(issues) for t in (i.get("low_confidence") or [])} |
                 set(meta.get("low_confidence") or []), key=lambda s: [int(x) for x in s.split(":")])
    if low:
        L += ["## Check the audio", "", "The transcript is unsure at: " + ", ".join(low), ""]
    ret = [i for i in issues if i.get("retracted")]
    if ret:
        L += [f"{len(ret)} issue(s) were taken back by the player (\"scratch that\") and are left out "
              f"({', '.join(i['id'] for i in ret)}; kept in issues.json).", ""]
    return "\n".join(L).rstrip() + "\n"


def render_timeline(segments: list, issues: list) -> str:
    L = ["# Session timeline", ""] + _timeline_lines(segments)
    for s in segments or []:
        ids = [i["id"] for i in rank(visible(issues)) if i.get("segment") == s.get("id")]
        if ids:
            L.append(f"- {s['id']} ({s.get('label')}, {mmss(s.get('start'))}-{mmss(s.get('end'))}): {', '.join(ids)}")
    return "\n".join(L).rstrip() + "\n"


def _change(i: dict) -> str:
    """The change wanted, in the player's terms (never a guess about code)."""
    t, ttl = i.get("type"), _title(i)
    if i.get("suggestion"):
        s = i["suggestion"]
    elif t == "bug":
        s = f"Fix: {i.get('observed') or ttl}" + (f" (expected: {i['expected']})" if i.get("expected") else "")
    elif t == "expectation":
        s = (f"Make it behave as the player expected: {i['expected']}" if i.get("expected") else f"Look at: {ttl}") \
            + (f" (now: {i['observed']})" if i.get("observed") else "")
    else:
        s = f"Look at: {ttl}"
    return re.sub(r"\s+", " ", s).strip()


def render_tasks(issues: list) -> str:
    v = rank(visible(issues))
    groups: dict = {}
    for i in v:
        groups.setdefault((i.get("area") or "General").strip() or "General", []).append(i)
    order = sorted(groups, key=lambda a: (min(_sev(i) for i in groups[a]), a.lower()))
    L = ["# Tasks from the playthrough review", "",
         "Proposed changes, grouped by area and ordered by severity. Each links to its issue in playthrough_report.md.", ""]
    for a in order:
        L += [f"## {a}", ""]
        for i in groups[a]:
            L.append(f"- [ ] {_change(i)} ({i['id']}, {i.get('severity')}, {mmss(i.get('start'))})")
        L.append("")
    if not v:
        L.append("Nothing to do: no issues were found.")
    return "\n".join(L).rstrip() + "\n"


def _bundle(out: Path) -> str:
    z = out / FILES["bundle_zip"]
    tmp = z.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name not in (FILES["bundle_zip"], tmp.name) and not p.name.startswith("."):
                zf.write(p, p.relative_to(out).as_posix())
    tmp.replace(z)
    return FILES["bundle_zip"]


def write_outputs(out_dir, meta: dict, issues: list, auto: list, segments: list, transcript=None, *,
                  reviewed: bool = False, reviewed_at: Optional[str] = None) -> dict:
    """Write every output into out_dir. transcript: the word list ([{"w","s","e","p"}]) or {"words": [...]}, or None
    to keep the transcript files already there. -> {file key: name relative to out_dir}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    issues = [_norm_issue(i) for i in issues]
    auto = [_norm_issue(a) for a in auto]
    files = {}
    if transcript is not None:
        words = transcript.get("words") if isinstance(transcript, dict) else transcript
        files.update(write_transcript(out, words or []))
    else:
        files.update({k: FILES[k] for k in ("transcript_txt", "transcript_srt", "transcript_vtt", "words_json")
                      if (out / FILES[k]).is_file()})
    doc = {"schema_version": SCHEMA_VERSION, "media_gen_version": meta.get("media_gen_version"),
           "reviewed_by_user": bool(reviewed), "reviewed_at": reviewed_at, "meta": meta,
           "issues": issues, "auto": auto, "segments": segments or []}
    tmp = out / (FILES["issues_json"] + ".part")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(out / FILES["issues_json"])
    (out / FILES["report_md"]).write_text(render_report(meta, issues, auto, segments, reviewed, reviewed_at))
    (out / FILES["tasks_md"]).write_text(render_tasks(issues))
    (out / FILES["timeline_md"]).write_text(render_timeline(segments, issues))
    files.update({k: FILES[k] for k in ("issues_json", "report_md", "tasks_md", "timeline_md")})
    files["bundle_zip"] = _bundle(out)
    return files


# ------------------------------------------------------------------ job notes

def _pack(lines: list, limit: int = NOTE_MAX) -> list:
    """Lines joined into notes of at most `limit` characters (a too-long line is cut)."""
    notes, cur = [], ""
    for ln in lines:
        ln = ln if len(ln) <= limit else ln[:limit - 1] + "…"
        if cur and len(cur) + 1 + len(ln) > limit:
            notes.append(cur)
            cur = ln
        else:
            cur = f"{cur}\n{ln}" if cur else ln
    if cur:
        notes.append(cur)
    return notes


def summary_notes(meta: dict, issues: list, auto: list, mode_notes=(), files_urls: Optional[dict] = None) -> list:
    """What media_check_job shows: a count line, the summary table (split across notes), the most severe issues in
    short, the mode notes and the file links. Each note at most NOTE_MAX characters, at most NOTES_MAX notes (some
    MCP clients can't fetch the files, so the text carries the substance)."""
    v = rank(visible([_norm_issue(i) for i in issues]))
    by_type = {t: sum(1 for i in v if i.get("type") == t) for t in TYPES}
    head = (f"playthrough review: {len(v)} issue(s) from the commentary ("
            + ", ".join(f"{n} {t}" for t, n in by_type.items() if n) + f"), {len(auto)} not mentioned in it"
            + (", reviewed by the user" if meta.get("reviewed_by_user") else ", not checked by the user yet"))
    notes = [head[:NOTE_MAX]]
    rows = ["ID | type | severity | time | title | area"] + [
        f"{i['id']} | {i.get('type')} | {i.get('severity')}{'*' if i.get('severity_source') in (None, '', 'guessed') else ''} | "
        f"{mmss(i.get('start'))} | {_cell(_title(i))[:60]} | {_cell(i.get('area'))[:30]}" for i in v]
    table = _pack(rows)
    links = []
    if files_urls:
        for k in ("report_md", "tasks_md", "issues_json", "bundle_zip"):
            if files_urls.get(k):
                links.append(f"{k}: {files_urls[k]}")
    tail = [n[:NOTE_MAX] for n in list(mode_notes or []) + list(meta.get("mode_notes") or []) if n]
    tail = list(dict.fromkeys(tail))
    link_notes = _pack(["files: " + links[0]] + links[1:]) if links else []
    room = NOTES_MAX - 1 - len(link_notes) - len(tail)
    notes += table[:max(1, room)]
    room = NOTES_MAX - len(notes) - len(link_notes) - len(tail)
    details = []
    for i in v:
        parts = [f"{i['id']} ({i.get('type')}, {i.get('severity')}, {mmss(i.get('start'))})"]
        if i.get("said"):
            parts.append(f"said: \"{_cell(i['said'])[:160]}\"")
        for k in ("expected", "observed", "suggestion"):
            if i.get(k):
                parts.append(f"{k}: {_cell(i[k])[:120]}")
        st = [x.get("text") for x in ((i.get("evidence") or {}).get("screen_text") or []) if x.get("text")]
        if st:
            parts.append(f"screen: \"{_cell(' / '.join(st))[:100]}\"")
        details.append("; ".join(parts))
    if room > 0:
        notes += _pack(details)[:room]
    if auto and len(notes) + len(link_notes) + len(tail) < NOTES_MAX:
        notes.append(_pack(["not mentioned in the commentary: " + "; ".join(
            f"{a['id']} {a.get('kind')} at {mmss(a.get('start'))}" for a in auto)])[0])
    notes += tail[:max(0, NOTES_MAX - len(notes) - len(link_notes))]
    notes += link_notes
    return [n[:NOTE_MAX] for n in notes][:NOTES_MAX]


# ------------------------------------------------------------------ review page: load and save

def load(out_dir) -> dict:
    return json.loads((Path(out_dir) / FILES["issues_json"]).read_text())


def _next_id(issues: list, prefix: str = "P") -> str:
    n = max([int(m.group(1)) for i in issues for m in [re.match(rf"{prefix}-(\d+)$", str(i.get("id") or ""))] if m]
            or [0])
    return f"{prefix}-{n + 1:03d}"


def _words_between(words: list, t0: float, t1: float) -> str:
    return " ".join(str(w["w"]).strip() for w in words if t0 <= float(w["s"]) < t1).strip()


def save_edits(out_dir, edits: dict, reviewed: bool = True) -> dict:
    """Apply the review page's edits and write every output again; the report and issues.json then say "reviewed by
    the user". edits: {"issues": [issue dicts: editable fields by id], "deleted": [ids], "merged": [[ids, ...]],
    "split": [{"id", "at": seconds}], "accepted_auto": [auto ids]}. Unknown ids are ignored."""
    out = Path(out_dir)
    doc = load(out)
    issues = [copy.deepcopy(i) for i in doc.get("issues") or []]
    auto = [copy.deepcopy(a) for a in doc.get("auto") or []]
    meta = dict(doc.get("meta") or {})
    try:
        words = json.loads((out / FILES["words_json"]).read_text())
    except (OSError, ValueError):
        words = []
    by_id = {i["id"]: i for i in issues}
    for e in edits.get("issues") or []:              # field edits
        i = by_id.get(e.get("id"))
        if not i:
            continue
        for k in EDITABLE:
            if k in e:
                v = e[k]
                if k == "type" and v not in TYPES or k == "severity" and v not in SEVERITIES:
                    continue
                if k == "severity" and v != i.get("severity"):
                    i["severity_source"] = "user"
                if k == "area" and v != i.get("area"):
                    i["area_source"] = "user"
                i[k] = bool(v) if k == "retracted" else str(v or "")
        i["edited"] = True
    for a_id in edits.get("accepted_auto") or []:    # automatic findings promoted to issues
        a = next((x for x in auto if x.get("id") == a_id), None)
        if not a:
            continue
        auto.remove(a)
        a = dict(a, auto_id=a_id, id=_next_id(issues), accepted=True, detected_by="auto")
        a.setdefault("severity", "minor")
        a.setdefault("severity_source", "guessed")
        issues.append(a)
        by_id[a["id"]] = a
    for group in edits.get("merged") or []:          # several into the first
        keep = [by_id[x] for x in group if x in by_id]
        if len(keep) < 2:
            continue
        first, rest = keep[0], keep[1:]
        for o in rest:
            first["start"] = min(float(first["start"]), float(o["start"]))
            first["end"] = max(float(first["end"]), float(o["end"]))
            first["said"] = " / ".join(x for x in (first.get("said"), o.get("said")) if x)
            first["raw"] = " / ".join(x for x in (first.get("raw"), o.get("raw")) if x)
            for k in ("expected", "observed", "suggestion", "area"):
                if not first.get(k) and o.get(k):
                    first[k] = o[k]
            first["repeats"] = sorted(set(first.get("repeats") or []) | set(o.get("repeats") or []) | {float(o["start"])})
            if _sev(o) < _sev(first):
                first["severity"], first["severity_source"] = o["severity"], o.get("severity_source")
            ev, oev = first.setdefault("evidence", {}), o.get("evidence") or {}
            ev["frames"] = (ev.get("frames") or []) + (oev.get("frames") or [])
            ev["screen_text"] = (ev.get("screen_text") or []) + (oev.get("screen_text") or [])
            for k in ("clip", "slowmo", "filmstrip", "diffstrip", "burst", "scene_description"):
                if not ev.get(k) and oev.get(k):
                    ev[k] = oev[k]
            first["merged_from"] = (first.get("merged_from") or []) + [o["id"]]
            issues.remove(o)
            by_id.pop(o["id"], None)
        first["edited"] = True
    for sp in edits.get("split") or []:              # one into two at a time
        i = by_id.get(sp.get("id"))
        try:
            at = float(sp.get("at"))
        except (TypeError, ValueError):
            continue
        if not i or not (float(i["start"]) < at < float(i["end"])):
            continue
        new = copy.deepcopy(i)
        new["id"] = _next_id(issues)
        new["start"], i["end"] = at, at
        new["split_from"] = i["id"]
        if words:
            a, b = _words_between(words, float(i["start"]), at), _words_between(words, at, float(new["end"]))
            if a and b:
                i["said"], new["said"] = a, b
                i["raw"], new["raw"] = a, b
        for x, (lo, hi) in ((i, (float(i["start"]) - 60, at)), (new, (at, float(new["end"]) + 60))):
            ev = x.get("evidence") or {}
            ev["frames"] = [f for f in ev.get("frames") or [] if lo <= float(f.get("t") or 0) < hi]
            ev["screen_text"] = [s for s in ev.get("screen_text") or [] if lo <= float(s.get("t") or 0) < hi]
        new["title"] = ""
        i["edited"] = new["edited"] = True
        issues.append(new)
        by_id[new["id"]] = new
    deleted = [x for x in edits.get("deleted") or [] if x in by_id]
    if deleted:
        issues = [i for i in issues if i["id"] not in deleted]
        meta["deleted_ids"] = sorted(set(meta.get("deleted_ids") or []) | set(deleted))
    issues.sort(key=lambda i: float(i.get("start") or 0))
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if reviewed else doc.get("reviewed_at")
    meta["reviewed_by_user"] = bool(reviewed or doc.get("reviewed_by_user"))
    return write_outputs(out, meta, issues, auto, doc.get("segments") or [], None,
                         reviewed=meta["reviewed_by_user"], reviewed_at=when)
