"""Check of review_playthrough's outputs (pt_report): the report, issues.json, tasks.md, the transcript files,
bundle.zip, the job notes, and saving the review page's edits. Fake issues, no video, no network.
Run:  python mcp/tests/check_pt_report.py"""
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "mcp" / "build"))
import pt_report as R  # noqa: E402

out = Path(tempfile.mkdtemp(prefix="mg_pt_report_"))
PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00"
       b"\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82")


def files_for(pid):
    d = out / pid
    d.mkdir(exist_ok=True)
    (d / "frame_1.png").write_bytes(PNG)
    (d / "frame_2.png").write_bytes(PNG)
    (d / "filmstrip.jpg").write_bytes(b"jpg")
    (d / "clip.mp4").write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 32)
    b = out / f"{pid}_burst"
    b.mkdir(exist_ok=True)
    (b / "f01_t12.433.jpg").write_bytes(b"jpg")
    return {"frames": [{"t": 12.4, "path": f"{pid}/frame_1.png", "full": True, "why": "motion peak"},
                       {"t": 13.9, "path": f"{pid}/frame_2.png", "full": True, "why": "when it was said"}],
            "clip": f"{pid}/clip.mp4", "slowmo": None, "filmstrip": f"{pid}/filmstrip.jpg", "diffstrip": None,
            "burst": {"dir": f"{pid}_burst", "mode": "every_frame", "window": [12.0, 13.0],
                      "frames": [{"t": 12.433, "path": f"{pid}_burst/f01_t12.433.jpg", "dup": False}],
                      "note": "30 frames = 1.0 s at 30 fps"},
            "motion_peak": 12.43, "onsets": [12.1], "duplicate_frame_ratio": 0.1, "gaps": [[12.5, 0.1]],
            "screen_text": [{"t": 12.4, "text": "Press E to open"}, {"t": 15.4, "text": "Error: nil value"}],
            "scene_description": "a door half sunk into the floor", "audio_series": [{"t": 12.0, "lufs": -23.1}],
            "audio_silent": False, "notes": ["recorded at 30 fps"]}


issues = [
    {"id": "P-001", "type": "bug", "severity": "major", "severity_source": "spoken", "title": "Door clips through the floor",
     "start": 14.0, "end": 18.5, "said": "bug the door is clipping through the floor I expected it to open",
     "raw": "bug um the door is clipping through the floor", "expected": "it opens when I walk up",
     "observed": "the door is clipping through the floor", "suggestion": "", "area": "level 2 door",
     "area_source": "glossary", "detected_by": "spoken", "confidence": 0.9, "repeats": [40.0], "retracted": False,
     "unattributed": False, "context_before": "ok going to level two now", "low_confidence": ["0:15"],
     "segment": "S-02", "evidence": files_for("P-001")},
    {"id": "P-002", "type": "suggestion", "severity": "nit", "severity_source": "guessed", "title": "Bigger prompt",
     "start": 60.0, "end": 63.0, "said": "it should be a bigger prompt", "raw": "it should be a bigger prompt",
     "expected": "", "observed": "", "suggestion": "Make the interact prompt bigger", "area": "HUD",
     "area_source": "guess", "detected_by": "spoken", "confidence": 0.7, "repeats": [], "retracted": False,
     "context_before": "", "segment": "S-02", "evidence": files_for("P-002")},
    {"id": "P-003", "type": "bug", "severity": "minor", "severity_source": "guessed", "title": "Retracted thing",
     "start": 70.0, "end": 72.0, "said": "the sky is wrong scratch that", "retracted": True, "area": "sky",
     "evidence": {}},
    {"id": "P-004", "type": "bug", "severity": "blocker", "severity_source": "spoken", "title": "Crash on respawn",
     "start": 90.0, "end": 100.0, "said": "game breaking it crashed when I respawned", "expected": "",
     "observed": "it crashed when I respawned", "area": "HUD", "area_source": "said", "detected_by": "spoken",
     "evidence": files_for("P-004")},
]
(out / "A-001").mkdir()
(out / "A-001" / "frame.jpg").write_bytes(b"jpg")
auto = [{"id": "A-001", "type": "bug", "kind": "error_text", "start": 120.0, "end": 121.0, "title": "Error text on screen",
         "detected_by": "auto", "accepted": False,
         "evidence": {"frames": [{"t": 120.5, "path": "A-001/frame.jpg"}],
                      "screen_text": [{"t": 120.5, "text": "attempt to index nil"}]}}]
segments = [{"id": "S-01", "start": 0, "end": 10, "label": "loading", "area": "", "guess": True},
            {"id": "S-02", "start": 10, "end": 130, "label": "gameplay", "area": "level 2", "guess": True}]
words = [{"w": w, "s": 14.0 + n * 0.4, "e": 14.3 + n * 0.4, "p": 0.9}
         for n, w in enumerate("bug the door is clipping through the floor I expected it to open".split())]
words += [{"w": "later", "s": 95.0, "e": 95.4, "p": 0.8}, {"w": "words", "s": 96.0, "e": 96.4, "p": 0.8}]
meta = {"game": "Animal Uprising", "build": "0.9.1", "media": "run1.mkv", "duration": 2700.0,
        "video": {"w": 2560, "h": 1440, "fps": 60, "vfr": True}, "tracks_note": "mic is track 2 (most speech)",
        "mixed_audio": False, "mode_notes": ["issues found by the text model"], "media_gen_version": "5.35.0",
        "job_id": "0123456789ab"}

files = R.write_outputs(out, meta, issues, auto, segments, words)
for k in ("report_md", "issues_json", "tasks_md", "timeline_md", "transcript_txt", "transcript_srt", "transcript_vtt",
          "words_json", "bundle_zip"):
    assert k in files and (out / files[k]).is_file(), k

md = (out / files["report_md"]).read_text()
# summary table first, ranked by severity (blocker before major before nit), retracted left out
assert md.index("## Session timeline") < md.index("## Summary") < md.index("## Issues")
table = md[md.index("## Summary"):md.index("## Issues")]
assert table.index("P-004") < table.index("P-001") < table.index("P-002"), table
assert "P-003" not in table and "### P-003" not in md and "taken back" in md
assert "| ID | Type | Severity | Time | Title | Area |" in md
assert "HUD (guess)" in table
# sections: said / expected / observed / suggestion, OCR verbatim, model description labelled, relative links
assert "**Said:** \"bug the door is clipping" in md and "**Expected:** it opens when I walk up" in md
assert "**Suggestion:** Make the interact prompt bigger" in md
assert "[0:12.4] Press E to open" in md and "Error: nil value" in md
assert "**Model description, unverified:** a door half sunk" in md
assert "![P-001 frame 1 at 0:12.4](P-001/frame_1.png)" in md
assert "Frame 1: 0:12.4 (motion peak); on screen: \"Press E to open\"" in md
assert "[clip with commentary](P-001/clip.mp4)" in md and "30 frames = 1.0 s at 30 fps" in md
assert "Check the audio at 0:15" in md and "Said again at 0:40 (2 times in all)" in md
assert "> ok going to level two now" in md
for link in re.findall(r"\]\(([^)]+)\)", md):
    assert not link.startswith("/") and "://" not in link and (out / link).is_file(), link
# automatic findings in their own section, after the issues
assert "## Not mentioned in the commentary" in md and md.index("## Issues") < md.index("## Not mentioned")
assert "attempt to index nil" in md and "### A-001" not in md
assert "not checked by the user yet" in md

# tasks: grouped by area, areas ordered by their most severe issue, retracted out
tasks = (out / files["tasks_md"]).read_text()
assert tasks.index("## HUD") < tasks.index("## level 2 door"), tasks
hud = tasks[tasks.index("## HUD"):tasks.index("## level 2 door")]
assert hud.index("P-004") < hud.index("P-002")
assert "- [ ] Make the interact prompt bigger (P-002, nit" in tasks
assert "Fix: it crashed when I respawned (P-004, blocker" in tasks and "P-003" not in tasks and "sky" not in tasks

# issues.json: schema version and stable keys in order
doc = json.loads((out / files["issues_json"]).read_text())
assert doc["schema_version"] == 1 and doc["media_gen_version"] == "5.35.0" and doc["reviewed_by_user"] is False
assert [list(i)[:len(R.ISSUE_KEYS)] for i in doc["issues"]] == [list(R.ISSUE_KEYS)] * 4
assert doc["issues"][0]["start_mmss"] == "0:14" and len(doc["auto"]) == 1 and len(doc["segments"]) == 2
assert next(i for i in doc["issues"] if i["id"] == "P-003")["retracted"] is True

# transcript files
srt = (out / files["transcript_srt"]).read_text()
assert srt.startswith("1\n00:00:14,000 --> ") and "WEBVTT" in (out / files["transcript_vtt"]).read_text()
assert "[0:14] bug the door" in (out / files["transcript_txt"]).read_text()

# bundle: everything, with relative paths
with zipfile.ZipFile(out / files["bundle_zip"]) as z:
    names = set(z.namelist())
assert {"playthrough_report.md", "issues.json", "tasks.md", "session_timeline.md", "transcript.srt",
        "P-001/frame_1.png", "P-001/clip.mp4", "P-001_burst/f01_t12.433.jpg", "A-001/frame.jpg"} <= names, names
assert not any(n.startswith("/") or ".." in n or n == "bundle.zip" for n in names)
assert "S-02 (gameplay, 0:10-2:10): P-001, P-002" in (out / files["timeline_md"]).read_text()

# job notes: the table and the first issues inline, limits kept
urls = {k: f"http://h/files/game/playthrough/run1/{v}" for k, v in files.items()}
notes = R.summary_notes(meta, issues, auto, ["mic is track 2"], urls)
assert len(notes) <= R.NOTES_MAX and all(len(n) <= R.NOTE_MAX for n in notes), [len(n) for n in notes]
joined = "\n".join(notes)
assert notes[0].startswith("playthrough review: 3 issue(s)") and "ID | type | severity" in joined
assert "P-004 | bug | blocker" in joined and "report_md: http://h/files/" in joined and "A-001 error_text" in joined
many = [dict(issues[0], id=f"P-{n:03d}", title="x" * 300, said="y" * 900) for n in range(1, 200)]
notes2 = R.summary_notes(meta, many, auto * 30, ["z" * 900] * 5, urls)
assert len(notes2) <= R.NOTES_MAX and all(len(n) <= R.NOTE_MAX for n in notes2)
assert "report_md:" in "\n".join(notes2), "links must survive a long report"

# the review page's edits: edit, delete, merge, split, accept
files2 = R.save_edits(out, {
    "issues": [{"id": "P-002", "type": "expectation", "severity": "minor", "title": "Interact prompt too small",
                "area": "HUD prompt"}, {"id": "P-001", "severity": "bogus"}],
    "deleted": ["P-004"], "merged": [["P-001", "P-002"]], "split": [{"id": "P-001", "at": 16.0}],
    "accepted_auto": ["A-001"]})
doc2 = R.load(out)
ids = [i["id"] for i in doc2["issues"]]
assert doc2["reviewed_by_user"] is True and doc2["reviewed_at"] and "P-004" not in ids and "P-002" not in ids, ids
assert doc2["meta"]["deleted_ids"] == ["P-004"]
p1 = next(i for i in doc2["issues"] if i["id"] == "P-001")
assert p1["merged_from"] == ["P-002"] and p1["end"] == 16.0 and p1["severity"] == "major"
assert p1["said"].startswith("bug the door"), p1["said"]
new = [i for i in doc2["issues"] if i.get("split_from") == "P-001"][0]
assert new["start"] == 16.0 and new["end"] == 63.0 and new["id"] == "P-006"
acc = [i for i in doc2["issues"] if i.get("auto_id") == "A-001"][0]
assert acc["accepted"] and acc["detected_by"] == "auto" and acc["id"] == "P-005" and not doc2["auto"]
md2 = (out / files2["report_md"]).read_text()
assert "**reviewed by the user**" in md2 and "Merged from P-002" in md2 and "### P-005" in md2
assert "Not mentioned in the commentary" not in md2 and "P-004" not in (out / files2["tasks_md"]).read_text()
with zipfile.ZipFile(out / files2["bundle_zip"]) as z:
    assert "Merged from P-002" in z.read("playthrough_report.md").decode()
print("ok")
