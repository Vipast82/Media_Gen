"""Check of the job report and the /files route against the real server module, with temp folders
(no GPU, no ComfyUI, no network). Run:  python mcp/tests/check_job_report.py
Needs the packages of mcp/build/Dockerfile's first pip line (mcp, httpx, python-multipart)."""
import asyncio
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="mg_check_"))
os.environ.update(STATE_DIR=str(tmp / "state"), OUTPUT_ROOT=str(tmp / "out"),
                  WORKFLOW_DIR=str(REPO / "mcp" / "workflows"), PUBLIC_BASE_URL="http://gpu.lan:8190")
(tmp / "state").mkdir()
(tmp / "out").mkdir()
sys.path.insert(0, str(REPO / "mcp" / "build"))
import server as S  # noqa: E402

vid = S._dest("personal", "video")
(vid / "fox_e513.mp4").write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 64)
(vid / "fox_e513.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n")
sfx = S._dest("game", "sfx")
for ext in ("ogg", "mp3", "flac"):
    (sfx / f"hit_9b02.{ext}").write_bytes(b"x" * 10)


def job(files, **kw):
    return dict({"id": "0123456789ab", "status": "done", "tool": "generate_video", "model": "LTX", "library": "personal",
                 "kind": "video", "params": {}, "files": files}, **kw)


full = job({"mp4": S._url(vid / "fox_e513.mp4"), "srt": S._url(vid / "fox_e513.srt")})
text = S._describe(full)
print("--- all files there\n" + text)
assert "mp4: http://gpu.lan:8190/files/personal/video/fox_e513.mp4" in text and "eleted" not in text
assert "To use this result in another tool, pass job_id '0123456789ab'." in text

(vid / "fox_e513.srt").unlink()
text = S._describe(full)
print("--- a side file deleted\n" + text)
assert "mp4: http://gpu.lan:8190/files/personal/video/fox_e513.mp4" in text
assert "fox_e513.srt" not in text and "Deleted from the library since this job ran (no link works any more): srt." in text
assert "run the tool again" not in text and "pass job_id" in text          # the main result is still there

(vid / "fox_e513.mp4").unlink()
text = S._describe(full)
print("--- everything deleted\n" + text)
assert "http://" not in text and "FILES DELETED: every file of this job was deleted" in text and "mp4, srt." in text
assert "run the tool again to make a new one" in text and "pass job_id" not in text
assert text.splitlines()[1] == "STATUS: done"                                # the status line is unchanged

sound = job({k: S._url(sfx / f"hit_9b02.{k}") for k in ("ogg", "mp3", "flac")}, tool="generate_sfx", kind="sfx",
            library="game")
(sfx / "hit_9b02.flac").unlink()
text = S._describe(sound)
assert "ogg: http://" in text and "flac: http" not in text and "run the tool again" in text   # a main format is gone
# a link that is not one of this server's files is never called deleted
assert not S._file_gone("https://example.com/x.mp4") and not S._file_gone(None) and not S._file_gone(12)
assert S._file_gone("http://gpu.lan:8190/files/personal/video/nope.mp4")
# a queued or failed job is reported as before
assert "Files" not in S._describe(job({}, status="failed", error="out of memory"))

# /files sends the real type
from starlette.testclient import TestClient  # noqa: E402

app = S.mcp.streamable_http_app()
with TestClient(app) as c:
    for name, want in (("game/sfx/hit_9b02.ogg", "audio/ogg"), ("game/sfx/hit_9b02.mp3", "audio/mpeg")):
        r = c.get("/files/" + name)
        print(name, r.status_code, r.headers.get("content-type"))
        assert r.status_code == 200 and r.headers["content-type"].startswith(want), (name, r.headers)
    (vid / "clip.mp4").write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 64)
    (vid / "clip.vtt").write_text("WEBVTT\n")
    assert c.get("/files/personal/video/clip.mp4").headers["content-type"] == "video/mp4"
    assert c.get("/files/personal/video/clip.vtt").headers["content-type"].startswith("text/vtt")
    assert c.get("/files/personal/video/fox_e513.mp4").status_code == 404
    part = c.get("/files/personal/video/clip.mp4", headers={"Range": "bytes=0-7"})
    print("range:", part.status_code, len(part.content))
import mimetypes  # noqa: E402

assert mimetypes.guess_type("a.flac")[0] == "audio/flac" and mimetypes.guess_type("a.srt")[0] == "application/x-subrip"
assert "already waited for it" in S.mcp.instructions or "wait for the job themselves" in S.mcp.instructions
print("ALL OK")
