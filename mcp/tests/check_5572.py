"""5.57.2: fixes from the live LongCat presenter test. Deleting a pipeline job takes its steps' files to the trash
too; LongCat and presenter time estimates follow the measured 5-6 minutes per 3.7 s segment; a 720p presenter made
from the 2x-upscaled LongCat take (1664x960) is fitted to 1280x720."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="mg5572_"))
os.environ.update(STATE_DIR=str(tmp / "state"), OUTPUT_ROOT=str(tmp / "out"), WORKFLOW_DIR=str(REPO / "mcp" / "workflows"),
                  UI_HOSTS="testserver")
(tmp / "state" / "jobs").mkdir(parents=True)
(tmp / "out").mkdir()
sys.path.insert(0, str(REPO / "mcp" / "build"))
import server as S  # noqa: E402
import engines29 as E  # noqa: E402
import story as ST  # noqa: E402
import libtrash as T  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


# ---- segment count and estimates (the pack's segment_count: 93 frames, each next one continuing from 13)
check(E.longcat_segments(3.7) == 1 and E.longcat_segments(3.8) == 2, "one segment up to 93 frames, two past it")
check(E.longcat_segments(18.9) == 6, "18.9 s of speech is 6 segments, as ComfyUI logged live")
lo, hi = E.longcat_minutes(18.9)
check(lo <= 32 <= hi and hi <= 40, f"the 18.9 s estimate ({lo}-{hi} min) covers the measured 32 minutes")
script = " ".join(["word"] * 47)                       # the live script: 47 words, 18.9 s of narration
eta = ST._presenter_longcat_eta({"script": script, "resolution": "720p"})
check("minutes" in eta and "upscale" in eta, eta)
nums = [int(x) for x in eta.split("about ")[1].split(" ")[0].split("-")]
check(nums[0] <= 36 <= nums[1], f"the presenter estimate ({eta}) covers the measured 36 minutes")
check("upscale" not in ST._presenter_longcat_eta({"script": script, "resolution": "480p"}), "no upscale at 480p")
check("15-20 minutes per 10 s" in ST._presenter_longcat_eta({"resolution": "720p"}), "without a script: the rule of thumb")

# ---- deleting a pipeline takes its steps' files (and their steps' files) with it
vid = S._dest("personal", "video")
for n in ("talk_aaaa1111.mp4", "talk_bbbb2222.mp4", "talk_hd_cccc3333.mp4", "talk_dddd4444.png", "keep_eeee5555.mp4"):
    (vid / n).write_bytes(b"\x00" * 64)


def rec(i, name, files, children=(), parent=None):
    r = {"id": i, "tool": "x", "kind": "video", "library": "personal", "name": name, "status": "done",
         "created": "2026-12-18T00:00:00+00:00", "params": {}, "files": {k: S._url(vid / v) for k, v in files.items()},
         "children": list(children)}
    if parent:
        r["parent"] = parent
    S._jobs[i] = r
    S._job_file(i).write_text(json.dumps(r))


rec("aaaa11112222", "talk", {"mp4": "talk_aaaa1111.mp4", "uncaptioned_mp4": "talk_hd_cccc3333.mp4"},
    children=["bbbb22223333", "cccc33334444"])
rec("bbbb22223333", "talk", {"mp4": "talk_bbbb2222.mp4"}, children=["dddd44445555"], parent="aaaa11112222")
rec("cccc33334444", "talk_hd", {"mp4": "talk_hd_cccc3333.mp4"}, parent="aaaa11112222")
rec("dddd44445555", "talk", {"png": "talk_dddd4444.png"}, parent="bbbb22223333")
rec("eeee55556666", "keep", {"mp4": "keep_eeee5555.mp4"})

H = {"X-MG": "1", "Origin": "http://testserver"}
with TestClient(S.mcp.streamable_http_app()) as c:
    r = c.delete("/api/jobs/aaaa11112222", headers=H)
    check(r.status_code == 200 and r.json()["files_removed"] == 4, f"all four files counted: {r.text[:200]}")
    left = sorted(p.name for p in vid.iterdir())
    check(left == ["keep_eeee5555.mp4"], f"the LongCat take, the upscale and the step's step left the library: {left}")
    check(not any(i in S._jobs for i in ("aaaa11112222", "bbbb22223333", "cccc33334444", "dddd44445555"))
          and "eeee55556666" in S._jobs, "all four records went, the other job stayed")
    g = c.get("/api/library/trash", headers=H).json()["groups"][0]
    check(set(g["jobs"]) == {"aaaa11112222", "bbbb22223333", "cccc33334444", "dddd44445555"}, f"one trash group: {g}")
    r = c.post("/api/library/trash/restore", headers=H, json={"ids": [g["id"]]})
    check(r.status_code == 200 and not r.json()["errors"], r.text[:200])
    check(sorted(p.name for p in vid.iterdir()) == sorted(["talk_aaaa1111.mp4", "talk_bbbb2222.mp4", "talk_hd_cccc3333.mp4",
                                                          "talk_dddd4444.png", "keep_eeee5555.mp4"])
          and S._get("dddd44445555"), "restore brings every step and its file back")

# ---- the 720p presenter is fitted to 1280x720
src = vid / "lc_hd_ffff6666.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=1664x960:d=1:r=25", "-f", "lavfi",
                "-i", "sine=f=220:d=1", "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(src)],
               check=True)
nar = vid / "pres_parts_narration.flac"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=220:d=1", str(nar)], check=True)
S._jobs["ffff66667777"] = {"id": "ffff66667777", "tool": "upscale_video", "kind": "video", "library": "personal",
                           "name": "lc_hd", "status": "done", "files": {"mp4": S._url(src)}, "params": {}}
S._jobs["9999aaaabbbb"] = {"id": "9999aaaabbbb", "tool": "create_presenter_video", "workflow": "presenter", "model": "test",
                           "kind": "video", "library": "personal", "name": "pres", "status": "running",
                           "created": "2026-12-18T00:00:00+00:00", "params": {"resolution": "720p", "captions": "none",
                                                                               "music": "none"},
                           "prod": {"video_job": "ffff66667777", "upscale_job": "ffff66667777", "narration": str(nar)}}
S._job_file("9999aaaabbbb").write_text("{}")
ST.finish_presenter(None, "9999aaaabbbb")
j = S._get("9999aaaabbbb")
out = S._probe(S._url_to_path(j["files"]["mp4"]))
check((j["status"] == "done" or j.get("phase") == "finish") and (out["width"], out["height"]) == (1280, 720) and out["has_audio"],
      f"the result is 1280x720 with its sound: {j['status']} {out}")
check(j["files"]["uncaptioned_mp4"] == S._url(src), "without captions the uncaptioned link still names the upscaled take")
print(f"check_5572: {ok} checks passed")
