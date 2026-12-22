"""5.63.5: a job's estimate comes from the finished jobs like it on this server."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.environ.setdefault("STATE_DIR", d + "/st")
os.environ.setdefault("OUTPUT_ROOT", d + "/out")
import server as S

n = [0]


def past(tool, run_s, wf="wf", status="done", library="personal", parent=None, day=1, **params):
    n[0] += 1
    S._jobs[f"h{n[0]}"] = {"id": f"h{n[0]}", "tool": tool, "workflow": wf, "status": status, "library": library,
                           "parent": parent, "params": params,
                           "started": f"2026-12-{day:02d}T10:00:00+00:00",
                           "finished": (S.datetime.fromisoformat(f"2026-12-{day:02d}T10:00:00+00:00")
                                        + S.timedelta(seconds=run_s)).isoformat(timespec="seconds")}


def new(tool, wf="wf", library="personal", parent=None, **params):
    return {"tool": tool, "workflow": wf, "library": library, "parent": parent, "params": params}


S._jobs.clear()
# the live numbers: an assembly said "30-120 minutes" and takes 8
for i, t in enumerate((465, 488, 506, 500, 731, 480, 495)):
    past("create_3d_assembly", t, day=i + 1, complete_parts=False, parts_engine="auto", prompt=f"cart {i}")
secs, text = S.learned_eta(new("create_3d_assembly", complete_parts=False, parts_engine="auto", prompt="another"))
assert 480 <= secs <= 510 and "8" in text and "7 jobs" in text, (secs, text)          # the middle run, not the slow one
assert S.eta_seconds("30-120 minutes (more with many hidden parts)") == 7200            # what it said before
# another setting is another kind of job: no runs, no number
assert S.learned_eta(new("create_3d_assembly", complete_parts=True, parts_engine="auto")) is None
# a dub with and without lip sync (105 s and 17 minutes live) are not mixed
for t in (85, 92, 118):
    past("dub_video", t, lip_sync=False, language="Spanish")
for t in (1027, 1030):
    past("dub_video", t, lip_sync=True, language="Spanish")
assert S.learned_eta(new("dub_video", lip_sync=False, language="French"))[0] == 92      # the language is not a setting
assert 1020 <= S.learned_eta(new("dub_video", lip_sync=True))[0] <= 1035
assert "17 minutes" in S.learned_eta(new("dub_video", lip_sync=True))[1]
# one run is not enough; failed and cancelled runs, and a pipeline's own steps, do not count for a job asked directly
past("upscale_video", 230, seconds=3.0)
assert S.learned_eta(new("upscale_video", seconds=3.0)) is None
past("upscale_video", 9000, status="failed", seconds=3.0)
past("upscale_video", 5, status="cancelled", seconds=3.0)
past("upscale_video", 40, parent="h1", seconds=3.0)
assert S.learned_eta(new("upscale_video", seconds=3.0)) is None
past("upscale_video", 240, seconds=3.2)
assert S.learned_eta(new("upscale_video", seconds=3.0))[0] == 235
# another length: in proportion, and the text says so
secs, text = S.learned_eta(new("upscale_video", seconds=9.0))
assert 650 <= secs <= 730 and "in proportion" in text, (secs, text)
# only the most recent runs count (the server got faster: the old runs drop out)
for i in range(10):
    past("generate_image", 300, day=1, quality_level="best")
for i in range(8):
    past("generate_image", 60 + i, day=20, quality_level="best")
assert S.learned_eta(new("generate_image", quality_level="best"))[0] < 70
# a private library's runs are for private jobs only
S.private_names = lambda: {"vault"}
for t in (700, 720, 710):
    past("generate_video", t, library="vault", duration=5.0)
assert S.learned_eta(new("generate_video", duration=5.0)) is None
assert S.learned_eta(new("generate_video", library="vault", duration=5.0))[0] == 710
# words
assert S._dur_words(47) == "45 seconds" and S._dur_words(500) == "8.5 minutes" and S._dur_words(1030) == "17 minutes"
assert S._dur_words(3 * 3600) == "3 hours"
S._jobs.clear()
print("check_5635_eta: all passed")
