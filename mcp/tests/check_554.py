"""5.54.0: short generate_video clips at the best level: two takes, judged as strips of frames in time order, a
frozen take loses outright, the runner-up kept as alt1_mp4; long clips and pipelines stay at one take."""
import os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
_tmp = Path(tempfile.mkdtemp(prefix="mg554_"))
os.environ.setdefault("STATE_DIR", str(_tmp / "state"))
os.environ.setdefault("OUTPUT_ROOT", str(_tmp / "out"))
os.environ.setdefault("WORKFLOW_DIR", str(Path(__file__).resolve().parent.parent / "workflows"))
from PIL import Image
import server as S
import quality as Q
(S.STATE_DIR / "jobs").mkdir(parents=True, exist_ok=True)
ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


def clip(path, moving=True):
    src = "testsrc2=size=320x180:rate=24:duration=3" if moving else "color=c=gray:size=320x180:rate=24:duration=3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", src, "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


out_root = S.OUTPUT_ROOT / S.COMFY_OUTPUT_SUBDIR
check(Q.candidate_count("generate_video", "best") == 2 and Q.candidate_count("generate_video", "standard") == 1,
      "video: 2 takes at best, one otherwise")

# frames, strips and the motion measure
mv, fz = clip(_tmp / "moving.mp4"), clip(_tmp / "frozen.mp4", moving=False)
fr = S._clip_frames(mv, _tmp / "fm", 6)
ff = S._clip_frames(fz, _tmp / "ff", 6)
check(len(fr) == 6 and len(ff) == 6, "six frames from each clip")
check(Q.motion_level(fr) > 2 and Q.motion_level(ff) < Q.FROZEN_MOTION,
      f"motion: the test pattern moves, the grey clip is frozen ({Q.motion_level(fr)}, {Q.motion_level(ff)})")
st = Q.frame_strip(fr)
check(st.height == 288 and st.width > 6 * 400, f"a strip is one row of frames ({st.size})")

# best of 2 with ComfyUI mocked: take 1 frozen, take 2 moving
_seq = iter([True, False])
made = []


def take_entry(k, moving):
    sub = f"mcp/jvid00000001/video_t{k}"
    (out_root / sub).mkdir(parents=True, exist_ok=True)
    clip(out_root / sub / "c.mp4", moving)
    made.append(sub)
    return {"outputs": {"9": {"images": [{"filename": "c.mp4", "subfolder": sub, "type": "output"}], "animated": [True]}}}


S._comfy_exec = lambda c, j, tag, g: take_entry(int(tag.replace("take", "")), True)
S.BUILDERS["fake_ltx"] = lambda p, prefix, names: {}
seen = {}


def ask(system, content, max_tokens):
    seen.setdefault("systems", []).append(system)
    imgs = [c for c in content if c.get("type") == "image_url"]
    seen["imgs"] = len(imgs)
    # the judge (wrongly) prefers the frozen take A: the frozen rule must still put B first
    return {"pictures": {"A": {"match": 9, "severity": 0, "look": 9}, "B": {"match": 7, "severity": 2, "look": 7}},
            "ranking": ["A", "B"], "best": "A", "why": "A is cleaner"}


S._vision_ask = lambda: ask
job = {"id": "jvid00000001", "tool": "generate_video", "workflow": "fake_ltx", "kind": "video", "library": "game",
       "name": "fox_run", "model": "fake", "created": "2026-12-18T00:00:00+00:00", "status": "running",
       "params": {"prompt": "a fox runs across a meadow", "duration": 5, "seed": 40, "quality_level": "best"}}
S._jobs["jvid00000001"] = dict(job)
first = take_entry(0, False)
win, alts, rep = S._best_of_video(None, "jvid00000001", S._get("jvid00000001"), first)
check(rep["candidates"] == 2 and "frame strips" in rep["judge"], rep)
check("time order" in seen["systems"][0] and seen["imgs"] == 1, "the judge gets the video rubric and one sheet of strips")
check(win["outputs"]["9"]["images"][0]["subfolder"].endswith("video_t1"), "the frozen take loses even though the judge liked it")
check(rep["takes"][1].get("frozen") and rep["takes"][0]["motion"] > 2, f"the report marks the frozen take ({rep['takes']})")
check(any("barely moved and was left out" in n for n in S._get("jvid00000001").get("notes") or []),
      S._get("jvid00000001").get("notes"))
check(len(alts) == 1, "the runner-up is kept")
S.finish_video("jvid00000001", win, alternates=alts, quality_report=rep)
jv = S._get("jvid00000001")
check(list(jv["files"]) == ["mp4", "alt1_mp4"] and all(S._url_to_path(u).is_file() for u in jv["files"].values()),
      f"the winner and the alternate are in the library ({jv['files']})")
check(not (S.STATE_DIR / "tmp" / "judge_jvid00000001").exists(), "the frames are cleaned up")

# both moving: the judge decides (and a close call gets the side-by-side rows)
S._jobs["jvid00000002"] = dict(job, id="jvid00000002")
seen.clear()


def ask2(system, content, max_tokens):
    seen.setdefault("systems", []).append(system)
    if "LEFT" in system:          # 5.61.2: asked both ways round; take 2 is right first, then left
        seen["pairs"] = seen.get("pairs", 0) + 1
        return {"better": "right" if seen["pairs"] % 2 else "left", "why": "the fox keeps its face in take 2"}
    return {"pictures": {"A": {"match": 8, "severity": 1, "look": 8}, "B": {"match": 8, "severity": 1, "look": 8}},
            "best": "A"}


S._vision_ask = lambda: ask2
w2, a2, r2 = S._best_of_video(None, "jvid00000002", S._get("jvid00000002"), take_entry(0, True))
check(r2["close_look"] and "time order" in seen["systems"][1], "a close call compares the two clips' rows")
check(r2["takes"][0]["take"] == 2, "the close look's verdict decides")

# long clips, standard level and pipeline clips: one take
S._jobs["jvid00000003"] = dict(job, id="jvid00000003", params=dict(job["params"], duration=12))
e = take_entry(0, True)
check(S._best_of_video(None, "jvid00000003", S._get("jvid00000003"), e)[0] is e, "a 12 s clip stays at one take")
S._jobs["jvid00000004"] = dict(job, id="jvid00000004", parent="jparent00001")
check(S._best_of_video(None, "jvid00000004", S._get("jvid00000004"), e)[2]["candidates"] == 1,
      "a pipeline's clip stays at one take")
# 5.55: the judges are told whose left and right; the ComfyUI add-ons carry the LongCat and Joy-LTX packs, pinned
for name in ("JUDGE_SYSTEM", "VIDEO_SYSTEM", "PAIR_SYSTEM", "VIDEO_PAIR_SYSTEM"):
    check("right hand on the viewer's left" in getattr(Q, name), f"{name} says whose left and right")
_inst = open(Path(S.__file__).resolve().parents[2] / "comfyui" / "addons" / "install.sh").read()
check('LONGCAT_REF="31fbd2209aeaa4c81534a23266f635832336d211"' in _inst
      and 'JOYLTX_REF="7aba9294c2b3e2b1d04a36fbf0a774eb97f660e8"' in _inst, "both packs are pinned to reviewed commits")
check(_inst.index("pack ComfyUI-LongCat-Avatar") < _inst.index('TAG="$('), "the packs install before the torch check")
print(f"check_554: {ok} checks passed")
