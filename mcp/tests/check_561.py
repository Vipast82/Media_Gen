"""5.61.0: the private library's safety gates block first (references checked for apparent age and public figures when
saved; every finished picture and clip age-checked; unsure, or no check possible, counts as a block), and
InfiniteTalk renders the whole speech by default."""
import os, subprocess, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="mg561_"))
os.environ.update(STATE_DIR=str(tmp / "state"), OUTPUT_ROOT=str(tmp / "out"), WORKFLOW_DIR=str(REPO / "mcp" / "workflows"))
(tmp / "state" / "jobs").mkdir(parents=True)
(tmp / "out").mkdir()
sys.path.insert(0, str(REPO / "mcp" / "build"))
from PIL import Image  # noqa: E402
import server as S  # noqa: E402
import private as PV  # noqa: E402

ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


pic = tmp / "p.png"
Image.new("RGB", (256, 256), (180, 150, 130)).save(pic)
answers = {}
S._llm_ready = lambda: True
S.PROMPT_LLM_VISION = "vision"
PV._llm = lambda system, content, n, t: answers["fig" if "public" in system.lower() else "age"]

# ---- the age check: unsure and failures block
for ans, want in (({"minor": False, "unsure": False}, False), ({"minor": True}, True), ({"minor": False, "unsure": True}, True),
                  ({}, True)):
    answers["age"] = ans
    check(PV.picture_minor(pic) is want, f"{ans} -> {want}")
S._llm_ready = lambda: False
check(PV.picture_minor(pic) is True and PV.picture_minor(pic, fail_closed=False) is False, "no vision model: blocked")
check(PV.public_figure(pic) == "unchecked", "no vision model: the public-figure check counts as failed")
S._llm_ready = lambda: True
PV._llm = lambda *a: (_ for _ in ()).throw(RuntimeError("judge down"))
check(PV.picture_minor(pic) is True, "a failed check blocks")
PV._llm = lambda system, content, n, t: answers["fig" if "public" in system.lower() else "age"]

# ---- saving a reference
S.is_private = lambda lib: lib == "vault"
data = pic.read_bytes()
answers.update(fig={"public_figure": False}, age={"minor": False, "unsure": False})
rec = PV.save_ref("vault", "me", data, "me.png", "image/png", confirmed=True)
check(rec["ref"] == "ref:me" and "age and public figure" in rec["checked"], rec)
for fig, age, word in (({"public_figure": True, "who": "a famous singer"}, {"minor": False}, "public figure"),
                       ({"public_figure": False}, {"minor": False, "unsure": True}, "under 18")):
    answers.update(fig=fig, age=age)
    try:
        PV.save_ref("vault", "x", data, "x.png", "image/png", confirmed=True)
        check(False, f"{word}: refused")
    except ValueError as exc:
        check(word in str(exc), str(exc))
check(sorted(p.name for p in (tmp / "state" / "private" / "vault" / "refs").iterdir()) == ["me.json", "me.png"],
      "a refused reference leaves nothing on disk")

# ---- the last check on the one-shot tools
out = tmp / "o.png"
Image.new("RGB", (64, 64)).save(out)
answers["age"] = {"minor": False, "unsure": False}
PV.gate_output({"library": "vault", "tool": "private_image"}, out, "image")
check(out.is_file(), "an adult result is kept")
answers["age"] = {"minor": False, "unsure": True}
try:
    PV.gate_output({"library": "vault", "tool": "private_image"}, out, "image")
    check(False, "unsure: refused")
except RuntimeError as exc:
    check("not kept" in str(exc) and not out.is_file(), str(exc))
Image.new("RGB", (64, 64)).save(out)
PV.gate_output({"library": "vault", "parent": "abc", "tool": "private_image"}, out, "image")
PV.gate_output({"library": "personal", "tool": "generate_image"}, out, "image")
check(out.is_file(), "pipeline steps and other libraries are not gated here")
clip = tmp / "c.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x96:d=2:r=12", "-c:v", "libx264",
                "-preset", "ultrafast", str(clip)], check=True)
seen = []
PV.picture_minor = lambda p, fail_closed=True: seen.append(p) or False
check(PV.video_minor(clip) is False and len(seen) == 3, "a clip is checked on three frames")

# ---- InfiniteTalk renders the whole speech by default
src = (REPO / "mcp" / "build" / "server.py").read_text()
check("duration_seconds if duration_seconds != 5.0 else None, resolution," in src
      and "if duration_seconds is None:                            # 5.61" in src, "the default 5 s means the whole speech")
print(f"check_561: {ok} checks passed")
