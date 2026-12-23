"""5.65.1: a music-only dance copies a reference dance by default; Wan Dancer and its careful plan are by request."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.makedirs(d + "/st/jobs", exist_ok=True); os.makedirs(d + "/out", exist_ok=True)
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
import subprocess  # noqa: E402
import server as S  # noqa: E402
import bodymotion as B  # noqa: E402
import requirements as R  # noqa: E402
from PIL import Image  # noqa: E402

S.install_check_off = lambda: True              # no ComfyUI here
S.load_state()
lib = sorted(n for n in S.library_names() if n not in S.private_names())[0] if hasattr(S, "library_names") else "personal"
photo = os.path.join(d, "who.png"); Image.new("RGB", (480, 832), (90, 90, 90)).save(photo)
song = os.path.join(d, "song.wav")
subprocess.run([S.FFMPEG, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                "sine=frequency=220:duration=20", song], check=True)
looked = []
keep = (B._photo, B.full_body, S.quality_for, S._media)
B._photo = lambda ref, what, consent: ref
B.full_body = lambda path: looked.append(path) or True          # a full-body photo: the case that used to pick Wan Dancer
S.quality_for = lambda *a, **k: "best"
S._media = lambda ref, kind, label: ref
job = lambda **a: S.capture_job("generate_dance_video", photo=photo, library=lib, music=song, **a)   # noqa: E731
try:
    got = job(style="street", seconds=5)
    assert got["workflow"] == "dance_copy", "auto copies a reference dance, also for a full-body photo and a Wan Dancer style"
    assert "LTX-2.5 reference dance" in got["model_label"] and got["params"]["style"] == "street" and not looked, \
        "and the vision model is not asked whether the photo is full-body"
    assert "dance" not in got["params"]["inputs"], "no clip was given: the runner has LTX make one"
    got = job(style="street", seconds=5, engine="dancer")
    assert got["workflow"] == "dance_music" and got["params"]["plan"] == "quick", "Wan Dancer by request; the quick plan even at the best level"
    got = job(style="street", seconds=5, engine="dancer", plan="careful")
    assert got["params"]["plan"] == "careful"
    try:
        job(style="disco", engine="dancer"); raise SystemExit("Wan Dancer took a style it does not know")
    except ValueError:
        pass
    got = job(style="disco", copier="scail2", seconds=5)
    assert got["workflow"] == "dance_copy" and got["params"]["copier"] == "scail2"
    # 5.65.2: "auto" copies with SCAIL-2 where its files are installed, else with Wan Animate 2
    assert B.scail_ready() is False and "copier" not in job(style="street", seconds=5)["params"], "no ComfyUI here: Wan Animate 2"
    real_ready = B.scail_ready
    B.scail_ready = lambda: True
    try:
        got = job(style="street", seconds=5)
        assert got["params"]["copier"] == "scail2" and got["params"]["plan"] == "quick" and "SCAIL-2" in got["model_label"]
        assert got["params"]["width"] % 32 == 0 and got["params"]["height"] % 32 == 0
        got = job(style="street", seconds=5, copier="animate2")
        assert "copier" not in got["params"] and "Wan Animate 2" in got["model_label"], "Wan Animate 2 stays a choice"
        got = job(style="street", seconds=5, engine="dancer")
        assert got["workflow"] == "dance_music", "Wan Dancer by request is not turned into a copy"
    finally:
        B.scail_ready = real_ready
finally:
    B._photo, B.full_body, S.quality_for, S._media = keep
src = open(B.__file__).read()
assert "(3 if how == 'careful' else 1)" in src, "the careful plan's estimate is three times the quick one"
need = lambda **a: R.needs("generate_dance_video", a)["required"]   # noqa: E731
assert "wan_animate2" in need(music="x") and "wan_dancer" not in need(music="x"), "the Models page asks for what auto uses"
assert "wan_dancer" in need(music="x", engine="dancer") and "wan_animate2" in need(dance_video="x", engine="dancer")
assert "scail2" in need(music="x", copier="scail2")
assert R.job_args("generate_dance_video", "dance_music", {})["engine"] == "dancer"
assert R.job_args("generate_dance_video", "dance_copy", {})["engine"] is None
print("check_5651_dance: all passed")
