"""5.64.0: relight_image. A worded light on the edit path; everything but the light is told to stay."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.makedirs(d + "/st/jobs", exist_ok=True); os.makedirs(d + "/out", exist_ok=True)
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
import server as S  # noqa: E402
from PIL import Image  # noqa: E402

t = S.relight_prompt("golden_hour", "left")
assert t.startswith("Relight the image using golden hour sunlight") and "coming from the left" in t
assert "Change only the lighting" in t and "Keep the subject, the face, the pose" in t
assert "outside the picture: add no lamp, candle, flame" in t, "5.65.0: the light's source is not drawn in"
assert "green light from a screen" in S.relight_prompt("green light from a screen") and "coming from" not in S.relight_prompt("studio")
assert all(S.relight_prompt(k) for k in S.RELIGHT) and len(S.RELIGHT) >= 10
S.load_state()
lib = sorted(n for n in S.library_names() if n not in S.private_names())[0] if hasattr(S, "library_names") else "personal"
pic = S.OUTPUT_ROOT / lib / "image"; pic.mkdir(parents=True, exist_ok=True)
f = pic / "mug_0001.png"; Image.new("RGB", (64, 64), (120, 90, 60)).save(f)
got = {}
real = S.submit
S.submit = lambda **k: got.update(k) or "queued"
real_media = S._media
S._media = lambda ref, kind, label: ref                # the reference check has its own tests
try:
    S.relight_image(str(f), lib, "candle", "below")
    assert got["tool"] == "relight_image" and got["workflow"] == "qwen21_edit" and got["kind"] == "image"
    p = got["params"]
    assert p["enhance"] is False and p["inputs"] == {"image0": str(f)} and p["variant"] == "turbo"
    assert "candlelight" in p["prompt"] and "coming from below" in p["prompt"] and p["light"] == "candle"
    assert "candle" in got["name"]
    S.relight_image(str(f), lib, "a green glow from a monitor", model="klein")
    assert got["workflow"] == "klein_edit" and "variant" not in got["params"] and "green glow from a monitor" in got["params"]["prompt"]
finally:
    S.submit = real
    S._media = real_media
import requirements as R  # noqa: E402
assert R.job_args("relight_image", "qwen21_edit", {})["model"] == "qwen" and R.job_args("relight_image", "klein_edit", {})["model"] == "klein"
assert (R.needs("relight_image", {"model": "qwen"}) or {}) == (R.needs("edit_image", {"model": "qwen"}) or {})
import quality as Q  # noqa: E402
assert Q.candidate_count("relight_image", "best") == 2 and Q.candidate_count("relight_image", "standard") == 1
print("check_5640_relight: all passed")
