"""5.46.4: a close-up that ends at the end of the voice track (4.02 s asked, 4.0199 s left) is trimmed, not refused."""
import os, sys, subprocess, tempfile
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import server as S
ok = 0
def check(c, msg):
    global ok
    assert c, msg
    ok += 1
tmp = Path(tempfile.mkdtemp())
wav = tmp / "voice.wav"
subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "75.6999",
                str(wav)], check=True)
S._media = lambda v, kind, name: str(wav) if kind == "audio" else str(tmp / "face.png")
S.engines26.IT_SIZES = getattr(S.engines26, "IT_SIZES", {"480p_vertical": 1})
seen = {}
S.submit = lambda **kw: seen.update(kw) or "jid"
S._infinitetalk_submit("sings", "personal", "upload:face.png", "upload:voice.wav", 71.68, 4.02, "480p_vertical", 1, "t")
d = seen["params"]["duration"]
check(2.0 <= d <= 75.6999 - 71.68, f"trimmed to what is left ({d})")
try:
    S._infinitetalk_submit("sings", "personal", "upload:face.png", "upload:voice.wav", 71.68, 4.5, "480p_vertical", 1, "t")
    check(False, "a real overshoot is still refused")
except ValueError:
    check(True, "a real overshoot is still refused")
src = (Path(__file__).parent.parent / "build" / "webui.py").read_text()
check('"clone_video"' in src and "S._url_to_path(url)" in src, "a clone video retry carries the finished shots")
src = (Path(__file__).parent.parent / "build" / "clonevideo.py").read_text()
check("vlen[voice] - sh[\"start\"]" in src, "clone shots never ask for more voice than is left")
print(f"check_5464: {ok} checks passed")
