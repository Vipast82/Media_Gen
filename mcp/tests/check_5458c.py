"""5.45.8: edit_video joins a cut followed by a fade (xfade after concat: time bases)."""
import os, sys, tempfile, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
from pathlib import Path
import server as S
import studio as ST
tmp = Path(tempfile.mkdtemp())
clips = []
for k, col in enumerate(("red", "green", "blue")):
    f = tmp / f"c{k}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color={col}:s=320x240:r=24:d=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(f)], check=True)
    clips.append({"src": str(f), "kind": "video", "speed": 1, "volume": 1, "motion": "none", "fit": "cover",
                  "transition": "cut" if k < 2 else "fade", "transition_seconds": 0.5})
p = {"clips": clips, "overlays": [], "texts": [], "audio": [], "size": "vertical", "fps": 25, "keep_clip_audio": True,
     "loudness": "none", "font": "modern", "accent": "#f5b700", "background": "#000000"}
w = tmp / "w"
w.mkdir()
r = ST.render_timeline(p, tmp / "out.mp4", w)
d = float(S._probe(tmp / "out.mp4").get("duration") or 0)
assert 5.2 < d < 5.8, d
print("check_5458c: cut then fade joins (%.2f s)" % d)
