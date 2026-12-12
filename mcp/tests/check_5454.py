"""5.45.4 fixes from the full pipeline run: LLM JSON repair, sprite pose words and outline match, paired items in the
3D check, stitch "fade", Ideogram lettering, the paint crop, the 512-voxel shape fallback graph.
No GPU, no ComfyUI.   python3 mcp/tests/check_5454.py"""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "build"))
os.environ.setdefault("WORKFLOW_DIR", str(HERE.parent / "workflows"))
tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("STATE_DIR", str(tmp / "state"))
os.environ.setdefault("OUTPUT_ROOT", str(tmp / "out"))
os.environ.setdefault("UPLOAD_DIR", str(tmp / "up"))
import server as S          # noqa: E402
import gameassets as G      # noqa: E402
import qa3d as Q            # noqa: E402
import mcp_compat as MC     # noqa: E402
import engines26 as E26     # noqa: E402
import mesh3d as M3         # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ok = 0


def check(cond, what):
    global ok
    if not cond:
        raise SystemExit("FAIL: " + what)
    ok += 1


P = S.parse_llm_json
check(P('```json\n{"a": 1, "b": [1, 2,],}\n```') == {"a": 1, "b": [1, 2]}, "trailing commas and fences")
check(P('{"title": "x"\n "segments": [{"t": "a"}\n {"t": "b"}]}')["segments"][1]["t"] == "b", "missing commas")
check(P('<think>{no}</think> {"q": "said \u201chi\u201d"}')["q"] == "said \u201chi\u201d", "think block; quotes in text stay")
check(P('{\u201ctitle\u201d: \u201cx\u201d}') == {"title": "x"}, "smart quotes as the JSON quotes")

check("mid-stride" in G.pose_text("walk") and "both feet off" in G.pose_text("Jumping"), "pose words spelt out")
check(G.pose_text("swinging a big sword") == "swinging a big sword", "a described pose stays")
a = Image.new("RGBA", (200, 200)); ImageDraw.Draw(a).rectangle((80, 20, 120, 190), fill=(255, 0, 0, 255))
b = Image.new("RGBA", (200, 200)); ImageDraw.Draw(b).rectangle((20, 80, 190, 120), fill=(255, 0, 0, 255))
check(G._silhouette_iou(a, a) > 0.99 and G._silhouette_iou(a, b) < 0.5, "outline overlap tells poses apart")

for w in ("suspenders", "black sunglasses", "leather boots", "gloves"):
    check(Q._paired_item(w), f"{w} is a pair by name")
for w in ("belt", "briefcase", "crown", "tail"):
    check(not Q._paired_item(w), f"{w} is not a pair")

MC.FULL_SCHEMAS["stitch_videos"] = {"properties": {"transition": {"type": "string", "enum": ["cut", "crossfade"]}},
                                    "required": []}
check(MC.loosen("stitch_videos", {"transition": "fade"})["transition"] == "crossfade", "stitch fade -> crossfade")

src = open(HERE.parent / "build" / "mesh3d.py").read()
check('if p.get("shape_512"):' in src and 'up = ("29", "30") if p.get("shape_512")' in src, "512-voxel fallback graph")
check("only lettering in the picture is the quoted text" in open(HERE.parent / "build" / "engines26.py").read(),
      "Ideogram keeps to the quoted lettering")

print(f"check_5454: {ok} checks passed")
