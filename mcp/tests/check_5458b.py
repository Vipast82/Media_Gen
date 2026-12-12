"""5.45.8: the 3D check leaves out 'missing' remarks seen only from thin views."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import tempfile
from pathlib import Path
import trimesh
from PIL import Image
import qa3d

tmp = Path(tempfile.mkdtemp())
trimesh.creation.box(extents=(0.3, 1.0, 0.05)).export(tmp / "wrench.glb")
trimesh.creation.box(extents=(1, 1, 1)).export(tmp / "cube.glb")
tiles = []
for n in qa3d._VIEW_DIRS:
    p = tmp / f"{n}.png"
    Image.new("RGB", (64, 64), (200, 0, 0)).save(p)
    tiles.append((n, p))


def llm_for(view, text):
    def llm(*a, **k):
        if "problems" in str(a) + str(k):
            return {"counts": {}, "unsure": [], "problems": [{"what": text, "view": view}], "changed": []}
        return {}
    return llm


ok = 0
def check(c, msg):
    global ok
    assert c, msg
    ok += 1

check({"left", "right", "top"} <= qa3d.thin_views(tmp / "wrench.glb", list(qa3d._VIEW_DIRS)), "wrench thin views")
check(qa3d.thin_views(tmp / "cube.glb", list(qa3d._VIEW_DIRS)) == set(), "a cube has no thin view")
r = qa3d.review(tiles, tiles[0][1], description="a wrench", llm=llm_for("left", "the jaw is missing"),
                glb=tmp / "wrench.glb", checks=())
check(r["verdict"] == "good" and "thin views" in r["note"], "thin-view 'missing' left out")
r = qa3d.review(tiles, tiles[0][1], description="a wrench", llm=llm_for("front", "the jaw is missing"),
                glb=tmp / "wrench.glb", checks=())
check(r["verdict"] == "unsure", "a front-view 'missing' still counts")
r = qa3d.review(tiles, tiles[0][1], description="a wrench", llm=llm_for("left", "the jaw is missing"),
                glb=tmp / "cube.glb", checks=())
check(r["verdict"] == "unsure", "no thin view: kept")
r = qa3d.review(tiles, tiles[0][1], description="a wrench", llm=llm_for("left", "a second handle is fused on"),
                glb=tmp / "wrench.glb", checks=())
check(r["verdict"] == "unsure", "other defects from thin views still count")
print(f"check_5458b: {ok} checks passed")
