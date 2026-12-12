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

# kit props: width cap, worn-size cap, eyewear side arms (attach.py)
import numpy as np
import attach as A
parts = []
for x in (-0.12, 0.12):
    parts.append(trimesh.creation.box(extents=(0.15, 0.8, 0.18)).apply_translation((x, 0.4, 0)))
parts.append(trimesh.creation.box(extents=(0.5, 0.7, 0.28)).apply_translation((0, 1.15, 0)))
parts.append(trimesh.creation.cylinder(radius=0.07, height=0.12).apply_transform(
    trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0))).apply_translation((0, 1.54, 0)))
parts.append(trimesh.creation.box(extents=(0.34, 0.36, 0.32)).apply_translation((0, 1.76, 0)))
for x in (-0.33, 0.33):
    parts.append(trimesh.creation.box(extents=(0.12, 0.65, 0.12)).apply_translation((x, 1.1, 0)))
trimesh.util.concatenate(parts).export(tmp / "body.glb")
g = [trimesh.creation.box(extents=(0.3, 0.06, 0.02))]
for x in (-0.14, 0.14):
    g.append(trimesh.creation.box(extents=(0.015, 0.015, 0.6)).apply_translation((x, 0, -0.3)))
trimesh.util.concatenate(g).export(tmp / "glasses.glb")
trimesh.creation.icosphere(subdivisions=2, radius=0.5).export(tmp / "bomb.glb")
r = A.assemble(tmp / "body.glb", [
    {"glb": str(tmp / "glasses.glb"), "name": "glasses", "attach": "face_front"},
    {"glb": str(tmp / "bomb.glb"), "name": "bomb", "attach": "waist_left", "rel_height": 0.5, "rel_width": 0.15}],
    tmp / "out.glb")
notes = " | ".join(r["notes"])
check("capped at" in notes, "smoke bomb scale capped by its drawn width")
check("side arms trimmed" in notes, "glasses arms trimmed")
sc = trimesh.load(tmp / "out.glb", force="scene")
bounds = {}
for nm, geom in sc.geometry.items():
    T, _ = sc.graph[sc.graph.geometry_nodes[nm][0]]
    gg = geom.copy()
    gg.apply_transform(T)
    bounds[nm] = gg.bounds
gb = next(v for k, v in bounds.items() if "glasses" in k.lower())
check(gb[0][2] > -0.16, "the arms end inside the head (not out the back)")
check(gb[1][2] > 0.16, "the lenses sit in front of the face")
bb = next(v for k, v in bounds.items() if "bomb" in k.lower())
check(float(np.max(bb[1] - bb[0])) < 0.35 * 1.94, "the smoke bomb is not torso-sized")
print(f"check_5458b: {ok} checks passed")

# background removal keeps an icon's dark outline (server.keep_outline)
import server as S
from PIL import ImageDraw
im = Image.new("RGB", (256, 256), (245, 245, 245))
dr = ImageDraw.Draw(im)
dr.ellipse((48, 48, 208, 208), fill=(20, 20, 20))         # thick black outline ring
dr.ellipse((60, 60, 196, 196), fill=(90, 60, 200))        # purple potion body
alpha = Image.new("L", (256, 256), 0)
ImageDraw.Draw(alpha).ellipse((60, 60, 196, 196), fill=255)    # what BiRefNet kept: no outline
rgba = im.copy()
rgba.putalpha(alpha)
rgba.save(tmp / "cut.png")
note = S.keep_outline(tmp / "cut.png")
a2 = np.asarray(Image.open(tmp / "cut.png"))[..., 3]
check(note and a2[128, 52] == 255 and a2[10, 10] == 0, "outline put back, background stays clear")
im = Image.new("RGB", (256, 256), (15, 15, 15))
ImageDraw.Draw(im).ellipse((60, 60, 196, 196), fill=(90, 60, 200))
rgba = im.copy()
rgba.putalpha(alpha)
rgba.save(tmp / "cut2.png")
check(S.keep_outline(tmp / "cut2.png") is None, "dark background: left alone")
print(f"check_5458b (with outlines): {ok} checks passed")
