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

# start picture extended to the video's shape instead of cropped (server.start_extension / _extend_start)
check(S.start_extension(1024, 1024, 1280, 704) == {"left": 438, "right": 438, "top": 0, "bottom": 0}
      or sum(S.start_extension(1024, 1024, 1280, 704).values()) > 800, "square to 16:9: canvas left and right")
e = S.start_extension(1280, 720, 704, 1280)
check(e["top"] + e["bottom"] == 720 and e["left"] == 0, "16:9 to vertical: at most double the height")
check(S.start_extension(1280, 720, 1280, 704) is None, "close shapes: nothing to do")
import types
sq = tmp / "fox.png"
Image.new("RGB", (512, 512), (40, 160, 60)).save(sq)
calls = {}
def fake_step(client, jid, key, builder, params, inputs, **k):
    calls["key"] = key
    out = tmp / "gen.png"
    Image.open(inputs["image"]).convert("RGB").point(lambda v: 255 - v).save(out)
    return out
sys.modules["gameassets"] = types.SimpleNamespace(_comfy_step=fake_step, build_klein_inpaint=None)
S.UPLOAD_DIR = tmp
S._update = lambda jid, **kw: None
S._get = lambda jid: {"params": {}}
got = S._extend_start(None, "jtest", {"inputs": {"image": str(sq)}, "resolution": "720p", "prompt": "a fox", "seed": 3})
gi = Image.open(got)
check(abs(gi.size[0] / gi.size[1] - 1280 / 704) < 0.03 and calls["key"] == "extend_start", "extended to 16:9")
px = np.asarray(gi)
check(tuple(px[256, gi.size[0] // 2]) == (40, 160, 60), "the original pixels are kept exactly")
print(f"check_5458b (with start extension): {ok} checks passed")

# reformat with no face follows the main object (studio._object_x / _face_track)
import studio as ST
import cv2
fr = np.full((270, 480), 30, np.uint8)
cv2.rectangle(fr, (330, 100), (400, 180), 220, -1)
x = ST._object_x(fr)
check(x is not None and 0.65 < x < 0.88, f"object found on the right ({x})")
check(ST._object_x(np.full((270, 480), 90, np.uint8)) is None, "flat frame: no answer")
vid = tmp / "obj.mp4"
vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 12, (960, 540))
for i in range(36):
    f3 = np.full((540, 960, 3), 25, np.uint8)
    cv2.rectangle(f3, (700, 200), (840, 360), (40, 200, 230), -1)
    vw.write(f3)
vw.release()
tr = ST._face_track(str(vid), tmp, 960, 540, 3.0)
check(tr and tr[-1][1] > 0.6, f"the crop follows the object to the right ({tr[-1][1]:.2f})")
print(f"check_5458b (with reformat): {ok} checks passed")

# raw voice lines / masters are turned down to -1 dBTP (server._master_peak_safe), any file type
import subprocess, re as _re
for ext in ("flac", "wav"):
    loud = tmp / f"loud.{ext}"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=3000:duration=2",
                    "-af", "volume=0.99,alimiter=limit=1:level=false", "-ar", "44100", str(loud)], check=True)
    S._master_peak_safe("t", loud)
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(loud), "-af", "ebur128=peak=true",
                        "-f", "null", "-"], capture_output=True, text=True)
    tp = float(_re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r.stderr)[-1])
    check(tp <= -0.8, f"{ext}: true peak now {tp}")
print(f"check_5458b (with peaks): {ok} checks passed")

# merged 3D: a "bad" review for a split / missing / extra part asks for the rebuild (mesh3d._review_for_retry)
import mesh3d as M3
check(M3._structural({"verdict": "bad", "problems": [{"what": "tails: 2 where the drawing has 1"}]}) != [],
      "a doubled part counts")
check(M3._structural({"verdict": "unsure", "problems": [{"what": "the tail is missing"}]}) == [], "unsure: no rebuild")
check(M3._structural({"verdict": "bad", "problems": [{"what": "eyes look painted differently"}]}) == [],
      "paint problems: no rebuild")
M3.S.mesh_tools = object()
M3.S.vision_status = lambda: "ok"
(tmp / "views.png").write_bytes(b"x")
M3.review_model = lambda *a, **k: ("note", "warn", {"verdict": "bad", "problems": [{"what": "the tail is split in two"}]})
ch = M3._review_for_retry("j", {"inputs": {"image": str(tmp / "views.png")}}, {"problems": [], "note": ""},
                          tmp / "m.glb", {}, tmp, "b")
check(ch.get("retry") and ch["retry"][0].startswith("review:") and ch["problems"], "the rebuild is asked for")
rv = {}
M3.review_model = lambda *a, **k: ("note", None, {"verdict": "good", "problems": []})
ch = M3._review_for_retry("j", {"inputs": {"image": str(tmp / "views.png")}}, {"problems": [], "note": ""},
                          tmp / "m.glb", rv, tmp, "b")
check(not ch.get("retry") and str(tmp / "m.glb") in rv, "good: no rebuild, the review is kept for later")
print(f"check_5458b (with merged rebuild): {ok} checks passed")
