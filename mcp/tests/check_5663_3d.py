"""5.66.3: what was still wrong in the eight builds on 5.66.2, without a GPU: a tail that is only a stub (the King), a
ringed tail painted plain (the Baroness), a patch of another part's colour on plain skin (the Rhino), a rabbit drawn
with a long tail, and corrections of the reference picture that waited for a check that never fired."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_tailfix as CT  # noqa: E402
import parts3d as P  # noqa: E402
import tailfix as TF  # noqa: E402
import texproject as T  # noqa: E402

n = 0
RINGED = "an upright raccoon with one ringed tail"


def check(ok, msg=""):
    global n
    assert ok, msg
    n += 1


tmp = Path(tempfile.mkdtemp())

# ------------------------------------------------------------------ a tail that is a stub, or not there at all
side, plain = tmp / "side.png", tmp / "plain.glb"
CT.side_drawing(side, True)
CT.body_glb(plain, False)
before = plain.read_bytes()
r = TF.rebuild_tail(plain, side, description="an upright creature")
check(not r["rebuilt"] and plain.read_bytes() == before, "no tail named: nothing is added")
out = tmp / "with_tail.glb"
r = TF.rebuild_tail(plain, side, out=out, description=RINGED)
check(r["rebuilt"] and r["removed_faces"] == 0 and "short of the drawn one" in r["note"], r)
g0, _b, pos0, faces0, *_ = T._load(plain)
g1, b1, pos1, faces1, uv1, nrm1, img1 = T._load(out)
new = faces1[len(faces0):]
tv = pos1[np.unique(new)]
check(np.array_equal(faces1[:len(faces0)], faces0), "the model's own triangles all stay")
check(tv[:, 2].min() < -0.75 and abs(float(np.median(tv[:, 0]))) < 0.05, ("behind the body, on its midline", tv.min(0)))
check(tv[:, 2].max() > -0.33, "its root is inside the body")
fn = np.cross(pos1[new[:, 1]] - pos1[new[:, 0]], pos1[new[:, 2]] - pos1[new[:, 0]])
check((np.einsum("ij,ij->i", fn, nrm1[new].mean(1)) > 0).all(), "every new triangle faces outward")
sx, sy, sw, sh = r["strip"]
tex = np.asarray(T._image_array(g1, b1, img1).convert("L")).astype(float)
check(TF._ring_swings(tex[sy + sh // 2, sx: sx + TF.STRIP_RING_W]) >= 2, "with the drawn rings")
import json  # noqa: E402
json.dumps(r)                                    # a result that cannot be stored fails the job
again = tmp / "again.glb"
r2 = TF.rebuild_tail(out, side, out=again, description=RINGED)
check(not r2["rebuilt"], ("a second pass leaves the new tail alone", r2))

# ------------------------------------------------------------------ a ringed tail that was painted plain
fat = tmp / "fat.glb"


def fat_tail(path: Path, upto: float = 1.0) -> None:
    """CT's body with the tail its side drawing shows (a little thinner), all in one fur colour; upto: only the first
    part of it."""
    from skimage.measure import marching_cubes
    lo, hi, k = np.array([-0.7, -0.02, -1.05]), np.array([0.7, 1.65, 0.5]), 80
    g = np.stack(np.meshgrid(*[np.linspace(lo[i], hi[i], k) for i in range(3)], indexing="ij"), -1)
    q = (g - np.array([0.0, 0.8, 0.0])) / np.array([0.38, 0.8, 0.34])
    d = (np.linalg.norm(q, axis=-1) - 1.0) * 0.34
    for t in np.linspace(0, upto, 24):
        c = np.array([0.0, 0.36 + 0.06 * np.sin(np.pi * t) - 0.12 * t, -0.25 - 0.62 * t])
        d = np.minimum(d, np.linalg.norm(g - c, axis=-1) - 0.09 * (1.0 - 0.45 * t ** 3))
    v, f, _n, _ = marching_cubes(d, 0.0, spacing=tuple((hi - lo) / (k - 1)))
    m = trimesh.Trimesh(v + lo, f[:, ::-1], process=True)
    if m.volume < 0:
        m.invert()
    # left and right half beside each other, so that no two places share a texel
    x, y, z = m.vertices.T
    uv = np.stack([0.03 + (z + 1.05) / 1.55 * 0.44 + np.where(x > 0, 0.5, 0.0), 0.04 + (1.65 - y) / 1.7 * 0.9], axis=1)
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (512, 512), CT.FUR), metallicFactor=0.0, roughnessFactor=0.9))
    m.export(path)


fat_tail(fat)
before = fat.read_bytes()
r = TF.rebuild_tail(fat, side, description="an upright raccoon with one bushy tail")
check(not r["rebuilt"] and fat.read_bytes() == before, ("no rings named: left as painted", r))
out = tmp / "rings.glb"
r = TF.rebuild_tail(fat, side, out=out, description=RINGED)
check(r["rebuilt"] and r.get("repainted") and "shape was kept" in r["note"], r)
json.dumps(r)
m0, m1 = TF._mesh(fat), TF._mesh(out)
check(np.allclose(m0["pos"], m1["pos"]) and np.array_equal(m0["faces"], m1["faces"]), "the shape is the same")
c = TF.find_tail(out, m1)[0]
check(TF._ring_swings(TF._band_tones(m1, c)) >= 2, "the model's tail has rings now")
tex = np.asarray(T._image_array(m1["gltf"], m1["binary"], m1["img_i"]).convert("RGB")).astype(int)
check(np.abs(tex[320:460, 40:200] - np.array(CT.FUR)).max() <= 2, "the head's paint is untouched")
check(TF._ring_swings(np.array([10, 90, 20, 80.0])) == 3 and TF._ring_swings(np.array([10, 20, 12, 22.0])) == 0, "swings")
# 5.67.1: the King's real stub was long enough to be found as a tail, and was then left as it was
stub = tmp / "stub.glb"
fat_tail(stub, 0.45)
check(TF.find_tail(stub) and TF.find_tail(stub)[0]["length"] >= TF.TAIL_MIN_LEN, "this stub is found as a tail")
r = TF.rebuild_tail(stub, side, out=tmp / "stub_out.glb", description=RINGED, expected_legs=2)
check(r["rebuilt"] and "stub" in r["note"] and r["removed_faces"] == 0, r)
r = TF.rebuild_tail(stub, side, out=tmp / "stub_out4.glb", description=RINGED, expected_legs=4)
check(not (r["rebuilt"] and "stub" in (r["note"] or "")), "only on an upright character")

for d, want in (("one ringed tail", True), ("a tail with dark rings", True), ("striped tail", True),
                ("a tail. A ring on its finger", False), ("a bushy tail", False)):
    check(bool(TF._RINGED.search(d)) == want, d)

# ------------------------------------------------------------------ a patch of a colour no drawing shows there
RED, SKIN = (200, 30, 25), (150, 140, 130)


def ball(path: Path, patch: bool) -> None:
    s = trimesh.creation.uv_sphere(radius=0.5, count=(48, 48))
    half = s.triangles_center[:, 2] > 0          # front and back lie beside each other in the colour map
    m = trimesh.util.concatenate([s.submesh([np.nonzero(k)[0]], append=True) for k in (half, ~half)])
    front = np.arange(len(m.vertices)) < len(s.submesh([np.nonzero(half)[0]], append=True).vertices)
    x, y, _z = m.vertices.T
    uv = np.stack([np.where(front, 0.25, 0.75) + np.where(front, x, -x) * 0.42, 0.5 + y * 0.9], axis=1)
    m.apply_scale((1.0, 1.0, 0.7))
    im = Image.new("RGB", (512, 512), SKIN)
    if patch:                                    # on the back, to one side
        ImageDraw.Draw(im).ellipse((400, 230, 424, 254), fill=RED)
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=im, metallicFactor=0.0, roughnessFactor=0.9))
    m.export(path)


def drawing(path: Path, dot=None) -> Path:
    im = Image.new("RGB", (512, 512), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((56, 56, 456, 456), fill=SKIN)
    if dot:
        d.ellipse(dot, fill=RED)
    im.save(path)
    return path


def reds(path: Path) -> int:
    g, b, *_rest, i = T._load(path)
    a = np.asarray(T._image_array(g, b, i).convert("RGB")).astype(int)
    return int((a[..., 0] - a[..., 1] > 60).sum())


patchy = tmp / "patchy.glb"
ball(patchy, True)
had = reds(patchy)
check(had > 300, had)
clean = {"front": drawing(tmp / "f.png"), "back": drawing(tmp / "b.png")}
done = tmp / "done.glb"
shutil.copy(patchy, done)
r = T.drop_stray_colour(done, clean)
check(r["patches"] == 1 and r["views"] == ["back"] and reds(done) == 0, (r, reds(done)))
# the same patch where the back drawing has one stays, and so does a model without any
g_, _b, pos, *_ = T._load(patchy)
box = None
for cx in (150, 200, 312, 362):                  # wherever the back view puts it, one of these drawings shows it
    shown = {**clean, "back": drawing(tmp / f"b{cx}.png", (cx - 22, 180, cx + 22, 332))}
    shutil.copy(patchy, done)
    if T.drop_stray_colour(done, shown)["patches"] == 0:
        box = cx
        check(reds(done) == had, "a drawn patch stays")
        break
check(box is not None, "a patch the drawing shows is not taken out")
ball(done, False)
before = done.read_bytes()
check(T.drop_stray_colour(done, clean)["patches"] == 0 and done.read_bytes() == before, "nothing to do, nothing written")

# ------------------------------------------------------------------ short tails, and corrected pictures
check(P.short_tail("a crouched rabbit with a small round fluffy white tail", "rabbit") == "small, round, fluffy, white", "its words")
check(P.short_tail("a rabbit matriarch in a shawl", "rabbit") == "small, round, fluffy", "a rabbit's, when nothing is said")
check(P.short_tail("a rabbit with a long tail", "rabbit") is None and P.short_tail("a fox, long bushy white tail", "fox") is None
      and P.short_tail("a rhino with a thin tail", "rhino") is None, "other tails are the sheet's")


two = P.straighten("bison", "a bison, two white horns")
check("one eye and one horn to be seen" in two and "Remove the far eye and the far horn" in two and "ear" not in two.split("Keep")[0]
      .replace("near", ""), two)


def figure(path: Path, head: int, size: int = 0) -> str:
    im = Image.new("RGB", (400, 400), "white")
    d = ImageDraw.Draw(im)
    d.rectangle((100, 180, 300, 320 - size), fill=SKIN)
    d.ellipse((60, head, 130, head + 70), fill=SKIN)
    im.save(path)
    return str(path)


a = figure(tmp / "a.png", 140)
check(P.still_the_same(a, figure(tmp / "a2.png", 150)), "a moved head is the same picture")
im = Image.new("RGB", (400, 400), "white")
ImageDraw.Draw(im).ellipse((180, 40, 260, 380), fill=SKIN)
im.save(tmp / "other.png")
check(not P.still_the_same(a, str(tmp / "other.png")), "another animal is not")
check(not P.still_the_same(a, str(tmp / "missing.png")), "and a picture that is not there is not used")
shutil.rmtree(tmp)
print(f"check_5663_3d: {n} checks passed")
