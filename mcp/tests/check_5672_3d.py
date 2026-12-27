"""5.67.2, without a GPU: the eyes in a front drawing told from what looks like them (spikes, black button eyes, a curler net
beside the head), found on a model whose head sits elsewhere, both repainted or neither; rings on a tail with faint bands."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_eyes as CE  # noqa: E402
import eyes as E  # noqa: E402
import tailfix as TF  # noqa: E402
import texproject as T  # noqa: E402

n = 0


def check(ok, msg=""):
    global n
    assert ok, msg
    n += 1


tmp = Path(tempfile.mkdtemp())


def near(found, points, tol=14) -> bool:
    return any(all(np.hypot(e["x"] - x, e["y"] - y) < tol for e, (x, y) in zip(p, points)) for p in found["pairs"])


# ------------------------------------------------------------------ which spots of the drawing are eyes
want = [CE.px(*e) for e in CE.EYES]
im = Image.new("RGB", (1024, 1024), "white")
d = ImageDraw.Draw(im)
d.rectangle((*CE.px(-1.0, 1.0), *CE.px(1.0, -1.0)), fill=CE.FUR)
for x, y in want:
    d.ellipse((x - 18, y - 28, x + 18, y + 28), fill=(12, 12, 12))
    d.ellipse((x - 2, y - 14, x + 5, y - 7), fill=(250, 250, 250))
f = E.find_eyes(np.asarray(im))
check(near(f, want) and not f["lens"], f"button eyes are eyes, not dark lenses: {f}")
plain = Image.new("RGB", (1024, 1024), "white")
d = ImageDraw.Draw(plain)
d.rectangle((*CE.px(-1.0, 1.0), *CE.px(1.0, -1.0)), fill=CE.FUR)
for x, y in want:
    d.ellipse((x - 18, y - 28, x + 18, y + 28), fill=(12, 12, 12))
check(not E.find_eyes(np.asarray(plain))["pairs"], "two dark spots without a highlight are not")
CE.drawing(tmp / "net.png", "eyes")
net = Image.open(tmp / "net.png")
ImageDraw.Draw(net).rectangle((CE.px(1.0, 0)[0] + 8, want[0][1] - 30, 1015, want[0][1] + 30), fill=(230, 90, 150))
check(near(E.find_eyes(np.asarray(net)), want), "something beside the head does not move its middle")

# ------------------------------------------------------------------ where they are on the model
glb = tmp / "head.glb"
CE.head_glb(glb)
front = tmp / "front.png"
CE.drawing(front, "eyes")
two = Image.open(front)
d = ImageDraw.Draw(two)
low = [CE.px(-0.45, 0.0), CE.px(0.45, 0.0)]
for x, y in low:                                # a second pair that the model does not have there
    d.ellipse((x - 32, y - 21, x + 32, y + 21), fill=(30, 25, 20))
    d.ellipse((x - 29, y - 18, x + 29, y + 18), fill=(255, 255, 255))
    d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=(10, 10, 10))
two.save(tmp / "two.png")
f = E.find_eyes(tmp / "two.png")
check(near(f, want) and near(f, low), "both pairs are found")
r = E.repaint_eyes(glb, tmp / "two.png", out=tmp / "two.glb")
check(r["eyes"] == 2 and all(abs(q["drawing"][1] - want[0][1]) < 14 for q in r["detail"]), f"the pair on the model is taken: {r}")

g, b, pos, faces, uv, _n, i = T._load(glb)
bare = np.zeros_like(np.asarray(T._image_array(g, b, i).convert("RGB")))
bare[:] = CE.FUR
T._write_glb(tmp / "bare.glb", g, b, {i: (T._png_bytes(Image.fromarray(bare)), "image/png")})
before = (tmp / "bare.glb").read_bytes()
r = E.repaint_eyes(tmp / "bare.glb", front)
check(not r["eyes"] and r["skipped"] and (tmp / "bare.glb").read_bytes() == before, f"no eyes on the model: nothing is painted {r}")

# one right eye beside a smeared one: both are painted
r = E.repaint_eyes(glb, front, out=tmp / "good.glb")
check(r["eyes"] == 2, r)
check(E.repaint_eyes(tmp / "good.glb", front, out=tmp / "x.glb")["eyes"] == 0, "right eyes are left alone")
gg, gb, *_r = T._load(tmp / "good.glb")
g, b, *_r = T._load(glb)
a, c = (np.asarray(T._image_array(q, w, i).convert("RGB")).copy() for q, w in ((gg, gb), (g, b)))
ys, xs, fc, bary = T._texel_map(uv, faces, a.shape[0])
right_half = (pos[faces[fc]] * bary[:, :, None]).sum(1)[:, 0] > 0
a[ys[right_half], xs[right_half]] = c[ys[right_half], xs[right_half]]
T._write_glb(tmp / "half.glb", g, b, {i: (T._png_bytes(Image.fromarray(a)), "image/png")})
check(E.repaint_eyes(tmp / "half.glb", front, out=tmp / "x.glb")["eyes"] == 2, "never one new eye beside an old one")

# ------------------------------------------------------------------ rings
rings = np.array([90.0] * 3 + [55] * 8 + [80] * 8)
check(TF._ring_strength(np.linspace(70, 105, 13)) < 0.01, "a tail that only gets lighter has no rings")
faint = np.array([77, 87, 86, 90, 89, 91, 87, 87, 102, 74, 89, 102, 105.0])       # the Baroness's, measured
check(TF._ring_swings(faint) == 3 and TF._ring_strength(faint) < TF.RING_FAINT * TF._ring_strength(rings), "faint bands are no rings")
cols = np.repeat(rings[:, None], 3, axis=1)
wide = TF._whole_rings(cols, cols)
check(len(wide) == len(cols) + 1 and TF._ring_swings(wide.mean(1)) == 2, "the ring cut off by a skirt is made half a ring wide")
check(TF._whole_rings(cols[:3], cols) is not None and len(TF._whole_rings(cols[:3], cols)) == 3, "a plain tail stays as drawn")
shutil.rmtree(tmp)
print(f"check_5672_3d: {n} checks passed")
