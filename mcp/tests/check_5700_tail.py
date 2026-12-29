"""5.70.0, without a GPU: a tail with rings on one side only, and one that runs into a skirt without a clear end (BS-BARONESS)."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_5663_3d as C3  # noqa: E402
import check_paint_cleanup as PC  # noqa: E402
import check_tailfix as CT  # noqa: E402
import tailfix as TF  # noqa: E402

n = 0


def check(ok, msg=""):
    global n
    assert ok, msg
    n += 1


check(TF._tail_waist(np.array([.02, .05, .08, .09, .10, .10, .09, .08, .075, .08, .09, .11, .13])) == 8, "its thinnest band")
check(TF._tail_waist(np.linspace(.02, .3, 14)) is None, "a cone has no waist")
check(TF._tail_waist(np.array([.02, .05, .08, .09, .10, .10, .095, .09, .10, .12])) is None, "a slight dip is none")

tmp = Path(tempfile.mkdtemp())
side, fat, full, half = (tmp / x for x in ("side.png", "fat.glb", "full.glb", "half.glb"))
CT.side_drawing(side, True)
C3.fat_tail(fat)
m0 = trimesh.load(fat, force="mesh")             # each face on its own half of the colour map: none reaches across both
v, x_ = m0.vertices[m0.faces].reshape(-1, 3), np.repeat(m0.triangles_center[:, 0] > 0, 3)
uv = np.stack([0.03 + (v[:, 2] + 1.05) / 1.55 * 0.44 + np.where(x_, 0.5, 0.0), 1 - (0.04 + (1.65 - v[:, 1]) / 1.7 * 0.9)], axis=1)
m1 = trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=False)
m1.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
    baseColorTexture=Image.new("RGB", (512, 512), CT.FUR), metallicFactor=0.0, roughnessFactor=0.9))
m1.export(fat)
r = TF.rebuild_tail(fat, side, out=full, description=C3.RINGED, expected_legs=2)
check(r.get("repainted"), r)
r = TF.rebuild_tail(full, side, description=C3.RINGED, expected_legs=2)
check(not r.get("repainted"), f"rings all the way round are left alone: {r}")
for left in (True, False):                       # one half's paint goes back to plain fur
    shutil.copyfile(full, half)
    img = np.array(PC.tex_of(half)[0])
    w = img.shape[1]
    img[:, :w // 2] = CT.FUR if left else img[:, :w // 2]
    img[:, w // 2:] = img[:, w // 2:] if left else CT.FUR
    PC.write_tex(half, img)
    r = TF.rebuild_tail(half, side, description=C3.RINGED, expected_legs=2)
    check(r.get("repainted"), f"rings on one side only are painted: {r}")

# no clear end for the usual search: found by its waist, painted, never replaced
real, real_w = TF._tail_end, TF._tail_waist
end = TF.find_tail(fat)[0]["length"] / TF.TAIL_BAND
TF._tail_end, TF._tail_waist = lambda rs: (None, None, None), lambda rs: int(round(end))
check(TF.find_tail(fat) == [] and len(TF.find_tail(fat, waist=True)) >= 1, "only when asked")
TF._tail_end, TF._tail_waist = real, real_w
shutil.rmtree(tmp)
print(f"check_5700_tail: {n} checks passed")
