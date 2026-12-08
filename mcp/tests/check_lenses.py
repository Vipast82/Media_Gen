"""5.38.5: lenses in open glasses rims (texproject.find_lenses / cap_lenses), on a synthetic head (no GPU).

- a head with two open rectangular rims in front of it: both openings are found from the front
- with a front drawing that shows dark, even lenses, a lens is added in each, set back inside the rim and
  showing the face painted straight behind it, darkened to the drawing's tint; the old triangles stay
- with a drawing that shows the eyes through the rims (see-through), nothing is added
- the head alone: no lens

Run: python3 mcp/tests/check_lenses.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import texproject as T  # noqa: E402

FUR = (150, 95, 60)


def rim(cx, cy, w, h, t, z, d):
    """A rectangular frame of four bars round (cx, cy), t thick, from z to z + d."""
    parts = []
    for (x, y, sx, sy) in ((cx, cy + h / 2, w + t, t), (cx, cy - h / 2, w + t, t),
                           (cx - w / 2, cy, t, h + t), (cx + w / 2, cy, t, h + t)):
        b = trimesh.creation.box((sx, sy, d))
        b.apply_translation((x, y, z + d / 2))
        parts.append(b)
    return parts


def head_glb(path: Path, glasses: bool) -> None:
    parts = [trimesh.creation.box((2.0, 2.0, 1.0))]                    # front face at z = 0.5
    if glasses:
        parts += rim(-0.45, 0.25, 0.6, 0.4, 0.03, 0.58, 0.03)          # rims standing off the face
        parts += rim(0.45, 0.25, 0.6, 0.4, 0.03, 0.58, 0.03)
        bridge = trimesh.creation.box((0.3, 0.03, 0.03))
        bridge.apply_translation((0, 0.42, 0.595))
        parts.append(bridge)
    m = trimesh.util.concatenate(parts)
    v_, f_ = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=0.05)   # small triangles, like a model's
    m = trimesh.Trimesh(v_, f_, process=False)
    m = trimesh.Trimesh(m.vertices[m.faces.reshape(-1)], np.arange(len(m.faces) * 3).reshape(-1, 3), process=False)
    v = m.vertices
    uv = np.stack([0.05 + (v[:, 0] + 1.0) / 2.0 * 0.45, 0.05 + (v[:, 1] + 1.0) / 2.0 * 0.45], axis=1)  # left part
    img = Image.new("RGB", (256, 256), FUR)
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=img, metallicFactor=0.0, roughnessFactor=0.9))
    m.export(path)


def drawing(path: Path, lens) -> None:
    """The front drawing: the head (the box seen from the front fills x, y in -1.06..1.06 of the frame)."""
    im = Image.new("RGB", (1024, 1024), (200, 200, 205))
    d = ImageDraw.Draw(im)
    s, o = 1024 / 2.4, 512

    def px(x, y):
        return o + x * s, o - y * s
    d.rectangle((*px(-1.0, 1.0), *px(1.0, -1.0)), fill=FUR)
    for cx in (-0.45, 0.45):
        x0, y0 = px(cx - 0.33, 0.25 + 0.23)
        x1, y1 = px(cx + 0.33, 0.25 - 0.23)
        d.rectangle((x0, y0, x1, y1), fill=(20, 20, 20))
        ix0, iy0 = px(cx - 0.27, 0.25 + 0.17)
        ix1, iy1 = px(cx + 0.27, 0.25 - 0.17)
        if lens == "dark":
            d.rectangle((ix0, iy0, ix1, iy1), fill=(40, 28, 20))
        else:                                                           # see-through: fur and an eye
            d.rectangle((ix0, iy0, ix1, iy1), fill=FUR)
            ex, ey = px(cx, 0.25)
            d.ellipse((ex - 40, ey - 40, ex + 40, ey + 40), fill=(250, 250, 250))
            d.ellipse((ex - 18, ey - 18, ex + 18, ey + 18), fill=(10, 10, 10))
    im.save(path)


def main() -> None:
    with tempfile.TemporaryDirectory() as dd:
        tmp = Path(dd)
        g, plain = tmp / "g.glb", tmp / "plain.glb"
        head_glb(g, True)
        head_glb(plain, False)
        dark, clear = tmp / "dark.png", tmp / "clear.png"
        drawing(dark, "dark")
        drawing(clear, "clear")
        f = T.find_lenses(g, dark)
        assert len(f["holes"]) == 2 and all(h["solid"] for h in f["holes"]), [
            {k: h[k] for k in h if k != "mask"} for h in f["holes"]]
        assert sorted(h["x"] for h in f["holes"])[0] < 0.5 < sorted(h["x"] for h in f["holes"])[1]
        assert not T.find_lenses(plain, dark)["holes"], "a plain head has no lens openings"
        gltf0, b0, pos0, faces0, uv0, _n0, img0 = T._load(g)
        tex0 = np.asarray(T._image_array(gltf0, b0, img0).convert("RGB"))
        out = tmp / "capped.glb"
        r = T.cap_lenses(g, dark, out=out)
        assert r["lenses"] == 2 and "2 lenses" in r["note"], r
        gltf1, b1, pos1, faces1, uv1, _n1, img1 = T._load(out)
        assert len(faces1) > len(faces0) and np.allclose(pos1[:len(pos0)], pos0) and \
            np.array_equal(faces1[:len(faces0)], faces0), "the old triangles stay as they were"
        tex1 = np.asarray(T._image_array(gltf1, b1, img1).convert("RGB"))
        # each lens point shows the face straight behind it: its UV is on the head's front (+Z) side
        new_uv = uv1[len(pos0):]
        fz = np.cross(pos0[faces0[:, 1]] - pos0[faces0[:, 0]], pos0[faces0[:, 2]] - pos0[faces0[:, 0]])
        front_f = faces0[(fz[:, 2] > 0) & (pos0[faces0].mean(1)[:, 2] > 0.49) & (pos0[faces0].mean(1)[:, 2] < 0.51)]
        fu = uv0[front_f].reshape(-1, 2)
        lo_, hi_ = fu.min(0) - 1e-3, fu.max(0) + 1e-3
        assert ((new_uv >= lo_) & (new_uv <= hi_)).all(1).mean() > 0.9, "the lens samples the face behind it"
        diff = np.abs(tex1.astype(int) - tex0.astype(int)).max(2) > 3
        assert 0 < diff.mean() < 0.1, ("only the face behind the lenses is darkened", diff.mean())
        assert tex1[diff].mean() < tex0[diff].mean() * 0.6, "darkened toward the drawing's tint"
        new_pos = pos1[len(pos0):]
        assert (new_pos[:, 2] > 0.5).all() and (new_pos[:, 2] < 0.64).all(), "lenses sit in the rims, off the face"
        lens_f = faces1[len(faces0):]
        fn = np.cross(pos1[lens_f[:, 1]] - pos1[lens_f[:, 0]], pos1[lens_f[:, 2]] - pos1[lens_f[:, 0]])
        assert (fn[:, 2] > 0).all(), "every lens triangle faces the front (engines cull back faces)"
        # the lens covers the opening seen from the front
        f2 = T.find_lenses(out, dark)
        assert not f2["holes"], "no opening is left"
        # see-through glasses: nothing added
        r = T.cap_lenses(g, clear, out=tmp / "clear.glb")
        assert r["lenses"] == 0 and r["open"] == 2, r
        assert not (tmp / "clear.glb").exists()
    print("lenses ok")


if __name__ == "__main__":
    main()
