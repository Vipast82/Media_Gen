"""5.38.9: eyes repainted sharp from the front drawing (eyes.repaint_eyes), on a synthetic head (no GPU).

- a box head whose colour map has two smeared grey eyes; a front drawing with two crisp eyes (white sclera, black
  pupil, catchlight) at the same places: both are repainted, and the texels there now carry the drawing's colours
- the same drawing with its eyes shifted a few percent: registration still lands them on the model's eyes (the
  texels under the model's eyes are repainted, and a front render of the result shows one pupil per eye: no
  double eye)
- a drawing with no eyes, and one with the eyes behind dark sunglasses lenses: skipped, file unchanged

Run: python3 mcp/tests/check_eyes.py"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import eyes as EY  # noqa: E402
import texproject as T  # noqa: E402

FUR = (150, 95, 60)
EYES = ((-0.45, 0.25), (0.45, 0.25))       # eye centres on the head's front face (model units)
SCALE, ORIGIN = 1024 / 2.4, 512             # drawing pixels per model unit, picture centre


def px(x, y):
    return ORIGIN + x * SCALE, ORIGIN - y * SCALE


def head_glb(path: Path) -> None:
    """A 2 x 2 x 1 box (front face at z = 0.5), its front face filling most of the colour map, the rest of the box
    squeezed into a corner; the front's paint has two smeared grey eyes."""
    m = trimesh.creation.box((2.0, 2.0, 1.0))
    v_, f_ = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=0.05)
    m = trimesh.Trimesh(v_, f_, process=False)
    m = trimesh.Trimesh(m.vertices[m.faces.reshape(-1)], np.arange(len(m.faces) * 3).reshape(-1, 3), process=False)
    v = m.vertices
    front = np.repeat(m.face_normals[:, 2] > 0.9, 3)
    uv = np.stack([0.04 + (v[:, 0] + 1.0) / 2.0 * 0.9, 0.04 + (v[:, 1] + 1.0) / 2.0 * 0.9], axis=1)
    uv[~front] = 0.97 + (v[~front][:, :2] + 1.0) / 2.0 * 0.02
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (1024, 1024), FUR), metallicFactor=0.0, roughnessFactor=0.9))
    m.export(path)
    # the smeared eyes, painted where the surface is (whatever way the exporter laid the UVs out)
    gltf, binary, pos, faces, uvs, _n, img_i = T._load(path)
    ys, xs, f, bary = T._texel_map(uvs, faces, 1024)
    p3 = (pos[faces[f]] * bary[:, :, None]).sum(1)
    tex = np.zeros((1024, 1024, 3), np.float32)
    tex[:] = FUR
    on = p3[:, 2] > 0.49
    for ex, ey in EYES:
        d = np.hypot((p3[:, 0] - ex) / 0.075, (p3[:, 1] - ey) / 0.05)
        smear = np.exp(-0.5 * (d / 0.9) ** 2) * on
        tex[ys, xs] = tex[ys, xs] * (1 - smear[:, None] * 0.8) + np.array([175, 175, 175]) * smear[:, None] * 0.8
        dk = np.exp(-0.5 * (np.hypot(p3[:, 0] - ex, p3[:, 1] - ey) / 0.03) ** 2) * on
        tex[ys, xs] = tex[ys, xs] * (1 - dk[:, None] * 0.6) + np.array([60, 60, 60]) * dk[:, None] * 0.6
    ins = np.zeros((1024, 1024), bool)
    ins[ys, xs] = True
    tex = T._fill_gutters(tex, ins)
    img = Image.fromarray(np.clip(tex + 0.5, 0, 255).astype(np.uint8))
    T._write_glb(path, gltf, binary, {img_i: (T._png_bytes(img), "image/png")})


def drawing(path: Path, kind: str, shift=(0.0, 0.0)) -> None:
    """The front drawing: the head (the box seen from the front), with crisp eyes ("eyes"), none ("none") or dark
    sunglasses lenses with faint eyes behind them ("lens"). shift moves the eyes (drawing pixels)."""
    im = Image.new("RGB", (1024, 1024), (200, 200, 205))
    d = ImageDraw.Draw(im)
    d.rectangle((*px(-1.0, 1.0), *px(1.0, -1.0)), fill=FUR)
    for ex, ey in EYES:
        cx, cy = px(ex, ey)
        cx, cy = cx + shift[0], cy + shift[1]
        if kind == "eyes":
            d.ellipse((cx - 32, cy - 21, cx + 32, cy + 21), fill=(70, 45, 30))                 # outline
            d.ellipse((cx - 29, cy - 18, cx + 29, cy + 18), fill=(250, 250, 250))              # sclera
            d.ellipse((cx - 13, cy - 13, cx + 13, cy + 13), fill=(10, 10, 10))                 # pupil
            d.ellipse((cx + 2, cy - 9, cx + 8, cy - 3), fill=(255, 255, 255))                  # catchlight
        elif kind == "lens":
            d.rectangle((cx - 70, cy - 45, cx + 70, cy + 45), fill=(15, 12, 10))
            d.rectangle((cx - 62, cy - 37, cx + 62, cy + 37), fill=(45, 32, 25))
            d.ellipse((cx - 13, cy - 13, cx + 13, cy + 13), fill=(25, 18, 14))
            d.ellipse((cx + 2, cy - 9, cx + 6, cy - 5), fill=(120, 110, 100))
    if kind == "lens":
        a, b = px(EYES[0][0], EYES[0][1]), px(EYES[1][0], EYES[1][1])
        d.rectangle((a[0] + 70, a[1] - 40, b[0] - 70, a[1] - 30), fill=(15, 12, 10))       # the bridge
    im.save(path)


def texels_at(glb: Path, pts):
    """The colour map's colour at the front-face texels nearest each (x, y) point of the front face."""
    gltf, binary, pos, faces, uv, _n, img_i = T._load(glb)
    tex = np.asarray(T._image_array(gltf, binary, img_i).convert("RGB")).astype(np.float32)
    ys, xs, f, bary = T._texel_map(uv, faces, tex.shape[0])
    p3 = (pos[faces[f]] * bary[:, :, None]).sum(1)
    on = p3[:, 2] > 0.49
    out = []
    for x, y in pts:
        d = np.where(on, np.hypot(p3[:, 0] - x, p3[:, 1] - y), 9.0)
        i = np.argsort(d)[:6]
        out.append(tex[ys[i], xs[i]].mean(0))
    return np.array(out)


def pupils(glb: Path, drawing_path: Path) -> list:
    """Dark pupil blobs in the front view of the painted model, counted round each eye."""
    gltf, binary, pos, faces, uv, _n, img_i = T._load(glb)
    tex = np.asarray(T._image_array(gltf, binary, img_i).convert("RGB")).astype(np.float32)
    img = np.asarray(Image.open(drawing_path).convert("RGB").resize((T.RES, T.RES)))
    right, down, toward = T._basis("front")
    xy0 = np.stack([pos @ right, pos @ down], axis=1)
    s, t, _iou = T._fit_view(xy0, -(pos @ toward), faces, T._drawing_mask(img))
    rend, _ids, _zb = EY._front_render(pos, faces, uv, tex, s, t)
    dark = ((rend @ EY._LUM) < 35).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark, connectivity=8)
    counts = []
    for ex, ey in EYES:
        cx, cy = np.array([ex, -ey]) * s + t        # the model's eye in the render (down = -y)
        near = [i for i in range(1, n) if st[i, 4] >= 30 and np.hypot(*(cen[i] - (cx, cy))) < 90]
        counts.append(len(near))
    return counts


def main() -> None:
    with tempfile.TemporaryDirectory() as dd:
        tmp = Path(dd)
        g = tmp / "head.glb"
        head_glb(g)
        crisp, shifted, none, lens = (tmp / n for n in ("crisp.png", "shifted.png", "none.png", "lens.png"))
        drawing(crisp, "eyes")
        drawing(shifted, "eyes", shift=(22.0, 14.0))
        drawing(none, "none")
        drawing(lens, "lens")
        f = EY.find_eyes(crisp)
        assert len(f["eyes"]) == 2 and f["eyes"][0]["r"] == f["eyes"][1]["r"], f
        for e, (ex, ey) in zip(sorted(f["eyes"], key=lambda e: e["x"]), EYES):
            x, y = px(ex, ey)
            assert abs(e["x"] - x) < 6 and abs(e["y"] - y) < 6, (e, x, y)
        before = texels_at(g, [(ex, ey) for ex, ey in EYES] + [(ex - 0.05, ey) for ex, ey in EYES])
        assert before[:2].mean() > 60 and before[2:].mean() < 200, "the model's eyes start smeared grey"
        # crisp eyes at the same places: both repainted, pupil black and sclera white on the texels
        out = tmp / "crisp.glb"
        r = EY.repaint_eyes(g, crisp, out=out)
        assert r["eyes"] == 2 and r["note"] and not r["skipped"], r
        after = texels_at(out, [(ex, ey) for ex, ey in EYES] + [(ex - 0.05, ey) for ex, ey in EYES])
        assert (after[:2] < 40).all(), ("pupil texels take the drawing's black", after[:2])
        assert (after[2:] > 220).all(), ("sclera texels take the drawing's white", after[2:])
        far = texels_at(out, [(0.0, -0.6), (0.8, 0.8)])
        assert np.abs(far - np.array(FUR)).max() < 4, "texels away from the eyes keep their paint"
        assert pupils(out, crisp) == [1, 1], pupils(out, crisp)
        # eyes drawn a few percent off: registration lands them on the model's eyes, one pupil each
        out2 = tmp / "shifted.glb"
        r = EY.repaint_eyes(g, shifted, out=out2)
        assert r["eyes"] == 2, r
        after = texels_at(out2, [(ex, ey) for ex, ey in EYES])
        assert (after < 40).all(), ("the drawn pupils land on the model's eyes", after, r["detail"])
        assert pupils(out2, shifted) == [1, 1], ("no double eye", pupils(out2, shifted))
        # no eyes in the drawing / eyes behind dark lenses: nothing changes
        raw = g.read_bytes()
        r = EY.repaint_eyes(g, none)
        assert r["eyes"] == 0 and r["skipped"] and g.read_bytes() == raw, r
        r = EY.repaint_eyes(g, lens)
        assert r["eyes"] == 0 and "lens" in r["skipped"] and g.read_bytes() == raw, r
        r = EY.repaint_eyes(g, lens, out=tmp / "lens.glb")
        assert not (tmp / "lens.glb").exists()
    print("eyes ok")


if __name__ == "__main__":
    main()
