"""5.38.2: the paint clean-up after UltraTex, on synthetic boxes (no GPU, no network, no server).

- background bleed: a pure white patch in the "UltraTex" paint where the "Hi3D" paint is dark takes Hi3D's colour
  in hybrid_paint, with its dark outline; a white patch where Hi3D is light too stays (it is paint, not background)
- gutters: texels outside the UV islands take their NEAREST island texel, not the lightest neighbour
- reduce: a map baked at twice the size is reduced per island (no colour from across a gutter on a border texel)
- seams: a one-texel light rim along the islands' borders is mended, a drawn edge that runs on inwards is not
- invented detail: a striped patch that the drawing shows plain is repainted plain; stripes the drawing has stay

Run: python3 mcp/tests/check_paint_cleanup.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_hybrid_paint import T, box, make_glb  # noqa: E402

TEX = 256
CELLS = [0, 1, 2, 3, 4, 5]
FUR = (150, 95, 60)


def tex_of(glb):
    gltf, binary, pos, faces, uv, _n, img_i = T._load(Path(glb))
    img = np.asarray(T._image_array(gltf, binary, img_i).convert("RGB")).astype(np.float64)
    ys, xs, f, bary = T._texel_map(uv, faces, img.shape[0])
    ins = np.zeros(img.shape[:2], bool)
    ins[ys, xs] = True
    return img, ins, (gltf, binary, pos, faces, uv, img_i, ys, xs, f, bary)


def write_tex(glb, arr):
    gltf, binary, *_rest, img_i = T._load(Path(glb))
    T._write_glb(Path(glb), gltf, binary, {img_i: (T._png_bytes(Image.fromarray(arr.astype(np.uint8))), "image/png")})


def front_cell_box(ins):
    """Pixel box of the +Z side's island (cell 4 of the 3 x 2 atlas)."""
    S = ins.shape[0]
    x0, y0 = int((4 % 3) / 3 * S), int((4 // 3) / 2 * S)
    sub = ins[y0:y0 + S // 2, x0:x0 + S // 3]
    yy, xx = np.nonzero(sub)
    return x0 + xx.min(), y0 + yy.min(), x0 + xx.max() + 1, y0 + yy.max() + 1


def bleed(tmp: Path) -> None:
    ut, hi = tmp / "ut.glb", tmp / "hi.glb"
    make_glb(ut, CELLS, FUR)
    make_glb(hi, CELLS, (90, 60, 40))
    img, ins, _ = tex_of(ut)
    x0, y0, x1, y1 = front_cell_box(ins)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    img[cy - 10:cy + 10, cx - 12:cx + 12] = (20, 15, 10)          # dark outline round ...
    img[cy - 8:cy + 8, cx - 10:cx + 10] = 255                     # ... the baked background
    write_tex(ut, img)
    r = T.hybrid_paint(ut, hi, seen_from=["front"])
    after, _i, _ = tex_of(ut)
    patch = after[cy - 8:cy + 8, cx - 10:cx + 10]
    assert r["bleed"] > 0 and patch.min(axis=2).max() < 200, f"the white patch is gone ({patch.max()})"
    assert "white background" in r["note"]
    assert after[cy - 10:cy + 10, cx - 12:cx + 12].mean(2).min() > 50, "and its dark outline with it"
    assert abs(after[y0 + 4, x0 + 4].mean() - np.mean(FUR)) < 12, "the paint around it is UltraTex's still"
    # white paint over a light Hi3D surface is paint
    make_glb(ut, CELLS, FUR)
    make_glb(hi, CELLS, (235, 232, 228))
    img, ins, _ = tex_of(ut)
    img[cy - 8:cy + 8, cx - 10:cx + 10] = 255
    write_tex(ut, img)
    r = T.hybrid_paint(ut, hi, seen_from=["front"])
    after, _i, _ = tex_of(ut)
    assert r["bleed"] == 0 and after[cy, cx].min() > 240, "white where Hi3D is light too is kept"
    print("  background bleed ok")


def gutters_and_reduce(tmp: Path) -> None:
    rgb = np.zeros((40, 40, 3), np.float32)
    ins = np.zeros((40, 40), bool)
    ins[5:15, 5:15] = True
    ins[5:15, 20:30] = True
    rgb[5:15, 5:15] = (30, 30, 30)
    rgb[5:15, 20:30] = (240, 240, 240)
    rgb[~ins] = 255                                               # a bake's white background
    out = T._fill_gutters(rgb.copy(), ins)
    assert out[10, 16].max() == 30 and out[10, 18].max() == 240, "each gutter texel takes its nearest island"
    assert out[10, 3].max() == 30 and out[2, 25].max() == 240
    near = T._fill_gutters(rgb.copy(), ins, reach=2)
    assert near[10, 16].max() == 30 and near[35, 35].max() == 255, "reach limits how far"
    # reduce a 2x map per island: a white gutter never lands on a border texel
    g = tmp / "big.glb"
    make_glb(g, CELLS, FUR)
    img, ins, _ = tex_of(g)
    big = np.full((2 * TEX, 2 * TEX, 3), 255.0)
    gltf, binary, pos, faces, uv, _n, img_i = T._load(g)
    ys, xs, _f, _b = T._texel_map(uv, faces, 2 * TEX)
    big[ys, xs] = FUR
    write_tex(g, big)
    assert T.resize_colour_map(g, TEX) is True
    small, ins_s, _ = tex_of(g)
    assert small.shape[0] == TEX
    assert np.abs(small[ins_s] - np.array(FUR)).max() <= 1, "no white mixed into the islands' border texels"
    assert np.abs(small - np.array(FUR)).max() <= 1, "and the gutters carry the islands' colour"
    assert T.resize_colour_map(g, TEX) is False
    print("  gutters and per-island reduction ok")


def seams(tmp: Path) -> None:
    from scipy import ndimage
    g = tmp / "seam.glb"
    make_glb(g, CELLS, FUR)
    img, ins, _ = tex_of(g)
    d = ndimage.distance_transform_edt(ins)
    rim = ins & (d <= 1.01)
    img[rim] = (230, 225, 215)                                    # the bake's pale rim
    x0, y0, x1, y1 = front_cell_box(ins)
    img[y0:y1, x0:x0 + 6] = (20, 20, 20)                          # a drawn dark band that runs on inwards
    write_tex(g, img)
    share = T.mend_seams(g)
    after, _i, _ = tex_of(g)
    assert share > 0.5, share
    top = after[y0, (x0 + x1) // 2]
    assert np.abs(top - np.array(FUR)).max() <= 2, f"the pale rim is gone ({top})"
    assert after[(y0 + y1) // 2, x0 + 2].max() <= 25, "the drawn band stays"
    assert np.abs(after[y0 - 2, (x0 + x1) // 2] - np.array(FUR)).max() <= 2, "the gutter beside it follows"
    print("  seam rims ok")


def invented(tmp: Path) -> None:
    ut, hi = tmp / "iu.glb", tmp / "ih.glb"
    make_glb(ut, CELLS, FUR)
    make_glb(hi, CELLS, (120, 80, 55))
    for g, c in ((ut, FUR), (hi, (120, 80, 55))):                 # a 1024 map, as the builds have
        write_tex(g, np.full((1024, 1024, 3), c, np.float64))
    img, ins, _ = tex_of(ut)
    x0, y0, x1, y1 = front_cell_box(ins)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    for k in range(-28, 28, 4):                                   # a vent: fine dark stripes
        img[cy + k:cy + k + 2, cx - 36:cx + 36] = (60, 35, 20)
    write_tex(ut, img)
    # the drawing: the box's front (0.8 x 1.0), plain
    S = 512
    plain = np.full((S, S, 3), 255, np.uint8)
    w, h = int(0.8 * 0.8 * S), int(0.8 * S)
    bx, by = (S - w) // 2, (S - h) // 2
    plain[by:by + h, bx:bx + w] = FUR
    p_plain = tmp / "plain.png"
    Image.fromarray(plain).save(p_plain)
    r = T.drop_invented_detail(ut, hi, {"front": str(p_plain)}, out=tmp / "iu_out.glb")
    assert r["patches"] == 1 and r["views"] == ["front"], r
    after, _i, _ = tex_of(tmp / "iu_out.glb")
    patch = after[cy - 28:cy + 28, cx - 36:cx + 36]
    assert patch.std(axis=(0, 1)).max() < 6, f"the stripes are gone ({patch.std(axis=(0, 1))})"
    assert np.abs(patch.mean(axis=(0, 1)) - np.array(FUR)).max() < 30, "in the tone of the paint around"
    # the drawing has the stripes too: they stay
    striped = plain.copy()
    for k in range(-40, 40, 6):
        striped[S // 2 + k:S // 2 + k + 2, S // 2 - 45:S // 2 + 45] = (60, 35, 20)
    p_str = tmp / "striped.png"
    Image.fromarray(striped).save(p_str)
    r = T.drop_invented_detail(ut, hi, {"front": str(p_str)}, out=tmp / "iu_keep.glb")
    assert r["patches"] == 0, r
    print("  invented detail ok")


def unseen_marks(tmp: Path) -> None:
    """5.38.6: a small mark Hi3D paints on a side no drawing sees takes the colour round it; a long stripe across
    that side (a trim) and a mark on the seen side stay."""
    PURPLE, DARK, GOLD = (140, 80, 190), (95, 50, 140), (230, 180, 40)
    ut, hi = tmp / "m_ut.glb", tmp / "m_hi.glb"
    make_glb(ut, CELLS, PURPLE)
    make_glb(hi, CELLS, PURPLE)
    img, ins, (gltf, binary, pos, faces, uv, img_i, ys, xs, f, bary) = tex_of(hi)
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    p3 = (pos[faces[f]] * bary[:, :, None]).sum(1)
    back = fn[f][:, 2] < -0.99
    mark = back & (np.abs(p3[:, 0] - 0.1) < 0.06) & (np.abs(p3[:, 1] - 0.15) < 0.06)
    stripe = back & (np.abs(p3[:, 1] + 0.3) < 0.03)
    hi_img = img.copy()
    hi_img[ys[mark], xs[mark]] = DARK
    hi_img[ys[stripe], xs[stripe]] = GOLD
    write_tex(hi, hi_img)
    r = T.hybrid_paint(ut, hi, seen_from=["front"])
    assert r["marks"]["patches"] >= 1, r["marks"]
    after, _i, _ = tex_of(ut)
    m_col = after[ys[mark], xs[mark]].mean(0)
    s_col = after[ys[stripe], xs[stripe]].mean(0)
    assert np.abs(m_col - np.array(PURPLE)).max() < 20, ("the mark takes the colour round it", m_col)
    assert np.abs(s_col - np.array(GOLD)).max() < 30, ("the trim stays", s_col)
    print("  unseen marks ok", r["marks"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        bleed(tmp)
        gutters_and_reduce(tmp)
        seams(tmp)
        invented(tmp)
        unseen_marks(tmp)
    print("paint clean-up ok")
