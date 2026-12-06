"""Check of texproject.paint_from_views' texture set 1 (extra views, outline warp, drift repaint, palette snap) on a
synthetic box model and synthetic drawings (no GPU, no network, no server). Run:  python mcp/tests/check_texproject.py"""
import io
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "mcp" / "build"))
import texproject as T  # noqa: E402

DIRS = {"+x": (0, 1), "-x": (0, -1), "+y": (1, 1), "-y": (1, -1), "+z": (2, 1), "-z": (2, -1)}
TEX = 256


def box(half=(0.5, 0.8, 0.4), n=8):
    """A box, each side its own UV island (3 x 2 atlas with gutters), each side an n x n grid of quads.
    Returns positions, normals, uvs, faces (int), side name per vertex, and the UV cell of each side."""
    pos, nrm, uvs, faces, side, cells = [], [], [], [], [], {}
    for k, (name, (ax, sg)) in enumerate(DIRS.items()):
        u_ax, v_ax = [a for a in range(3) if a != ax]
        cx, cy = (k % 3) / 3.0, (k // 3) / 2.0
        cells[name] = (cx + 0.02, cy + 0.02, cx + 1 / 3 - 0.02, cy + 0.5 - 0.02)
        base = len(pos)
        for i in range(n + 1):
            for j in range(n + 1):
                p = [0.0, 0.0, 0.0]
                p[ax] = sg * half[ax]
                p[u_ax] = (-1 + 2 * i / n) * half[u_ax]
                p[v_ax] = (-1 + 2 * j / n) * half[v_ax]
                q = [0.0, 0.0, 0.0]
                q[ax] = float(sg)
                pos.append(p)
                nrm.append(q)
                x0, y0, x1, y1 = cells[name]
                uvs.append([x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * j / n])
                side.append(name)
        for i in range(n):
            for j in range(n):
                a = base + i * (n + 1) + j
                b, c, d = a + n + 1, a + n + 2, a + 1
                faces += [[a, b, c], [a, c, d]]
    return (np.array(pos, np.float32), np.array(nrm, np.float32), np.array(uvs, np.float32),
            np.array(faces, np.uint32), side, cells)


def write_glb(path: Path, pos, nrm, uvs, faces, tex: np.ndarray):
    buf = io.BytesIO()
    Image.fromarray(tex.astype(np.uint8)).save(buf, format="PNG")
    blobs = [pos.tobytes(), nrm.tobytes(), uvs.tobytes(), faces.reshape(-1).tobytes(), buf.getvalue()]
    views, data = [], bytearray()
    for b in blobs:
        while len(data) % 4:
            data.append(0)
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(b)})
        data += b
    while len(data) % 4:
        data.append(0)
    gltf = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3,
                                    "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0, "sampler": 0}], "samplers": [{}],
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uvs), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": faces.size, "type": "SCALAR"}],
        "bufferViews": views, "buffers": [{"byteLength": len(data)}]}
    js = json.dumps(gltf).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(data)))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(data), 0x004E4942) + bytes(data))


def read_tex(path: Path) -> np.ndarray:
    gltf, binary = T._read_glb(path)
    bv = gltf["bufferViews"][gltf["images"][0]["bufferView"]]
    s = bv.get("byteOffset", 0)
    return np.asarray(Image.open(io.BytesIO(binary[s: s + bv["byteLength"]])).convert("RGB")).astype(np.float32)


def drawing(pos, faces, side, view, colours, path: Path, shift=(0, 0), fill=None):
    """A framed drawing of the box from `view`: each side in its colour (or fill(side, x, y) -> rgb), white
    background, the model spanning ~70 % of the frame; drawn with texproject's own camera and z-buffer."""
    r, d, tw = T._basis(view)
    xy0 = np.stack([pos @ r, pos @ d], 1).astype(np.float64)
    dep = -(pos @ tw).astype(np.float64)
    lo, hi = xy0.min(0), xy0.max(0)
    s = 0.7 * T.RES / float((hi - lo).max())
    t = T.RES / 2 - s * (lo + hi) / 2 + np.array(shift)
    ids, _ = T._render(xy0 * s + t, dep, faces.astype(np.int64), T.RES)
    img = np.full((T.RES, T.RES, 3), 255, np.uint8)
    yy, xx = np.nonzero(ids >= 0)
    fs = np.array([side[faces[i, 0]] for i in range(len(faces))])
    names = fs[ids[yy, xx]]
    for nm in set(names):
        m = names == nm
        if fill is not None:
            img[yy[m], xx[m]] = fill(nm, xx[m], yy[m])
        else:
            img[yy[m], xx[m]] = colours.get(nm, (128, 128, 128))
    Image.fromarray(img).save(path)
    return path


def side_colour(tex, cells, name, inner=0.25):
    x0, y0, x1, y1 = cells[name]
    a = tex[int((y0 + (y1 - y0) * inner) * TEX): int((y1 - (y1 - y0) * inner) * TEX),
            int((x0 + (x1 - x0) * inner) * TEX): int((x1 - (x1 - x0) * inner) * TEX)]
    return np.median(a.reshape(-1, 3), axis=0), a.reshape(-1, 3).std(0).mean()


def de(a, b):
    return float(np.linalg.norm(T._lab(np.array([a], np.float32))[0] - T._lab(np.array([b], np.float32))[0]))


def check_cameras():
    expect = {"front": (0, 0, 1), "left": (1, 0, 0), "back": (0, 0, -1), "right": (-1, 0, 0),
              "front_left": (0.7071, 0, 0.7071), "back_left": (0.7071, 0, -0.7071),
              "back_right": (-0.7071, 0, -0.7071), "front_right": (-0.7071, 0, 0.7071), "top": (0, 1, 0)}
    for v, tw in expect.items():
        r, d, t = T._basis(v)
        assert np.allclose(t, tw, atol=1e-3), (v, t)
        assert np.allclose(np.cross(r, d), -t, atol=1e-9), v              # one proper camera frame
        if v != "top":
            assert np.allclose(d, (0, -1, 0)), v                            # Y up in every side view
    assert np.allclose(T._basis("top")[1], (0, 0, 1))                       # front at the bottom of the top view
    assert np.allclose(T._basis("front-left")[2], T._basis("front_left")[2])
    assert np.allclose(T._camera("left")[1], (1, 0, 0))                     # the old two-vector form still works
    print("ok cameras")


def check_fit():
    pos, nrm, uvs, faces, side, cells = box()
    with tempfile.TemporaryDirectory() as td:
        p = drawing(pos, faces, side, "front_right", {n: (200, 60, 60) for n in DIRS}, Path(td) / "d.png")
        img = np.asarray(Image.open(p).convert("RGB"))
        r, d, tw = T._basis("front_right")
        xy0 = np.stack([pos @ r, pos @ d], 1).astype(np.float64)
        s, t, iou = T._fit_view(xy0, -(pos @ tw).astype(np.float64), faces.astype(np.int64), T._drawing_mask(img))
        assert iou > 0.95, iou
    print("ok fit", round(iou, 3))


def check_warp():
    h = T.RES
    yy, xx = np.mgrid[0:h, 0:h]
    sil = ((xx - 512) ** 2 + (yy - 512) ** 2) < 300 ** 2
    tgt = ((xx - 520) / 318.0) ** 2 + ((yy - 506) / 290.0) ** 2 < 1
    out = T._align_warp(sil, tgt)
    assert out is not None
    mx, my, after, shift = out
    before = T._iou(sil, tgt)
    assert after > before + 0.02 and shift <= T.WARP_MAX + 1e-3, (before, after, shift)
    assert T._align_warp(sil, sil) is None                                  # nothing to gain: no bend
    far = ((xx - 512) ** 2 + (yy - 512) ** 2) < 200 ** 2                    # a much smaller outline: bend is capped
    o2 = T._align_warp(sil, far)
    assert o2 is None or o2[3] <= T.WARP_MAX + 1e-3
    print("ok warp", round(before, 3), "->", round(after, 3))


def check_palette():
    rng = np.random.default_rng(0)
    img = np.full((256, 256, 3), 255, np.uint8)
    img[40:220, 40:120] = (200, 40, 40)
    img[40:220, 120:200] = (40, 160, 60)
    img[100:140, 60:180] = (30, 30, 30)
    noisy = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    mask = np.zeros((256, 256), bool)
    mask[40:220, 40:200] = True
    pal, share, flat = T._drawing_palette([(noisy, mask)])
    assert 3 <= len(pal) <= 5 and flat > 0.9, (len(pal), flat)
    h = T.RES                                                               # an airbrushed glow (at RES): not flat
    rr = np.hypot(*(np.mgrid[0:h, 0:h] - h / 2)) / 150.0
    g = np.zeros((h, h, 3), np.uint8)
    g[..., 0] = np.clip(255 * (1 - rr), 0, 255)
    g[..., 1] = np.clip(230 * (1 - rr) ** 2, 0, 255)
    g[..., 2] = np.clip(120 * rr, 0, 120)
    pal2, _s2, flat2 = T._drawing_palette([(g, rr < 0.95)])
    assert flat2 < T.FLAT_MIN, flat2
    glow = T._glow_map(g, rr < 0.95)
    assert glow[rr < 0.8].mean() > 0.5, glow[rr < 0.8].mean()
    big = np.zeros((h, h, 3), np.uint8)                                     # the flat drawing at RES: no glow
    big[:, :h // 2] = (200, 40, 40)
    big[:, h // 2:] = (40, 160, 60)
    assert T._glow_map(big, np.ones((h, h), bool)).max() < 0.05
    print("ok palette", len(pal), round(flat, 2), "| glow drawing flat", round(flat2, 2),
          "glow", round(float(glow[rr < 0.8].mean()), 2))


def check_paint_views():
    """Extra views paint the sides they see; the unseen bottom keeps its colour."""
    pos, nrm, uvs, faces, side, cells = box()
    rng = np.random.default_rng(1)
    tex = np.clip(128 + rng.normal(0, 3, (TEX, TEX, 3)), 0, 255)
    cols = {"+z": (210, 40, 40), "+x": (40, 170, 60), "+y": (40, 70, 200), "-z": (230, 200, 40), "-x": (40, 190, 200)}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        g = td / "box.glb"
        write_glb(g, pos, nrm, uvs, faces, tex)
        views = {v: drawing(pos, faces, side, v, cols, td / f"{v}.png")
                 for v in ("front", "left", "top", "back_right")}
        r = T.paint_from_views(g, views, warp=True, palette_snap=True, drift_repaint=True)
        assert r["painted"] and set(r["views"]) == set(views), r["views"]
        for k in ("alignment", "seen", "palette", "drift_parts"):
            assert k in r, k
        out = read_tex(g)
        for nm, c in cols.items():
            got, _sd = side_colour(out, cells, nm)
            assert de(got, c) < de(got, (128, 128, 128)), (nm, got, c)
            if nm in ("+z", "+x", "+y"):                                    # head-on views: near the drawing
                assert de(got, c) < 15, (nm, got, c)
        bottom, _sd = side_colour(out, cells, "-y")
        assert de(bottom, (128, 128, 128)) < 6, bottom
        for v in views:
            assert r["alignment"][v]["iou_before"] > 0.9, r["alignment"]
        assert "palette" in r["note"]
    print("ok views", {v: a["iou_before"] for v, a in r["alignment"].items()})


def check_drift_and_snap():
    """A part whose colour drifted (orange model, drawn brown) is recoloured on its hidden side too; with flat
    drawings the noisy texture is smoothed toward the palette; turning each option off leaves that out."""
    pos, nrm, uvs, faces, side, cells = box(half=(0.5, 0.8, 0.15))
    rng = np.random.default_rng(2)
    orange = np.array([235, 130, 40], np.float32)
    tex = np.clip(orange + rng.normal(0, 9, (TEX, TEX, 3)), 0, 255)
    brown = (120, 70, 35)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        views = {"front": drawing(pos, faces, side, "front", {n: brown for n in DIRS}, td / "front.png")}
        runs = {}
        for name, kw in {"off": dict(warp=False, palette_snap=False, drift_repaint=False), "on": dict(warp=True, palette_snap=True, drift_repaint=True)}.items():
            g = td / f"{name}.glb"
            write_glb(g, pos, nrm, uvs, faces, tex)
            runs[name] = (T.paint_from_views(g, views, **kw), read_tex(g))
        r_off, t_off = runs["off"]
        r_on, t_on = runs["on"]
        assert r_off["drift_parts"] == [] and r_off["palette"]["on"] is False
        assert r_on["drift_parts"], r_on["drift_parts"]
        back_off, _ = side_colour(t_off, cells, "-z")
        back_on, _ = side_colour(t_on, cells, "-z")
        assert de(back_off, orange) < 8                                     # hidden back untouched by the old paint
        assert de(back_on, brown) < de(back_on, orange), (back_on, brown)  # ... recoloured by drift repaint
        _c, sd_off = side_colour(t_off, cells, "-z")
        _c, sd_on = side_colour(t_on, cells, "-z")
        assert r_on["palette"]["snapped"] > 0.1 and sd_on < sd_off, (r_on["palette"], sd_on, sd_off)
        assert "drifted" in r_on["note"] and "snapped" in r_on["note"]
        # an airbrushed drawing: palette snap measures it and stays off
        grad = lambda nm, x, y: np.stack([128 + 110 * np.sin(x / 30.0), 128 + 110 * np.cos(y / 35.0),  # noqa: E731
                                          np.full(len(x), 35.0)], 1).astype(np.uint8)
        views2 = {"front": drawing(pos, faces, side, "front", {}, td / "front2.png", fill=grad)}
        g = td / "grad.glb"
        write_glb(g, pos, nrm, uvs, faces, tex)
        r2 = T.paint_from_views(g, views2, palette_snap=True)
        assert r2["palette"]["why_not"] and "flat" in r2["palette"]["why_not"], r2["palette"]
    print("ok drift+snap", r_on["drift_parts"][0], "snapped", r_on["palette"]["snapped"],
          "| gradient:", r2["palette"]["why_not"])


if __name__ == "__main__":
    check_cameras()
    check_fit()
    check_warp()
    check_palette()
    check_paint_views()
    check_drift_and_snap()
    print("ok")
