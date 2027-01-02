"""Eyewear rebuilt from the front drawing (glasses.build_eyewear), on a synthetic head (no GPU, no real data).

- a head box with a texture (free room in its colour map) and the shape model's own lumpy eyewear standing off its
  face (two wire rims with stubby temples; or a wire ring), and a front drawing of black sunglasses (two rims
  joined by a bridge, dark lenses with the eyes faint behind): one pair of glasses with two rims is found; the old
  rims and temple stubs are deleted and nothing else (no hole in the face); a lens sheet goes in each rim, facing
  the camera, showing the drawing's own lens copied into free room of the colour map; temple arms run back along
  the head, level, just outside it; the frame and arms are closed and wound outward (positive volume), the frame
  in front of the face, its colour in a block no old triangle uses (the normal map made flat there)
- a drawing with no frame (eyes only), even when the description says glasses: skipped, the file unchanged
- a single gold ring with "monocle" in the description: by default the model's own ring is left alone (skipped,
  "left": ["monocle"]); with MONOCLE_REPLACE on, over a head that has its own ring: a monocle, the old ring deleted,
  no temples, no lens (it is see-through); over a head without a ring to replace: skipped (no second ring); the same
  ring without the word: skipped
- half-moon reading glasses named in the description, drawn as two pale grey patches: a pair of thin silver wire
  half-moons (flat top, round bottom), clear lenses (no sheet), and temples; unnamed: skipped

Run: python3 mcp/tests/check_glasses.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import glasses as G  # noqa: E402
import texproject as T  # noqa: E402

FUR = (150, 95, 60)
FRAME = (20, 20, 22)
LENS = (45, 30, 22)
GOLD = (225, 175, 60)
EYE = (75, 55, 45)


def bar(x0, y0, z0, x1, y1, z1):
    b = trimesh.creation.box((x1 - x0, y1 - y0, z1 - z0))
    b.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return b


def old_glasses() -> list:
    """The shape model's eyewear: two wire rims standing off the face, joined, with temple stubs to the cheeks."""
    parts = []
    for cx in (-0.45, 0.45):
        x0, x1, y0, y1 = cx - 0.31, cx + 0.31, 0.3 - 0.2, 0.3 + 0.2
        z0, z1 = 0.56, 0.59
        parts += [bar(x0, y1 - 0.03, z0, x1, y1, z1), bar(x0, y0, z0, x1, y0 + 0.03, z1),
                  bar(x0, y0, z0, x0 + 0.03, y1, z1), bar(x1 - 0.03, y0, z0, x1, y1, z1)]
    parts.append(bar(-0.14, 0.4, 0.56, 0.14, 0.43, 0.59))
    for sd in (-1, 1):                                   # stubby temples, from the outer ends back along the cheek
        parts.append(bar(sd * 0.76 - 0.015, 0.4, 0.3, sd * 0.76 + 0.015, 0.43, 0.59) if sd < 0 else
                     bar(0.745, 0.4, 0.3, 0.775, 0.43, 0.59))
    return parts


def old_ring() -> list:
    r = trimesh.creation.torus(major_radius=0.15, minor_radius=0.014)
    r.apply_translation((0.45, 0.3, 0.57))
    return [r]


def head_glb(path: Path, extra: tuple = ()) -> int:
    """A 2 x 2 x 1 head box (its front face at z = 0.5), small triangles, plus `extra` pieces, mapped into the colour
    map's left part (the right part is free room), with a normal map. -> the head's own triangle count."""
    def fine(m):
        # 5.74.0: every triangle is split (subdivide_to_size left a cylinder's ends joined to nothing)
        v_, f_ = np.asarray(m.vertices), np.asarray(m.faces)
        while np.linalg.norm(v_[f_] - v_[np.roll(f_, 1, axis=1)], axis=2).max() > 0.08:
            v_, f_ = trimesh.remesh.subdivide(v_, f_)
        return trimesh.Trimesh(v_, f_, process=False)
    head = fine(trimesh.creation.box((2.0, 2.0, 1.0)))
    m = trimesh.util.concatenate([head] + [fine(e) for e in extra])
    m = trimesh.Trimesh(m.vertices[m.faces.reshape(-1)], np.arange(len(m.faces) * 3).reshape(-1, 3), process=False)
    v = m.vertices
    uv = np.stack([0.05 + (np.clip(v[:, 0], -1, 1) + 1.0) / 2.0 * 0.4,
                   0.05 + (np.clip(v[:, 1], -1, 1) + 1.0) / 2.0 * 0.4 + (v[:, 2] < 0) * 0.45], axis=1)
    img = Image.new("RGB", (256, 256), FUR)
    nimg = Image.new("RGB", (256, 256), (140, 120, 240))
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=img, normalTexture=nimg, metallicFactor=0.0, roughnessFactor=0.9))
    m.export(path)
    return len(head.faces)


S, O = 1024 / 2.4, 512


def px(x, y):
    return O + x * S, O - y * S


def drawing(path: Path, kind: str) -> None:
    """The front drawing: the head (the box seen from the front), two eyes, and the eyewear."""
    im = Image.new("RGB", (1024, 1024), (200, 200, 205))
    d = ImageDraw.Draw(im)
    d.rectangle((*px(-1.0, 1.0), *px(1.0, -1.0)), fill=FUR)
    for cx in (-0.45, 0.45):
        ex, ey = px(cx, 0.3)
        d.ellipse((ex - 30, ey - 30, ex + 30, ey + 30), fill=(245, 245, 245))
        d.ellipse((ex - 14, ey - 14, ex + 14, ey + 14), fill=(10, 10, 10))
    if kind == "sunglasses":
        for cx in (-0.45, 0.45):
            x0, y0 = px(cx - 0.33, 0.3 + 0.22)
            x1, y1 = px(cx + 0.33, 0.3 - 0.22)
            d.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=FRAME)
            ix0, iy0 = px(cx - 0.29, 0.3 + 0.18)
            ix1, iy1 = px(cx + 0.29, 0.3 - 0.18)
            d.rounded_rectangle((ix0, iy0, ix1, iy1), radius=12, fill=LENS)
            ex, ey = px(cx, 0.3)
            d.ellipse((ex - 22, ey - 22, ex + 22, ey + 22), fill=EYE)          # the eye, faint behind the lens
        bx0, by0 = px(-0.13, 0.42)
        bx1, by1 = px(0.13, 0.36)
        d.rectangle((bx0, by0, bx1, by1), fill=FRAME)
    elif kind == "half":
        for cx in (-0.45, 0.45):
            x0, y0 = px(cx - 0.18, 0.12)
            x1, y1 = px(cx + 0.18, 0.02)
            d.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=(170, 170, 172))
    elif kind == "monocle":
        ex, ey = px(0.45, 0.3)
        d.ellipse((ex - 62, ey - 62, ex + 62, ey + 62), outline=GOLD, width=11)
        d.line((ex + 62, ey, ex + 70, ey + 160), fill=GOLD, width=5)       # the chain hangs from it
    im.save(path)


def bodies(pos: np.ndarray, faces: np.ndarray) -> list:
    m = trimesh.Trimesh(pos, faces, process=True)            # welds the per-triangle corners
    return m.split(only_watertight=False)


def main() -> None:
    with tempfile.TemporaryDirectory() as dd:
        tmp = Path(dd)
        g, gm, plain_head = tmp / "head.glb", tmp / "head_ring.glb", tmp / "plain_head.glb"
        n_head = head_glb(g, tuple(old_glasses()))
        head_glb(gm, tuple(old_ring()))
        head_glb(plain_head)
        sun, plain, mono = tmp / "sun.png", tmp / "plain.png", tmp / "mono.png"
        drawing(sun, "sunglasses")
        drawing(plain, "none")
        drawing(mono, "monocle")
        gltf0, b0, pos0, faces0, uv0, _n0, img0 = T._load(g)
        tex0 = np.asarray(T._image_array(gltf0, b0, img0).convert("RGB"))

        # sunglasses: two rims, two lenses, two temples; the old eyewear gone
        out = tmp / "sun.glb"
        r = G.build_eyewear(g, sun, out=out, description="a bear in sunglasses")
        assert r["skipped"] is None and r["parts"] == 2 and r["kinds"] == ["glasses"], r
        assert r["lenses"] == 2 and r["temples"] == 2 and 0 < r["triangles"] < 600, r
        gltf1, b1, pos1, faces1, uv1, n1, img1 = T._load(out)
        assert np.allclose(pos1[:len(pos0)], pos0), "the old vertices stay"
        old_kept = faces1[:len(faces1) - r["triangles"]]
        assert r["removed"] == len(faces0) - n_head and len(old_kept) == n_head, \
            ("exactly the old eyewear is deleted", r["removed"], len(faces0) - n_head)
        assert np.array_equal(old_kept, faces0[:n_head]), "the head's own triangles all stay: no hole in the face"
        new_f = faces1[len(old_kept):]
        assert new_f.min() >= len(pos0), "triangles appended to the one primitive"
        assert len(gltf1["meshes"]) == 1 and len(gltf1["meshes"][0]["primitives"]) == 1
        P = pos1
        fn = np.cross(P[new_f[:, 1]] - P[new_f[:, 0]], P[new_f[:, 2]] - P[new_f[:, 0]])
        fn /= np.linalg.norm(fn, axis=1, keepdims=True)
        assert ((n1[new_f[:, 0]] * fn).sum(1) > 0.99).all(), "vertex normals follow the triangles' winding"
        on_face = P[new_f.reshape(-1)][np.abs(P[new_f.reshape(-1), 0]) < 0.95]     # all but the temples
        assert len(on_face) and (on_face[:, 2] > 0.5).all(), "frame and lenses sit in front of the face"
        parts = bodies(P, new_f)
        closed = [b for b in parts if b.is_watertight]
        sheets = [b for b in parts if not b.is_watertight]
        # the frame and the temple bars (a bar per straight run of each arm): closed, wound outward
        assert len(closed) >= 3 and all(b.volume > 0 for b in closed), [round(b.volume, 6) for b in closed]
        frame = [b for b in closed if np.abs(b.vertices[:, 0]).max() < 0.95]
        assert len(frame) == 1, "one frame"
        fb = frame[0]
        cap = np.abs(fb.face_normals[:, 2]) > 0.5
        probe = fb.triangles_center[cap] + 0.002 * fb.face_normals[cap]
        assert not fb.contains(probe).any(), "every cap faces out of the frame"
        seen = fb.ray.intersects_first(fb.triangles_center[cap] + [0, 0, 5.0], np.tile([0, 0, -1.0], (cap.sum(), 1)))
        hit = seen[seen >= 0]
        assert len(hit) and (fb.face_normals[hit, 2] > 0.5).all(), "what the camera sees of the frame faces +Z"
        # the two lens sheets: facing the camera, behind the frame's front, across the openings
        assert len(sheets) == 2 and all((b.face_normals[:, 2] > 0.99).all() for b in sheets), len(sheets)
        assert all(b.vertices[:, 2].max() < frame[0].vertices[:, 2].max() for b in sheets)
        lens_x = np.concatenate([b.vertices[:, 0] for b in sheets])
        assert lens_x.min() < -0.65 and lens_x.max() > 0.65 and np.abs(lens_x).min() < 0.25, lens_x.min()
        # temples: level, back along the head, just outside it
        tb = [b for b in closed if np.abs(b.vertices[:, 0]).max() >= 0.95]
        arms = [np.concatenate([b.vertices for b in tb if np.sign(b.vertices[:, 0].mean()) == sd]) for sd in (-1, 1)]
        for v in arms:
            assert np.ptp(v[:, 1]) < 0.06 and v[:, 2].min() < 0.2, "a level arm reaching back"
            back = v[v[:, 2] < 0.4]
            assert (np.abs(back[:, 0]) > 1.0).all() and (np.abs(back[:, 0]) < 1.06).all(), "hugging the head"
            assert v[:, 2].min() > -0.5, "the arm ends on the head, not in the air behind it"
        # colours: the frame's colour block and the lenses' pictures sit where no old triangle samples
        tex1 = np.asarray(T._image_array(gltf1, b1, img1).convert("RGB")).astype(int)
        size = tex1.shape[0]
        ys, xs, _f, _b = T._texel_map(uv0, faces0, size)
        used = np.zeros((size, size), bool)
        used[ys, xs] = True
        nuv = uv1[new_f.reshape(-1)]
        tx = np.clip((nuv[:, 0] * size).astype(int), 0, size - 1)
        ty = np.clip((nuv[:, 1] * size).astype(int), 0, size - 1)
        assert not used[ty, tx].any(), "the eyewear's colours sit where no old triangle samples"
        assert np.array_equal(tex1[used], tex0.astype(int)[used]), "the model's own paint is untouched"
        fr = np.array([tex1[y, x] for y, x in zip(ty, tx)])
        is_lens = np.zeros(len(new_f), bool)
        for b in sheets:                                 # which new triangles are lens sheets
            c = b.triangles_center
            is_lens |= np.isin(np.round(P[new_f].mean(1), 6).view([("", float)] * 3).ravel(),
                               np.round(c, 6).view([("", float)] * 3).ravel())
        fc = fr.reshape(-1, 3, 3)
        assert (np.abs(fc[~is_lens] - FRAME).max(-1) < 12).all(), "frame and arms in the drawing's frame colour"
        lens_px = fc[is_lens].reshape(-1, 3)
        assert lens_px.mean(0).max() < 90, ("lenses as dark as the drawing's", lens_px.mean(0))
        ni = gltf1["textures"][gltf1["materials"][0]["normalTexture"]["index"]]["source"]
        nmap = np.asarray(T._image_array(gltf1, b1, ni).convert("RGB")).astype(int)
        assert (nmap[ty, tx] == (128, 128, 255)).all(), "the normal map is flat where the eyewear samples it"
        # no description: a bridged pair is clear enough on its own
        r2 = G.build_eyewear(g, sun, out=tmp / "sun2.glb")
        assert r2["kinds"] == ["glasses"], r2

        # no frame in the drawing: nothing changes, even when the description says glasses
        before = g.read_bytes()
        for desc in ("", "a bear in glasses"):
            r = G.build_eyewear(g, plain, description=desc)
            assert r["skipped"] and r["parts"] == 0, r
            assert g.read_bytes() == before, "the file is not touched when nothing is found"

        # a gold ring asked for as a monocle: by default the model's own ring is left alone (MONOCLE_REPLACE off)
        before = gm.read_bytes()
        r = G.build_eyewear(gm, mono, description="a raccoon with a monocle")
        assert r["skipped"] and r["left"] == ["monocle"] and r["kinds"] == [], r
        assert gm.read_bytes() == before, "the ring is left as the model made it"
        # with replacing on: the old ring replaced, no temples, no lens (see-through)
        G.MONOCLE_REPLACE = True
        try:
            _gm, _bm, posm, facesm, *_ = T._load(gm)
            out = tmp / "mono.glb"
            r = G.build_eyewear(gm, mono, out=out, description="a raccoon with a monocle")
            assert r["kinds"] == ["monocle"] and r["parts"] == 1 and r["temples"] == 0 and r["lenses"] == 0, r
            assert r["removed"] == len(facesm) - n_head, ("the old ring is deleted", r["removed"])
            _g, _b, pos3, faces3, uv3, _n3, _i3 = T._load(out)
            nf3 = faces3[len(faces3) - r["triangles"]:]
            newp = pos3[nf3.reshape(-1)]
            assert newp[:, 0].min() > 0.2 and newp[:, 1].min() > 0.0 and (newp[:, 2] > 0.5).all(), \
                "the ring sits over the right eye (the picture's right), in front of the face, without the chain"
            nb = bodies(pos3, nf3)
            assert len(nb) == 1 and nb[0].is_watertight and nb[0].volume > 0, "one closed ring, wound outward"
            # no old ring to replace: no second ring added
            r = G.build_eyewear(plain_head, mono, out=tmp / "mono_plain.glb",
                                description="a raccoon with a monocle")
            assert r["skipped"] and "ring" in r["skipped"] and not (tmp / "mono_plain.glb").exists(), r
        finally:
            G.MONOCLE_REPLACE = False
        r = G.build_eyewear(gm, mono, out=tmp / "mono2.glb")
        assert r["skipped"] and not (tmp / "mono2.glb").exists(), r

        # half-moon reading glasses, named in the description: two pale grey patches below the eyes
        half = tmp / "half.png"
        drawing(half, "half")
        out = tmp / "half.glb"
        r = G.build_eyewear(plain_head, half, out=out, description="an old badger in half-moon reading glasses")
        assert r["kinds"] == ["glasses"] and r["parts"] == 2 and r["lenses"] == 0 and r["temples"] == 2, r
        assert r["triangles"] < 600, r
        gh, bh, posh, facesh, uvh, _nh, imh = T._load(out)
        nfh = facesh[len(facesh) - r["triangles"]:]
        vh = posh[nfh.reshape(-1)]
        front_h = vh[np.abs(vh[:, 0]) < 0.95]
        # thin wire half-moons: flat on top (at the patches' top, y = 0.12), round below, the rims a few px thin
        assert abs(front_h[:, 1].max() - 0.12) < 0.04 and front_h[:, 1].min() > -0.12, \
            (front_h[:, 1].min(), front_h[:, 1].max())
        assert np.ptp(front_h[:, 2]) < 0.08, "a flat wire frame on the face"
        texh = np.asarray(T._image_array(gh, bh, imh).convert("RGB")).astype(int)
        tu = np.clip((uvh[nfh.reshape(-1)] * texh.shape[0]).astype(int), 0, texh.shape[0] - 1)
        cols = texh[tu[:, 1], tu[:, 0]]
        assert (np.ptp(cols, axis=1) < 20).all() and (cols.mean(1) > 120).all(), "silver-grey wire"
        assert G.build_eyewear(plain_head, half, out=tmp / "half2.glb")["skipped"], "unnamed: nothing"
    print("glasses ok")


if __name__ == "__main__":
    main()
