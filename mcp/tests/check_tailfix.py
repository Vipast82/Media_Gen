"""Tail rebuild (tailfix.rebuild_tail) on a synthetic upright body (no GPU).

- a body with a "drumstick" tail (a thin stalk from the rump to a fat lump lying on the ground behind and beside it)
  and a side drawing that shows a thick, ringed tail curving out behind: the lump and stalk are taken out of the
  triangle list, a closed tube is added along the drawn tail, joined to the body (its root ring touches the body's
  surface), every new triangle wound outward, its UVs in a strip of the colour map no other triangle uses, holding
  the drawing's dark and light rings
- the same body without a tail and a drawing without one: skipped, the file unchanged
- a thin tail ending in a tuft that the drawing also shows (the Elephant): its neck is drawn, so it is left alone
- old tails that can't come off cleanly are left alone (5.38.x took off only a piece of Capo's fat tail, fused with
  his sack, and added a second tail): a drumstick under a sack fused to the body's back (its stalk joins where the
  new tail can't cover the hole), and the main drumstick when the cut is forced one club-width from the tip

Run: python3 mcp/tests/check_tailfix.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import tailfix as TF  # noqa: E402
import texproject as T  # noqa: E402

FUR = (150, 120, 95)
DARK, LIGHT = (50, 42, 38), (165, 150, 135)
LUMP = np.array([0.45, 0.13, -0.62])        # the drumstick's club, on the ground beside and behind the body
ROOT = np.array([0.0, 0.32, -0.28])         # where the stalk leaves the rump
TUFT = np.array([0.0, 0.28, -0.62])         # the tuft at the end of a thin hanging tail
SACK = np.array([0.0, 0.42, -0.42])         # a sack fused to the body's back, over the drawn tail's root


def _capsule_sdf(p, a, b, r):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1) - r


def _smin(a, b, k=0.03):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def body_glb(path: Path, tail, sack: bool = False) -> None:
    """An upright body (an ellipsoid standing on the ground, y = 0) as one welded surface, with or without a
    drumstick tail (tail=True; "tuft": a thin tail hanging from the rump to a small tuft), optionally with a sack
    fused to its back where the drawing has the tail, a plain fur colour map using only its left part."""
    from skimage.measure import marching_cubes
    n = 72
    lo, hi = np.array([-0.7, -0.02, -0.9]), np.array([0.7, 1.65, 0.5])
    g = np.stack(np.meshgrid(*[np.linspace(lo[i], hi[i], n) for i in range(3)], indexing="ij"), -1)
    q = (g - np.array([0.0, 0.8, 0.0])) / np.array([0.38, 0.8, 0.34])
    d = (np.linalg.norm(q, axis=-1) - 1.0) * 0.34
    if tail == "tuft":
        stalk = _capsule_sdf(g, np.array([0.0, 0.75, -0.3]), TUFT + np.array([0.0, 0.08, 0.0]), 0.03)
        tuft = np.linalg.norm((g - TUFT) / np.array([1.0, 1.4, 1.0]), axis=-1) - 0.11
        d = _smin(d, _smin(stalk, tuft, 0.01), 0.01)
    elif tail:
        stalk = _capsule_sdf(g, ROOT, LUMP + np.array([-0.08, 0.02, 0.05]), 0.035)
        lump = np.linalg.norm(g - LUMP, axis=-1) - 0.13
        d = _smin(d, _smin(stalk, lump))
        if sack:
            bag = np.linalg.norm(g - SACK, axis=-1) - 0.16
            d = _smin(d, bag, 0.05)
    v, f, _n, _ = marching_cubes(d, 0.0, spacing=tuple((hi - lo) / (n - 1)))
    v = v + lo
    m = trimesh.Trimesh(v, f[:, ::-1], process=True)
    if m.volume < 0:
        m.invert()
    uv = np.stack([0.04 + (m.vertices[:, 2] + 0.9) / 1.4 * 0.42,
                   0.04 + (1.65 - m.vertices[:, 1]) / 1.7 * 0.9], axis=1)
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (256, 256), FUR), metallicFactor=0.0, roughnessFactor=0.9))
    m.export(path)


def tuft_drawing(path: Path) -> None:
    """The left side of the body with its thin hanging tail and the tuft at its end, as the model has them."""
    im = Image.new("RGB", (1024, 1024), (200, 200, 205))
    d = ImageDraw.Draw(im)
    s, ox, oy = 1024 / 2.6, 420, 900

    def px(z, y):
        return ox - z * s, oy - y * s
    a, b = px(-0.3, 0.75), px(TUFT[2], TUFT[1] + 0.08)
    d.line((*a, *b), fill=FUR, width=int(0.06 * s))
    cx, cy = px(TUFT[2], TUFT[1])
    d.ellipse((cx - 0.11 * s, cy - 0.15 * s, cx + 0.11 * s, cy + 0.15 * s), fill=DARK)
    x0, y0 = px(0.34, 1.6)
    x1, y1 = px(-0.34, 0.0)
    d.ellipse((x0, y0, x1, y1), fill=FUR)
    im.save(path)


def side_drawing(path: Path, tail: bool) -> None:
    """The left side (looking from +X: picture x runs toward the back, -Z; y down): the body, and a thick tail
    leaving the lower back and curving out and down, in dark and light rings."""
    im = Image.new("RGB", (1024, 1024), (200, 200, 205))
    d = ImageDraw.Draw(im)
    s, ox, oy = 1024 / 2.6, 420, 900

    def px(z, y):
        return ox - z * s, oy - y * s
    x0, y0 = px(0.34, 1.6)
    x1, y1 = px(-0.34, 0.0)
    if tail:
        k = 40
        for i in range(k):                                      # a chain of discs along a curve, in rings
            t = i / (k - 1)
            z = -0.25 - 0.62 * t
            y = 0.36 + 0.06 * np.sin(np.pi * t) - 0.12 * t
            r = 0.12 * (1.0 - 0.45 * t ** 3)
            col = DARK if int(t * 5) % 2 == 0 else LIGHT
            cx, cy = px(z, y)
            d.ellipse((cx - r * s, cy - r * s, cx + r * s, cy + r * s), fill=col)
    d.ellipse((x0, y0, x1, y1), fill=FUR)                       # the body, in front of the tail's root
    im.save(path)


def main() -> None:
    with tempfile.TemporaryDirectory() as dd:
        tmp = Path(dd)
        g, side = tmp / "drum.glb", tmp / "side.png"
        body_glb(g, True)
        side_drawing(side, True)
        _gl0, _b0, pos0, faces0, uv0, _n0, img0 = T._load(g)
        out = tmp / "fixed.glb"
        r = TF.rebuild_tail(g, side, out=out, description="an upright creature with one ringed tail")
        assert r["rebuilt"] and r["note"] and r["model_tail"]["neck"] is not None, r
        gl1, b1, pos1, faces1, uv1, nrm1, img1 = T._load(out)
        n0 = len(pos0)
        assert np.allclose(pos1[:n0], pos0), "old vertices stay where they were"
        # the lump and the stalk are gone from the triangle list
        used = np.unique(faces1[(faces1 < n0).all(1)])
        assert np.linalg.norm(pos1[used] - LUMP, axis=1).min() > 0.12, "the lump is removed"
        mid_stalk = 0.5 * (ROOT + LUMP)
        assert np.linalg.norm(pos1[used] - mid_stalk, axis=1).min() > 0.06, "the stalk is removed"
        new = faces1[(faces1 >= n0).any(1)]
        assert len(new) == r["added_faces"] and 0 < len(new) < 2000, len(new)
        tube = new[: r["tube_faces"]]
        tv = pos1[np.unique(tube)]
        # the tube lies where the drawing has the tail: behind the body, on its midline
        assert tv[:, 2].min() < -0.75 and abs(float(np.median(tv[:, 0]))) < 0.05, (tv.min(0), np.median(tv, 0))
        # joined: the root ring reaches the body's surface (no gap)
        from scipy.spatial import cKDTree
        kept = faces1[(faces1 < n0).all(1)]
        surf = cKDTree(np.concatenate([pos1[kept].mean(1), pos1[np.unique(kept)]]))
        root = pos1[n0: n0 + TF.TUBE_SIDES]
        assert surf.query(root)[0].min() < 0.02 and r["root_gap"] < 0.02, r["root_gap"]
        # wound outward: each new triangle turns the way its corners' normals point, and the closed tube encloses a
        # positive volume
        fn = np.cross(pos1[new[:, 1]] - pos1[new[:, 0]], pos1[new[:, 2]] - pos1[new[:, 0]])
        assert (np.einsum("ij,ij->i", fn, nrm1[new].mean(1)) > 0).all(), "every new triangle faces outward"
        vol = np.einsum("ij,ij->i", pos1[tube[:, 0]], np.cross(pos1[tube[:, 1]], pos1[tube[:, 2]])).sum() / 6
        assert vol > 0, vol
        # the rings: the tube's UVs sit in a strip no old triangle uses, painted dark and light like the drawing
        sx, sy, sw, sh = r["strip"]
        tex = np.asarray(T._image_array(gl1, b1, img1).convert("RGB")).astype(int)
        size = tex.shape[0]
        nuv = uv1[np.unique(new)] * size
        assert (nuv[:, 0] >= sx).all() and (nuv[:, 0] <= sx + sw).all() and \
               (nuv[:, 1] >= sy).all() and (nuv[:, 1] <= sy + sh).all(), "new UVs in the strip"
        ys, xs, _f, _bb = T._texel_map(uv1, kept, size)
        assert not ((xs >= sx) & (xs < sx + sw) & (ys >= sy) & (ys < sy + sh)).any(), "the strip was free"
        strip = tex[sy + sh // 2, sx: sx + TF.STRIP_RING_W]
        lum = strip @ np.array([0.299, 0.587, 0.114])
        assert lum.min() < 70 and lum.max() > 120, lum.round()
        swings = int(np.sum(np.abs(np.diff(np.sign(lum - lum.mean()))) > 0))
        assert swings >= 3, ("ringed: dark and light alternate along the tail", swings)
        # one primitive still
        assert sum(len(m["primitives"]) for m in gl1["meshes"]) == 1

        # no tail on the body nor in the drawing: nothing changes
        plain, pside = tmp / "plain.glb", tmp / "pside.png"
        body_glb(plain, False)
        side_drawing(pside, False)
        before = plain.read_bytes()
        for desc in ("", "an upright creature"):
            r2 = TF.rebuild_tail(plain, pside, description=desc)
            assert not r2["rebuilt"] and r2["skipped"], r2
        assert plain.read_bytes() == before, "the file is unchanged"
        # a thin tail with a tuft the drawing has too: the neck is drawn, nothing changes
        tuft, tside = tmp / "tuft.glb", tmp / "tside.png"
        body_glb(tuft, "tuft")
        tuft_drawing(tside)
        assert TF.find_tail(tuft) and TF.find_tail(tuft)[0]["neck"] is not None, "the tuft makes a neck"
        before = tuft.read_bytes()
        r4 = TF.rebuild_tail(tuft, tside, description="a creature with a thin tail ending in a tuft")
        assert not r4["rebuilt"] and r4["drawn_tail"]["club"] and "no fault" in r4["skipped"], r4
        assert tuft.read_bytes() == before
        # a club fused with a sack beside the body: it can't come off on its own, nothing changes
        fused = tmp / "fused.glb"
        body_glb(fused, True, sack=True)
        before = fused.read_bytes()
        r5 = TF.rebuild_tail(fused, side, description="an upright creature with one ringed tail, holds a sack")
        clean = ("not be fully removed", "not cleanly", "joins the body away", "holes")
        assert not r5["rebuilt"] and any(w in r5["skipped"] for w in clean), r5
        assert fused.read_bytes() == before
        # the old cut-short bug, forced: only the club would come off, so nothing changes
        real_end = TF._tail_end
        try:
            TF._tail_end = lambda rs: (8, 0.3, 4)              # a "neck" next to the club, cut there
            before = g.read_bytes()
            r6 = TF.rebuild_tail(g, side, out=tmp / "short.glb", description="an upright creature with one ringed tail")
        finally:
            TF._tail_end = real_end
        assert not r6["rebuilt"] and not (tmp / "short.glb").exists() and g.read_bytes() == before, r6
        assert any(w in r6["skipped"] for w in clean), r6
        # the description says there is none: skipped before anything is read
        r3 = TF.rebuild_tail(g, side, out=tmp / "x.glb", description="a frog with no tail")
        assert not r3["rebuilt"] and not (tmp / "x.glb").exists(), r3
    print("tailfix ok")


if __name__ == "__main__":
    main()
