"""Check of texproject.hybrid_paint on two synthetic GLBs (no GPU, no network, no server): the same box painted flat
red ("UltraTex") and flat blue ("Hi3D"). Texels facing the front camera (+Z) must keep red, texels facing away (-Z)
must take blue; the side faces blend. Run once with the same UV layout and once with a different one (closest-point
lookup on the Hi3D mesh). Run:  python3 mcp/tests/check_hybrid_paint.py"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "mcp" / "build"))
import texproject as T  # noqa: E402

A = (220, 40, 40)      # UltraTex colour
B = (40, 60, 220)      # Hi3D colour
TEX = 256
SIDES = [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]     # +x -x +y -y +z -z


def box(cell_of_side, n=24, half=(0.4, 0.5, 0.3)):
    """A box with each side its own UV island; cell_of_side[k] = atlas cell (0-5, 3 x 2 grid) of side k."""
    pos, uvs, faces = [], [], []
    for k, (ax, sg) in enumerate(SIDES):
        ua, va = [a for a in range(3) if a != ax]
        c = cell_of_side[k]
        x0, y0 = (c % 3) / 3 + 0.02, (c // 3) / 2 + 0.02
        x1, y1 = x0 + 1 / 3 - 0.04, y0 + 0.5 - 0.04
        base = len(pos)
        for i in range(n + 1):
            for j in range(n + 1):
                p = [0.0, 0.0, 0.0]
                p[ax] = sg * half[ax]
                p[ua] = (-1 + 2 * i / n) * half[ua]
                p[va] = (-1 + 2 * j / n) * half[va]
                pos.append(p)
                uvs.append([x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * j / n])
        for i in range(n):
            for j in range(n):
                a = base + i * (n + 1) + j
                b, cc, d = a + n + 1, a + n + 2, a + 1
                tri = [[a, b, cc], [a, cc, d]]
                # outward winding
                e1 = np.subtract(pos[b], pos[a])
                e2 = np.subtract(pos[cc], pos[a])
                if np.cross(e1, e2)[ax] * sg < 0:
                    tri = [[a, cc, b], [a, d, cc]]
                faces += tri
    return np.array(pos), np.array(uvs), np.array(faces)


def make_glb(path: Path, cells, colour):
    pos, uv, faces = box(cells)
    img = Image.new("RGB", (TEX, TEX), colour)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=1.0)
    # trimesh's glTF exporter flips V (glTF's origin is top-left); hand it the flipped value so the file holds `uv`
    vis = trimesh.visual.TextureVisuals(uv=np.column_stack([uv[:, 0], 1 - uv[:, 1]]), material=mat)
    m = trimesh.Trimesh(vertices=pos, faces=faces, visual=vis, process=False)
    m.export(str(path))


def side_colours(glb: Path):
    """Mean colour of the texels of each side, read back through texproject's own loader."""
    gltf, binary, pos, faces, uv, nrm, img_i = T._load(glb)
    img = np.asarray(T._image_array(gltf, binary, img_i).convert("RGB")).astype(np.float64)
    ys, xs, f, bary = T._texel_map(uv, faces, img.shape[0])
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    out = {}
    for name, d in (("front", [0, 0, 1]), ("back", [0, 0, -1]), ("left", [1, 0, 0]), ("top", [0, 1, 0])):
        sel = (fn[f] @ np.array(d, float)) > 0.99
        out[name] = img[ys[sel], xs[sel]].mean(0)
    return out


def close(c, ref, tol=12.0):
    return float(np.abs(np.asarray(c) - np.asarray(ref)).max()) <= tol


def run(case: str, hi_cells, tone_match: bool, tmp: Path):
    ut, hi = tmp / f"{case}_ut.glb", tmp / f"{case}_hi.glb"
    make_glb(ut, [0, 1, 2, 3, 4, 5], A)
    make_glb(hi, hi_cells, B)
    out = tmp / f"{case}_out.glb"
    r = T.hybrid_paint(ut, hi, out=out, tone_match=tone_match)
    c = side_colours(out)
    print(f"  {case}: uv_same={r['uv_same']} kept_ultratex={r['kept_ultratex']} "
          + " ".join(f"{k}={tuple(int(v) for v in col)}" for k, col in c.items()))
    return r, c


def main():
    tmp = Path(tempfile.mkdtemp(prefix="hybrid_"))
    try:
        # same UV layout
        r, c = run("same_uv", [0, 1, 2, 3, 4, 5], False, tmp)
        assert r["uv_same"] is True, r
        assert close(c["front"], A), ("front should keep UltraTex", c["front"])
        assert close(c["back"], B), ("back should take Hi3D", c["back"])
        assert close(c["left"], B, 40) and close(c["top"], B, 40), ("side faces (cos 0) should be mostly Hi3D", c)
        assert 0.1 < r["kept_ultratex"] < 0.4, r
        # a different UV layout: the closest-point lookup must find the same surface
        r, c = run("other_uv", [5, 3, 4, 0, 2, 1], False, tmp)
        assert r["uv_same"] is False, r
        assert close(c["front"], A), ("front should keep UltraTex", c["front"])
        assert close(c["back"], B), ("back should take Hi3D (via closest point)", c["back"])
        # tone match on: Hi3D moves toward UltraTex's tone but the back is still Hi3D's colour, not UltraTex's
        r, c = run("tone", [0, 1, 2, 3, 4, 5], True, tmp)
        assert close(c["front"], A), c["front"]
        dA = np.linalg.norm(c["back"] - np.array(A))
        dB = np.linalg.norm(c["back"] - np.array(B))
        assert dB < dA, ("tone match must not turn the back into UltraTex's colour", c["back"])
        # out is written separately: the input GLB is left alone
        assert side_colours(tmp / "tone_ut.glb")["back"].round().tolist() == list(map(float, A))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("OK")


if __name__ == "__main__":
    main()
