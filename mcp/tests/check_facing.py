"""Front-or-back check (mesh3d._face_front, 5.40.5) on a synthetic four-legged body (no GPU).

The p3 Bear was built from its left drawing facing backwards: its front and back drawings have nearly the same
outline (a stocky body seen end-on), so the mean outline match over all three drawings told the two ways apart by
only 0.03, under the 0.05 the turn needs, and the sunglasses went on its rump. Only a side drawing tells the nose
from the tail, so it alone now decides between the turn and the turn plus half a turn.

- the scores measured on the p3 Bear (outline match over front, left and back 0.69 as built against 0.72 turned
  round; the left drawing alone 0.63 against 0.74), fed through a stub: the model is turned half a turn more and
  the note says so. With the old mean alone it stayed backwards
- a synthetic body (raised head at one end, low tail at the other) built facing backwards and the right way round:
  turned round only when it was backwards
- a front-anchor build with no side drawing: never turned round

Run: python3 mcp/tests/check_facing.py"""
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import texproject  # noqa: E402
import mesh3d  # noqa: E402

mesh3d.S = types.SimpleNamespace(_url_to_path=lambda u: Path(u))


def animal() -> trimesh.Trimesh:
    """Faces +Z: body along Z, head raised at +Z, a thin low tail at -Z, four legs."""
    parts = [trimesh.creation.box((0.8, 0.7, 1.6)).apply_translation((0, 0.75, 0)),
             trimesh.creation.box((0.6, 0.55, 0.55)).apply_translation((0, 1.2, 1.0)),
             trimesh.creation.box((0.2, 0.15, 0.4)).apply_translation((0, 0.55, -0.95))]
    for x in (-0.28, 0.28):
        for z in (-0.6, 0.6):
            parts.append(trimesh.creation.box((0.22, 0.45, 0.22)).apply_translation((x, 0.2, z)))
    return trimesh.util.concatenate(parts)


def drawing(mesh: trimesh.Trimesh, view: str, out: Path) -> Path:
    """The model's outline from a view, filled brown on white, like a framed drawing."""
    right, down, _ = texproject._basis(view)
    v = mesh.vertices
    xy = np.stack([v @ right, v @ down], axis=1)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    s = 400.0 / float((hi - lo).max())
    xy = (xy - (lo + hi) / 2) * s + 256
    img = Image.new("RGB", (512, 512), "white")
    d = ImageDraw.Draw(img)
    for f in mesh.faces:
        d.polygon([tuple(xy[i]) for i in f], fill=(120, 80, 45))
    img.save(out)
    return out


def built(mesh: trimesh.Trimesh, yaw: float, path: Path) -> Path:
    m = mesh.copy()
    m.vertices = m.vertices @ texproject._yaw(yaw).T
    m.export(path)
    return path


def bear_numbers() -> bool:
    """The p3 Bear's measured scores through stubs: yaw 90 is the left anchor's turn, 270 the turn plus half a turn."""
    turns = []
    real = (texproject.orientation_scores, texproject.symmetry_yaw, texproject.proportion_fix,
            texproject.transform_model)

    def scores(glb, drawings, yaws=(0.0, 90.0, 180.0, 270.0)):
        table = ({90.0: 0.631, 270.0: 0.735} if set(drawings) == {"left"} else
                 {0.0: 0.40, 90.0: 0.688, 180.0: 0.41, 270.0: 0.722})
        return {float(y): table.get(float(y) % 360.0, 0.3) for y in yaws}

    def transform(path, M, out=None):
        if out is None:
            turns.append(M)
    texproject.orientation_scores = scores
    texproject.symmetry_yaw = lambda *a, **k: 0.0
    texproject.proportion_fix = lambda *a, **k: (None, None)
    texproject.transform_model = transform
    try:
        here = Path(__file__)
        p = {"shape_view": "left", "model": "trellis2", "shape_views": ["all"],
             "inputs": {"image": str(here), "view_left": str(here), "view_back": str(here)}}
        note = mesh3d._face_front("t", p, {"glb": str(here)}) or ""
    finally:
        (texproject.orientation_scores, texproject.symmetry_yaw, texproject.proportion_fix,
         texproject.transform_model) = real
    want = texproject._yaw(270.0)
    if "facing backwards" not in note or len(turns) != 1 or not np.allclose(turns[0], want):
        print("FAIL Bear numbers: not turned round:", note, turns)
        return False
    return True


def main() -> None:
    ok = bear_numbers()
    tmp = Path(tempfile.mkdtemp())
    good = animal()
    ins = {"image": str(drawing(good, "front", tmp / "front.png")),
           "view_left": str(drawing(good, "left", tmp / "left.png")),
           "view_back": str(drawing(good, "back", tmp / "back.png"))}
    p = {"shape_view": "left", "model": "trellis2", "inputs": ins, "shape_views": ["all"]}
    side = {"left": ins["view_left"]}

    # built facing backwards: _face_front's quarter turn would leave it turned round
    glb = built(good, 90.0, tmp / "back.glb")
    mean = texproject.orientation_scores(glb, {"front": ins["image"], "left": ins["view_left"],
                                               "back": ins["view_back"]}, yaws=[90.0, 270.0])
    note = mesh3d._face_front("t", p, {"glb": str(glb)}) or ""
    sc = texproject.orientation_scores(glb, side, yaws=[0.0, 180.0])
    if not sc[0.0] > sc[180.0] + 0.05:
        ok = False
        print("FAIL backwards build not turned round:", note, sc, "mean", mean)

    # built the right way round
    glb = built(good, -90.0, tmp / "right.glb")
    note = mesh3d._face_front("t", p, {"glb": str(glb)}) or ""
    sc = texproject.orientation_scores(glb, side, yaws=[0.0, 180.0])
    if "facing backwards" in note or not sc[0.0] > sc[180.0] + 0.05:
        ok = False
        print("FAIL right-way build changed:", note, sc)

    # a front anchor without a side drawing: nothing decides front from back, so it is not turned round
    glb = built(good, 0.0, tmp / "front.glb")
    note = mesh3d._face_front("t", {"shape_view": "front", "model": "trellis2",
                                    "inputs": {"image": ins["image"], "view_back": ins["view_back"]}},
                              {"glb": str(glb)}) or ""
    if "facing backwards" in note:
        ok = False
        print("FAIL front build without a side drawing turned round:", note)

    print("facing ok" if ok else "facing FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
