"""5.67.3, without a GPU: what the King's build on 5.67.2 got wrong. A full colour map left no room for the new tail, and the
rings then went onto his cape."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_5663_3d as C3  # noqa: E402
import check_tailfix as CT  # noqa: E402
import tailfix as TF  # noqa: E402

n = 0


def check(ok, msg=""):
    global n
    assert ok, msg
    n += 1


tmp = Path(tempfile.mkdtemp())
side, plain = tmp / "side.png", tmp / "plain.glb"
CT.side_drawing(side, True)
CT.body_glb(plain, False)

# ------------------------------------------------------------------ little room in the colour map
real = TF._free_strip
asked = []


def crowded(uv, faces, size, w, h, margin=TF.STRIP_MARGIN):
    asked.append((h, margin))
    return real(uv, faces, size, w, h, margin) if (h, margin) == (5, 2) else None


TF._free_strip = crowded
r = TF.rebuild_tail(plain, side, out=tmp / "low.glb", description=C3.RINGED)
check(r["rebuilt"] and r["strip"][3] == 5, f"a lower strip does as well: {r}")
check(asked[0] == (TF.STRIP_H, TF.STRIP_MARGIN), "the full one is tried first")
TF._free_strip = lambda *a, **k: None
r = TF.rebuild_tail(plain, side, out=tmp / "none.glb", description=C3.RINGED)
check(not r["rebuilt"] and "no free room" in r["skipped"] and not (tmp / "none.glb").exists(), r)
stub = tmp / "stub.glb"
C3.fat_tail(stub, 0.45)
cover, TF.RING_ON_TAIL = TF.RING_ON_TAIL, 2.0
r = TF.rebuild_tail(stub, side, out=tmp / "none.glb", description=C3.RINGED, expected_legs=2)
check(not r["rebuilt"] and "no free room" in r["skipped"] and r["fault"], f"the notes give the reason: {r}")
TF._free_strip, TF.RING_ON_TAIL = real, cover
used = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
check(real(used, np.array([[0, 1, 2], [1, 3, 2]]), 256, TF.STRIP_W, 3, 1) is None, "a map with no room at all has none")

# ------------------------------------------------------------------ rings only on the tail
fat = tmp / "fat.glb"
C3.fat_tail(fat)
r = TF.rebuild_tail(fat, side, out=tmp / "ringed.glb", description=C3.RINGED, expected_legs=2)
check(r["rebuilt"] and r.get("repainted"), f"a real tail gets them: {r}")
keep, TF.RING_ON_TAIL = TF.RING_ON_TAIL, r["side_iou"] + 0.01
before = fat.read_bytes()
r = TF.rebuild_tail(fat, side, description=C3.RINGED, expected_legs=2)
check(not r.get("repainted") and fat.read_bytes() == before, f"a part that hardly covers the drawn tail does not: {r}")
TF.RING_ON_TAIL = keep
check(0.21 < TF.RING_ON_TAIL < 0.55, "between the King's cape and the Baroness's tail, as measured")
shutil.rmtree(tmp)
print(f"check_5673_3d: {n} checks passed")
