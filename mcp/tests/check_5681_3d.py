"""5.68.1, without a GPU: what the six builds on 5.67.2 got wrong. A full colour map left no room for the King's new tail, and
the rings then went onto his cape; the Baroness's tail was cut at its tip; the Rhino got a tail from the side drawing and one from
the back; the Matriarch's head came back from its correction with a second ear."""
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
C3.fat_tail(stub, 0.2)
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

# ------------------------------------------------------------------ where a tail ends
rs = np.array([.004, .010, .011, .0115, .012, .012, .0125, .013, .013, .04, .06])
check(TF._tail_end(rs)[0] == 9, f"the body, not the swelling just past the point: {TF._tail_end(rs)}")

# ------------------------------------------------------------------ a correction that made the head worse
import check_5662_3d as C2  # noqa: E402

RABBIT = dict(description="a crouched rabbit on four legs, two ears, a small round white tail", expected_legs=4,
              expected_parts={"tails": 1, "ears": 2})
body = {"body": "quadruped", "animal": "rabbit", "items": []}
j, c = C2.build("rab1", body, {"turned": [False], "seen": [1, 1, 1, 2]}, **RABBIT)
check(c["ref_a_tail"]["images"] == [j["prod"]["ref_a"]] and any("was not used" in x for x in j["notes"]), j["notes"])
j, c = C2.build("rab2", body, {"turned": [False], "seen": [2, 2, 1, 1]}, **RABBIT)
check(c["ref_a_tail"]["images"] == [j["prod"]["ref_a_head"]], "one that took the far ear away is used")
j, c = C2.build("rab3", body, {"turned": [False]}, **RABBIT)
check(c["ref_a_tail"]["images"] == [j["prod"]["ref_a_head"]], "no answer: used, as before")
check("behind the rump" in c["ref_a_tail"]["prompt"] and "not on the hip" in c["ref_a"]["prompt"], "a short tail is off the hip")

# ------------------------------------------------------------------ a four-legged animal's tail comes from one drawing
import check_5660_3d as C0  # noqa: E402

C0.M.S = C0.S
C0.T.shape_view_check = lambda framed, anchor, extra, **k: (list(extra), {}, [])
for text, legs, arg, want in (("a rhino on four legs, one tufted tail", 4, "agree", ["front"]),
                              ("a mole on four legs", 4, "agree", ["front", "back"]),
                              ("a rhino on four legs, one tufted tail", 4, "all", ["front", "back"])):
    C0.tool(library="game", views={v: "x" for v in C0.views}, route="single", description=text, expected_legs=legs,
            shape_views=[arg], shape_from="anchor", anchor_view="side")
    q = C0.sent[-1]["params"]
    check(q.get("shape_views") == want, (text, arg, q.get("shape_views")))

# ------------------------------------------------------------------ "dark lenses" on somebody without glasses
import eyes  # noqa: E402

eyes.repaint_eyes = lambda *a, **k: {"skipped": "eyes behind dark lenses"}
M, glb = C0.M, tmp / "e.glb"
glb.write_bytes(plain.read_bytes())
M.S._url_to_path, M.S._get, M.S._update = (lambda u: Path(u)), (lambda j: None), (lambda *a, **k: None)
for text, says in (("a rabbit in a shawl", "no pair of eyes"), ("a bear in sunglasses", "dark lenses")):
    said = M._fix_parts("j", {"inputs": {"image": str(side)}, "description": text}, {"glb": str(glb)}, {"glb": 1}, {})
    check(any(says in x for x in said), (text, said))
shutil.rmtree(tmp)
print(f"check_5681_3d: {n} checks passed")
