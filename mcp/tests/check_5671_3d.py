"""5.67.1, without a GPU: the second build of a four-legged animal is led by its side drawing, a short tail that came out as
another shape is reported, and the job says why a wrong tail was left. (A long stub: check_5663_3d.)"""
import shutil
import sys
import tempfile
import types
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import mesh3d as M  # noqa: E402
import qa3d as Q  # noqa: E402

n = 0


def check(ok, msg=""):
    global n
    assert ok, msg
    n += 1


tmp = Path(tempfile.mkdtemp())
RABBIT = "a crouched rabbit matriarch on four legs, one small round white tail"

# ------------------------------------------------------------------ the second build
for v in ("front", "left", "back"):
    Image.new("RGB", (32, 32), "white").save(tmp / f"{v}.png")


def second(want: int, shape_view: str) -> dict:
    """What the second build is asked for when a part of the first came out doubled."""
    asked = {}

    def capture(tool, **kw):
        asked.update(kw)
        raise RuntimeError("enough")
    S = types.SimpleNamespace(UPLOAD_DIR=tmp, _get=lambda j: {}, _update=lambda *a, **k: {}, capture_job=capture, create_child=lambda *a: "c",
                              JobCancelled=type("JobCancelled", (Exception,), {}))
    p = {"inputs": {"image": str(tmp / "front.png"), "view_left": str(tmp / "left.png"), "view_back": str(tmp / "back.png")},
         "shape_from": "anchor", "shape_view": shape_view, "shape_views_arg": ["agree"], "seed": 7, "texture": True,
         "description": RABBIT, "expected_legs": want}
    keep, M.S = M.S, S
    try:
        r = M._retry_build("j", {"library": "personal", "name": "x"}, p,
                           {"retry": ["review: 4 ears where 2 are expected"], "problems": ["4 ears"], "note": "", "want": want},
                           {}, {}, {}, tmp, "x")
    finally:
        M.S = keep
    check("enough" in r["note"], r)
    return asked


four = second(4, "left")
check(four["anchor_view"] == "side" and four["shape_from"] == "anchor" and four["shape_views"] == ["agree"], four)
check(four["seed"] == 8, "the same drawings need another seed")
check(set(four["views"]) == {"front", "left", "back"}, "with every drawing")
two = second(2, "left")
check(two["anchor_view"] == "front" and two["seed"] == 7, "an upright character: from the other drawing, as before")

# ------------------------------------------------------------------ the short tail's shape
tiles = []
for v in Q._VIEW_DIRS:
    Image.new("RGB", (64, 64), "gray").save(tmp / f"t_{v}.png")
    tiles.append((v, tmp / f"t_{v}.png"))


def review(answer: str, description: str, legs: int = 4) -> tuple:
    asked = []

    def llm(system, content, *a, **k):
        t = content[-1]["text"]
        if "grows out of the rump" in t:
            asked.append(t)
            return {"answer": answer, "where": "an orange paddle"}
        if "\"problems\"" in t:
            return {"counts": {"heads": 1, "faces": 1, "legs": legs, "tails": 1, "arms": 0}, "unsure": [], "problems": [], "changed": []}
        return {}
    return Q.review(tiles, tiles[0][1], llm=llm, checks=("tail",), description=description, expected_legs=legs), asked


r, asked = review("wrong", RABBIT)
check(r["verdict"] == "unsure" and "an orange paddle" in r["warning"], r["note"])
check(len(asked) == 1 and "small, round, white" in asked[0], asked)
r = review("right", RABBIT)[0]
check(r["verdict"] == "good", ("the right tail passes", r["note"], r["problems"]))
check(not review("wrong", "a fox on four legs with a long bushy tail")[1], "only a short tail is asked about")
check(not review("wrong", "an upright rabbit with a small round tail", 2)[1], "and only on four legs")
check("tail" in Q.STRICT_CHECKS, "asked by default")

# ------------------------------------------------------------------ why a wrong tail was left
import eyes  # noqa: E402
import glasses  # noqa: E402
import texproject as T  # noqa: E402

M.S = types.SimpleNamespace(_get=lambda j: {"params": {}}, _update=lambda *a, **k: {}, _url_to_path=lambda u: Path(u))
eyes.repaint_eyes = glasses.build_eyewear = T.cap_lenses = lambda *a, **k: {}
par = {"inputs": {"image": str(tmp / "front.png"), "view_left": str(tmp / "left.png")}, "description": "a raccoon, one tail"}
for fault in ("18% of the model's size long, drawn 45%", None):
    M._tail_step = lambda *a, **k: {"rebuilt": False, "skipped": "no clean cut", "fault": fault}
    got = " ".join(M._fix_parts("j", par, {"glb": str(tmp / "m.glb")}, {}, {}))
    check(("drawn 45%" in got and "no clean cut" in got) == bool(fault), got)
shutil.rmtree(tmp)
print(f"check_5671_3d: {n} checks passed")
