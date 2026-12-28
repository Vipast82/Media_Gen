"""5.68.2, without a GPU, from the builds on 5.68.1: a head correction that takes away what the head wears (BS-MATRIARCH's hair
curlers), a tail that started on the cape's hem (the King), two surfaces on one piece of the colour map (BS-BISONCHIEF)."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_5662_3d as C2  # noqa: E402
import parts3d as P  # noqa: E402

n = 0


def check(ok, msg=""):
    global n
    assert ok, msg
    n += 1


RABBIT = dict(description="a crouched rabbit on four legs, two ears, hair curlers, a small round white tail", expected_legs=4,
              expected_parts={"tails": 1, "ears": 2})
body = {"body": "quadruped", "animal": "rabbit", "items": []}


def tail_from(j, c):
    return next(k for k, v in j["prod"].items() if [v] == c["ref_a_tail"]["images"])


j, c = C2.build("lost0", body, {"turned": [False]}, **RABBIT)
check("ref_a_head_2" not in c and tail_from(j, c) == "ref_a_head", "nothing lost: one correction")
j, c = C2.build("lost1", body, {"turned": [False], "gone": [["the hair curlers"], []], "there": [True, False]}, **RABBIT)
check("hair curlers" in c["ref_a_head_2"]["prompt"] and c["ref_a_head_2"]["images"] == [j["prod"]["ref_a"]], list(c))
check(tail_from(j, c) == "ref_a_head_2" and c["ref_a_head_2"]["seed"] != c["ref_a_head"]["seed"], "the second one kept them")
j, c = C2.build("lost2", body, {"turned": [False], "gone": [["hair curlers"], ["hair curlers"]],
                                "there": [True, False, True, False]}, **RABBIT)
check(tail_from(j, c) == "ref_a" and any("was not used" in x for x in j["notes"]), "lost twice: the first picture stays")
# 5.68.3: the example in the question came back for BS-BISONCHIEF, who has no curlers
j, c = C2.build("lost3", body, {"turned": [False], "gone": [["hair curlers"]], "there": [False]}, **RABBIT)
check("ref_a_head_2" not in c and tail_from(j, c) == "ref_a_head", "something that was never there is not lost")
j, c = C2.build("lost4", body, {"turned": [False], "gone": [["hat"], ["hat"]], "there": [True, False, True, False],
                                "seen": [2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1]}, **RABBIT)
check(tail_from(j, c) == "ref_a_head" and any("lost this: the hat" in x for x in j["notes"]), "a turned head is worse than a lost hat")


def ask(x):
    left = [True, False] * 3

    def llm(_s, content, *a, **k):
        assert "curler" not in content[-1]["text"].split("Can you clearly")[0], "no examples to repeat"
        return {"gone": x} if "is picture 1 with" in content[-1]["text"] else {"there": left.pop(0)}
    return P.lost_parts(C2.PIC, C2.PIC, llm)


check(ask(["the far ear", "second eye", "ears"]) == [] and ask(["Her curlers"]) == ["curlers"], "what is meant to go is not lost")
check(P.lost_parts("a", "b", None) == [], "no vision model")

# ------------------------------------------------------------------ the tail starts on the body, not on a cape's hem
import check_5663_3d as C3  # noqa: E402
import check_tailfix as CT  # noqa: E402
import tailfix as TF  # noqa: E402
import texproject as T  # noqa: E402

tmp = Path(tempfile.mkdtemp())
side, plain = tmp / "side.png", tmp / "plain.glb"
CT.side_drawing(side, True)
CT.body_glb(plain, False)
good = TF.rebuild_tail(plain, side, out=tmp / "good.glb", description=C3.RINGED, expected_legs=2)
check(good["rebuilt"], good)
real, asked = TF._rump, []


def hem(m, x, y):                                 # the first point looked at meets a cape far behind the body
    asked.append((x, y))
    return -0.6 if len(asked) == 1 else real(m, x, y)


def back_end(path):
    return trimesh.load(path, force="mesh").vertices[:, 2].min()


TF._rump = hem
r = TF.rebuild_tail(plain, side, out=tmp / "hem.glb", description=C3.RINGED, expected_legs=2)
check(r["rebuilt"] and len(asked) > 1 and abs(back_end(tmp / "hem.glb") - back_end(tmp / "good.glb")) < 0.03, r)
a, b = (len(trimesh.load(tmp / x, force="mesh").faces) for x in ("good.glb", "hem.glb"))
check(abs(a - b) <= 0.1 * a, f"no sections lost to a fold: {a} {b}")
TF._rump = real

# ring colours are read across the tail; a cape's colour over the root is left out
img = np.full((200, 400, 3), 255, np.uint8)
mask = np.zeros((200, 400), bool)
mask[60:140, 20:380] = True
for i, c in enumerate(((120, 40, 160), (40, 30, 25), (200, 170, 140), (40, 30, 25), (200, 170, 140), (40, 30, 25))):
    img[60:140, 20 + 60 * i:80 + 60 * i] = c
line = np.stack([np.linspace(20, 380, 25), np.full(25, 100.0)], axis=1)
cols = TF._band_colours(img, mask, line)
check(np.abs(cols[0] - (40, 30, 25)).max() < 5 and TF._ring_swings(cols.mean(1)) == 4, cols.mean(1).round())

# ------------------------------------------------------------------ two surfaces on the same texels
RED, BLUE = (200, 60, 40), (40, 60, 200)


def plates(path, shared):
    """A red plate seen from the front, and a blue one hidden behind it; shared: both on one piece of the colour map."""
    v, f, uv = [], [], []
    for k, z in enumerate((0.1, -0.1)):
        n0 = len(v)
        v += [(-.5, 0, z), (.5, 0, z), (.5, 1, z), (-.5, 1, z)]
        f += [(n0, n0 + 1, n0 + 2), (n0, n0 + 2, n0 + 3)]
        u = 0.05 if shared or not k else 0.55
        uv += [(u, .1), (u + .4, .1), (u + .4, .9), (u, .9)]
    tex = Image.new("RGB", (256, 256), BLUE)
    if not shared:
        tex.paste(RED, (0, 0, 128, 256))
    m = trimesh.Trimesh(np.array(v, float), np.array(f), process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=np.array(uv), material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=0.9))
    m.export(path)


front = Image.new("RGB", (1024, 1024), "white")
front.paste(RED, (212, 212, 812, 812))
front.save(tmp / "front.png")
plates(tmp / "two.glb", True)
r = T.mend_shared_texels(tmp / "two.glb", {"front": str(tmp / "front.png")})
g, bn, _p, _f, _u, _n, ii = T._load(tmp / "two.glb")
at = np.asarray(T._image_array(g, bn, ii).convert("RGB")).astype(int)[128, 60]
check(r["views"] == ["front"] and r["share"] > 0.2 and at[0] > 150 and at[2] < 90, (r, at))
plates(tmp / "own.glb", False)
before = (tmp / "own.glb").read_bytes()
r = T.mend_shared_texels(tmp / "own.glb", {"front": str(tmp / "front.png")})
check(r == {"share": 0.0, "views": []} and (tmp / "own.glb").read_bytes() == before, "nothing shared: nothing touched")
shutil.rmtree(tmp)
print(f"check_5682_3d: {n} checks passed")
