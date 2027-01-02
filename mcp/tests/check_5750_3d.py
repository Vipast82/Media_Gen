#!/usr/bin/env python3
"""5.75.0, without a GPU: objects are not checked for a head, a face, eyes or legs, and a shape that does not fit the GPU at 1024
voxels is made at 512 at once, whichever refiner it was going to. Names and numbers are those of the server's jobs of 2027-01-01."""
import os
import sys
import tempfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
os.environ.update(STATE_DIR=str(tmp / "state"), OUTPUT_ROOT=str(tmp / "out"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import mesh3d as M  # noqa: E402
import qa3d as Q  # noqa: E402
import server as S  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

n = 0


def check(c, msg):
    global n
    assert c, msg
    n += 1


# ------------------------------------------------------------------ the check with the vision model
tiles = []
for v in Q._VIEW_DIRS:
    im = Image.new("RGB", (256, 256), "white")
    ImageDraw.Draw(im).rectangle((90, 30, 166, 226), fill="brown")
    im.save(tmp / f"{v}.png")
    tiles.append((v, tmp / f"{v}.png"))
NONE = {"heads": 0, "faces": 0, "tails": 0, "legs": 0, "stubs": 0, "arms": 0, "horns": 0, "wings": 0, "ears": 0}


def review(description, drawn, built, items=None, legs=0, second="no", **kw):
    asked = []

    def llm(system, content, *a, **k):
        t = content[-1]["text"]
        if "Count its parts ONCE" in t:
            return {"counts": {**NONE, **drawn}, "unsure": [], "items": items or {}}
        if "The images show ONE 3D model of" in t:
            return {"counts": {**NONE, **built}, "unsure": [], "problems": [], "changed": []}
        if "SECOND face" in t:
            asked.append("second")
            return {"answer": second, "where": "the same face on the back", "view": "back"}
        if "Look only at the model's eyes" in t:
            asked.append("eyes")
            k = 2 if built.get("faces") else 0
            return {"eyes": k, "left_side": k // 2, "right_side": k // 2, "same_size": "yes" if k else "no", "same_height": "yes" if k else "no",
                    "extra_eye": "no", "chrome": "no", "pupils_match": "yes" if k else "no", "blurry": "no", "where": ""}
        if "painted copy of a prop or body part" in t:
            return {"answer": "no", "what": "", "where": ""}
        if "exactly ONE" in t:
            if not any(v for k, v in built.items() if k not in NONE):
                return {"left": 0, "right": 0, "one_on_each_side": "no", "total": 0, "note": ""}
            return {"left": 1, "right": 1, "one_on_each_side": "no", "total": 1, "note": ""}
        return {}
    return Q.review(tiles, tiles[0][1], llm=llm, description=description, expected_legs=legs, **kw), asked


for what, drawn, built, items in (
        ("one big tree with a thick brown trunk, a round woodpecker hole, two broken branches and a blocky green leaf crown", {}, {"crown": 1}, {}),
        ("one standing shop sign: a square wooden post on a flat base with an arm, a wooden board with a black bag picture hanging from it", {}, {"bag": 1}, {"bag": 1}),
        ("one closed purple treasure chest with a gold frame and a metal lock", {}, {"legs": 4, "treasure chest": 1}, {"treasure chest": 1}),
        ("two square wooden posts with one curved dark rope between their tops", {"legs": 2}, {"legs": 2}, {}),
        ("one small round piece of grassy ground with a wooden sign, grey rocks and bushes", {}, {"rocks": 10, "bushes": 10, "wooden sign": 1},
         {"rocks": None, "bushes": 1, "wooden sign": 1}),
        ("one solid heap of chunky gold coins with a few coloured gems", {}, {"gold coin": 12, "red gem": 6}, {"gold coin": 11, "red gem": 3})):
    r, asked = review(what, drawn, built, items)
    check(r["verdict"] == "good" and not r["warning"], (what, r["warning"]))
    check(not asked, ("no question about eyes or a second face", what, asked))

r, _ = review("one standing shop sign with an arm, a board hanging from it", {}, {"wooden board": 0}, {"wooden board": 1})
check(r["verdict"] == "bad" and "0 wooden board" in r["warning"] and "head" not in r["warning"], r["note"])
r, _ = review("one blue flag on a pole", {}, {"flag": 2}, {"flag": 1})
check(r["verdict"] == "bad" and "2 flag" in r["warning"], "and one that was drawn once and built twice")
r, _ = review("a small wooden table", {"legs": 4}, {"legs": 3}, {})
check("3 legs where the drawing has 4" in (r["warning"] or ""), "a table that lost a leg is still found")
r, _ = review("a green snake", {"heads": 1, "faces": 1}, {"heads": 0, "faces": 0})
check("0 heads" in r["warning"] and "0 faces" in r["warning"], "a snake has no legs but a head")
r, _ = review("a green snake", {"heads": 1, "faces": 1}, {"heads": 1, "faces": 1, "legs": 2})
check("2 legs" in r["warning"], "and no legs")
r, asked = review("one flat wooden boar target board on a wooden stand", {"heads": 1, "faces": 1}, {"heads": 1, "faces": 1}, second="yes")
check(r["verdict"] == "bad" and "a second face" in r["warning"] and "eyes" in asked, "a board with a face on both sides is still reported")
r, _ = review("a ghost with one head", {}, {})
check("0 heads" in r["warning"], "a head that the description names is looked for")
r, _ = review("a one-eyed blob", {}, {}, expected_parts={"heads": 1})
check("0 heads" in r["warning"], "and one the caller asks for")
r, _ = review("a fox on four legs", {"heads": 1, "faces": 1, "legs": 4}, {"heads": 0, "faces": 0, "legs": 4}, legs=4)
check("0 heads" in r["warning"] and "0 faces" in r["warning"], "creatures as before")
check([Q._several(x) for x in ("rocks", "gold coins", "glass", "cactus", "stone block", "")] == [True, True, False, False, False, False], "names for several")

# ------------------------------------------------------------------ legs counted on the mesh
chest = [trimesh.creation.box((1, .7, .7), trimesh.transformations.translation_matrix((0, .75, 0)))]
chest += [trimesh.creation.box((.14, .42, .14), trimesh.transformations.translation_matrix((x, .21, z))) for x in (-.4, .4) for z in (-.25, .25)]
trimesh.util.concatenate(chest).export(tmp / "chest.glb")
job = lambda d, want: {"id": "x", "params": {"description": d, "expected_legs": want}}
b = M.build_checks(job("one closed purple treasure chest with a gold frame and a metal lock", 0), tmp / "chest.glb")
check(not [x for x in b["problems"] if "legs" in x] and "legs" not in b["note"] and not [x for x in b["retry"] if "legs" in x] and b["score"][1] == 0, b)
b = M.build_checks(job("a mechanic with two arms, wearing a jacket", 0), tmp / "chest.glb")
check([x for x in b["problems"] if "4 legs where 0" in x], ("somebody without legs is still checked", b["problems"]))
b = M.build_checks(job("a dog on four legs", 2), tmp / "chest.glb")
check([x for x in b["problems"] if "4 legs where 2" in x], b["problems"])

# ------------------------------------------------------------------ out of GPU memory
SHAPE = ("ComfyUI error: VaeDecodeShapeTrellis: torch.OutOfMemoryError: Allocation on device 0 would exceed allowed memory. (out of memory)\n"
         "Currently allocated     : 13.51 GiB\nRequested               : 1.81 GiB")
OTHER = "ComfyUI error: RemeshMesh: torch.OutOfMemoryError: CUDA out of memory"
S.JOBS_DIR.mkdir(parents=True, exist_ok=True) if hasattr(S, "JOBS_DIR") else (S.STATE_DIR / "jobs").mkdir(parents=True, exist_ok=True)
S._wait_vram = S._comfy_free = lambda *a, **k: None
M._ensure_clay = lambda *a, **k: None
for model, refiner in (("trellis2", "direct3d_native"), ("trellis2", "hi3d"), ("pixal3d_mv", "direct3d_native")):
    p = {"model": model, "refiner": refiner, "files": {r: M.FILES[r][1][0] for r in M.roles(model, True, refiner)}, "seed": 1, "detail": "1024",
         "game_faces": 10000, "texture": True, "texture_size": 1024, "keep_detail": True, "shape_resolution": 1024, "steps": 25, "clean_mesh": True,
         "shape_512": True}
    g = M.build_mesh3d(p, "x", {k: "a.png" for k in ("image", "view_left", "view_back", "view_right")})
    lost = [(i, v) for i, node in g.items() for v in node["inputs"].values() if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in g]
    check(not lost and not [1 for x in g.values() if x["class_type"] == "Trellis2UpsampleStage"], ("the 512 shape goes into every refiner", model, refiner, lost))
M.status = lambda *a, **k: {"ready": True}
M.pick_files = lambda *a, **k: ({}, [])
S._comfy_upload = lambda *a, **k: "x.png"
M.build_mesh3d = lambda p, *a: {"p": dict(p)}
M.finish_mesh3d = lambda jid, e: S._update(jid, status="done")


def build(runner, errors, **params):
    """errors: what each try ends in, None for a good one. -> (the job, [(refiner, 512?)], the error)."""
    S._jobs["j"] = {"id": "j", "status": "running", "notes": [], "workflow": params.pop("workflow", "mesh3d"), "refiner_notes": None,
                    "params": {"model": "trellis2", "refiner": "direct3d_native", "detail": "1024", "clean_resolution": "auto",
                               "refiner_notes": ["the clay picture fed the refiner"], **params}}
    tries, left = [], list(errors)

    def run(p):
        tries.append((p["refiner"], bool(p.get("shape_512"))))
        e = left.pop(0)
        if e:
            raise e if isinstance(e, Exception) else RuntimeError(e)

    def comfy_job(client, jid):
        run(S._get(jid)["params"])
        S._update(jid, status="done")
    S.run_comfy_job = comfy_job
    S._comfy_exec = lambda client, jid, key, graph: run(graph()["p"])
    err = None
    try:
        runner(None, "j")
    except Exception as exc:  # noqa: BLE001
        err = exc
    return S._get("j"), tries, err


D, H = "direct3d_native", "hi3d"
for forced in (False, True):
    j, tries, err = build(M.run_mesh3d_d3d, [SHAPE, None], refiner_forced=forced)
    check(tries == [(D, False), (D, True)] and err is None and j["status"] == "done", ("the raccoon: smaller at once, the same refiner", tries, err))
    check(any("512 voxels" in x for x in j["refiner_notes"]) and j["refiner_notes"][0].startswith("the clay"), j["refiner_notes"])
j, tries, err = build(M.run_mesh3d_d3d, [SHAPE, "a node error", None])
check(tries == [(D, False), (D, True), (H, True)] and err is None, ("then Hi3D, still at 512", tries, err))
j, tries, err = build(M.run_mesh3d_d3d, ["a node error", SHAPE, None])
check(tries == [(D, False), (H, False), (H, True)] and err is None, ("Hi3D runs out: smaller", tries, err))
check(len(j["refiner_notes"]) == 3, j["refiner_notes"])
j, tries, err = build(M.run_mesh3d_d3d, [SHAPE] * 3)
check(tries == [(D, False), (D, True), (H, True)] and "also with the shape at 512 voxels" in str(err), ("it ends, with advice", tries, err))
j, tries, err = build(M.run_mesh3d_d3d, [SHAPE, SHAPE], refiner_forced=True)
check(tries == [(D, False), (D, True)] and "VaeDecodeShapeTrellis" in str(err), ("a refiner asked for by name is kept", tries, err))
j, tries, err = build(M.run_mesh3d_d3d, [OTHER, None], clean_resolution=1536)
check(tries == [(D, False)] * 2 and j["params"]["clean_resolution"] == 1024 and "shape_512" not in j["params"], ("the clean-up's own retry stays", tries))
j, tries, err = build(M.run_mesh3d_d3d, [SHAPE, S.JobCancelled()])
check(isinstance(err, S.JobCancelled) and len(tries) == 2, "cancelled during the second try")

j, tries, err = build(M.run_mesh3d_safe, [SHAPE, None], refiner="none")
check(tries == [("none", False), ("none", True)] and err is None, ("env5_shed2: no second try at the same size", tries))
j, tries, err = build(M.run_mesh3d_safe, [OTHER, OTHER, None], refiner="none")
check(tries == [("none", False)] * 2 + [("none", True)], ("elsewhere: once more, then smaller, as before", tries))
j, tries, err = build(M.run_mesh3d_safe, [SHAPE, SHAPE], refiner="none")
check(len(tries) == 2 and "also with the shape at 512 voxels" in str(err), ("it ends", tries, err))
os.environ["FREE_BEFORE_DECODE"] = "0"
j, tries, err = build(M.run_mesh3d_safe, [SHAPE, None], refiner="none")
check(tries == [("none", False)] * 2, ("when the card is not cleared before the decode, a second try can help", tries))
print(f"5.75.0, 3D: all {n} checks passed")
