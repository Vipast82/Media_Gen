"""parts3d (5.40.0): the plan (vision answer checked, description fallback), the body description, and the runner's
order of steps with stand-in children (no GPU, no vision model)."""
import json
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import parts3d as P  # noqa: E402

# body plan from the description
assert P.body_plan("a stylised brown bear standing on four legs, black sunglasses", None) == "quadruped"
assert P.body_plan("a stylised hawk standing on two legs with talons, two folded wings", 2) == "bird"
assert P.body_plan("an upright raccoon king on two legs, two arms", 2) == "biped"

# the description's words
d = ("an upright raccoon on two legs, two arms, one ringed tail, black fedora, sunglasses, pinstripe vest, holds brown "
     "candy sack, purple smoke bombs on belt")
got = {i["name"]: (i["kind"], i["attach"]) for i in P.plan_from_words(d, "biped")}
assert got == {"black fedora": ("prop", "head_top"), "sunglasses": ("eyewear", "face_front"),
               "candy sack": ("prop", "hand_right"), "smoke bombs": ("prop", "waist_right")}, got
got = {i["name"] for i in P.plan_from_words("a turtle on four legs, red bedroll, yellow canteen, bucket and pouch",
                                            "quadruped")}
assert got == {"red bedroll", "yellow canteen", "bucket", "pouch"}, got

# the vision model's plan, checked
plan = P.normalise_plan({"body": "quadruped", "animal": "bear", "items": [
    {"name": "Black Sunglasses", "kind": "prop", "attach": "eyes", "under": "the eyes"},
    {"name": "black studded leather vest", "kind": "prop", "attach": "chest_front"},      # clothing stays on
    {"name": "red bedroll", "kind": "prop", "attach": "back_top", "under": "the plain shell"}]},
    "a bear", "biped")
assert plan["body"] == "quadruped" and plan["animal"] == "bear"
assert [(i["name"], i["kind"], i["attach"]) for i in plan["items"]] == [
    ("black sunglasses", "eyewear", "face_front"), ("red bedroll", "prop", "back_top")], plan
assert P.normalise_plan(None, "a raccoon with a gold crown", "biped")["items"][0]["attach"] == "head_top"
# the same item twice (a smoke bomb on each hip): one prop, attached at both points
two = P.normalise_plan({"body": "biped", "items": [{"name": "purple smoke bomb", "attach": "waist_right"},
                                                   {"name": "purple smoke bomb", "attach": "waist_left"}]}, "", "biped")
assert len(two["items"]) == 1 and two["items"][0]["attach"] == "waist_right" and two["items"][0]["also"] == ["waist_left"]
# the vision model's names don't match the description's words exactly
assert P.body_description("a raccoon, black fedora, pinstripe vest", ["black fedora hat"]) == "a raccoon, pinstripe vest"

# the body's description without the items taken off
bd = P.body_description("a stylised brown bear standing on four legs, one tiny tail, black sunglasses, black studded "
                        "leather vest", ["black sunglasses"])
assert bd == "a stylised brown bear standing on four legs, one tiny tail, black studded leather vest", bd
assert P.body_description(d, ["black fedora", "sunglasses", "candy sack", "smoke bombs"]) == \
    "an upright raccoon on two legs, two arms, one ringed tail, pinstripe vest", P.body_description(
        d, ["black fedora", "sunglasses", "candy sack", "smoke bombs"])

# the runner with stand-in children: order of steps, references passed on, files of the result
from PIL import Image  # noqa: E402

tmp = Path(tempfile.mkdtemp())
OUT = tmp / "game"
OUT.mkdir()
jobs: dict = {}
calls: list = []


def _png(name):
    p = OUT / f"{name}.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(p)
    return f"/files/game/{p.name}"


def _glb(name):
    import trimesh
    p = OUT / f"{name}.glb"
    trimesh.creation.box((0.5, 1.0, 0.3)).export(p)
    return f"/files/game/{p.name}"


class _Cancel(Exception):
    pass


def capture_job(tool, **kw):
    return {"tool": tool, "kw": kw}


def create_child(parent, job):
    cid = f"{len(jobs):012x}"
    jobs[cid] = {"id": cid, "status": "queued", "tool": job["tool"], "kw": job["kw"], "files": {}}
    return cid


OOM = set()        # names whose 3D build runs the GPU out of memory


def run_child(client, cid, label):
    j = jobs[cid]
    # the tool's own argument checks (5.41.5's retry asked for texture_size 512 and failed Capo's whole build)
    if j["tool"] == "generate_3d_model" and j["kw"].get("texture_size") not in (None, 1024, 2048, 4096):
        j["status"] = "failed"
        raise ValueError("texture_size must be 1024, 2048 or 4096")
    calls.append((j["tool"], j["kw"].get("name"), j["kw"].get("images") or j["kw"].get("views") or j["kw"].get("image")))
    if j["kw"].get("name") in OOM:
        j["status"] = "failed"
        raise RuntimeError("the GPU ran out of memory twice, also after freeing everything")
    if j["tool"] == "edit_image":
        j["files"] = {"png": _png(j["kw"]["name"])}
    else:
        j["files"] = {"glb": _glb(j["kw"]["name"]), "review_png": _png(j["kw"]["name"] + "_review")}
        j["notes"] = ["built"]
    j["status"] = "done"
    return j


parent = {"id": "p" * 12, "status": "queued", "library": "game", "name": "capo", "params": {
    "sheet_ref": "upload:abc_sheet.png", "sheet_path": str(tmp / "sheet.png"), "description": d, "expected_legs": 2,
    "seed": 5, "game_faces": 20000, "texture": True, "texture_size": 1024, "qa": True, "view_notes": ["views read"]}}       # no assembly: a job from before 5.42.0, the kit
Image.new("RGB", (64, 64), (255, 255, 255)).save(tmp / "sheet.png")
jobs[parent["id"]] = parent


def _get(j):
    return jobs.get(j)


def _update(j, **kw):
    jobs[j].update(kw)


S = types.SimpleNamespace(_get=_get, _update=_update, now=lambda: "now", create_child=create_child,
                          capture_job=capture_job, run_child=run_child, JobCancelled=_Cancel, PROMPT_LLM_URL=None,
                          _url_to_path=lambda u: OUT / u.split("/")[-1], _url=lambda p: f"/files/game/{Path(p).name}",
                          LOCAL_RUNNERS={}, RUN_TIMEOUTS={}, JOB_TIMEOUT=3600)
P.register(S)
assert "mesh3d_parts" in S.LOCAL_RUNNERS
placed_kw = {}


def _checked(body, parts, out, plan, **kw):
    placed_kw.update(kw)
    return {"placed": [{"name": x["name"], "attach": x["attach"]} for x in parts], "notes": ["attached"],
            "skipped": []}


sys.modules["placefit"] = types.SimpleNamespace(assemble_checked=_checked)
P.run_parts(None, parent["id"])
done = jobs[parent["id"]]
assert done["status"] == "done", done
tools = [c[0] for c in calls]
names = [c[1] for c in calls]
# A (items on), B (items off), the front is the anchor, then left and back drawn from B, the body, then each prop
assert names[:5] == ["capo_ref_a", "capo_ref_b", "capo_view_left", "capo_view_back", "capo_body"], names
assert calls[1][2] == [jobs[parent["id"]]["prod"]["ref_a"]], calls[1]          # B is edited from A
assert calls[2][2][0] == jobs[parent["id"]]["prod"]["ref_b"]                   # the other views are drawn from B
body_views = calls[4][2]
assert set(body_views) == {"front", "left", "back"} and body_views["front"] == jobs[parent["id"]]["prod"]["ref_b"]
body_kw = jobs[jobs[parent["id"]]["prod"]["body"]]["kw"]
assert body_kw["route"] == "single" and "sack" not in body_kw["description"] and "fedora" not in body_kw["description"]
props = [n for n in names if n.startswith("capo_prop_")]
meshes = [n for n in names if n.startswith("capo_") and n not in names[:5] and not n.startswith("capo_prop_")]
# the sunglasses: glasses.py finds none on the stand-in picture, so they are built as a prop like the others
assert props == ["capo_prop_black_fedora", "capo_prop_sunglasses", "capo_prop_candy_sack", "capo_prop_smoke_bombs"], props
assert meshes == ["capo_black_fedora", "capo_sunglasses", "capo_candy_sack", "capo_smoke_bombs"], meshes
prop_kw = jobs[jobs[parent["id"]]["prod"]["mesh_candy_sack"]]["kw"]
assert prop_kw["game_faces"] == P.PROP_FACES and prop_kw["route"] == "single" and prop_kw["expected_legs"] == 0
assert prop_kw["detail"] in ("512", "1024", "1536"), prop_kw["detail"]        # the tool takes it as a string
f = done["files"]
assert f["glb"].endswith("_parts.glb") and f["glb_body"] and f["parts_json"] and f["reference_png"] and f["body_png"]
assert {"glb_prop_black_fedora", "glb_prop_candy_sack", "glb_prop_smoke_bombs"} <= set(f), f
pj = json.loads((OUT / f["parts_json"].split("/")[-1]).read_text())
assert [x["name"] for x in pj["props"]] == ["black_fedora", "sunglasses", "candy_sack", "smoke_bombs"], pj
assert done["notes"][0].startswith("parts route: 4 prop(s)"), done["notes"][:3]
# 5.41.0: the props are placed against picture A (the front anchor here), measured against picture B
assert placed_kw["a_png"] and placed_kw["view"] == "front" and callable(placed_kw["render"]), placed_kw
assert placed_kw["labels"]["candy_sack"] == "candy sack", placed_kw["labels"]
assert "capo_body2" not in names, names      # the stand-in pictures can't be measured: no second body build
# a second run resumes: no new children
n0 = len(jobs)
jobs[parent["id"]]["status"] = "queued"
P.run_parts(None, parent["id"])
assert len(jobs) == n0, "children were made again on resume"

# 5.41.5: a prop that runs the GPU out of memory is built again with another seed; one that fails both times is left
# off, and its own picture and attach points go to placefit so its colours keep its place in the picture
P.body_fit = lambda glb, png, view: None
for both in (False, True):
    pid = ("o" if both else "n") * 12
    jobs[pid] = {"id": pid, "status": "queued", "library": "game", "name": "capo", "params": dict(parent["params"])}
    calls.clear()
    placed_kw.clear()

    def run_child_oom(client, cid, label, _both=both):
        kw = jobs[cid]["kw"]
        if kw.get("name") == "capo_candy_sack" and (_both or kw.get("seed") == parent["params"]["seed"]):
            calls.append((jobs[cid]["tool"], kw.get("name"), kw.get("image")))
            jobs[cid]["status"] = "failed"
            raise RuntimeError("the GPU ran out of memory twice, also after freeing everything")
        return run_child(client, cid, label)
    S.run_child = run_child_oom
    P.run_parts(None, pid)
    S.run_child = run_child
    dj = jobs[pid]
    said = " ".join(dj["notes"])
    retry = [c for c in calls if c[1] == "capo_candy_sack" and c[0] == "generate_3d_model"]
    assert len(retry) == 2, (both, retry)
    if not both:
        assert "built again with another seed" in said and "candy_sack" in " ".join(dj["files"]), dj["notes"]
        assert not placed_kw.get("unbuilt_pictures"), placed_kw.get("unbuilt_pictures")
    else:
        assert "failed to build" in said, dj["notes"]
        un = placed_kw.get("unbuilt_pictures") or {}
        assert "candy sack" in un and un["candy sack"]["attach"] and un["candy sack"]["picture"], un
OOM.clear()

# 5.41.2: a body that matches its clean picture's outline badly is built again from that picture alone, and the
# better one kept (the 5.40.4 Weasel, 0.52); a good one (0.80) is not
for first, second, rebuilt in ((0.52, 0.81, True), (0.52, 0.40, False), (0.80, None, False)):
    P.body_fit = lambda glb, png, view, _f=first, _s=second: _s if "body2" in str(glb) else _f
    pid = f"q{int(first * 100)}{int((second or 0) * 100)}".ljust(12, "0")
    jobs[pid] = {"id": pid, "status": "queued", "library": "game", "name": "weasel", "params": dict(
        parent["params"], description="a weasel on four legs, one long tail, maroon briefcase", expected_legs=4)}
    calls.clear()
    P.run_parts(None, pid)
    dj = jobs[pid]
    names2 = [c[1] for c in calls]
    assert dj["status"] == "done", dj
    assert ("weasel_body2" in names2) == (first < P.BODY_FIT_MIN), (first, names2)
    used = jobs[dj["prod"]["body_2"]]["files"]["glb"] if rebuilt else jobs[dj["prod"]["body"]]["files"]["glb"]
    assert dj["files"]["glb_body"] == used, (first, second, dj["files"]["glb_body"], used)
    said = " ".join(dj["notes"])
    assert ("built again from the clean left and front pictures" in said) == rebuilt, dj["notes"]
    if first < P.BODY_FIT_MIN and not rebuilt:
        assert "so the first is kept" in said, dj["notes"]
    body2 = [c for c in calls if c[1] == "weasel_body2"]
    if body2:
        kw = jobs[dj["prod"]["body_2"]]["kw"]
        assert kw["shape_views"] == ["front"] and kw["seed"] == parent["params"]["seed"] + 1, kw

# 5.42.0: assembly "merged" (the tool's default) builds one model from picture A with the items on: nothing is taken off,
# the views are drawn from A, no props and no placement
P.body_fit = lambda glb, png, view: None
for mode in ("merged", "both"):
    pid = f"m{mode}".ljust(12, "0")
    prm = dict(parent["params"], assembly=mode)
    jobs[pid] = {"id": pid, "status": "queued", "library": "game", "name": "capo", "params": prm}
    calls.clear()
    placed_kw.clear()
    P.run_parts(None, pid)
    dj = jobs[pid]
    assert dj["status"] == "done", dj
    nm3 = [c[1] for c in calls]
    if mode != "both":
        assert nm3 == ["capo_ref_a", "capo_view_left", "capo_view_back", "capo_body"], nm3
        assert calls[1][2][0] == dj["prod"]["ref_a"]                  # the views are drawn from A
        bk = jobs[dj["prod"]["body"]]["kw"]
        assert set(bk["views"]) == {"front", "left", "back"} and bk["views"]["front"] == dj["prod"]["ref_a"]
        assert "sack" in bk["description"] and "fedora" in bk["description"], bk["description"]
        assert dj["files"]["glb"] == jobs[dj["prod"]["body"]]["files"]["glb"] and "parts_json" not in dj["files"]
        assert dj["notes"][0].startswith("merged: one model"), dj["notes"][:2]
        assert not placed_kw, "merged mode placed props"
    else:
        assert nm3[:2] == ["capo_ref_a", "capo_ref_b"] and "capo_body" in nm3 and placed_kw, nm3
        assert nm3[-3:] == ["capo_m_view_left", "capo_m_view_back", "capo_merged"], nm3
        mk = jobs[dj["prod"]["merged"]]["kw"]
        assert mk["views"]["front"] == dj["prod"]["ref_a"] and "sack" in mk["description"], mk
        assert dj["files"]["glb"].endswith("_parts.glb") and dj["files"]["glb_merged"] and dj["files"]["parts_json"]
        assert dj["notes"][0].startswith("parts route: 4 prop(s)"), dj["notes"][:2]
print("parts ok")
