"""Check of rig/rig_template.py on real generated models (no GPU, no network, no server). Every model is rigged by
the script's own command line (as the rig service would run it), then the written GLBs are read back with numpy
only, so the check does not trust anything the script reports about itself:

  - the body type that was detected
  - bone names and parents are the template's (fixed names; tail / ear bones optional), every joint has rotation 0
  - Root moves no vertex, no vertex has more than 4 influences, every vertex is fully weighted
  - every clip of the body type is there with its frame range, loops end on their first pose, and each
    <base>__<clip>.glb holds exactly that one clip
  - flap moves a wing tip by at least 25% of the wingspan (models whose wings are spread)
  - the gate: clean models have no problems; folded wings and a wrong number of legs are reported

Run:   python3 mcp/tests/check_rig_template.py [ASSET ...]
Needs: a Python with bpy (set RIG_PYTHON, or run this file with one) or `blender` on the PATH, and the models
       (RIG_TEST_GLB_DIR, default ../qp/data/glb next to the repo). About 25 s per model."""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "rig" / "rig_template.py"
GLB_DIR = Path(os.environ.get("RIG_TEST_GLB_DIR") or REPO.parent / "qp" / "data" / "glb")
FPS = 30

# ---- what the template promises (written out here on purpose: the check must not import the code it checks)
LEG = ("UpperLeg", "LowerLeg", "Foot")
SPINE = {"Root": None, "Hips": "Root", "Spine": "Hips", "Chest": "Spine", "Neck": "Chest", "Head": "Neck"}
OPTIONAL = {"Jaw": "Head", "LeftEar": "Head", "RightEar": "Head", "Tail1": "Hips", "Tail2": "Tail1",
            "Tail3": "Tail2", "Tail4": "Tail3"}


def limb(prefix, names, parent):
    out = {}
    for n in names:
        out[prefix + n] = parent
        parent = prefix + n
    return out


def template(body_type):
    t = dict(SPINE)
    if body_type == "quadruped":
        for p, a in (("FrontLeft", "Chest"), ("FrontRight", "Chest"), ("HindLeft", "Hips"), ("HindRight", "Hips")):
            t.update(limb(p, LEG, a))
        return t
    side = ("UpperArm", "LowerArm", "Hand") if body_type == "biped" else ("WingUpper", "WingLower", "WingTip")
    for p in ("Left", "Right"):
        t.update(limb(p, side, "Chest"))
        t.update(limb(p, LEG, "Hips"))
    return t


CLIPS = {  # clip -> last frame (clips start at frame 0, 30 fps)
    "quadruped": {"idle": 60, "walk": 30, "run": 16, "attack": 24, "hit": 12, "death": 36},
    "biped": {"idle": 60, "walk": 26, "run": 16, "attack": 22, "hit": 12, "death": 36},
    "bird": {"idle": 60, "walk": 18, "flap": 14, "glide": 60, "takeoff": 30, "attack": 20, "death": 36},
}
CLIPS["bat"] = CLIPS["bird"]
LOOPS = {"idle", "walk", "run", "flap", "glide"}

# ---- the models: asset -> (body type, what the gate must say)
#   clean   = no problems at all          flap    = wings spread: the flap must travel
#   wings   = a problem about the wings   feet    = a problem about the number of legs
CASES = {
    "EN-BEAR": ("quadruped", {"clean"}),
    "EN-FROG": ("quadruped", set()),
    "EN-RAT": ("quadruped", set()),
    "BS-KING": ("biped", set()),
    "EN-BAT": ("bat", {"flap"}),
    "EN-CROW": ("bird", {"flap"}),
    "EL-VULTURE": ("bird", {"wings"}),
    "EN-HAWK": ("bird", {"wings"}),
    "BS-WEDGIE": ("bird", {"wings"}),
    "BS-TORTOISE": ("quadruped", {"feet"}),
}


def runner():
    """The command that runs a bpy script: RIG_PYTHON, this interpreter if it has bpy, or blender itself."""
    py = os.environ.get("RIG_PYTHON")
    if py:
        return [py, str(SCRIPT)]
    try:
        import bpy  # noqa: F401
        return [sys.executable, str(SCRIPT)]
    except ImportError:
        pass
    blender = shutil.which("blender")
    if blender:
        return [blender, "-b", "-P", str(SCRIPT), "--"]
    print("check_rig_template: SKIPPED (needs Blender: set RIG_PYTHON to a python that has bpy, or put blender on "
          "the PATH)")
    raise SystemExit(0)


# ---- a small glTF reader (numpy only)
COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Glb:
    def __init__(self, path):
        data = Path(path).read_bytes()
        assert data[:4] == b"glTF", f"{path} is not a GLB"
        n = struct.unpack_from("<I", data, 12)[0]
        self.j = json.loads(data[20:20 + n])
        self.bin = data[20 + n + 8:]
        self.nodes = self.j["nodes"]
        self.parent = {}
        for i, nd in enumerate(self.nodes):
            for c in nd.get("children", []):
                self.parent[c] = i
        skin = self.j["skins"][0]
        self.joints = skin["joints"]                                   # node indices
        self.names = [self.nodes[i]["name"] for i in self.joints]
        self.inverse_bind = self.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)

    def accessor(self, index):
        a = self.j["accessors"][index]
        view = self.j["bufferViews"][a["bufferView"]]
        dtype, width = COMPONENT[a["componentType"]], WIDTH[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride") or np.dtype(dtype).itemsize * width
        raw = np.frombuffer(self.bin, np.uint8, count=stride * (a["count"] - 1) + np.dtype(dtype).itemsize * width,
                            offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, (a["count"], np.dtype(dtype).itemsize * width), (stride, 1))
        out = np.ascontiguousarray(rows).view(dtype).reshape(a["count"], width).astype(np.float64)
        if a.get("normalized"):
            out /= np.iinfo(dtype).max
        return out

    def skinned_mesh(self):
        """positions, joint indices (n x 4), weights (n x 4) of all skinned primitives; and whether any primitive
        carries a second set of influences (more than 4 per vertex)."""
        P, J, W, extra = [], [], [], False
        for mesh in self.j["meshes"]:
            for prim in mesh["primitives"]:
                at = prim["attributes"]
                if "JOINTS_0" not in at:
                    continue
                P.append(self.accessor(at["POSITION"]))
                J.append(self.accessor(at["JOINTS_0"]).astype(int))
                W.append(self.accessor(at["WEIGHTS_0"]))
                extra |= "JOINTS_1" in at
        return np.concatenate(P), np.concatenate(J), np.concatenate(W), extra

    def animation(self, name):
        """times, and per node {translation / rotation: values per key}."""
        anim = next(a for a in self.j["animations"] if a["name"] == name)
        times, tracks = None, {}
        for ch in anim["channels"]:
            sampler = anim["samplers"][ch["sampler"]]
            t = self.accessor(sampler["input"]).ravel()
            times = t if times is None or len(t) > len(times) else times
            tracks.setdefault(ch["target"]["node"], {})[ch["target"]["path"]] = (t, self.accessor(sampler["output"]))
        return times, tracks

    def world(self, tracks=None, time=None):
        """World matrix of every node, at rest or at a time of an animation."""
        local = []
        for i, nd in enumerate(self.nodes):
            t = np.array(nd.get("translation", (0, 0, 0)), float)
            q = np.array(nd.get("rotation", (0, 0, 0, 1)), float)
            s = np.array(nd.get("scale", (1, 1, 1)), float)
            for path, (kt, values) in (tracks or {}).get(i, {}).items():
                v = np.array([np.interp(time, kt, values[:, c]) for c in range(values.shape[1])])
                if path == "translation":
                    t = v
                elif path == "rotation":
                    q = v / np.linalg.norm(v)
                elif path == "scale":
                    s = v
            x, y, z, w = q
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            M = np.eye(4)
            M[:3, :3] = R * s
            M[:3, 3] = t
            local.append(M)
        world = {}

        def get(i):
            if i not in world:
                world[i] = get(self.parent[i]) @ local[i] if i in self.parent else local[i]
            return world[i]
        return [get(i) for i in range(len(self.nodes))]

    def skin_points(self, P, J, W, tracks=None, time=None):
        """Where vertices P (with their 4 joints and weights) are, at rest or at a time of an animation."""
        world = self.world(tracks, time)
        M = np.stack([world[n] @ self.inverse_bind[k] for k, n in enumerate(self.joints)])
        Ph = np.c_[P, np.ones(len(P))]
        out = np.zeros((len(P), 3))
        for k in range(4):
            out += W[:, k:k + 1] * np.einsum("vij,vj->vi", M[J[:, k]], Ph)[:, :3]
        return out


def check(asset, body_type, expect, cmd, tmp):
    src = GLB_DIR / f"{asset}.glb"
    assert src.is_file(), f"no test model {src}"
    out = tmp / asset
    p = subprocess.run(cmd + [str(src), str(out), "--type", "auto", "--clips", "all"], capture_output=True, text=True)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    assert p.returncode == 0 and lines, f"{asset}: the script failed\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}"
    r = json.loads(lines[-1][7:])
    for k in ("body_type", "bones", "clips", "problems", "files"):
        assert k in r, f"{asset}: the result has no {k!r}"
    assert r["body_type"] == body_type, f"{asset}: detected as {r['body_type']}, it is a {body_type}"
    for name in r["files"].values():
        assert (out / name).is_file() and (out / name).stat().st_size > 0, f"{asset}: {name} was not written"
    g = Glb(out / r["files"]["rigged_glb"])

    # bones: fixed names and parents, rotation 0, nothing else in the skeleton
    want, optional = template(body_type), OPTIONAL
    names = set(g.names)
    assert set(want) <= names, f"{asset}: missing bones {sorted(set(want) - names)}"
    assert names <= set(want) | set(optional), f"{asset}: bones outside the template {sorted(names - set(want) - set(optional))}"
    assert sorted(r["bones"]) == sorted(g.names), f"{asset}: the result's bone list differs from the file's"
    assert 18 <= len(names) <= 35, f"{asset}: {len(names)} bones"
    objects = {nd.get("name") for i, nd in enumerate(g.nodes) if i not in g.joints}
    assert not names & objects, f"{asset}: a bone shares its name with an object: {names & objects}"
    for node, name in zip(g.joints, g.names):
        parent = {**optional, **want}[name]
        got = g.nodes[g.parent[node]]["name"] if g.parent.get(node) in g.joints else None
        assert got == parent, f"{asset}: {name} hangs under {got}, the template says {parent}"
        rot = g.nodes[node].get("rotation", [0, 0, 0, 1])
        assert max(abs(rot[0]), abs(rot[1]), abs(rot[2])) < 1e-4, f"{asset}: joint {name} has a rest rotation {rot}"
        assert not name.lower().endswith(("_joint", "_bone")), f"{asset}: bone name {name}"
    root = g.nodes[g.joints[g.names.index("Root")]]
    assert np.abs(np.array(root.get("translation", (0, 0, 0)))).max() < 1e-6, f"{asset}: Root is not at the origin"

    # skin: nothing on Root, at most 4 influences, every vertex fully weighted
    P, J, W, extra = g.skinned_mesh()
    assert not extra, f"{asset}: more than 4 influences per vertex (a JOINTS_1 set)"
    assert int((W > 1e-6).sum(axis=1).max()) <= 4
    total = W.sum(axis=1)
    assert total.min() > 0.99 and total.max() < 1.01, f"{asset}: {int((total < 0.99).sum())} vertices are not fully weighted"
    on_root = W[J == g.names.index("Root")]
    assert not len(on_root) or on_root.max() < 1e-6, f"{asset}: Root has skin weights"
    assert np.abs(g.skin_points(P, J, W) - P).max() < 1e-4, f"{asset}: the bind pose does not reproduce the mesh"

    # clips: all there, right length, loops close, one clip per clip file
    clips = CLIPS[body_type]
    have = {a["name"] for a in g.j.get("animations", [])}
    assert have == set(clips), f"{asset}: clips {sorted(have)}, expected {sorted(clips)}"
    for clip, frames in clips.items():
        times, tracks = g.animation(clip)
        assert abs(times[0]) < 1e-6 and abs(times[-1] - frames / FPS) < 1e-3, \
            f"{asset}: {clip} runs {times[0]:.3f}-{times[-1]:.3f} s, expected 0-{frames / FPS:.3f}"
        assert len(times) == frames + 1, f"{asset}: {clip} has {len(times)} keys, expected {frames + 1}"
        assert r["clips"][clip]["frames"] == frames
        if clip in LOOPS:
            for node, tr in tracks.items():
                for path, (_, v) in tr.items():
                    assert np.abs(v[0] - v[-1]).max() < 1e-4, f"{asset}: {clip} does not loop ({g.nodes[node]['name']} {path})"
        one = Glb(out / r["files"][f"{clip}_glb"])
        assert [a["name"] for a in one.j["animations"]] == [clip], f"{asset}: {clip} file holds {[a['name'] for a in one.j['animations']]}"
        assert one.names == g.names, f"{asset}: {clip} file has a different skeleton"
    for clip in ("walk", "run"):
        if clip in clips:
            assert r["clips"][clip]["foot_slide"] < 0.03, f"{asset}: {clip} feet slide {r['clips'][clip]['foot_slide']}"

    # the gate
    problems = " | ".join(r["problems"])
    if "clean" in expect:
        assert not r["problems"], f"{asset}: unexpected problems: {problems}"
    if "wings" in expect:
        assert "wing" in problems, f"{asset}: folded / fused wings were not reported ({problems or 'no problems'})"
    if "feet" in expect:
        assert "legs standing on the ground" in problems, f"{asset}: the wrong leg count was not reported ({problems})"
    note = ""
    if "flap" in expect:
        assert "wing" not in problems, f"{asset}: its wings are spread but the gate says: {problems}"
        times, tracks = g.animation("flap")
        tips = {}
        for side in ("Left", "Right"):
            mine = np.nonzero(J[np.arange(len(J)), W.argmax(axis=1)] == g.names.index(side + "WingTip"))[0]
            assert len(mine), f"{asset}: no vertex follows {side}WingTip"
            shoulder = g.world()[g.joints[g.names.index(side + "WingUpper")]][:3, 3]
            tips[side] = mine[np.argmax(np.linalg.norm(P[mine] - shoulder, axis=1))]
        idx = np.array([tips["Left"], tips["Right"]])
        span = float(np.linalg.norm(P[idx[0]] - P[idx[1]]))
        path = np.array([g.skin_points(P[idx], J[idx], W[idx], tracks, t) for t in times])       # keys x 2 x 3
        travel = min(float(np.linalg.norm(path[:, k][:, None] - path[:, k][None], axis=2).max()) for k in (0, 1))
        assert travel >= 0.25 * span, f"{asset}: flap moves a wing tip {travel / span:.0%} of the wingspan (needs 25%)"
        note = f" flap travel {travel / span:.0%} of span"
    print(f"  {asset}: {body_type}, {len(names)} bones, {len(clips)} clips, {len(r['problems'])} problems{note}")
    for prob in r["problems"]:
        print(f"      gate: {prob}")


def main():
    wanted = sys.argv[1:] or list(CASES)
    unknown = [a for a in wanted if a not in CASES]
    assert not unknown, f"no expectations for {unknown}; known: {', '.join(CASES)}"
    cmd = runner()
    tmp = Path(tempfile.mkdtemp(prefix="rig_template_"))
    try:
        for asset in wanted:
            body_type, expect = CASES[asset]
            check(asset, body_type, expect, cmd, tmp)
            shutil.rmtree(tmp / asset, ignore_errors=True)          # the files are big; keep the disk free
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("OK")


if __name__ == "__main__":
    main()
