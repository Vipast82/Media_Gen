"""Check of the free-VRAM step media-mcp adds before the big decodes (freevram.py), on the built-in LTX and 3D
graphs and on the submit gate in server.py (no GPU, no ComfyUI). Run:  python mcp/tests/check_freevram.py
Needs the packages of mcp/build/Dockerfile's first pip line (mcp, httpx, python-multipart)."""
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="mg_fv_"))
os.environ.update(STATE_DIR=str(tmp / "state"), OUTPUT_ROOT=str(tmp / "out"),
                  WORKFLOW_DIR=str(REPO / "mcp" / "workflows"), MODEL_CHECK="off")
(tmp / "state").mkdir()
(tmp / "out").mkdir()
sys.path.insert(0, str(REPO / "mcp" / "build"))
import freevram as F  # noqa: E402

fails = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        fails.append(what)


def links(g):
    return [(nid, k, v) for nid, n in g.items() for k, v in (n.get("inputs") or {}).items()
            if isinstance(v, list) and len(v) == 2 and str(v[0]) in g]


# 1. LTX-2.5 workflow: one step before the video decode, one before the audio decode
g = json.loads((REPO / "mcp" / "workflows" / "ltx25.json").read_text())
g = {k: v for k, v in g.items() if isinstance(v, dict) and "class_type" in v}
before = copy.deepcopy(g)
n = F.add_free_vram(g)
fv = [k for k, v in g.items() if v["class_type"] == F.NODE]
check(n == len(fv) >= 2, f"ltx25: {n} free steps added")
for nid, node in g.items():
    if node["class_type"] in ("VAEDecodeTiled", "LTXVAudioVAEDecode"):
        src = g[str(node["inputs"]["samples"][0])]["class_type"]
        check(src == F.NODE, f"ltx25: {node['class_type']} reads the free step")
for nid, node in g.items():
    if node["class_type"] == F.NODE:
        orig = node["inputs"]["value"]
        check(before.get(str(orig[0])) is not None, f"ltx25: free step {nid} reads the original output {orig}")
check(all(str(v[0]) in g for _, _, v in links(g)), "ltx25: every link resolves")
check(F.add_free_vram(g) == 0, "ltx25: a second pass adds nothing")
check(set(before) <= set(g), "ltx25: no node removed")

# 2. two decodes of the same output share one step
g = {"1": {"class_type": "KSampler", "inputs": {}},
     "2": {"class_type": "VAEDecode", "inputs": {"samples": ["1", 0], "vae": ["9", 0]}},
     "3": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["1", 0], "vae": ["9", 0]}},
     "9": {"class_type": "VAELoader", "inputs": {}}}
check(F.add_free_vram(g) == 1 and g["2"]["inputs"]["samples"] == g["3"]["inputs"]["samples"], "shared step for one output")
check(g["2"]["inputs"]["vae"] == ["9", 0], "other inputs untouched")

# 3. no decode -> unchanged
g = {"1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}}, "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}}}
g0 = copy.deepcopy(g)
check(F.add_free_vram(g) == 0 and g == g0, "graph without a decode is unchanged")

# 4. 3D graph (TRELLIS.2 + Hi3D, game version, texture): structure/shape/texture decodes, Hi3D first pass only
import server as S  # noqa: E402
import mesh3d  # noqa: E402  (registered by server)
model = "trellis2"
chosen, _ = mesh3d.pick_files(model, True)
files = {r: chosen.get(r) or mesh3d.FILES[r][1][0] for r in mesh3d.roles(model, True)}
g = S.BUILDERS["mesh3d"]({"model": model, "files": files, "seed": 1, "detail": "1024", "game_faces": 20000,
                          "texture": True, "texture_size": 1024, "keep_detail": True, "shape_resolution": 1024,
                          "steps": 25}, "x/y", {"image": "a.png"})
n = F.add_free_vram(g)
fed = {g[nid]["class_type"] for nid, k, v in links(g) if g[str(v[0])]["class_type"] == F.NODE}
for cls in ("VaeDecodeStructureTrellis2", "VaeDecodeShapeTrellis", "VaeDecodeTextureTrellis", "VAEDecodeHi3D",
            "Hi3DRefineStage"):
    check(cls in fed, f"3D: {cls} is freed first")
stages = [nid for nid, v in g.items() if v["class_type"] == "Hi3DRefineStage"]
freed_stages = [nid for nid in stages if g[str(g[nid]["inputs"]["mesh"][0])]["class_type"] == F.NODE]
check(len(freed_stages) == 1, f"3D: only the first Hi3D pass frees ({len(stages)} passes)")
check(all(str(v[0]) in g for _, _, v in links(g)), "3D: every link resolves")

# 5. the env switch and the submit gate
os.environ["FREE_BEFORE_DECODE"] = "0"
check(not F.enabled(), "FREE_BEFORE_DECODE=0 turns it off")
os.environ["FREE_BEFORE_DECODE"] = "1"
check(F.enabled(), "FREE_BEFORE_DECODE=1 turns it on")
del os.environ["FREE_BEFORE_DECODE"]
check(F.enabled(), "on by default")


class FakeResp:
    def __init__(self, code, body):
        self.status_code, self._b = code, body

    def json(self):
        return self._b


class FakeClient:
    def __init__(self, has):
        self.has, self.calls = has, 0

    def get(self, url, timeout=None):
        self.calls += 1
        return FakeResp(200, {F.NODE: {}} if self.has else {})


g = {"1": {"class_type": "KSampler", "inputs": {}}, "2": {"class_type": "VAEDecode", "inputs": {"samples": ["1", 0]}}}
S._free_node.update(at=0.0, ok=False)
ga = copy.deepcopy(g)
S._free_before_decode(FakeClient(False), "j1", ga)
check(ga == g, "submit: no node in ComfyUI -> graph sent as built")
S._free_node.update(at=0.0, ok=False)
c = FakeClient(True)
gb = copy.deepcopy(g)
S._free_before_decode(c, "j2", gb)
check(any(v["class_type"] == F.NODE for v in gb.values()), "submit: node in ComfyUI -> step added")
S._free_before_decode(c, "j3", copy.deepcopy(g))
check(c.calls == 1, "submit: the node check is cached")

print("FAILED:" if fails else "all checks passed", *fails, sep="\n  " if fails else "")
sys.exit(1 if fails else 0)
