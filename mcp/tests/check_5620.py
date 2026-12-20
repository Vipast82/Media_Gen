"""5.62.0: Direct3D-V3 1.1 on ComfyUI's built-in nodes with the 1.1 recipe (PixelArtistry's workflows 01/05: 15 steps,
lcm, cfg 1 with CFGOverride 4 over 10-90 %), the int8 stage files, and the clean-up at the refine's own detail."""
import os, sys, tempfile
from pathlib import Path
_tmp = Path(tempfile.mkdtemp(prefix="mg5620_"))
os.environ.update(STATE_DIR=str(_tmp / "state"), OUTPUT_ROOT=str(_tmp / "out"))
(_tmp / "state" / "jobs").mkdir(parents=True)
(_tmp / "out").mkdir()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import server as S
import mesh3d as M
import wfcheck as W
import engines27 as E

ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


def graph(**kw):
    nodes = {}

    def n(i, cls, **inputs):
        nodes[i] = {"class_type": cls, "inputs": inputs}
    p = {"detail": 1536, "model": "trellis2", **kw}
    out = E.d3d_native_graph(n, p, {"image": "a.png"}, 7, ["36", 0], ["1", 0], ["2", 0])
    return nodes, out


# ---- the 1.1 recipe
g, out = graph(d3d_version="1.1", d3d_precision="int8", d3d_guidance="auto")
ks = [v for v in g.values() if v["class_type"] == "KSampler"]
co = [v for v in g.values() if v["class_type"] == "CFGOverride"]
un = [v["inputs"]["unet_name"] for v in g.values() if v["class_type"] == "UNETLoader"]
check(len(ks) == 3 and all(k["inputs"]["sampler_name"] == "lcm" and k["inputs"]["cfg"] == 1.0
                           and k["inputs"]["steps"] == 15 and k["inputs"]["scheduler"] == "simple" for k in ks),
      "1.1: three stages, 15 lcm steps at cfg 1")
check(len(co) == 3 and all(c["inputs"]["cfg"] == 4.0 and c["inputs"]["start_percent"] == 0.1
                           and c["inputs"]["end_percent"] == 0.9 for c in co), "CFGOverride 4 over 10-90 %")
check(all(k["inputs"]["model"][0] in g and g[k["inputs"]["model"][0]]["class_type"] == "CFGOverride" for k in ks),
      "each sampler reads its override")
check(un == [f"direct3d_v3_1.1_{r}_int8_convrot.safetensors" for r in (512, 1024, 1536)], un)
check(not any(v["class_type"] == "MediaGenD3DGuidance" for v in g.values()), "no fdg node on the 1.1 default")
check(ks[0]["inputs"]["denoise"] == 1.0, "full denoise from 512")

g, _ = graph(d3d_version="1.1", d3d_precision="bf16", d3d_guidance="fdg", d3d_guidance_node=True)
fd = [v for v in g.values() if v["class_type"] == "MediaGenD3DGuidance"]
check(fd and all(f["inputs"]["high_scale"] == 5.5 for f in fd), "fdg on 1.1: fine detail 5.5")
check(all(v["inputs"]["unet_name"].endswith("_bf16.safetensors") for v in g.values() if v["class_type"] == "UNETLoader"),
      "bf16 1.1 stages when asked")
g, _ = graph(d3d_version="1.1", d3d_guidance="fdg", d3d_guidance_node=False)
check(any(v["class_type"] == "CFGOverride" for v in g.values()), "1.1 without the MediaGen node: the 1.1 recipe")

# ---- 1.0 unchanged
g, _ = graph(d3d_version="1.0", d3d_guidance="auto", d3d_guidance_node=True)
ks = [v for v in g.values() if v["class_type"] == "KSampler"]
check(all(k["inputs"]["sampler_name"] == "euler" and k["inputs"]["cfg"] == 4.0 and k["inputs"]["steps"] == E.D3D_STEPS
          for k in ks), "1.0: euler, cfg 4, 16 steps as before")
check(all(v["inputs"]["high_scale"] == 9.0 for v in g.values() if v["class_type"] == "MediaGenD3DGuidance"),
      "1.0 fdg keeps 9")

# ---- which files: int8 preferred, falling back to what is installed
have = set(E.D3D_STAGES_11_INT8.values())
check(E.d3d_precision(lambda f: f in have) == "int8" and E.d3d_version(lambda f: f in have) == "1.1", "int8 1.1")
have = {E.D3D_STAGES_11[512], E.D3D_STAGES_11[1024]}
check(E.d3d_precision(lambda f: f in have) == "bf16" and E.d3d_version(lambda f: f in have) == "1.1",
      "only bf16 installed: bf16")
check(E.d3d_version(lambda f: False) == "1.0", "no 1.1 files: 1.0")
check(E.SOURCES[E.D3D_STAGES_11_INT8[1536]][1] == "Comfy-Org/Direct3D-v3"
      and E.D3D_SIZES_GB[E.D3D_STAGES_11_INT8[512]] == 1.58, "download source and size")

# ---- clean-up resolution follows the refine
check(M.clean_res({"refiner": "direct3d_native", "detail": "1536"}) == 1536, "auto: a 1536 refine cleans at 1536")
check(M.clean_res({"refiner": "direct3d_native", "detail": "1024", "clean_resolution": "auto"}) == 1024, "1024")
check(M.clean_res({"refiner": "none", "detail": "1536"}) == 512 and M.clean_res({"refiner": "hi3d"}) == 512,
      "other builds stay at 512")
check(M.clean_res({"refiner": "direct3d_native", "detail": "1536", "clean_resolution": 512}) == 512, "explicit wins")

built = {label: S.BUILDERS[b](p, "mcp/wfcheck/x", names) for label, b, p, names in W._direct({})
         if "Direct3D-V3 1.1 int8 at 1536" in label}
check(len(built) == 1, "the graph check builds the 1.1 graph")
gg = next(iter(built.values()))
check(gg["55"]["inputs"]["resolution"] == 1536 and gg["56"]["class_type"] == "DecimateMesh"
      and gg["56"]["inputs"]["target_face_count"] == M.BAKE_SOURCE_FACES, "clean-up at 1536, 2M-face bake source")
check(any(v["class_type"] == "CFGOverride" for v in gg.values()), "the 1.1 recipe in the full build")

# ---- out of memory at the 1536 clean-up: once more at 1024
calls = []
job = {"id": "d1", "status": "running", "notes": [], "params": {"refiner": "direct3d_native", "detail": "1536",
                                                                 "clean_resolution": "auto", "refiner_forced": True}}
S._jobs["d1"] = job
S._wait_vram = lambda *a, **k: None
S._comfy_free = lambda *a, **k: None
M._ensure_clay = lambda *a, **k: None


def fake_run(client, jid):
    calls.append(dict(S._get(jid)["params"]))
    if len(calls) == 1:
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.1 GiB")
    return "ok"


S.run_comfy_job = fake_run
check(M.run_mesh3d_d3d(None, "d1") == "ok" and calls[-1]["clean_resolution"] == 1024, calls)
check(any("cleaned up at 1024" in n for n in S._get("d1")["notes"]), S._get("d1")["notes"])

print(f"check_5620: {ok} checks passed")
