"""5.47.0: the 3D quality options build valid graphs (clay, fdg, LATO.2, adaptive unwrap, UltraTex second pass,
SkinTokens), checked against a static dump of ComfyUI's node inputs plus the add-on packs' nodes."""
import json, os, sys
from pathlib import Path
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


graphs = {}
for label, builder, params, names in W._direct({}):
    if any(x in label for x in ("LATO.2", "clay render", "SkinTokens", "second pass")):
        graphs[label] = S.BUILDERS[builder](params, "mcp/wfcheck/x", names)
check(len(graphs) == 4, f"four new graphs built ({list(graphs)})")
g = graphs["3D model: clay render, Direct3D-V3 fdg, LATO.2 game mesh"]
cls = {n["class_type"] for n in g.values()}
check({"LATO2Remesh", "MediaGenD3DGuidance", "Direct3DV3Conditioning"} <= cls, f"LATO.2, fdg, D3D in the graph {cls}")
lato = next(n for n in g.values() if n["class_type"] == "LATO2Remesh")
check(lato["inputs"]["vertex_count"] == M.lato_vertices(20000 - 1000) and 200 <= lato["inputs"]["vertex_count"] <= 5000,
      f"vertex count from the triangle budget ({lato['inputs']['vertex_count']})")
d3c = next(n for n in g.values() if n["class_type"] == "Direct3DV3Conditioning")
check(d3c["inputs"]["front_image"] == ["16", 0] and g["16"]["inputs"]["image"] == "wfcheck_image.png",
      "the refiner reads the clay picture")
check(g["1"]["inputs"]["image"] == "wfcheck_image.png", "the shape reads the colour picture in refiner mode")
ks = [n for n in g.values() if n["class_type"] == "KSampler" and n["inputs"]["model"][0].startswith("99")]
check(ks and ks[0]["inputs"]["denoise"] == 0.8 and ks[0]["inputs"]["steps"] == E.D3D_STEPS,
      "fdg model into the D3D sampler, first stage starts from the coarse SDF")
un = next(n for n in g.values() if n["class_type"] == "UnwrapMesh")
check(un["inputs"]["segmenter"] == "adaptive", "adaptive unwrap")
g2 = graphs["3D model: shape from the clay render, colours from the picture"]
check(g2["1"]["inputs"]["image"] == "wfcheck_image.png" and g2["150"]["class_type"] == "LoadImage", "shape from clay")
check(g2["71"]["inputs"]["positive"] == ["153", 0], "TRELLIS.2 colours from the colour picture")
g3 = graphs["UltraTex paint with the 45-degree second pass"]
check(g3["50"]["inputs"]["base_color"] == ["61", 0] and g3["42"]["inputs"]["count"] == 4, "pass 2 feeds the colour map")
# the plain build is unchanged: decimation, pec, no clay node, plain cfg when the node is missing
p0 = {"model": "trellis2", "refiner": "direct3d_native", "files": {r: M.FILES[r][1][0] for r in M.roles("trellis2", True, "hi3d")},
      "seed": 1, "detail": "1024", "game_faces": 20000, "texture": True, "texture_size": 1024, "keep_detail": True,
      "shape_resolution": 1024, "clean_mesh": True, "d3d_guidance_node": False}
g0 = M.build_mesh3d(p0, "x", {"image": "a.png"})
c0 = {n["class_type"] for n in g0.values()}
check("LATO2Remesh" not in c0 and "MediaGenD3DGuidance" not in c0 and "16" not in g0, "defaults: decimate, cfg, no clay")
check(g0["63"]["inputs"]["segmenter"] == "pec" and g0["61"]["class_type"] == "DecimateMesh", "decimation route kept")
check(M.lato_vertices(20000) == 5000 and M.lato_vertices(2000) == 1000 and M.lato_vertices(100) == 200, "vertex mapping")
check(M.clay_use({"refiner": "none"}) is None and M.clay_use({"refiner": "direct3d_native"}) == "refiner"
      and M.clay_use({"clay": "shape", "refiner": "none"}) == "shape" and M.clay_use({"clay": "off", "refiner": "hi3d"}) is None
      and M.clay_use({"model": "pixal3d_mv", "refiner": "hi3d"}) is None, "clay modes")

# static node check: ComfyUI 0.48.2 core + the add-on nodes
oi_path = Path(os.environ.get("OI_STATIC_482", "") or "/nonexistent")
if oi_path.is_file():
    oi = json.loads(oi_path.read_text())
    oi.update({"MediaGenD3DGuidance": {"model": {"optional": False}, "mode": {"optional": False},
                                       "high_scale": {"optional": False}},
               "LATO2Remesh": {k: {"optional": k not in ("vertex_count", "seed")} for k in
                               ("vertex_count", "seed", "mesh", "model_file", "input_path", "filename_prefix",
                                "vflow_steps", "tflow_steps", "cfg", "remove_inner_walls", "rebuild_surface")},
               "SkinTokensModelLoader": {"model_name": {"optional": False}},
               "SkinTokensGenerator": {k: {"optional": False} for k in (
                   "model", "model_3d", "seed", "num_beams", "top_k", "top_p", "temperature", "repetition_penalty",
                   "use_skeleton", "bone_names", "postprocess", "skeleton_style")}})
    classic = {"KSampler", "LoadImage", "SaveImage", "VAEDecode", "VAEEncode", "VAELoader", "UNETLoader",
               "CLIPVisionLoader", "LoraLoaderModelOnly", "ImageCompositeMasked", "EmptyImage"}
    for label, gr in list(graphs.items()) + [("default", g0)]:
        for nid, node in gr.items():
            spec = oi.get(node["class_type"])
            check(spec is not None or node["class_type"] in classic, f"{label}: unknown node {node['class_type']}")
            if not spec or node["class_type"] in classic:
                continue
            new = ("LATO2Remesh", "SkinTokensGenerator", "MediaGenD3DGuidance", "UltraTexConditioning", "RenderMesh",
                   "CreateCameraOrbit", "CreateCameraInfo", "BakeTextureFromViews", "ThresholdMask", "MaskComposite",
                   "InvertMask", "ImageFromBatch", "UnwrapMesh", "Direct3DV3Conditioning", "Trellis2Conditioning",
                   "Trellis2TextureStage", "ApplyTextureToMesh", "Load3DAdvanced", "SaveGLB", "DecimateMesh")
            if node["class_type"] not in new:
                continue
            for k in node["inputs"]:
                assert k.split(".")[0] in spec, (label, node["class_type"], k)
            for k, d in spec.items():
                if node["class_type"] == "CreateCameraInfo":       # dynamic combo options, parsed flat
                    break
                if not d.get("optional"):
                    assert k in node["inputs"] or k.startswith("extra_views"), (label, node["class_type"], "missing", k)
    print("  graphs checked against the ComfyUI 0.48.2 node definitions")
print(f"check_547: {ok} checks passed")

# described clips: the prompt LLM's keyframes go to the rig service as a "clips" job; specs pass straight through
import mesh_tools as MT
seen = {}
S._llm_json = lambda system, user, **kw: seen.update(user=user) or {"clips": [
    {"name": "wave", "seconds": 1.2, "keys": [{"t": 0}, {"t": 0.5, "bones": {"RightUpperArm": {"roll": 70}}}, {"t": 1}]}]}
out = MT.describe_clips(["waves hello with the right arm", {"name": "mine", "keys": [{"t": 0}, {"t": 1}]}], "biped")
check([c["name"] for c in out] == ["mine", "wave"] and "RightUpperArm" in seen["user"] and "FrontLeftUpperLeg" not in seen["user"],
      f"descriptions written by the LLM with the biped's bones, specs kept ({[c['name'] for c in out]})")
import tempfile
tmp = Path(tempfile.mkdtemp())
glb = tmp / "m.glb"; glb.write_bytes(b"glTF")
calls = []
def fake_rig_run(client, jid, spec, src):
    calls.append(spec)
    return {"local": {}, "report": {}, "clips": {"idle": {"frames": 60}, "wave": {"frames": 36, "custom": True,
                                                                             "seconds": 1.2, "foot_slide": 0.0}},
            "body_type": "biped", "notes": [], "warnings": []}
MT.rig_run = fake_rig_run
MT.rig_cleanup = lambda jid: None
MT.thumbnail = lambda *a, **k: None
store = {}
S._get = lambda jid: store.get(jid)
S._update = lambda jid, **kw: store.setdefault(jid, {}).update(kw)
S.STATE_DIR, S._dest, S._url, S._sidecar = tmp, (lambda lib, kind: tmp), (lambda p: str(p)), (lambda *a, **k: None)
jid = "r1"
store[jid] = {"id": jid, "name": "t", "library": "personal", "status": "running", "tool": "rig_3d_model",
              "params": {"inputs": {"model": str(glb)}, "seed": 1, "formats": ["glb"], "skeleton": "auto",
                         "method": "template", "body_type": "biped", "clips": "all",
                         "custom_clips": ["waves hello with the right arm"]}}
MT.run_rig(None, jid)
j = S._get(jid)
check(calls[-1]["kind"] == "clips" and calls[-1]["custom"][0]["name"] == "wave", "a clips job with the keyframes")
check(any("described clips" in n for n in j.get("notes") or []), "the notes list the described clip")
check((j["params"].get("custom_specs") or [{}])[0].get("name") == "wave", "the keyframes are kept for a re-run")
print(f"check_547 (with clips): {ok} checks passed")

# the clay step: a child Klein edit, used when its outline matches the picture, else skipped with a note
from PIL import Image, ImageDraw
def pic(path, colour, box):
    im = Image.new("RGB", (512, 512), (255, 255, 255)); ImageDraw.Draw(im).ellipse(box, fill=colour); im.save(path)
pic(tmp / "colour.png", (200, 40, 40), (100, 60, 400, 480))
pic(tmp / "clay_ok.png", (128, 128, 128), (102, 62, 398, 478))
pic(tmp / "clay_bad.png", (128, 128, 128), (10, 10, 200, 200))
import reuse
reuse._as_upload = lambda src, name: "upload:" + name
S.UPLOAD_DIR = tmp
for name, clay, want in (("c1", "clay_ok.png", True), ("c2", "clay_bad.png", False)):
    store[name] = {"id": name, "name": "m", "library": "personal", "status": "running",
                   "params": {"refiner": "direct3d_native", "model": "trellis2", "seed": 1,
                              "inputs": {"image": str(tmp / "colour.png")}}}
    S.capture_job = lambda tool, **kw: {"tool": tool, **kw}
    S.create_child = lambda jid, spec: "child_" + jid
    S.run_child = lambda client, cid, label, _c=clay: {"files": {"png": str(tmp / _c)}}
    S._url_to_path = lambda u: u
    M._ensure_clay(None, name)
    p = store[name]["params"]
    check(bool(p["inputs"].get("clay_image")) == want and p.get("clay_done"), f"{name}: clay used = {want}")
    check(any(("clay render" in n) for n in store[name].get("refiner_notes") or []), f"{name}: noted")
print(f"check_547 (with clay): {ok} checks passed")
store["l1"] = {"id": "l1", "status": "running", "params": {"game_mesh": "lato2"}}
check(M._lato_failed("l1", RuntimeError("LATO2Remesh: CUDA error")) and store["l1"]["params"]["game_mesh"] == "decimate",
      "a failed LATO.2 run switches to decimation")
check(not M._lato_failed("l1", RuntimeError("x")), "only once")
store["l2"] = {"id": "l2", "status": "running", "params": {"game_mesh": "lato2"}}
check(not M._lato_failed("l2", RuntimeError("CUDA out of memory")), "out of memory keeps its own retry")
_nr = M.nodes_ready
M.nodes_ready = lambda names: True
check(M.pick_game_mesh("auto", 20000)[0] == "decimate" and M.pick_game_mesh("auto", 8000)[0] == "lato2"
      and M.pick_game_mesh("auto")[0] == "lato2" and M.pick_game_mesh("lato2", 20000)[0] == "lato2",
      "auto: LATO.2 only for budgets it can reach (10k or less)")
check(M.quality_kw({"game_faces": 20000})["game_mesh"] == "decimate"
      and M.quality_kw({"game_faces": 6000})["game_mesh"] == "lato2", "children resolve auto by the budget")
M.nodes_ready = _nr
print(f"check_547 (all): {ok} checks passed")
