"""5.58.0: best-level image to video on the LTX-2.5 DFR graph (three passes, 48 fps, one take), and generate_video's
own quality_level."""
import json, os, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="mg558_"))
os.environ.update(STATE_DIR=str(tmp / "state"), OUTPUT_ROOT=str(tmp / "out"), WORKFLOW_DIR=str(REPO / "mcp" / "workflows"))
(tmp / "state" / "jobs").mkdir(parents=True)
(tmp / "out").mkdir()
sys.path.insert(0, str(REPO / "mcp" / "build"))
import server as S  # noqa: E402
import engines29 as E  # noqa: E402
import requirements as RQ  # noqa: E402

ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


MODELS = {"loras": [E.DFR_LORA], "latent_upscale_models": [E.DFR_SPATIAL, E.DFR_TEMPORAL],
          "diffusion_models": [E.LTX25_UNET], "text_encoders": [E.LTX25_TE]}
S._available_models = lambda folder: list(MODELS.get(folder, []))

# ---- the workflow file and the builder
raw = json.loads((REPO / "mcp" / "workflows" / E.DFR_FILE).read_text())
classes = {n["class_type"] for n in raw.values()}
check(not any(n["class_type"] == "CLIPLoader" and "e2b" in str(n["inputs"].get("clip_name")) for n in raw.values())
      and "TextGenerateLTX2Prompt" not in classes and "PreviewAny" not in classes,
      "the prompt-enhancer branch (and its 9.6 GB Gemma E2B) is gone from the graph")
check(all(v[0] in raw for n in raw.values() for v in n["inputs"].values() if isinstance(v, list) and v
          and isinstance(v[0], str)), "every link in the graph points at a node")
check({"LoraLoaderModelOnly", "LTXVAddLatentGuide", "LTXVLatentUpsampler", "LTXVGeneratedKeyframesToGuides"} <= classes,
      "the IC-LoRA detail pass and the temporal pass are there")
p = {"prompt": "a fox waves", "negative": None, "duration": 5.0, "fps": 24, "seed": 41, "resolution": "720p"}
g = E.build_ltx25_dfr(p, "mcp/job1/video", {"image": "mcp_job1_image.png"})
check(g["1"]["inputs"]["image"] == "mcp_job1_image.png" and g["5508"]["inputs"]["value"] == "a fox waves"
      and g["5509"]["inputs"]["value"] == S.LTX_NEGATIVE and g["2"]["inputs"]["filename_prefix"] == "mcp/job1/video",
      "picture, prompt, default negative and output name")
check((g["5904"]["inputs"]["resize_type.width"], g["5904"]["inputs"]["resize_type.height"]) == (1280, 704)
      and g["5918"]["inputs"]["value"] == 5.0 and g["5917"]["inputs"]["value"] == 24.0, "720p, 5 s, 24 fps base")
check([g[n]["inputs"]["noise_seed"] for n in ("5808", "5843", "5878")] == [41, 42, 43], "one seed per pass")
check(g["5903"]["inputs"]["lora_name"] == E.DFR_LORA and g["5747"]["inputs"]["model_name"] == E.DFR_TEMPORAL
      and g["5745"]["inputs"]["clip_name"] == E.LTX25_TE, "the IC-LoRA, temporal upscaler and int8 Gemma 12B")
# 5.61.3: ComfyUI 0.49's SaveVideo reads the codec as "format.codec" (the console's graph check flagged DFR)
import glob as _glob  # noqa: E402
for wf in sorted(_glob.glob(str(REPO / "mcp" / "workflows" / "*.json"))):
    try:
        gg = json.load(open(wf))
    except Exception:  # noqa: BLE001
        continue
    for nid, node in (gg.items() if isinstance(gg, dict) else []):
        if isinstance(node, dict) and node.get("class_type") == "SaveVideo":
            check("format.codec" in node["inputs"], f"{Path(wf).name} node {nid}: SaveVideo has format.codec")

# 5.61.1: text to video gives passes 2 and 3 an all-ones noise mask, so the keyframe nodes find free frames
gt = E.build_ltx25_dfr(p, "mcp/job1/video", {"blank": "mcp_blank.png"})
check(gt["5767"]["inputs"]["value"] is True and gt["1"]["inputs"]["image"] == "mcp_blank.png", "t2v: blank and bypass")
for k, nid in enumerate(E.DFR_REFINE_INPLACE):
    m = gt[nid]["inputs"]["latent"][0]
    z = gt[m]["inputs"]["samples1"][0]
    a = gt[z]["inputs"]["samples"][0]
    check(gt[m]["class_type"] == "LatentAdd" and gt[z]["class_type"] == "LatentMultiply"
          and gt[z]["inputs"]["multiplier"] == 0.0 and gt[a]["class_type"] == "LTXVImgToVideoInplace"
          and gt[a]["inputs"]["strength"] == 0.0 and gt[a]["inputs"]["bypass"] is False
          and gt[m]["inputs"]["samples2"] == gt[a]["inputs"]["latent"], f"t2v mask chain for {nid}")
gi = E.build_ltx25_dfr(p, "mcp/job1/video", {"image": "i.png"})
check(not any(k.startswith("97") for k in gi), "i2v: no mask chain")
g = E.build_ltx25_dfr(dict(p, resolution="720p_vertical", negative="no text"), "x", {"image": "i.png"})
check((g["5904"]["inputs"]["resize_type.width"], g["5904"]["inputs"]["resize_type.height"]) == (704, 1280)
      and g["5509"]["inputs"]["value"] == "no text", "vertical frame and an own negative")
check("5903" in S.build_ltx25(dict(p, dfr=True, engine="ltx2.5"), "x", {"image": "i.png"})
      and "5903" not in S.build_ltx25(dict(p, engine="ltx2.5"), "x", {"image": "i.png"}),
      "build_ltx25 hands DFR jobs to the DFR graph and leaves the rest alone")

# ---- readiness and routing
check(E.dfr_ready(), "ready with the IC-LoRA and both upscalers")
MODELS["loras"] = []
check(not E.dfr_ready(), "not ready without the IC-LoRA")
MODELS["loras"] = [E.DFR_LORA]

calls = []
S.submit = lambda **kw: calls.append(("submit", kw)) or "job"
S.long_submit = lambda job, duration, variations: calls.append(("long", job)) or "job"
S._media = lambda ref, *a, **k: str(tmp / "pic.png")
(tmp / "pic.png").write_bytes(b"x")


def run(**kw):
    calls.clear()
    S.generate_video(prompt="a fox waves", library="personal", enhance_prompt=False, **kw)
    return calls[-1]


kind, kw = run(image="pic", quality_level="best")
check(kw["params"].get("dfr") and "DFR" in kw["model_label"] and "minutes" in kw["eta"]
      and kw["params"]["quality_level"] == "best", f"best image to video runs DFR: {kw['model_label']} / {kw['eta']}")
check(S._run_timeout({"workflow": "ltx", "params": kw["params"]}) >= 2400, "a DFR run may take 40 minutes")
check(not run(image="pic", quality_level="standard")[1]["params"].get("dfr"), "standard stays on the one-pass graph")
check(run(quality_level="best")[1]["params"].get("dfr") and "text to video" in calls[-1][1]["model_label"],
      "5.59: best text to video is DFR too")
kind, job = run(image="pic", quality_level="best", duration_seconds=20)
check(kind == "long" and not job["params"].get("dfr"), "a long video (several clips) is not DFR")
check(not run(image="pic", quality_level="best", engine="ltx2.3")[1]["params"].get("dfr"), "LTX-2.3 is not DFR")
MODELS["latent_upscale_models"] = [E.DFR_SPATIAL]
check(not run(image="pic", quality_level="best")[1]["params"].get("dfr"), "missing the temporal upscaler: no DFR")
MODELS["latent_upscale_models"] = [E.DFR_SPATIAL, E.DFR_TEMPORAL]
S.set_prefs({"quality": "standard"})
check(not run(image="pic")[1]["params"].get("dfr") and run(image="pic")[1]["params"]["quality_level"] == "standard",
      "without quality_level the console setting decides")
S.set_prefs({"quality": "best"})

# ---- one take at best
entry, alts, rep = S._best_of_video(None, "j", {"tool": "generate_video", "params": {"dfr": True, "duration": 5,
                                                                                    "quality_level": "best"}}, {"mp4": "x"})
check(entry == {"mp4": "x"} and alts == [] and rep["candidates"] == 1 and "DFR" in rep["note"], f"one DFR take: {rep}")

# ---- the Models page and the requirements list
n = RQ.needs("generate_video", {"image": "pic"})
check("ltx25_dfr" in n["optional"] and "ltx25_dfr" not in n["required"], f"DFR files are optional: {n['optional']}")
check(E.DFR_LORA in RQ.SETS["ltx25_dfr"] and RQ.SOURCES[E.DFR_LORA][1] == E.DFR_LORA_REPO, "the set and its source")
print(f"check_558: {ok} checks passed")
