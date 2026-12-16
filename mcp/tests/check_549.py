"""5.49.0: the ComfyUI 0.49 engines (ACE-Music Flash, RMBG 3.0, WeVisOne-VL, object removal), the model clean-up,
the Qwen3-ASR transcripts and the direct-link catalog entries. Graphs are checked against a static dump of
ComfyUI 0.49's node inputs when OI_STATIC_490 points at one."""
import json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import server as S
import engines28 as E
import requirements as R
import wfcheck as W
ok = 0
def check(c, msg):
    global ok
    assert c, msg
    ok += 1


S.install_check_off = lambda: True              # build graphs and capture jobs without a live ComfyUI
graphs = {}
for label, builder, params, names in W._direct({}):
    if builder in E.BUILDERS:
        graphs[builder] = S.BUILDERS[builder](params, "mcp/wfcheck/x", names)
check(set(graphs) == set(E.BUILDERS), f"the four 5.49 graphs are in the workflow check ({list(graphs)})")

g = graphs["ace_flash"]
cls = [n["class_type"] for n in g.values()]
check(cls.count("AceMusicFlashGenerateABC") == 1 and "TextEncodeAceMusicFlash" in cls and
      "EmptyAceMusicFlashLatentAudio" in cls, "ACE-Music Flash: score, music tokens, empty latent")
te = g["3"]["inputs"]
check(te["plan_mode"] == "use supplied plan" and te["plan_mode.plan"] == ["2", 1] and te["abc"] == ["2", 0]
      and g["2"]["inputs"]["plan_mode"] == "generate", "the plan and score from Generate ABC feed Generate Music")
check(g["4"]["inputs"]["seconds"] == ["3", 1] and g["6"]["inputs"]["sampler_name"] == "ab3"
      and g["6"]["inputs"]["steps"] == 15 and g["6"]["inputs"]["cfg"] == 1.0, "the template's sampler: ab3, 15 steps, cfg 1")
check(g["8"]["inputs"]["format"] == "flac", "saved as FLAC like the other music engines")
check(E.ace_flash_caption("indie pop, piano", 96, "A major", True) == "indie pop, piano, 96 BPM, A major"
      and "instrumental" in E.ace_flash_caption("lofi beat", None, None, False), "caption gets tempo, key, instrumental")

g = graphs["rmbg3"]
check(g["5"]["inputs"]["images.image_1"] == ["1", 0] and g["3"]["inputs"]["type"] == "fibo2"
      and g["6"]["inputs"]["steps"] == 4, "RMBG 3.0: FIBO-2 encode of the picture, 4 steps")
check(g["11"]["inputs"]["alpha"] == ["10", 0] and g["10"]["class_type"] == "InvertMask",
      "the matte becomes the alpha (Join with Alpha inverts, so the mask is inverted first)")
check("edit_instruction" in g["5"]["inputs"]["prompt"], "the template's fixed matte instruction")

g = graphs["wevis_segment"]
det = next(n for n in g.values() if n["class_type"] == "WeVisOneDetect")
check(det["inputs"]["task"] == "segmentation" and det["inputs"]["query"] == "the person"
      and g["w1"]["inputs"]["clip_name"] == E.WEVIS, "WeVisOne-VL: segmentation of the query")
check({g["4"]["inputs"]["filename_prefix"], g["6"]["inputs"]["filename_prefix"]} ==
      {"mcp/wfcheck/x_cutout", "mcp/wfcheck/x_mask"}, "cut-out and mask saved")

g = graphs["remove_object"]
check(g["7"]["inputs"]["lora_name"] == E.OBSCURA and g["7"]["inputs"]["strength_model"] == 2.0
      and g["6"]["inputs"]["strength_model"] == 0.4, "Obscura Remova at 2.0 over the distill LoRA at 0.4 (template)")
check(g["13"]["inputs"]["iclora_parameters"] == ["8", 0] and g["13"]["inputs"]["image"] == ["2", 0],
      "core LTXVAddGuide takes the IC-LoRA parameters and the clip's frames as the guide")
check(g["9"]["inputs"]["text"] == "Remove the cup from the foreground." and
      E.removal_prompt("remove the logo") == "Remove the logo.", "the LoRA card's prompt shape")
check(g["16"]["inputs"]["sampler_name"] == "euler_ancestral_cfg_pp" and g["16"]["inputs"]["steps"] == 8, "8 steps")
check("audio" not in g["20"]["inputs"], "no audio track when the clip had none")
check(g["14"]["inputs"]["audio_vae"] == ["4", 0], "the 0.49 empty audio latent gets its VAE")

# against ComfyUI 0.49's inputs (static dump), where the dump has the node
oi_path = Path(os.environ.get("OI_STATIC_490", "") or "/nonexistent")
if oi_path.is_file():
    oi = json.loads(oi_path.read_text())
    bad = []
    for name, gr in graphs.items():
        for nid, n in gr.items():
            spec = oi.get(n["class_type"])
            if spec is None:
                bad.append(f"{name}:{n['class_type']} unknown")
                continue
            for k in n["inputs"]:
                root = k.split(".")[0]
                if spec and root not in spec and root not in ("plan_mode", "images", "format", "codec", "audio_vae",
                                                              "iclora_parameters", "batch_size"):
                    bad.append(f"{name}:{n['class_type']}.{k}")
    check(not bad, f"every node and input is known to ComfyUI 0.49 ({bad[:8]})")
    print("checked against", oi_path.name)

# requirements: the new tools' files, the direct-link entry, the clean-up
check(R.needs("generate_music", {"engine": "ace_flash"})["required"] == ["ace_flash"], "ace_flash needs its checkpoint")
check(R.needs("remove_background", {"engine": "rmbg3"})["required"] == ["rmbg3"]
      and R.needs("remove_background", {})["required"] == ["birefnet"], "remove_background engines")
check(R.needs("segment_image", {})["required"] == ["wevisone"] and
      R.needs("remove_object_from_video", {})["required"] == ["obscura"], "segment_image / remove_object_from_video")
check(R.file_url(E.OBSCURA) == E.OBSCURA_URL and R._remote_info(E.OBSCURA_URL, E.OBSCURA) == {},
      "a Civitai link is downloaded as it is")
check(R.SETS["birefnet"] == ["birefnet_v2_dis5k_bf16.safetensors"] and "birefnet.safetensors" not in R.SOURCES,
      "BiRefNet v1 retired from the catalog")
check(not any("metallic_roughness" in f for f in R.SOURCES) and
      not any("metallic_roughness" in f for f in R.SETS["ultratex"]), "the unused UltraTex metal/rough LoRA retired")
inst = (Path(__file__).parent.parent.parent / "comfyui" / "addons" / "install.sh").read_text()
check('"${LATO2:-0}" = "1"' in inst, "LATO.2 no longer installed by default")
check(R.job_args("generate_music", "ace_flash", {}) == {"engine": "ace_flash"} and
      R.job_args("remove_background", "rmbg3", {}) == {"engine": "rmbg3"}, "job checks map the new workflows")

# the tools
E.ready = lambda: True
tmp = Path(tempfile.mkdtemp())
img = tmp / "a.png"
from PIL import Image
Image.new("RGB", (64, 64), (200, 10, 10)).save(img)
S._media = lambda ref, kind, label: str(img) if kind == "image" else ref
job = S.capture_job("segment_image", image="x", query="the red square", library="game")
check(job["workflow"] == "wevis_segment" and job["params"]["query"] == "the red square", "segment_image queues")
job = S.capture_job("remove_background", image="x", library="game", engine="rmbg3")
check(job["workflow"] == "rmbg3" and job["model_label"] == "RMBG 3.0", "remove_background engine rmbg3")
job = S.capture_job("generate_music", caption="warm indie pop, piano", lyrics="[Verse]\nla la", library="game",
                    engine="ace_flash", duration_seconds=90)
check(job["workflow"] == "ace_flash" and job["params"]["duration"] == 90.0 and job["params"]["sung"], "ace_flash song")
try:
    S.capture_job("generate_music", caption="x", lyrics="y", library="game", engine="ace_flash", duration_seconds=700)
    check(False, "over 600 s must be refused")
except ValueError:
    check(True, "ace_flash refuses songs over 600 s")
E.ready = lambda: False
S.install_check_off = lambda: False
try:
    S.capture_job("segment_image", image="x", query="q", library="game")
    check(False, "an old ComfyUI must be refused")
except ValueError as exc:
    check("0.49" in str(exc), f"an old ComfyUI is refused with the upgrade note ({exc})")
# Qwen3-ASR for voice transcripts and the accurate transcript text
import engines27 as E27
S._available_models = lambda folder: [E27.QWEN3_ASR] if folder == "asr" else []
check(S.asr_engine() == "qwen3", "Qwen3-ASR is used once it is installed")
os.environ["ASR_ENGINE"] = "whisper"
check(S.asr_engine() == "whisper", "ASR_ENGINE=whisper keeps Whisper")
os.environ.pop("ASR_ENGINE")
gq = S.build_transcribe({"asr": "qwen3", "language": "English"}, "", {"audio": "a.wav"})
check(gq["3"]["class_type"] == "Qwen3ASRTranscribe" and gq["3"]["inputs"]["language"] == "English"
      and gq["4"]["inputs"]["source"] == ["3", 0], "the Qwen3-ASR transcript graph")
gw = S.build_transcribe({}, "", {"audio": "a.wav"})
check(gw["2"]["class_type"] == "BreezeWhisperTranscribe", "Whisper graph kept as the fallback")
S._available_models = lambda folder: []
check(S.asr_engine() == "whisper", "Whisper when Qwen3-ASR is missing")
# the words check on speech takes
check(S.word_error_rate("(warm) Hello there, friend. [Laughter]", "hello there friend") == 0.0
      and abs(S.word_error_rate("one two three four", "one two tree") - 0.5) < 1e-9, "word error rate ignores style tags")
sp = {"engine": "voxcpm", "quality": "standard", "cfg": 2.0, "asr": "qwen3", "seed": 1, "inputs": {},
      "lines": [{"text": "Hello there."}, {"text": "Goodbye now."}]}
try:
    gsp = S.build_speech(sp, "x", {})
    check(gsp["asr1"]["inputs"]["audio"] == gsp["301"]["inputs"]["audio"] and gsp["asrp0"]["class_type"] == "PreviewAny",
          "each line's audio is transcribed in the same run")
    sp["asr"] = "whisper"
    check(not any(k.startswith("asr") for k in S.build_speech(sp, "x", {})), "no words check without Qwen3-ASR")
except Exception as exc:  # noqa: BLE001
    check(False, f"speech graph with the words check ({exc})")
print(f"check_549: {ok} checks passed")

# every server module is copied into the media-mcp image (5.49.0 shipped without engines28.py)
import glob as _glob, re as _re
_df = (Path(__file__).parent.parent / "build" / "Dockerfile").read_text()
_missing = sorted(Path(f).name for f in _glob.glob(str(Path(__file__).parent.parent / "build" / "*.py"))
                  if Path(f).name not in set(_re.findall(r"[A-Za-z0-9_]+\.py", _df)))
check(not _missing, f"the Dockerfile copies every server module ({_missing})")
_rdf = (Path(__file__).parent.parent.parent / "rig" / "Dockerfile").read_text()
_rmissing = sorted(Path(f).name for f in _glob.glob(str(Path(__file__).parent.parent.parent / "rig" / "rig_*.py"))
                   if Path(f).name not in _rdf)
check(not _rmissing, f"the rig Dockerfile copies every rig module ({_rmissing})")

# 5.49.2: forgiving segment matching, texture kept, unmatched parts cut by box, decimation module, 512 remesh fallback
import numpy as _np
import assembly3d as _A
_wheel_box = (_np.array([0.47, 0.0, 1.17]), _np.array([1.07, 0.45, 1.88]))        # the 5.49.1 Corvette's front-left
_wheel_seg = (_np.array([0.46, 0.0, 0.87]), _np.array([1.04, 0.76, 1.62]))        # and P3-SAM's wheel beside it
check(_A._inside_share(*_wheel_seg, *_wheel_box) < _A.MATCH_MIN < _A._match_score(*_wheel_seg, *_wheel_box),
      "a wheel segment off its planned box still matches")
_body = (_np.array([-1.07, 0.1, -2.35]), _np.array([1.07, 1.28, 2.35]))
_door = (_np.array([0.11, 0.32, -0.47]), _np.array([1.07, 0.96, 0.7]))
_sill = (_np.array([0.49, 0.15, -0.92]), _np.array([0.88, 0.33, 0.76]))
check(_A._match_score(*_body, *_door) < _A.MATCH_MIN and _A._match_score(*_sill, *_door) < _A.MATCH_MIN,
      "the whole body and a sill strip do not win a door")
_asrc = (Path(__file__).parent.parent / "build" / "assembly3d.py").read_text()
check('p.get("complete_parts", False)' in _asrc and "complete_parts: bool = False" in _asrc,
      "X-Part is opt-in (P3-SAM labels keep the texture)")
check("no segment matched its place" not in _asrc and "remaining = xp_rest" in _asrc,
      "with X-Part, unmatched parts are still cut out by their boxes")
check("simplify_quadric_decimation" not in _asrc and '"faces": int(budgets.get(q["id"])' in _asrc,
      "part budgets go to the rig service's Blender (trimesh's decimation dropped the texture)")
_rsrc = (Path(__file__).parent.parent.parent / "rig" / "rig_assembly.py").read_text()
check('_decimate(geo, p.get("faces"))' in _rsrc and '"COLLAPSE"' in _rsrc, "Blender decimates each part to its budget")
check('shutil.copyfile(loc[f"view_{i}"], dst)' in _asrc, "the name finder copies its views before the rig folder goes")
check('or "plan_raw" not in p)' in _asrc, "the joint review does not re-hinge a supplied plan")
_msrc = (Path(__file__).parent.parent / "build" / "mesh3d.py").read_text()
check('"resolution": 512 if p.get("shape_512") else 1024' in _msrc, "the 512-voxel fallback remeshes at 512 too")

# 5.49.5: a part its name missed keeps its own box's faces from a bigger name-found part
_cen = _np.array([[0.5, 1.0, 1.5]] * 40 + [[0.9, 1.0, 1.9]] * 30)        # hood faces, then faces where a headlight sits
_bx = {"hood": (_np.array([0.0, 0.8, 1.0]), _np.array([1.0, 1.2, 2.0])),
       "hl": (_np.array([0.8, 0.9, 1.8]), _np.array([1.0, 1.1, 2.0]))}
_got = _A.claim_faces({"the hood": _np.ones(70), "the headlight": _np.zeros(70)},
                      {"the hood": ["hood"], "the headlight": ["hl"]}, _cen, _bx)
check(len(_got.get("hood", [])) == 40 and "hl" not in _got, f"the hood's mask leaves the headlight's box alone ({ {k: len(v) for k, v in _got.items()} })")
print(f"check_549 (all): {ok} checks passed")
