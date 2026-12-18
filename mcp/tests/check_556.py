"""5.56.0: LongCat-Video-Avatar 1.6 talking videos (generate_video engine="longcat", presenter video_engine) and
retake_video (JoyLTX Retake on LTX-2.5)."""
import base64, os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
_tmp = Path(tempfile.mkdtemp(prefix="mg556_"))
os.environ.setdefault("STATE_DIR", str(_tmp / "state"))
os.environ.setdefault("OUTPUT_ROOT", str(_tmp / "out"))
os.environ.setdefault("WORKFLOW_DIR", str(Path(__file__).resolve().parent.parent / "workflows"))
from PIL import Image
import server as S
import engines29 as E
import requirements as RQ
import story as ST
(S.STATE_DIR / "jobs").mkdir(parents=True, exist_ok=True)
ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


def uri(path, mime):
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


face = _tmp / "face.png"
Image.new("RGB", (512, 512), (200, 160, 140)).save(face)
speech = _tmp / "speech.wav"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=220:d=12", "-ar", "48000", str(speech)], check=True)

# ---- LongCat graph
S._available_models = lambda folder: {
    "diffusion_models": ["longcat-video-avatar/longcat_video_avatar_1.6_int8_convrot.safetensors", "other.safetensors"],
    "loras": ["longcat-video-avatar/longcat_video_avatar_1.6_dmd_lora_bf16.safetensors",
              "longcat-video-avatar/longcat_video_avatar_1.6_opsd_lora_bf16.safetensors"]}.get(folder, [])
g = E.build_longcat({"prompt": "a host talks", "seed": 7, "resolution": "480p_vertical"}, "mcp/j/video",
                    {"image": "face.png", "audio": "speech.wav"})
classes = {v["class_type"] for v in g.values()}
check({"LongCatAvatarModelLoader", "LongCatAvatarAudioEncode", "LongCatAvatarVideo", "AudioEncoderLoader",
       "CLIPLoader", "VAELoader", "SaveVideo", "LoadImage", "LoadAudio"} <= classes, classes)
v = g["10"]["inputs"]
check(g["2"]["inputs"]["unet_name"].startswith("longcat-video-avatar/") and v["dmd_lora"].startswith("longcat-video-avatar/"),
      "model and LoRA names are the paths ComfyUI lists (subfolder kept)")
check((v["width"], v["height"]) == (480, 832) and v["max_segments"] == 0 and v["mix_steps"] == 4
      and v["start_image"] == ["6", 0], f"480p vertical, the whole speech, the pack's distilled settings ({v})")
check(g["3"]["inputs"]["type"] == "wan" and g["11"]["inputs"]["filename_prefix"] == "mcp/j/video", "Wan text encoder, saved")

# 5.57.1: the build that fits without dynamic VRAM is preferred: W6A8, then W4A8, then int8
check(E.longcat_unet() == E.LONGCAT_UNET, "only int8 installed: int8")
_am = S._available_models
S._available_models = lambda folder: (["longcat-video-avatar/longcat_video_avatar_1.6_int8_convrot.safetensors",
                                       "longcat-video-avatar/longcat_video_avatar_1.6_w4a8.safetensors",
                                       "longcat-video-avatar/longcat_video_avatar_1.6_w6a8.safetensors"]
                                      if folder == "diffusion_models" else _am(folder))
check(E.longcat_unet() == E.LONGCAT_VARIANTS["w6a8"], "W6A8 is preferred when installed")
g2 = E.build_longcat({"prompt": "x", "seed": 1}, "p", {"image": "i", "audio": "a"})
check(g2["2"]["inputs"]["unet_name"] == "longcat-video-avatar/longcat_video_avatar_1.6_w6a8.safetensors", "the graph loads it")
S._available_models = _am

# ---- generate_video engine="longcat"
E.nodes_ready = lambda *n: []
j = S.capture_job("generate_video", prompt="A host welcomes the viewers", library="game", image=uri(face, "image/png"),
                  audio=uri(speech, "audio/wav"), engine="longcat", resolution="720p", seed=3)
p = j["params"]
check(j["workflow"] == "longcat" and p["resolution"] == "480p" and p["engine"] == "longcat",
      f"720p asks render at LongCat's 480p ({p['resolution']})")
check(abs(p["duration"] - 12.0) < 0.1, f"the default length is the whole speech ({p['duration']})")
cut = Path(p["inputs"]["audio"])
check(cut.is_file() and abs(float(S._probe(cut)["duration"]) - 12.0) < 0.1, "the speech is cut and kept for the graph")
j2 = S.capture_job("generate_video", prompt="x", library="game", image=uri(face, "image/png"), audio=uri(speech, "audio/wav"),
                   engine="longcat", audio_start_seconds=2, duration_seconds=6, resolution="square")
check(j2["params"]["audio_start"] == 2 and j2["params"]["duration"] == 6 and j2["params"]["resolution"] == "square",
      "a start and length cut the speech")
try:
    S.capture_job("generate_video", prompt="x", library="game", image=uri(face, "image/png"), engine="longcat")
    check(False, "longcat without speech is refused")
except ValueError as exc:
    check("needs an image" in str(exc) and "audio" in str(exc), str(exc))
E.nodes_ready = lambda *n: list(n)
try:
    S.capture_job("generate_video", prompt="x", library="game", image=uri(face, "image/png"), audio=uri(speech, "audio/wav"),
                  engine="longcat")
    check(False, "missing nodes are refused")
except ValueError as exc:
    check("add-ons installer" in str(exc) and "Nothing was queued" in str(exc), str(exc))
E.nodes_ready = lambda *n: []

# ---- the requirements catalog knows both
n = RQ.needs("generate_video", {"engine": "longcat"})
check("longcat" in n["required"] and set(E.SETS["longcat"]) <= set(RQ.SOURCES), "LongCat's files are in the catalog")
n = RQ.needs("retake_video", {})
check(n["required"] == ["retake"] and set(E.SETS["retake"]) <= set(RQ.SOURCES), "Retake's files are in the catalog")

# ---- retake: the clip LTX can encode
clip = _tmp / "clip.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1000x562:rate=24:duration=5",
                "-pix_fmt", "yuv420p", str(clip)], check=True)
info = E.prepare_retake(clip, _tmp / "prep.mp4")
pi = S._probe(_tmp / "prep.mp4")
frames = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                             "stream=nb_read_frames", "-of", "csv=p=0", str(_tmp / "prep.mp4")],
                            capture_output=True, text=True).stdout.strip())
check(info["width"] % 32 == 0 and info["height"] % 32 == 0 and (pi["width"], pi["height"]) == (info["width"], info["height"]),
      f"sides in multiples of 32 ({pi['width']}x{pi['height']})")
check(frames == info["frames"] and (frames - 1) % 8 == 0, f"8k+1 frames ({frames})")
check(pi["has_audio"] and not info["had_audio"], "a silent track is added when the clip has none")
gr = E.build_retake({"prompt": "the fox waves", "start": 1.0, "end": 2.5, "mode": "video_only", "fps": 24.0, "seed": 4},
                    "mcp/j/video", {"video": "prep.mp4"})
r = gr["7"]["inputs"]
check(gr["7"]["class_type"] == "JoyLTX_Retake" and r["mode"].startswith("video only") and r["frame_rate"] == 24.0
      and r["images"] == ["6", 0] and r["audio"] == ["6", 1], "the Retake node gets the clip's frames and sound")
check(gr["1"]["inputs"]["unet_name"] == E.LTX25_UNET and gr["8"]["inputs"]["audio"] == ["7", 1],
      "stock LTX-2.5 distilled; the new sound goes into the video")
jr = S.capture_job("retake_video", video=uri(clip, "video/mp4"), start_seconds=1, end_seconds=2.5,
                   prompt="the fox waves with his right hand", library="game", mode="video_only")
check(jr["workflow"] == "retake" and jr["params"]["fps"] == 24.0 and Path(jr["params"]["inputs"]["video"]).is_file(),
      "retake_video queues on the prepared copy")
for kw, frag in (({"start_seconds": 2, "end_seconds": 2.1}, "0.25 s after"), ({"start_seconds": 4.9, "end_seconds": 6}, "past the clip")):
    try:
        S.capture_job("retake_video", video=uri(clip, "video/mp4"), prompt="x", library="game", **kw)
        check(False, f"{kw} is refused")
    except ValueError as exc:
        check(frag in str(exc), str(exc))

# ---- the presenter's engine choice
E.longcat_ready = lambda: True
S.set_prefs({"quality": "best"})
check(ST.presenter_engine("auto") == "longcat", "best level + LongCat installed: one LongCat take")
S.set_prefs({"quality": "standard"})
check(ST.presenter_engine("auto") == "shots", "standard level: the shot cutter")
S.set_prefs({"quality": "best"})
E.longcat_ready = lambda: False
check(ST.presenter_engine("auto") == "shots" and ST.presenter_engine("shots") == "shots", "no LongCat: shots")
_st = open(Path(ST.__file__)).read()
check('engine="longcat"' in _st and '"upscale_video"' in _st and 'prod.get("upscale_job") or prod["video_job"]' in _st,
      "the presenter runs LongCat as a child, upscales 720p takes, and finishes from the upscale")
check("engines29.py" in open(Path(S.__file__).with_name("Dockerfile")).read(), "engines29.py is in the image")
print(f"check_556: {ok} checks passed")
