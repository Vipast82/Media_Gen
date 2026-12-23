"""5.65.0: remove_video_background and split_image_layers (gapfill.py), and the age check that says when it could
not look. The video path is run for real with ffmpeg on a made-up matte; ComfyUI is not there."""
import os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.makedirs(d + "/st/jobs", exist_ok=True); os.makedirs(d + "/out", exist_ok=True)
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
import server as S  # noqa: E402
import gapfill as G  # noqa: E402
import requirements as R  # noqa: E402
from pathlib import Path  # noqa: E402

assert S.gapfill is G and G.S is S
assert S.LOCAL_RUNNERS["video_matte"] is G.run_video_matte and S.LOCAL_RUNNERS["image_layers"] is G.run_layers

# ---- the plan: size, rate and length the clip is worked at
p = G.matte_plan({"width": 3840, "height": 2160, "fps": 59.94, "duration": 300.0}, None)
assert p == {"width": 1280, "height": 720, "fps": 30.0, "seconds": 120.0}, p
p = G.matte_plan({"width": 721, "height": 1281, "fps": 24.0, "duration": 6.04}, 4)
assert p["width"] % 2 == 0 and p["height"] == 1280 and p["seconds"] == 4.0 and p["fps"] == 24.0, p
p = G.matte_plan({"width": 640, "height": 360, "fps": 25, "duration": 3.0}, None)
assert (p["width"], p["height"]) == (640, 360), "a small clip is not enlarged"
for bad in ({"width": 0, "height": 0, "duration": 3}, {"width": 64, "height": 64, "duration": 0.1}):
    try:
        G.matte_plan(bad, None); raise SystemExit("a clip with no picture or no length was planned")
    except ValueError:
        pass

# ---- pieces: every frame once, in order, no tiny last piece
for n in (1, 7, 47, 48, 49, 55, 56, 96, 100, 3600):
    ps = G.pieces_of(n)
    assert ps[0][0] == 0 and sum(c for _, c in ps) == n, (n, ps)
    assert all(a + c == b for (a, c), (b, _) in zip(ps, ps[1:])), (n, ps)
    assert len(ps) == 1 or all(c >= 8 for _, c in ps), (n, ps)
assert G.pieces_of(49) == [(0, 49)] and G.pieces_of(56) == [(0, 48), (48, 8)]

# ---- the piece graph: only classes and inputs this ComfyUI has (read from /object_info on 0.49.0)
g = G.build_video_matte({"model_file": "birefnet_v2_dis5k_bf16.safetensors"}, "mcp/x/matte_000", {"video": "a.mp4"})
cls = [n["class_type"] for n in g.values()]
assert cls == ["LoadVideo", "GetVideoComponents", "LoadBackgroundRemovalModel", "RemoveBackground", "MaskToImage",
               "CreateVideo", "SaveVideo"], cls
assert g["4"]["inputs"]["image"] == ["2", 0] and g["6"]["inputs"]["fps"] == ["2", 2], "the frames and their rate come from the clip"
assert g["5"]["inputs"]["mask"] == ["4", 0], "the matte is the model's first output"
assert "audio" not in g["6"]["inputs"], "the matte video carries no sound"
for n in g.values():                                             # every link points at a node of the graph
    for v in n["inputs"].values():
        assert not (isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)) or v[0] in g

# ---- putting clip and matte together, for real
ff = S.FFMPEG
base, mask, tone = Path(d) / "base.mp4", Path(d) / "mask.mp4", Path(d) / "src.mp4"
run = lambda *a: subprocess.run([ff, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", *a], check=True)  # noqa: E731
run("-f", "lavfi", "-i", "color=c=red:s=320x180:r=24:d=1", "-pix_fmt", "yuv420p", str(base))
run("-f", "lavfi", "-i", "color=c=black:s=320x180:r=24:d=1", "-vf", "drawbox=x=80:y=45:w=160:h=90:color=white:t=fill",
    "-pix_fmt", "yuv420p", str(mask))
run("-f", "lavfi", "-i", "color=c=red:s=320x180:r=24:d=1", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
    "-shortest", "-pix_fmt", "yuv420p", str(tone))
plan = {"width": 320, "height": 180, "fps": 24.0, "seconds": 1.0}


def pixel(path, x, y, fmt="rgba", extra=()):
    r = subprocess.run([ff, "-hide_banner", "-nostdin", "-loglevel", "error", *extra, "-i", str(path), "-frames:v", "1",
                        "-vf", f"format={fmt},crop=1:1:{x}:{y}", "-f", "rawvideo", "-"], capture_output=True, check=True)
    return tuple(r.stdout[:4])


for kind, name in (("webm", "o.webm"), ("prores", "o.mov"), ("green", "o.mp4"), ("matte", "m.mp4")):
    dest = Path(d) / name
    S._ffmpeg_ok(*G.compose_args(kind, base, mask, tone if kind != "matte" else None, dest, plan, True), what=kind)
    info = S._probe(str(dest))
    assert (info["width"], info["height"]) == (320, 180) and 0.9 <= info["duration"] <= 1.1, (kind, info)
    assert bool(info.get("has_audio")) == (kind != "matte"), (kind, info)
    if kind == "webm":
        inside, outside = pixel(dest, 160, 90, extra=("-c:v", "libvpx-vp9")), pixel(dest, 10, 10, extra=("-c:v", "libvpx-vp9"))
        assert inside[3] > 240 and inside[0] > 180 and outside[3] < 15, ("webm alpha", inside, outside)
    elif kind == "prores":
        inside, outside = pixel(dest, 160, 90), pixel(dest, 10, 10)
        assert inside[3] > 240 and inside[0] > 180 and outside[3] < 15, ("prores alpha", inside, outside)
    elif kind == "green":
        inside, outside = pixel(dest, 160, 90, "rgb24"), pixel(dest, 10, 10, "rgb24")
        assert inside[0] > 180 and inside[1] < 80, ("the subject stays", inside)
        assert outside[1] > 140 and outside[0] < 60, ("the background is the green", outside)
    else:
        inside, outside = pixel(dest, 160, 90, "gray"), pixel(dest, 10, 10, "gray")
        assert inside[0] > 220 and outside[0] < 30, ("matte", inside, outside)
assert "tmix" in G.matte_filter(True, 8, 8) and "tmix" not in G.matte_filter(False, 8, 8)
blue = G.compose_args("green", base, mask, None, Path(d) / "b.mp4", plan, False, "0000FF")
assert any("0x0000FF" in a for a in blue) and "-an" in blue

# ---- the whole runner on a real clip, with a stand-in for the GPU step that returns a matte of each piece: a white
# box that is on the left in the first half of the clip and on the right in the second
import gameassets as GA  # noqa: E402
S.load_state()
long = Path(d) / "long.mp4"
run("-f", "lavfi", "-i", "testsrc2=s=322x182:r=30:d=4", "-f", "lavfi", "-i", "sine=frequency=330:duration=4", "-shortest",
    "-pix_fmt", "yuv420p", str(long))
store = {"M1": {"id": "M1", "status": "running", "library": "personal", "name": "walk", "tool": "remove_video_background",
                "model": "BiRefNet", "created": S.now(),
                "params": {"inputs": {"video": str(long)}, "output": "webm", "colour": "00B140", "smooth": True,
                           "keep_audio": True, "model_file": "birefnet.safetensors", "resolution": 1024,
                           "plan": G.matte_plan(S._probe(str(long)), None)}}}
assert store["M1"]["params"]["plan"] == {"width": 322, "height": 182, "fps": 30.0, "seconds": 4.0}
steps = []


def fake_step(client, jid, key, builder, params, inputs, kind="images", suffix=".png"):
    assert builder is G.build_video_matte and params["model_file"] == "birefnet.safetensors" and kind == "images" and suffix == ".mp4"
    graph = builder(params, f"mcp/{jid}/{key}", {"video": "uploaded.mp4"})
    assert graph["1"]["inputs"]["file"] == "uploaded.mp4"
    piece = Path(inputs["video"])
    n = G._frames(piece)
    steps.append((key, n))
    x = 20 if len(steps) <= 1 else 200                                  # pieces are 48 frames: the first is "left"
    dest = S.STATE_DIR / "work" / jid / f"{key}{suffix}"
    run("-f", "lavfi", "-i", f"color=c=black:s=322x182:r=30:d={n / 30:.4f}", "-vf",
        f"drawbox=x={x}:y=40:w=100:h=100:color=white:t=fill", "-frames:v", str(n), "-pix_fmt", "yuv420p", str(dest))
    return dest


keep3 = (S._get, S._update, S._sidecar, GA._comfy_step)
S._get = lambda j: store.get(j)
S._update = lambda j, **kw: store[j].update(kw)
S._sidecar = lambda *a, **k: None
GA._comfy_step = fake_step
try:
    G.run_video_matte(None, "M1")
finally:
    S._get, S._update, S._sidecar, GA._comfy_step = keep3
j = store["M1"]
assert j["status"] == "done" and set(j["files"]) == {"webm", "matte_mp4"}, j
assert steps == [("matte_000", 48), ("matte_001", 48), ("matte_002", 24)], steps
out = S._url_to_path(j["files"]["webm"])
info = S._probe(str(out))
assert (info["width"], info["height"]) == (322, 182) and 3.9 <= info["duration"] <= 4.1 and info.get("has_audio"), info
early = lambda x, y: pixel(out, x, y, extra=("-c:v", "libvpx-vp9"))          # noqa: E731
late = lambda x, y: pixel(out, x, y, extra=("-c:v", "libvpx-vp9", "-ss", "3"))  # noqa: E731
assert early(70, 90)[3] > 240 and early(250, 90)[3] < 15, ("first second: the box is on the left", early(70, 90), early(250, 90))
assert late(250, 90)[3] > 240 and late(70, 90)[3] < 15, ("last second: the box is on the right", late(250, 90), late(70, 90))
m = S._probe(str(S._url_to_path(j["files"]["matte_mp4"])))
assert abs(m["duration"] - info["duration"]) < 0.1 and not m.get("has_audio")
assert "120 frames at 322x182" in j["notes"][0] and "3 piece(s)" in j["notes"][0] and "smoothed" in j["notes"][0]
assert not (S.STATE_DIR / "work" / "M1").exists(), "the work folder is removed"

# ---- the tool: what it queues
lib = sorted(n for n in S.library_names() if n not in S.private_names())[0] if hasattr(S, "library_names") else "personal"
got = {}
real, real_media = S.submit, S._media
S.submit = lambda **k: got.update(k) or "queued"
S._media = lambda ref, kind, label: ref
try:
    S.remove_video_background(str(tone), lib)
    assert got["tool"] == "remove_video_background" and got["workflow"] == "video_matte" and got["kind"] == "video"
    q = got["params"]
    assert q["output"] == "webm" and q["smooth"] is True and q["keep_audio"] is True and q["colour"] == "00B140"
    assert q["plan"] == {"width": 320, "height": 180, "fps": 24.0, "seconds": 1.0} and q["model_file"].startswith("birefnet")
    S.remove_video_background(str(tone), lib, output="green", colour="#0000ff", seconds=0.5, smooth=False)
    assert got["params"]["colour"] == "0000FF" and got["params"]["plan"]["seconds"] == 0.5 and got["params"]["smooth"] is False
    for kw in ({"colour": "grass"}, {"output": "gif"}, {"seconds": 0.1}):
        try:
            S.remove_video_background(str(tone), lib, **kw); raise SystemExit(f"{kw} was accepted")
        except ValueError:
            pass

    # ---- layers
    from PIL import Image
    pic = Path(d) / "poster.png"; Image.new("RGB", (96, 64), (10, 120, 200)).save(pic)
    S.split_image_layers(str(pic), lib)
    assert got["tool"] == "split_image_layers" and got["workflow"] == "image_layers" and got["kind"] == "image"
    q = got["params"]
    assert (q["layers"], q["side"], q["steps"], q["cfg"]) == (4, 640, 20, 2.5) and q["inputs"] == {"image": str(pic)}
    S.split_image_layers(str(pic), lib, layers=6, size=1024, quality="best", prompt="a poster with a title")
    q = got["params"]
    assert (q["layers"], q["side"], q["steps"], q["cfg"]) == (6, 1024, 50, 4.0) and q["prompt"] == "a poster with a title"
    for kw in ({"layers": 1}, {"layers": 9}, {"size": 2048}):
        try:
            S.split_image_layers(str(pic), lib, **kw); raise SystemExit(f"{kw} was accepted")
        except ValueError:
            pass
finally:
    S.submit, S._media = real, real_media

g = G.build_layers({"layers": 4, "side": 640, "steps": 20, "cfg": 2.5, "seed": 7, "prompt": ""}, "mcp/x/layer", {"image": "p.png"})
by = {n["class_type"]: n["inputs"] for n in g.values() if n["class_type"] not in ("CLIPTextEncode", "ReferenceLatent")}
assert by["UNETLoader"]["unet_name"] == G.LAYERED_UNET and by["VAELoader"]["vae_name"] == G.LAYERED_VAE
assert by["CLIPLoader"] == {"clip_name": G.LAYERED_CLIP, "type": "qwen_image", "device": "default"}
assert by["EmptyQwenImageLayeredLatentImage"]["layers"] == 4 and by["ModelSamplingAuraFlow"]["shift"] == 1.0
assert by["LatentCut"] == {"samples": ["14", 0], "dim": "t", "index": 1, "amount": 16384}, "the first frame (the whole picture) is dropped"
assert by["LatentCutToBatch"]["slice_size"] == 1 and by["KSampler"]["scheduler"] == "simple" and by["KSampler"]["seed"] == 7
refs = [n["inputs"] for n in g.values() if n["class_type"] == "ReferenceLatent"]
assert len(refs) == 2 and all(r["latent"] == ["8", 0] for r in refs), "both prompts carry the picture"
assert by["KSampler"]["positive"] == ["9", 0] and by["KSampler"]["negative"] == ["10", 0]

a, b, c = Path(d) / "l1.png", Path(d) / "l2.png", Path(d) / "l3.png"
im = Image.new("RGBA", (40, 40), (0, 0, 0, 0)); im.paste((255, 0, 0, 255), (0, 0, 20, 40)); im.save(a)
Image.new("RGBA", (40, 40), (0, 0, 0, 0)).save(b)
Image.new("RGB", (40, 40), (9, 9, 9)).save(c)
rows, warns = G.layer_report([a, b])
assert abs(rows[0][1] - 0.5) < 0.01 and rows[1][1] == 0 and warns == ["layer 2 is empty"], (rows, warns)
rows, warns = G.layer_report([c, c])
assert rows == [(1, None), (2, None)] and "without transparency" in warns[0]

# ---- the layers runner, with a stand-in for ComfyUI that hands back three pictures (one of them empty)
store = {"L1": {"id": "L1", "status": "running", "library": "personal", "name": "poster", "tool": "split_image_layers",
                "params": {"inputs": {"image": str(pic)}, "layers": 3, "side": 640, "steps": 20, "cfg": 2.5, "seed": 5,
                           "prompt": ""}}}
made = {}


def fake_exec(client, jid, key, make_graph):
    made["graph"] = make_graph()
    return {"outputs": {"18": {"images": [{"filename": f"layer_0000{i}_.png", "subfolder": f"mcp/{jid}", "type": "output"}
                                          for i in (2, 1, 3)]}}}


def fake_take(item, dest):
    which = item["filename"]
    im = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    if "00001" in which:
        im.paste((200, 0, 0, 255), (0, 0, 40, 40))
    elif "00002" in which:
        im.paste((0, 200, 0, 255), (0, 0, 10, 40))
    im.save(dest); return dest


keep4 = (S._get, S._update, S._sidecar, S._comfy_exec, S._take, S._comfy_upload)
S._get = lambda j: store.get(j)
S._update = lambda j, **kw: store[j].update(kw)
S._sidecar = lambda *a, **k: None
S._comfy_exec, S._take = fake_exec, fake_take
S._comfy_upload = lambda client, local, name, jid=None: name
try:
    G.run_layers(None, "L1")
finally:
    S._get, S._update, S._sidecar, S._comfy_exec, S._take, S._comfy_upload = keep4
j = store["L1"]
assert j["status"] == "done" and list(j["files"]) == ["png", "layer2_png", "layer3_png"], j["files"]
assert made["graph"]["1"]["inputs"]["image"] == "mcp_L1_layers.png" and made["graph"]["12"]["inputs"]["layers"] == 3
assert "layer 1: 100% of the picture, layer 2: 25% of the picture, layer 3: 0% of the picture" in j["notes"][0], j["notes"]
assert j["warning"] == "layer 3 is empty: the model found fewer parts than the layers asked for", \
    "the layers are taken in the order ComfyUI numbered them"
# 5.65.2: a layer under 1% is empty (a live fourth layer at 0.3% read "0% of the picture" with no warning)
thin = Path(d) / "thin.png"
im = Image.new("RGBA", (100, 100), (0, 0, 0, 0)); im.paste((255, 255, 255, 255), (0, 0, 30, 1)); im.save(thin)     # 0.3%
rows, warns = G.layer_report([a, a, thin, b])
assert warns == ["layer 3, 4 are empty: the model found fewer parts than the layers asked for"], warns

# ---- what they need
assert R.needs("remove_video_background", {})["required"] == ["birefnet"]
assert R.needs("split_image_layers", {})["required"] == ["qwen_layered"]
assert R.SETS["qwen_layered"] == [G.LAYERED_UNET, G.LAYERED_VAE, G.LAYERED_CLIP]
for f in R.SETS["qwen_layered"]:
    folder, repo, path = R.SOURCES[f][:3]
    assert path.endswith(f) and "/" in repo, (f, R.SOURCES[f])
assert R.SOURCES[G.LAYERED_UNET][1] == "Comfy-Org/Qwen-Image-Layered_ComfyUI"
assert R.SOURCES[G.LAYERED_UNET][2] == "split_files/diffusion_models/" + G.LAYERED_UNET

# ---- the age check says which of the two it was, and blocks on both
import private as P  # noqa: E402
import bodymotion as B  # noqa: E402
face = Path(d) / "face.png"; Image.new("RGB", (64, 64), (200, 170, 150)).save(face)
keep = (S.PROMPT_LLM_URL, S.PROMPT_LLM_MODEL, S.PROMPT_LLM_VISION, P._llm)
try:
    S.PROMPT_LLM_URL, S.PROMPT_LLM_MODEL, S.PROMPT_LLM_VISION = "", "", ""
    assert P.picture_age(face) == "unchecked" and P.picture_minor(face) is True and P.picture_minor(face, fail_closed=False) is False
    S.PROMPT_LLM_URL, S.PROMPT_LLM_MODEL, S.PROMPT_LLM_VISION = "http://127.0.0.1:9/v1", "m", "m"

    def down(*a, **k):
        raise RuntimeError("connection refused")
    P._llm = down
    assert P.picture_age(face) == "unchecked" and P.picture_minor(face) is True
    why = B.likeness_check(str(face))
    assert why and "could not be checked" in why and "under 18" not in why, why
    P._llm = lambda *a, **k: {"minor": True}
    assert P.picture_age(face) == "minor" and "under 18" in B.likeness_check(str(face))
    P._llm = lambda *a, **k: {"minor": False, "unsure": True}
    assert P.picture_age(face) == "minor" and P.picture_minor(face) is True
    P._llm = lambda *a, **k: {}
    assert P.picture_age(face) == "minor", "an answer without a clear no still blocks"
    P._llm = lambda *a, **k: {"minor": False, "famous": False}
    assert P.picture_age(face) == "adult" and P.picture_minor(face) is False and B.likeness_check(str(face)) is None
finally:
    S.PROMPT_LLM_URL, S.PROMPT_LLM_MODEL, S.PROMPT_LLM_VISION, P._llm = keep

# ---- the console lists them
ui = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "ui", "index.html")).read()
for name in ("remove_video_background", "split_image_layers"):
    assert ui.count(f'"{name}"') == 1 and f"{name}:" in ui, name
print("check_5650_gapfill: all passed")
