"""engines27 (5.45.0): Ming-3.0 and Drama 3 voices, HunyuanVideo-Foley (generate_foley), the built-in Direct3D-V3
refiner, and dub_video lip_sync (InfiniteTalk keyed to the source video).
python3 mcp/tests/check_engines27.py"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "build"))
os.environ.setdefault("WORKFLOW_DIR", str(HERE.parent / "workflows"))
tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("STATE_DIR", str(tmp / "state"))
os.environ.setdefault("OUTPUT_ROOT", str(tmp / "out"))
os.environ.setdefault("UPLOAD_DIR", str(tmp / "up"))
import server as S          # noqa: E402
import engines26 as E26     # noqa: E402
import engines27 as E       # noqa: E402
import requirements as RQ   # noqa: E402
import mesh3d as M3         # noqa: E402

assert "hvf" in S.BUILDERS and "foley" in S.LOCAL_RUNNERS and "foley_part" in S.FINISHERS
assert hasattr(S, "generate_foley")
S.install_check_off = lambda: True
S._CAPTURE.on = True
up = Path(S.UPLOAD_DIR)
up.mkdir(parents=True, exist_ok=True)


def ff(*a):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a], check=True)


ff("-f", "lavfi", "-i", "sine=frequency=220:duration=6", "-ac", "1", "-ar", "24000", str(up / "e27.wav"))
ff("-f", "lavfi", "-i", "testsrc=size=640x360:rate=24:duration=34", "-f", "lavfi", "-i",
   "sine=frequency=330:duration=34", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
   str(up / "e27.mp4"))
AUD, VID = "upload:e27.wav", "upload:e27.mp4"
cap = S.capture_job


def classes(g):
    return {n["class_type"] for n in g.values()}


# ---------------------------------------------------------------- Ming-3.0
j = cap("generate_speech", text="(cheerful) Hello there, traveller! [Laughter]", engine="ming",
        voice_description="young woman, bright and friendly", library="game")
g = S.build_speech(j["params"], "x", {})
tts = next(n for n in g.values() if n["class_type"] == "MingTTS")["inputs"]
assert tts["task"] == "voice design" and "bright and friendly" in tts["task.description"] and "cheerful" in tts["task.description"]
assert tts["text"] == "Hello there, traveller! [Laughter]", tts["text"]
assert g["10"]["inputs"]["unet_name"] == E.MING["standard"] and tts["flow_steps"] == 10
assert g["300"]["class_type"] == "SaveAudioAdvanced" and g[g["300"]["inputs"]["audio"][0]]["class_type"] == "VAEDecodeAudio"
j = cap("generate_speech", text="Stay here.", engine="ming", quality="high", voice=AUD, reference_text="A test tone.",
        style="whispering, slowly", library="personal")
k = list(j["params"]["inputs"])[0]
g = S.build_speech(j["params"], "x", {k: "e27.wav"})
tts = next(n for n in g.values() if n["class_type"] == "MingTTS")["inputs"]
ref = next(n for n in g.values() if n["class_type"] == "MingReferenceVoice")["inputs"]
assert tts["task"] == "instruction" and tts["task.instruction"] == "whispering, slowly" and "voice" in tts
assert ref["transcript"] == "A test tone." and g["10"]["inputs"]["unet_name"] == E.MING["high"] and tts["flow_steps"] == 16
assert E.ming_task({"style": "Angry"}, True) == {"task": "emotion", "task.emotion": "angry"}
assert E.ming_task({}, True) == {"task": "speak"}
assert E.ming_task({}, False)["task"] == "built-in voice"
# a long reference: its speaker embedding only (the transcript would have to match the whole clip)
ff("-f", "lavfi", "-i", "sine=frequency=200:duration=20", str(up / "long.wav"))
j = cap("generate_speech", text="Hi.", engine="ming", voice="upload:long.wav", reference_text="words", library="game")
k = list(j["params"]["inputs"])[0]
g = S.build_speech(j["params"], "x", {k: "long.wav"})
assert next(n for n in g.values() if n["class_type"] == "MingReferenceVoice")["inputs"]["transcript"] == ""

# ---------------------------------------------------------------- Drama 3
j = cap("generate_speech", text="(sighs) Fine. [laughs] You win.", engine="drama", voice=AUD,
        reference_text="A test tone.", library="game")
k = list(j["params"]["inputs"])[0]
g = S.build_speech(j["params"], "x", {k: "e27.wav"})
gen = next(n for n in g.values() if n["class_type"] == "Drama3Generate")["inputs"]
assert gen["text"] == "<|speaker:0|> [sighs] Fine. [laughs] You win.", gen["text"]
assert "voices.voice0" in gen and gen["top_k"] == 0 and gen["temperature"] == 1.0
assert g["20"]["inputs"]["pin_experts"] is False and g["20"]["inputs"]["model_name"] == E.DRAMA
assert "Qwen3ASRTranscribe" not in classes(g)
j = cap("generate_speech", text="We should go.", engine="drama", voice=AUD, library="game")   # no transcript: ASR
k = list(j["params"]["inputs"])[0]
g = S.build_speech(j["params"], "x", {k: "e27.wav"})
enc = next(n for n in g.values() if n["class_type"] == "Drama3EncodeVoice")["inputs"]
assert g[enc["transcript"][0]]["class_type"] == "Qwen3ASRTranscribe"
j = cap("generate_speech", text="Hello.", engine="drama", voice_description="an old sea captain", library="game")
g = S.build_speech(j["params"], "x", {})
assert "[in the voice of an old sea captain]" in next(n for n in g.values() if n["class_type"] == "Drama3Generate")["inputs"]["text"]
j = cap("generate_dialogue", script="Fox: (nervous) Not me.\nBadger: Who then?", engine="drama",
        cast={"Fox": "young sly fox, light voice", "Badger": "old badger, deep voice"}, library="game")
g = S.build_speech(j["params"], "x", {})
assert sum(1 for n in g.values() if n["class_type"] == "Drama3Generate") == 2 and "301" in g
try:
    cap("generate_speech", text="x", engine="nope", library="game")
    raise SystemExit("an unknown engine was accepted")
except (ValueError, Exception) as exc:
    assert "engine" in str(exc).lower()

# ---------------------------------------------------------------- foley
assert E.foley_windows(10) == [(0.0, 10.0)]
w = E.foley_windows(34)
assert len(w) == 3 and w[0][0] == 0 and abs(w[-1][0] + w[-1][1] - 34) < 0.01
assert all(l <= E.FOLEY_WINDOW + 1e-6 for _, l in w)
assert all(w[i][0] + w[i][1] - w[i + 1][0] >= E.FOLEY_OVERLAP - 0.01 for i in range(len(w) - 1))
j = cap("generate_foley", video=VID, library="personal", prompt="clock ticking", mode="mix", volume=0.8)
assert j["workflow"] == "foley" and j["params"]["duration"] > 33 and j["params"]["mode"] == "mix"
g = E.build_hvf({"length": 5.0, "seed": 3, "prompt": "rain", "quality": "high"}, "x", {"video": "v.mp4"})
s5 = g["5"]["inputs"]
assert s5["steps"] == 50 and s5["frame_rate"] == ["2", 2] and s5["image"] == ["2", 0] and g["6"]["inputs"]["format"] == "flac"
assert g["3"]["inputs"]["model_name"] == E.HVF and g["4"]["inputs"]["vae_name"] == E.HVF_VAE

jobs, _store = {}, {}


def create_child(parent, job):
    cid = f"c{len(jobs):011d}"
    jobs[cid] = dict(job, id=cid, status="queued")
    return cid


def run_child(client, cid, label):
    c = jobs[cid]
    if c["workflow"] == "hvf":
        clip = Path(c["params"]["inputs"]["video"])
        info = S._probe(clip)
        assert not info.get("has_audio") and abs(float(info["duration"]) - c["params"]["length"]) < 0.2, info
        f = tmp / f"{cid}.flac"
        ff("-f", "lavfi", "-i", f"anoisesrc=d={c['params']['length']}:a=0.1", "-ar", "48000", "-ac", "2", str(f))
        c.update(status="done", audio_file=str(f))
        return c
    if c["workflow"] == "it_long":              # dub lip-sync: check what the dub asked for, make a 480p video
        p = c["params"]
        assert p["clean_drive"] and set(p["inputs"]) == {"image", "audio", "video", "soundtrack"}, p
        assert p["resolution"] == "480p"
        out = S._dest("personal", "video") / f"{cid}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        ff("-f", "lavfi", "-i", f"testsrc=size=832x480:rate=25:duration={p['duration']}", "-i",
           p["inputs"]["soundtrack"], "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out))
        c.update(status="done", files={"mp4": S._url(out)})
        return c
    raise AssertionError(c["workflow"])


S.create_child, S.run_child = create_child, run_child
S._get = lambda jid: jobs.get(jid) or _store.get(jid)
S._update = lambda jid, **kw: (jobs.get(jid) or _store.setdefault(jid, {})).update(kw)
S._sidecar = lambda *a, **k: None
_store["f" * 12] = dict(j, id="f" * 12, status="queued", name="foley")
E.run_foley(None, "f" * 12)
done = _store["f" * 12]
assert done["status"] == "done", done
assert len([k for k in done["prod"] if k.startswith("part")]) == 3
info = S._probe(S._url_to_path(done["files"]["mp4"]))
assert info.get("has_audio") and abs(float(info["duration"]) - 34) < 0.3, info
fl = S._probe(S._url_to_path(done["files"]["flac"]))
assert abs(float(fl["duration"]) - 34) < 0.3, fl
assert not any(Path((jobs[c].get("audio_file") or "x")).exists() for c in done["prod"].values())

# ---------------------------------------------------------------- dub_video lip_sync
import reuse  # noqa: E402
try:
    cap("dub_video", video=VID, language="Spanish", library="personal", voice="calm narrator", lip_sync=True,
        speaker_consent=False)
    raise SystemExit("lip_sync without consent was accepted")
except Exception as exc:
    assert "consent" in str(exc)
work = tmp / "dubwork"
work.mkdir()
vt, mx = work / "voice.wav", work / "mix.wav"
ff("-f", "lavfi", "-i", "sine=frequency=300:duration=34", "-ar", "48000", "-ac", "2", str(vt))
ff("-f", "lavfi", "-i", "sine=frequency=500:duration=34", "-ar", "48000", "-ac", "2", str(mx))
_store["d" * 12] = {"id": "d" * 12, "name": "dub", "library": "personal", "params": {"seed": 4}}
dest = tmp / "dub_out.mp4"
note = reuse._lip_resync(None, "d" * 12, _store["d" * 12], up / "e27.mp4", vt, mx, 34.0, dest, work)
assert dest.is_file() and "InfiniteTalk" in note and "upscaled" not in note       # 360p source: no upscale
assert jobs[_store["d" * 12]["prod"]["lips"]]["params"]["duration"] == 34.0

# ---------------------------------------------------------------- InfiniteTalk keyed to a source video
seen = []


def run_child_it(client, cid, label):
    c = jobs[cid]
    seen.append(c["params"]["inputs"]["image"])
    n = c["params"]["length"] - (E26.IT_MOTION if "prev0" in c["params"]["inputs"] else 0)
    from PIL import Image
    frames = []
    for i in range(n):
        f = tmp / f"{cid}_{i:03d}.png"
        Image.new("RGB", (64, 48), (i % 255, 10, 10)).save(f)
        frames.append(str(f))
    c.update(status="done", frames=frames)
    return c


S.run_child = run_child_it
_store["i" * 12] = {"id": "i" * 12, "tool": "dub_video", "name": "lips", "library": "personal", "status": "queued",
                    "params": {"prompt": "speaks", "duration": 7.0, "audio_start": 0.0, "seed": 1, "resolution": "480p",
                               "clean_drive": True,
                               "inputs": {"image": str(up / "e27.wav"), "audio": str(up / "e27.wav"),
                                          "video": str(up / "e27.mp4"), "soundtrack": str(mx)}}}
E26.run_it_long(None, "i" * 12)
d = _store["i" * 12]
assert d["status"] == "done" and len(seen) == len(E26.it_windows(175)) == 3, (d.get("status"), seen)
assert all("/src/" in s for s in seen) and seen[0].endswith("000001.png") and seen[1] != seen[0]
assert "lip re-sync" in d["notes"][0]
info = S._probe(S._url_to_path(d["files"]["mp4"]))
assert info.get("has_audio") and abs(float(info["duration"]) - 7.0) < 0.2

# ---------------------------------------------------------------- built-in Direct3D-V3
graph = {}


def n(nid, cls, **inputs):
    graph[nid] = {"class_type": cls, "inputs": inputs}
    return [nid, 0]


p = {"detail": "1024", "model": "pixal3d_mv", "d3d_steps": 15}
mesh = E.d3d_native_graph(n, p, {"image": "a", "view_left": "b", "view_back": "c"}, 7, ["36", 0], ["1", 0], ["3", 0])
assert mesh == ["99", 0]
cond = graph["94"]["inputs"]
assert cond["left_image"] == ["200", 0] and cond["back_mask"] == ["211", 0] and "right_image" not in cond
ks = [v for v in graph.values() if v["class_type"] == "KSampler"]
un = [v["inputs"]["unet_name"] for v in graph.values() if v["class_type"] == "UNETLoader"]
assert len(ks) == 2 and un == [E.D3D_STAGES[512], E.D3D_STAGES[1024]]
assert graph["962"]["class_type"] == "Direct3DV3UpsampleStage" and graph["964"]["inputs"]["positive"] == ["962", 0]
graph.clear()
E.d3d_native_graph(n, dict(p, detail="1536"), {}, 7, ["36", 0], ["1", 0], ["3", 0])
assert sum(1 for v in graph.values() if v["class_type"] == "KSampler") == 3
assert M3.pick_refiner("direct3d_native", True, "1024")[0] == "direct3d_native"
assert M3._label("pixal3d_mv", "direct3d_native").endswith("(ComfyUI built-in)") or "built-in" in M3._label("pixal3d_mv", "direct3d_native")

# ---------------------------------------------------------------- requirements
need = lambda tool, **a: (RQ.needs(tool, a) or {}).get("required")   # noqa: E731
assert need("generate_speech", engine="ming") == ["ming3"] and need("generate_speech", engine="ming", quality="high") == ["ming3_hq"]
assert need("generate_dialogue", engine="drama") == ["drama3"]
assert need("generate_foley") == ["hvfoley"]
assert "infinitetalk" in need("dub_video", lip_sync=True)
assert need("generate_speech") is None
assert all(f in RQ.SOURCES for s in E.SETS.values() for f in s)
assert "foley" in __import__("models").KNOWN_FOLDERS and "asr" in __import__("models").KNOWN_FOLDERS
print("engines27 ok")
