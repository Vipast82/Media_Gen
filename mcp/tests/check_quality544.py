"""5.44.0 quality pass: polish.py (video VAEs in bf16, SeedVR2 colour, empty-prompt guards), music captions, loudness
targets, seamless BGM loops, LTX drive audio, InfiniteTalk colour anchoring and vocal drive.
python3 mcp/tests/check_quality544.py"""
import json
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "build"))
os.environ.setdefault("WORKFLOW_DIR", str(HERE.parent / "workflows"))
tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("STATE_DIR", str(tmp / "state"))
os.environ.setdefault("OUTPUT_ROOT", str(tmp / "out"))
os.environ.setdefault("UPLOAD_DIR", str(tmp / "up"))
import server as S          # noqa: E402
import engines26 as E       # noqa: E402
import polish as P          # noqa: E402
import gameassets as GA     # noqa: E402

S.install_check_off = lambda: True
S._CAPTURE.on = True
have_all = lambda c: True   # noqa: E731
have_none = lambda c: False  # noqa: E731

# ---------------------------------------------------------------- polish: video VAEs
p = {"mode": "t2v", "prompt": "a red kite over a field", "duration": 5.0, "resolution": "720p", "fps": 24,
     "enhance": True, "seed": 1, "engine": "ltx2.5"}
g = S.build_ltx(dict(p), "x", {"blank": "b.png"})
src = P.video_vae_sources(g)
assert src, "LTX-2.5 graph has a video VAE"
notes = P.polish(g, have_all)
dt = [k for k, n in g.items() if n.get("class_type") == "VAEComputeDtype"]
assert len(dt) == len(src) and all(g[k]["inputs"]["dtype"] == "bf16" for k in dt), notes
for k, n in g.items():                       # nobody reads the raw video VAE any more, except the dtype node
    for v in (n.get("inputs") or {}).values():
        if isinstance(v, list) and len(v) == 2 and (str(v[0]), int(v[1])) in src:
            assert n["class_type"] == "VAEComputeDtype", (k, n["class_type"])
assert P.polish(g, have_all) == [] or all("VAE" not in x for x in P.polish(g, have_all)), "second pass adds nothing"
for mode in ("t2v", "i2v", "ia2v"):          # LTX-2.3: the VAE is output 2 of the checkpoint
    q = dict(p, mode=mode, engine="ltx2.3", audio_start=0.0)
    g = S.build_ltx(q, "x", {"image": "i.png", "audio": "a.wav"})
    if P.video_vae_sources(g):
        P.polish(g, have_all)
        assert any(n.get("class_type") == "VAEComputeDtype" for n in g.values()), mode
g = S.build_ltx(dict(p), "x", {"blank": "b.png"})
assert not any("VAE" in x for x in P.polish(g, have_none)), "older ComfyUI without the node: unchanged"
os.environ["VAE_VIDEO_DTYPE"] = "default"
g = S.build_ltx(dict(p), "x", {"blank": "b.png"})
P.polish(g, have_all)
assert not any(n.get("class_type") == "VAEComputeDtype" for n in g.values())
os.environ.pop("VAE_VIDEO_DTYPE")
g = S.BUILDERS["klein_t2i"]({"prompt": "a fox", "aspect": "1:1", "megapixels": 1.0, "seed": 1, "steps": 8,
                             "enhance": False}, "x", {}) if "klein_t2i" in S.BUILDERS else {}
assert not P.video_vae_sources(g), "picture VAEs stay fp32"
g = E.build_infinitetalk({"prompt": "sings", "length": 81, "seed": 1}, "x", {"image": "i.png", "audio": "a.wav"})
assert P.video_vae_sources(g), "the Wan VAE of InfiniteTalk counts as a video VAE"

# ---------------------------------------------------------------- polish: SeedVR2 colour
g = S.build_seedvr2({"scale": 2, "model": "3b", "seed": 1}, "x", {"image": "i.png"})
P.polish(g, have_all)
assert [n["inputs"]["color_correction_method"] for n in g.values() if n["class_type"] == "SeedVR2PostProcessing"] == ["lab"]
g = GA.build_seedvr2_video({"multiplier": 2, "seed": 1}, "x", {"video": "v.mp4"})
P.polish(g, have_all)
assert g["13"]["inputs"]["color_correction_method"] == "lab"

# ---------------------------------------------------------------- polish: empty-prompt guards
for f in ("krea_t2i.json", "stable_audio_3.json", "ltx_t2v.json", "ltx_i2v.json", "ltx_ia2v.json", "klein_t2i.json"):
    g = S.load_workflow(f)
    before = sum(1 for n in g.values() if n.get("class_type") == "ComfySwitchNode")
    k = P.add_prompt_guards(g)
    assert k >= 1, f
    guards = [n for n in g.values() if (n.get("_meta") or {}).get("guard")]
    assert len(guards) == k and sum(1 for n in g.values() if n.get("class_type") == "ComfySwitchNode") == before + k
    for gd in guards:                        # the guard reads the enhancer and falls back to the written prompt
        m = g[gd["inputs"]["switch"][0]]
        assert m["class_type"] == "RegexMatch" and m["inputs"]["string"] == gd["inputs"]["on_true"]
        assert g[gd["inputs"]["on_true"][0]]["class_type"].startswith("TextGenerate")
    assert P.add_prompt_guards(g) == 0, "idempotent"
import re  # noqa: E402
assert re.search(P.GUARD_PATTERN, "A calm forest theme with soft flute") and not re.search(P.GUARD_PATTERN, "  ok ")
assert not re.search(P.GUARD_PATTERN, "")

# the polished graphs still validate against a ComfyUI object_info dump (OI473=path/to/object_info.json)
oi_path = Path(os.environ.get("OI473", "") or "/nonexistent")
if oi_path.is_file():
    import wfcheck
    oi = json.loads(oi_path.read_text())
    for f in ("krea_t2i.json", "stable_audio_3.json", "ltx_t2v.json"):
        g = S.load_workflow(f)
        P.polish(g, lambda c: c in oi)
        res = wfcheck.validate(g, oi)
        assert not any("RegexMatch" in str(x) or "ComfySwitchNode" in str(x) or "VAEComputeDtype" in str(x)
                       for x in res.get("problems") or []), (f, res)
    print("validated against 0.47.3 object_info")

# ---------------------------------------------------------------- music captions
assert S.ace_caption("upbeat synthwave, 120 BPM, A minor, female vocals") == "upbeat synthwave, female vocals"
assert S.ace_caption("lofi hip hop in the key of F# major at 85 bpm") == "lofi hip hop"
assert S.ace_caption("waltz in 3/4 time, strings, D major") == "waltz, strings"
assert S.ace_caption("Late Night Trap") == "Late Night Trap"
assert S.ace_caption("120 BPM") == "120 BPM", "a caption of nothing but metadata is kept"
j = S.capture_job("generate_music", caption="gentle waltz in 3/4, music box and strings", library="game",
                  duration_seconds=30)
assert j["params"]["time_signature"] == "3" and j["params"]["caption"].startswith("gentle waltz in 3/4")
g = S.build_ace(j["params"], "x", {})
assert g["94"]["inputs"]["tags"] == "gentle waltz, music box and strings"
mc = E.minimax_caption("upbeat synthwave, female vocals with airy harmonies, analog synth arpeggios, punchy drums",
                       118, "A minor")
assert mc.splitlines()[0].startswith("Global Metadata: upbeat synthwave") and "118 BPM" in mc and "A minor" in mc
assert "Vocal Details: female vocals" in mc and "Arrangement: analog synth arpeggios, punchy drums" in mc
assert "no vocals" in E.minimax_caption("ambient drone", None, None, False)
own = "Global Metadata: x.\nVocal Details: y.\nArrangement: z."
assert E.minimax_caption(own, 100, "C major") == own
ys = E.yue2_style("upbeat synthwave, female vocals with airy harmonies, analog synth arpeggios, punchy drums, "
                  "nostalgic night drive through a neon city with the windows down, " + "extra tag, " * 20, 118, "A minor")
assert len(ys) <= E.YUE2_STYLE_MAX and ys.startswith("upbeat synthwave")
j = S.capture_job("generate_music", caption="dreamy indie pop, male vocals, jangly guitars, 104 BPM", engine="minimax",
                  lyrics="[Verse]\nla la", library="personal", duration_seconds=60)
assert j["params"]["bpm"] == 104 and j["params"]["sung"]
g = E.build_minimax_music(j["params"], "x", {})
cap = g["13"]["inputs"]["caption"]
assert cap.startswith("Global Metadata:") and "Vocal Details: male vocals" in cap, cap
j = S.capture_job("generate_music", caption="dreamy indie pop", engine="yue2", lyrics="[verse]\nla", library="personal",
                  duration_seconds=60, key="D major")
assert j["params"]["style"] == "dreamy indie pop, D major", j["params"]["style"]

# ---------------------------------------------------------------- loudness targets
assert S._loudness_target("music", "personal") == -14 and S._loudness_target("music", "game") == -16
assert S._loudness_target("bgm", "game") == -17 and S._loudness_target("speech", None) == S.SPEECH_LUFS
assert S.TRUE_PEAK_DB == -1


# ---------------------------------------------------------------- seamless loops
def tone(path: Path, seconds: float, freq: float = 220.0, sr: int = 48000) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"sine=frequency={freq}:sample_rate={sr}:duration={seconds}", "-ac", "2", str(path)], check=True)


L, X = S.loop_plan(30.0, 120, 4, room=3.6)
assert abs(L / 2.0 - round(L / 2.0)) < 1e-6 and L == 30.0 and X == 1.0, (L, X)
L, X = S.loop_plan(30.0, 100, 4, room=0.0)
assert L + X <= 30.0 and abs((L / 2.4) - round(L / 2.4)) < 1e-6, (L, X)
src = tmp / "bgm.wav"
tone(src, 36.0)
out = S.make_loop(src, tmp / "bgm_loop.flac", 30.0, 1.0)
info = S._probe(out)
assert abs(float(info["duration"]) - 30.0) < 0.05, info
raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(out), "-f", "f32le", "-ac", "2", "-ar", "48000", "-"],
                     capture_output=True).stdout
import numpy as np  # noqa: E402
a = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
jump = abs(float(a[-1, 0]) - float(a[0, 0]))         # the seam: end -> start of the next repeat
assert jump < 0.05, jump
j = S.capture_job("generate_bgm", prompt="calm forest theme with soft flute", duration_seconds=30, loop=True)
assert j["params"]["post"]["loop"] == {"bpm": 100, "beats_per_bar": 4, "seconds": 30.0}, j["params"]["post"]

# ---------------------------------------------------------------- LTX drive audio
loud = tmp / "quiet.wav"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=3",
                "-ac", "2", "-ar", "44100", str(loud)], check=True)
d = S._pad_audio(str(loud), tmp / "drive.wav")
with wave.open(str(d)) as w:
    assert w.getnchannels() == 1 and w.getframerate() == 24000
pk = S._levels(d)["max_volume"]
assert -5.5 <= pk <= -2.5, pk

# ---------------------------------------------------------------- InfiniteTalk colour anchoring
import cv2  # noqa: E402
fr0 = []
for i in range(8):
    f = tmp / f"w0_{i}.png"
    cv2.imwrite(str(f), np.full((48, 64, 3), (90, 120, 160), np.uint8))
    fr0.append(f)
fr1 = []
for i in range(8):
    f = tmp / f"w1_{i}.png"
    cv2.imwrite(str(f), np.full((48, 64, 3), (80, 125, 185), np.uint8))   # warmer: drifted
    fr1.append(f)
tgt = E.lab_stats(fr0)
before = abs(E.lab_stats(fr1)[0] - tgt[0]).max()
assert E.anchor_colors(fr1, tgt)
after = abs(E.lab_stats(fr1)[0] - tgt[0]).max()
assert after < before * 0.35, (before, after)
assert E.anchor_colors(fr0, tgt) is None, "no change when nothing drifted"
S.SINGER_URL = ""
assert not E.want_vocal_stem(60)
S.SINGER_URL = "http://singer:8197"
assert E.want_vocal_stem(60) and not E.want_vocal_stem(8)

print("check_quality544: all ok")
