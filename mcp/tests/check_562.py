"""5.62.0 (audio batch): ACE-Step 1.5 repaint, the song judges (SongEval and the words read back) in the music
best-of, and the singer's x_clip stand-in."""
import json, os, subprocess, sys, tempfile, types
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="mg562_"))
os.environ.update(STATE_DIR=str(tmp / "state"), OUTPUT_ROOT=str(tmp / "out"), WORKFLOW_DIR=str(REPO / "mcp" / "workflows"))
(tmp / "state" / "jobs").mkdir(parents=True)
(tmp / "out").mkdir()
sys.path.insert(0, str(REPO / "mcp" / "build"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import server as S  # noqa: E402
import engines30 as E  # noqa: E402
import quality as Q  # noqa: E402

ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


# ---- the repaint graph (re-render at partial strength) and the splice
g = E.build_repaint({"caption": "folk", "lyrics": "", "duration": 40.0, "seed": 9, "strength": 0.55}, "mcp/x/audio",
                    {"song": "song.flac"})
check("98" not in g and g["3"]["inputs"]["latent_image"] == ["201", 0] and g["3"]["inputs"]["denoise"] == 0.55,
      "the song's own latent, re-rendered at partial strength")
check(g["201"]["class_type"] == "VAEEncodeAudio" and g["201"]["inputs"]["vae"] == ["106", 0]
      and g["94"]["inputs"]["generate_audio_codes"] is False and g["94"]["inputs"]["duration"] == 40.0, "ACE VAE, no codes")


def clicks(path, period, dur=12.0, tone=330, sr=48000):
    t = np.arange(int(dur * sr)) / sr
    env = np.zeros_like(t)
    for c in np.arange(0, dur, period):
        k = int(c * sr)
        env[k:k + 2400] = np.exp(-np.arange(min(2400, len(env) - k)) / 300)
    x = (0.5 * env * np.sin(2 * np.pi * tone * t)).astype(np.float32)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", str(path)],
                   input=x.tobytes(), check=True)


clicks(tmp / "orig.flac", 0.5)
clicks(tmp / "same_beat.flac", 0.5, tone=520)          # a new sound on the same beat
clicks(tmp / "drift.flac", 0.37, tone=520)             # off the beat
info = E.splice(tmp / "orig.flac", tmp / "same_beat.flac", tmp / "out.flac", 4.0, 8.0)
check(info["rhythm_match"] > 0.8, info)
o = E._load(tmp / "orig.flac")[:, 0]
x = E._load(tmp / "out.flac")[:, 0]
spec = lambda a: np.abs(np.fft.rfft(a))
inside, outside = x[int(5.5 * 48000):int(6.5 * 48000)], x[int(1 * 48000):int(2 * 48000)]
freq = lambda a: np.argmax(spec(a)) * 48000 / len(a)
check(abs(freq(inside) - 520) < 10 and abs(freq(outside) - 330) < 10, (freq(inside), freq(outside)))
check(np.allclose(x[:int(3 * 48000)], o[:int(3 * 48000)], atol=1e-4), "outside the stretch the original is untouched")
# 5.61.1: a louder, clipping render is brought to the original's level and peak; the rest stays untouched
def loud(path, sr=48000):
    t = np.arange(int(12.0 * sr)) / sr
    env = np.zeros_like(t)
    for c in np.arange(0, 12.0, 0.5):
        k = int(c * sr)
        env[k:k + 2400] = np.exp(-np.arange(min(2400, len(env) - k)) / 300)
    x = np.clip(1.6 * env * np.sin(2 * np.pi * 520 * t), -1, 1).astype(np.float32)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", str(path)],
                   input=x.tobytes(), check=True)


loud(tmp / "loud.flac")
info3 = E.splice(tmp / "orig.flac", tmp / "loud.flac", tmp / "out3.flac", 4.0, 8.0)
x3 = E._load(tmp / "out3.flac")[:, 0]
check(info3["gain_db"] < -3 and np.abs(x3).max() <= np.abs(o).max() + 1e-3, ("level and peak kept", info3))
check(np.allclose(x3[:int(3 * 48000)], o[:int(3 * 48000)], atol=1e-4), "the rest of the song keeps its level")
check(E._true_peak(E._load(tmp / "out3.flac")) <= E._true_peak(E._load(tmp / "orig.flac")) * 1.01,
      "5.61.3: the clipped render stays under the original's true peak (not just its sample peak)")
try:
    E.splice(tmp / "orig.flac", tmp / "drift.flac", tmp / "out2.flac", 4.0, 8.0)
    check(False, "a render off the beat is refused")
except ValueError as exc:
    check("off the beat" in str(exc), str(exc))

got = []
S.submit = lambda **kw: got.append(kw) or "job_id: 0123456789ab"
song = S._dest("personal", "music") / "song.flac"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=330:d=40", str(song)], check=True)
S._media = lambda ref, *a, **k: str(song)
S.mcp_tools = None
E.repaint_submit("song", 15, 22, "folk with fiddle", "personal", seed=4)
p = got[-1]["params"]
check(got[-1]["workflow"] == "ace_repaint" and abs(p["duration"] - 40.0) < 0.1 and p["strength"] == 0.55
      and p["post"]["splice"]["start"] == 15 and p["post"]["splice"]["end"] == 22, p)
for bad in ((15, 16, "at least 2"), (39.5, 40, "start_seconds")):
    try:
        E.repaint_submit("song", bad[0], bad[1], "folk", "personal")
        check(False, f"{bad} refused")
    except ValueError as exc:
        check(bad[2] in str(exc) or "between" in str(exc), str(exc))
check("repaint_music" in {t.name for t in __import__("asyncio").run(S.mcp.list_tools())}, "the tool is listed")

# 5.61.1: MiniMax / YuE2 / ACE Flash songs record the level asked for
if S.engines26 is not None:
    S.engines26._need_comfy = lambda *a, **k: None
    S._music_engine26("minimax", "pop", "[verse]\nla", False, 45, None, None, None, 1, "personal", 3, "m", "standard")
    check(got[-1]["params"]["quality_level"] == "standard" and got[-1]["params"]["quality_asked"] == "standard",
          ("minimax keeps the level", got[-1]["params"]))
if S.engines28 is not None:
    S.engines28._need_comfy = lambda *a, **k: None
    S._music_ace_flash("pop", "", True, 30, None, None, 1, "personal", 3, "m", "standard")
    check(got[-1]["params"]["quality_level"] == "standard", "ace_flash keeps the level")

# ---- the song judges in the music score
base = {"aes": {"PQ": 7.0, "CE": 6.0}}
check(Q.audio_score("music", base) == 13.0, "production quality + enjoyment as before")
good = dict(base, song={"mean": 3.8}, lyrics=0.9)
bad = dict(base, song={"mean": 3.1}, lyrics=0.4)
check(Q.audio_score("music", good) > Q.audio_score("music", bad), "a better song with clearer words ranks first")
check(abs(Q.audio_score("music", good) - (13 + 1.6 - 0.6)) < 1e-6, Q.audio_score("music", good))
check(Q.rank_takes("music", [bad, good]) == [1, 0], "rank")

SINGER_SCORE = S._singer_score
items_seen = []
S._singer_score = lambda jid, items: items_seen.extend(items) or [good, bad]
S._render_takes = lambda client, jid, job, n, key: [(2, {"outputs": {"1": {"audio": [{"filename": "t2.flac", "subfolder": "", "type": "output"}]}}})]
S._audio_src = lambda item: tmp / item["filename"]
job = {"id": "m1", "tool": "generate_music", "kind": "music", "params": {"caption": "pop", "lyrics": "[verse]\nla la",
                                                                         "quality_level": "best", "seed": 1}}
S._jobs["m1"] = dict(job, status="running", notes=[])
entry = {"outputs": {"1": {"audio": [{"filename": "t1.flac", "subfolder": "", "type": "output"}]}}}
e, alts, rep = S._best_of_audio(None, "m1", job, entry)
check(items_seen and items_seen[0]["want"] == ["aes", "song", "lyrics"] and "la la" in items_seen[0]["lyrics"],
      f"a song with words asks for SongEval and the words: {items_seen[:1]}")
check("SongEval" in rep["judge"] and any("words 90% clear" in n for n in S._get("m1")["notes"]), (rep["judge"], S._get("m1")["notes"]))
items_seen.clear()
job2 = dict(job, params=dict(job["params"], instrumental=True, lyrics=""))
S._best_of_audio(None, "m1", job2, entry)
check(items_seen[0]["want"] == ["aes", "song"] and "lyrics" not in items_seen[0], "an instrumental: SongEval only")
# 5.61.1: the words reach the singer service (they were dropped when the takes were copied over)
posted = []


class FakeSinger:
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def post(self, url, json=None):
        posted.append(json)
        return type("R", (), {"status_code": 202, "text": ""})()
    def get(self, url):
        return type("R", (), {"status_code": 200, "json": lambda self: {"state": "done", "result": {"scores": [{"aes": {}}]}}})()


orig_client, orig_url, orig_dir = S.httpx.Client, S.SINGER_URL, S.SINGER_DIR
S.httpx.Client, S.SINGER_URL, S.SINGER_DIR = FakeSinger, "http://singer", tmp / "singer"
(tmp / "w.flac").write_bytes(b"x")
S._singer_score = SINGER_SCORE
out = S._singer_score("m9", [{"file": str(tmp / "w.flac"), "want": ["aes", "lyrics"], "lyrics": "la la"}])
S.httpx.Client, S.SINGER_URL, S.SINGER_DIR = orig_client, orig_url, orig_dir
check(out == [{"aes": {}}] and posted and posted[0]["items"][0].get("lyrics") == "la la", ("lyrics sent", posted[:1]))
# tag-only lyrics ("[Instrumental]") ask for no word check
items_seen.clear()
S._singer_score = lambda jid, items: items_seen.extend(items) or [good, bad]
S._best_of_audio(None, "m1", dict(job, params=dict(job["params"], lyrics="[Instrumental]")), entry)
check(items_seen[0]["want"] == ["aes", "song"], ("tag-only lyrics: no word check", items_seen[:1]))

# 5.61.1: a long MiniMax song stays at one take; a short one gets the best-of
calls = []
prev_takes = S._render_takes
S._render_takes = lambda client, jid, job, n, key: calls.append(n) or []
mjob = dict(job, workflow="minimax_music", params=dict(job["params"], duration=180))
S._best_of_audio(None, "m1", mjob, entry)
check(not calls, "a 3-minute MiniMax song: one take")
S._best_of_audio(None, "m1", dict(mjob, params=dict(mjob["params"], duration=45)), entry)
check(calls == [2], ("a 45 s MiniMax song: best of 2", calls))
S._render_takes = prev_takes

# 5.61.2: model-free clipping / dropout checks on the raw takes
sr = 48000
tt = np.arange(sr * 12) / sr
tone = (0.3 * np.sin(2 * np.pi * 220 * tt)).astype(np.float32)
for name, sig in (("t1.flac", np.clip(tone * 5, -1, 1)), ("t2.flac", tone)):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", str(tmp / name)],
                   input=sig.astype(np.float32).tobytes(), check=True)
check(Q.audio_defects(tmp / "t1.flac", "music")["defects"] == ["clipped"] and not Q.audio_defects(tmp / "t2.flac", "music")["defects"],
      "clipping is found, a clean take passes")
drop = tone.copy()
drop[4 * sr:8 * sr] = 0
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", str(tmp / "t3.flac")],
               input=drop.tobytes(), check=True)
check(Q.audio_defects(tmp / "t3.flac", "music")["defects"] == ["dropout"] and not Q.audio_defects(tmp / "t3.flac", "sfx").get("defects"),
      "a 4 s dropout in music is found; SFX may have silences")
S._jobs["m1"]["notes"] = []
close = dict(base, song={"mean": 3.3})
S._singer_score = lambda jid, items: [dict(close), dict(base, song={"mean": 3.2})]
e3, alts3, rep3 = S._best_of_audio(None, "m1", job2, entry)
check(rep3["takes"][0]["take"] == 2 and rep3["takes"][1].get("defects") == ["clipped"], ("the clean take wins", rep3["takes"]))
check(any("take 1 clipped" in n for n in S._get("m1")["notes"]), S._get("m1")["notes"])

# 5.61.1: a judge that errors is named in the note
S._jobs["m1"]["notes"] = []
S._singer_score = lambda jid, items: [dict(base, errors=["song: 'NoneType' object"]), dict(base, errors=["song: x"])]
S._best_of_audio(None, "m1", job2, entry)
check(any("not judged by SongEval" in n for n in S._get("m1")["notes"]), S._get("m1")["notes"])

# ---- the singer's x_clip stand-in and SongEval wiring (the judge itself runs in the singer image)
sys.path.insert(0, str(REPO / "singer"))
import audio_judge as AJ  # noqa: E402
sys.modules.pop("x_clip", None)
AJ._xclip_stand_in()
import x_clip.tokenizer as xt  # noqa: E402
# 5.61.1: muq_mulan/models/text.py does `from x_clip.tokenizer import tokenizer` and uses tokenizer.vocab_size as a
# default argument at import time; a None stand-in broke SongEval live ("'NoneType' object has no attribute 'vocab_size'")
exec("from x_clip.tokenizer import tokenizer\nVOCAB = tokenizer.vocab_size", ns := {})
check(ns["VOCAB"] == 49408, "x_clip is answered by the stand-in, with the vocab size MuQ reads on import")
try:
    xt.tokenizer.tokenize(["text"])
    check(False, "the stand-in must not pretend to tokenize")
except RuntimeError:
    check(True, "the stand-in refuses text use plainly")
src = (REPO / "singer" / "audio_judge.py").read_text()
check('hidden_states"][6]' in src and "load(path, 24000, SONG_MAX_SECONDS)" in src, "SongEval reads MuQ layer 6 at 24 kHz")
dock = (REPO / "singer" / "Dockerfile").read_text()
check("SONGEVAL_COMMIT=848fb2ff3a2a9d64dcb20d46f07238c28abd7add" in dock and "muq==0.1.0" in dock, "pinned in the image")
# ---- 5.61: audio checkpoints never reach a private picture job
import private as PV  # noqa: E402
PV.model_files = lambda *folders: ["ace_music_v1_flash_int8_convrot.safetensors", "acestep_v1.5.safetensors",
                                   "myPhotoModel_v3.safetensors", "ltx-2.3-22b.safetensors"]
check(PV.picture_checkpoints() == ["myPhotoModel_v3.safetensors"], PV.picture_checkpoints())
PV._models_dir = lambda: "/models"
check(PV._pick("model", "", PV.picture_checkpoints(), "picture checkpoint", "checkpoints") == "myPhotoModel_v3.safetensors",
      "with one picture checkpoint installed it is the one used, not the music model")
print(f"check_562: {ok} checks passed")
