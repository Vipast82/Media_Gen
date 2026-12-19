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

# ---- the song judges in the music score
base = {"aes": {"PQ": 7.0, "CE": 6.0}}
check(Q.audio_score("music", base) == 13.0, "production quality + enjoyment as before")
good = dict(base, song={"mean": 3.8}, lyrics=0.9)
bad = dict(base, song={"mean": 3.1}, lyrics=0.4)
check(Q.audio_score("music", good) > Q.audio_score("music", bad), "a better song with clearer words ranks first")
check(abs(Q.audio_score("music", good) - (13 + 1.6 - 0.6)) < 1e-6, Q.audio_score("music", good))
check(Q.rank_takes("music", [bad, good]) == [1, 0], "rank")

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

# ---- the singer's x_clip stand-in and SongEval wiring (the judge itself runs in the singer image)
sys.path.insert(0, str(REPO / "singer"))
import audio_judge as AJ  # noqa: E402
sys.modules.pop("x_clip", None)
AJ._xclip_stand_in()
import x_clip.tokenizer as xt  # noqa: E402
check(xt.tokenizer is None, "x_clip is answered by the stand-in")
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
