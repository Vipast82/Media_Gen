"""5.65.0: find_beats and isolate_voice. The singer service is played by a small HTTP server that answers as the
real one does (409 while busy, 202, status.json states); ffmpeg is real. The judge worker's new entries are run with
stand-ins for the two models."""
import http.server, json, os, sys, tempfile, threading, subprocess, wave
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "build"))
sys.path.insert(0, os.path.join(here, "..", "..", "singer"))
d = tempfile.mkdtemp()
os.makedirs(d + "/st/jobs", exist_ok=True); os.makedirs(d + "/out", exist_ok=True); os.makedirs(d + "/singer/work", exist_ok=True)
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
os.environ["SINGER_DIR"] = d + "/singer"
import numpy as np  # noqa: E402
import server as S  # noqa: E402
import gapfill as G  # noqa: E402
from pathlib import Path  # noqa: E402

# ---- the judge worker's side
import audio_judge as J  # noqa: E402
g = J.beat_summary([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5], [0.5, 2.5, 4.5])
assert g["bpm"] == 120.0 and g["beats_per_bar"] == 4 and g["downbeats"] == [0.5, 2.5, 4.5] and len(g["beats"]) == 9
g = J.beat_summary(np.array([0.0, 0.6, 1.2, 1.8, 2.4, 3.0, 3.6]), np.array([0.0, 1.8, 3.6]))
assert g["bpm"] == 100.0 and g["beats_per_bar"] == 3
assert J.beat_summary([], []) == {"beats": [], "downbeats": [], "bpm": None, "beats_per_bar": None}
tone = Path(d) / "tone.wav"
subprocess.run([S.FFMPEG, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                "sine=frequency=440:duration=6:sample_rate=44100", "-ac", "2", str(tone)], check=True)
a = J.load_start(str(tone), 22050, 4.0)
assert a.dtype == np.float32 and a.ndim == 1 and abs(len(a) - 4 * 22050) <= 2, a.shape
st = J.load_start(str(tone), 48000, 900.0, 2)
assert st.shape[0] == 2 and abs(st.shape[1] - 6 * 48000) <= 2, st.shape


class Fake:
    """Stands in for Judges: the two tools as score() calls them."""
    def __init__(self): self.calls = []
    def beat_grid(self, path): self.calls.append(("beats", path)); return J.beat_summary([0.5, 1.0], [0.5])
    def isolate(self, path, out, out_rest=None, policy="foreground"):
        self.calls.append(("isolate", path, out, out_rest, policy)); return {"voice": out, "rest": out_rest, "policy": policy}


f = Fake()
got = J.score([{"file": "a.flac", "want": ["beats"]},
               {"file": "b.flac", "want": ["isolate"], "out": "/w/v.wav", "out_rest": "/w/r.wav", "policy": "vocals"},
               {"file": "c.flac", "want": ["isolate"]}], judges=f)
assert got[0]["beats"]["bpm"] == 120.0 and got[1]["isolate"]["policy"] == "vocals" and got[2] == {}, got
assert f.calls == [("beats", "a.flac"), ("isolate", "b.flac", "/w/v.wav", "/w/r.wav", "vocals")]


class Broken(Fake):
    def beat_grid(self, path): raise ModuleNotFoundError("No module named 'beat_this'")


assert J.score([{"file": "a.flac", "want": ["beats"]}], judges=Broken()) == [{"errors": ["beats: No module named 'beat_this'"]}]
src = open(J.__file__).read()                       # the calls match the packages' own signatures (read from 1.1.0 / 1.5.0)
assert 'Audio2Beats(checkpoint_path=BEATS_MODEL, device=self.device, float16=False, dbn=False)' in src
assert "vi.VoiceIsolator(ISOLATOR_MODEL, device=self.device)" in src and "iso.separate(wav, vi.SR)" in src
api = open(os.path.join(here, "..", "..", "singer", "singer_api.py")).read()
assert 'get("limit_seconds")' in api and "min(7200.0, asked)" in api
dock = open(os.path.join(here, "..", "..", "singer", "Dockerfile")).read()
assert "pip install --no-deps beat-this==1.1.0 inworld-voice-isolation==1.5.0" in dock
lock = open(os.path.join(here, "..", "..", "singer", "requirements.lock")).read().lower()
for dep in ("einops==", "rotary-embedding-torch==", "soxr==", "soundfile==", "safetensors==", "huggingface-hub==", "torchaudio=="):
    assert dep in lock, f"{dep} is not in the singer image, and the two packages are installed with --no-deps"

# ---- 5.65.1: the result says how much voice the voice file holds (the first live one was silent for 9 of 10 s)
quiet = Path(d) / "mostly_silent.wav"
subprocess.run([S.FFMPEG, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                "sine=frequency=220:duration=10:sample_rate=48000", "-af",
                "volume='if(between(t,9,9.75),0.5,0)':eval=frame", str(quiet)], check=True)
spans, total = G.voice_spans(quiet)
assert len(spans) == 1 and spans[0][0] == 9.0 and spans[0][1] in (9.75, 10.0) and total == 10.0, (spans, total)
note, warn = G.heard_words([(9.0, 9.75)], total)
assert "0.8 s of 10.0 s (9.0-9.8 s)" in note and warn and "silent nearly all the way through" in warn, (note, warn)
assert G.heard_words([], 10.0) == ("the voice track is silent from start to end", "no voice was found in this recording")
note, warn = G.heard_words([(0.0, 4.0), (4.75, 9.0)], 10.0)
assert warn is None and "8.2 s of 10.0 s" in note
assert {"beat_grid", "voice_isolate"} <= S.LIGHT_WORKFLOWS and S._lane("voice_isolate") == "light", \
    "CPU work in the singer service does not wait behind the GPU queue"

# ---- snapping and the click track
assert G.snap_to([3.9, 8.2, 12.6], [0.0, 4.0, 8.0, 12.0, 16.0]) == [4.0, 8.0, 12.6]
assert G.snap_to([3.9, 4.1], [4.0]) == [4.0, 4.1], "two cuts never land on one beat"
assert G.snap_to([1.0], []) == [1.0]
ck = Path(d) / "ck.wav"
G.click_track(ck, [0.5, 1.0, 1.5], [0.5], 2.0)
with wave.open(str(ck)) as w:
    assert w.getframerate() == 44100 and w.getnframes() == 88200
    x = np.frombuffer(w.readframes(88200), "<i2").astype(np.float32) / 32767
assert abs(x[int(0.5 * 44100):int(0.53 * 44100)]).max() > 0.6 > abs(x[int(1.0 * 44100):int(1.03 * 44100)]).max() > 0.3
assert abs(x[:int(0.45 * 44100)]).max() == 0, "silence before the first beat"
assert "120 BPM, 4 beats in a bar, 9 beats, 3 bars (first downbeat at 0.50 s)" == G.beat_words(
    {"bpm": 120.0, "beats_per_bar": 4, "beats": [0] * 9, "downbeats": [0.5, 2.5, 4.5]})
assert G.beat_words({"beats": []}) == "no steady beat was found"

# ---- a stand-in singer service
state = {"busy": 2, "posts": [], "mode": "ok", "cancelled": [], "deleted": []}


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def reply(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/jobs":
            if state["busy"] > 0:
                state["busy"] -= 1; return self.reply(409, {"error": "busy"})
            state["posts"].append(body); it = body["items"][0]
            assert os.path.isfile(it["file"]) and it["file"].endswith("in.flac")
            res = {}
            if state["mode"] == "old":
                pass
            elif state["mode"] == "fail":
                res = {"errors": ["isolate: under half a second of sound"]}
            elif "beats" in it["want"]:
                res = {"beats": dict(J.beat_summary([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5], [0.5, 2.5, 4.5]), seconds=6.0)}
            else:
                for k in ("out", "out_rest"):
                    subprocess.run([S.FFMPEG, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                                    "sine=frequency=330:duration=6:sample_rate=48000", "-c:a", "pcm_s24le", it[k]], check=True)
                res = {"isolate": {"voice": it["out"], "rest": it["out_rest"], "rate": 48000, "seconds": 6.0,
                                   "policy": it["policy"], "voice_db": -18.2, "rest_db": -31.0}}
            state["result"] = {"state": "done", "result": {"scores": [res], "seconds": 0.1}}
            return self.reply(202, {"id": body["id"]})
        if self.path.startswith("/cancel/"):
            state["cancelled"].append(self.path.rsplit("/", 1)[1]); return self.reply(200, {})
        self.reply(404, {})

    def do_GET(self): self.reply(200, state["result"]) if self.path.startswith("/status/") else self.reply(404, {})
    def do_DELETE(self): state["deleted"].append(self.path.rsplit("/", 1)[1]); self.reply(200, {})


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
S.SINGER_URL = f"http://127.0.0.1:{srv.server_address[1]}"
S.SINGER_DIR = Path(d) / "singer"
assert S.LOCAL_RUNNERS["beat_grid"] is G.run_beats and S.LOCAL_RUNNERS["voice_isolate"] is G.run_isolate
S.load_state()
lib = sorted(n for n in S.library_names() if n not in S.private_names())[0] if hasattr(S, "library_names") else "personal"
store = {}
keep = (S._get, S._update)
S._get = lambda j: store.get(j)
S._update = lambda j, **kw: store[j].update(kw)
import time as _t  # noqa: E402
real_sleep = _t.sleep
_t.sleep = lambda s: real_sleep(min(s, 0.01))
try:
    store["B1"] = {"id": "B1", "status": "queued", "library": lib, "name": "song", "tool": "find_beats",
                   "model": "Beat This!", "created": S.now(),
                   "params": {"inputs": {"audio": str(tone)}, "duration": 6.0, "click": True}}
    G.run_beats(None, "B1")
    j = store["B1"]
    assert j["status"] == "done" and set(j["files"]) == {"json", "mp3"}, j
    grid = json.loads(S._url_to_path(j["files"]["json"]).read_text())
    assert grid["bpm"] == 120.0 and grid["beats_per_bar"] == 4 and grid["downbeats"] == [0.5, 2.5, 4.5] and grid["source"] == "tone.wav"
    # 5.65.1: on the server the file held the job's details and the number of beats, not the beats (the details file
    # of a result is <its name>.json, and it was written over the grid)
    assert grid["beats"] == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5], grid["beats"]
    assert grid["job_id"] == "B1" and grid["tool"] == "find_beats" and "MIT" in grid["license"], "the same file names the job"
    assert len(list(S._url_to_path(j["files"]["json"]).parent.glob("song_B1*.json"))) == 1, "one json, not two"
    assert j.get("started"), "5.65.1: the runner marks the job as started (it read queued while it ran, with no run time)"
    assert j["analysis"] == {"bpm": 120.0, "beats_per_bar": 4, "beats": 9, "bars": 3, "first_downbeat": 0.5}
    info = S._probe(str(S._url_to_path(j["files"]["mp3"])))
    assert 5.9 <= info["duration"] <= 6.2 and info.get("has_audio")
    post = state["posts"][-1]
    assert post["kind"] == "score" and post["device"] == "cpu" and post["items"][0]["want"] == ["beats"] and post["id"] == "B1_beats"
    assert state["busy"] == 0, "it waited while the service was busy"
    assert "B1_beats" in state["cancelled"] and "B1_beats" in state["deleted"], "the service is told the job is over"
    assert not (S.SINGER_DIR / "work" / "B1_beats").exists(), "the shared work folder is removed"

    store["V1"] = {"id": "V1", "status": "queued", "library": lib, "name": "talk", "tool": "isolate_voice",
                   "model": "Voice Isolator", "created": S.now(),
                   "params": {"inputs": {"audio": str(tone)}, "duration": 6.0, "keep": "everyone"}}
    G.run_isolate(None, "V1")
    j = store["V1"]
    assert j["status"] == "done" and set(j["files"]) >= {"voice_flac", "rest_flac"}, j
    it = state["posts"][-1]["items"][0]
    assert it["policy"] == "both" and it["out"].endswith("voice.wav") and it["out_rest"].endswith("rest.wav")
    assert state["posts"][-1]["limit_seconds"] >= 1200
    v = S._probe(str(S._url_to_path(j["files"]["voice_flac"])))
    assert 5.9 <= v["duration"] <= 6.1 and "everyone who speaks" in j["notes"][0] and "-18.2 dB" in j["notes"][0]
    assert j.get("started") and S._url_to_path(j["files"]["voice_flac"]).with_suffix(".json").is_file()
    assert "holds sound for 6.0 s of 6.0 s (0.0-6.0 s)" in j["notes"][1] and "warning" not in j, j["notes"]

    for mode, want in (("old", "deploy.sh singer"), ("fail", "under half a second")):
        state["mode"] = mode
        store["V2"] = dict(store["V1"], id="V2", status="running", files={})
        try:
            G.run_isolate(None, "V2"); raise SystemExit(f"{mode}: no error")
        except RuntimeError as exc:
            assert want in str(exc), (mode, str(exc))
        assert not (S.STATE_DIR / "work" / "V2_voice").exists() and not (S.SINGER_DIR / "work" / "V2_isolate").exists()
    state["mode"] = "old"
    assert G.beat_grid("V2", tone) is None, "a pipeline that asks for beats goes on without them"
    state["mode"] = "ok"
    assert G.beat_grid("V2", tone)["bpm"] == 120.0

    # ---- the tools: what they queue and refuse
    got = {}
    real, real_media = S.submit, S._media
    S.submit = lambda **k: got.update(k) or "queued"
    S._media = lambda ref, kind, label: ref
    try:
        S.find_beats(str(tone), lib)
        assert (got["tool"], got["workflow"], got["kind"]) == ("find_beats", "beat_grid", "music") and got["params"]["click"] is True
        S.isolate_voice(str(tone), lib, keep="singing")
        assert (got["tool"], got["workflow"], got["kind"]) == ("isolate_voice", "voice_isolate", "stems")
        assert got["params"]["keep"] == "singing" and got["params"]["duration"] == 6.0
        try:
            S.isolate_voice(str(tone), lib, keep="drums"); raise SystemExit("keep=drums was accepted")
        except ValueError:
            pass
        url, S.SINGER_URL = S.SINGER_URL, ""
        try:
            S.find_beats(str(tone), lib); raise SystemExit("queued without a singer service")
        except ValueError as exc:
            assert "singer service is not set up" in str(exc)
        finally:
            S.SINGER_URL = url
    finally:
        S.submit, S._media = real, real_media
finally:
    S._get, S._update = keep
    _t.sleep = real_sleep
    srv.shutdown()
ui = open(os.path.join(here, "..", "build", "ui", "index.html")).read()
for name in ("find_beats", "isolate_voice"):
    assert ui.count(f'"{name}"') == 1 and f"{name}:" in ui, name
print("check_5650_audio: all passed")
