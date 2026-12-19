"""5.53.0: audio in the quality system. Speech (3 takes a line, words check first, then voice match + production
quality), SFX / BGM (text match + production quality) and music (production quality + enjoyment) at the best level,
the singer service's CPU judges (score jobs) and the round trip to them."""
import json, os, subprocess, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "singer"))
_tmp = Path(tempfile.mkdtemp(prefix="mg553_"))
os.environ.setdefault("STATE_DIR", str(_tmp / "state"))
os.environ.setdefault("OUTPUT_ROOT", str(_tmp / "out"))
os.environ.setdefault("SINGER_DIR", str(_tmp / "singer"))
os.environ.setdefault("WORKFLOW_DIR", str(Path(__file__).resolve().parent.parent / "workflows"))
import server as S
import quality as Q
import audio_judge as AJ
(S.STATE_DIR / "jobs").mkdir(parents=True, exist_ok=True)
ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


def tone(path, f=440, d=1.0):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=f={f}:d={d}", "-ar", "48000", str(path)],
                   check=True)
    return path


# ---- scoring rules
check(Q.candidate_count("generate_speech", "best") == 3 and Q.candidate_count("generate_sfx", "best") == 4
      and Q.candidate_count("generate_music", "best") == 2 and Q.candidate_count("generate_sfx", "standard") == 1,
      "audio candidates: speech 3, sfx 4, music 2 at best; one at standard")
a = Q.audio_score("speech", {"speaker": 0.90, "aes": {"PQ": 6.0}}, 0.0)
b = Q.audio_score("speech", {"speaker": 0.86, "aes": {"PQ": 6.5}}, 0.0)
check(a > b, f"speech: a closer voice beats a slightly cleaner take ({a} vs {b})")
check(Q.audio_score("speech", {"speaker": 0.9, "aes": {"PQ": 6}}, 0.3) < a, "speech: word errors cost points")
check(Q.audio_score("sfx", {"clap": 0.32, "aes": {"PQ": 6}}) > Q.audio_score("sfx", {"clap": 0.05, "aes": {"PQ": 7}}),
      "sfx: the sound that matches its text wins")
check(Q.audio_score("music", {"aes": {"PQ": 7, "CE": 6}}) == 13 and Q.audio_score("music", {}) is None, "music: PQ + CE")
check(Q.rank_takes("speech", [{"speaker": 0.95}, {"speaker": 0.80}], [0.5, 0.0], 0.35) == [1, 0],
      "speech: a take over the words limit loses to one under it, whatever its voice match")
check(Q.rank_takes("speech", [{"speaker": 0.80}, {"speaker": 0.95}], [0.5, 0.6], 0.35) == [1, 0],
      "speech: when every take misses the words, the judges still decide")
check(Q.rank_takes("sfx", [{}, {}, {}]) == [0, 1, 2], "no scores: the first take stays first")

# ---- the judge module (singer side), with stand-in models
class FakeJudges:
    def speaker_sim(self, f, r):
        return 0.9 if "good" in f else 0.7

    def aesthetics(self, f):
        if "broken" in f:
            raise RuntimeError("bad file")
        return {"PQ": 7.0, "CE": 5.0, "CU": 6.0, "PC": 2.0}

    def clap_sim(self, f, t):
        return 0.3


r = AJ.score([{"file": "good.wav", "ref": "ref.wav", "want": ["speaker", "aes"]},
              {"file": "broken.wav", "ref": "ref.wav", "text": "a beep", "want": ["speaker", "aes", "clap"]},
              {"file": "x.wav", "want": ["speaker"]}], judges=FakeJudges())
check(r[0] == {"speaker": 0.9, "aes": {"PQ": 7.0, "CE": 5.0, "CU": 6.0, "PC": 2.0}}, f"scores per item ({r[0]})")
check(r[1]["speaker"] == 0.7 and r[1]["clap"] == 0.3 and "aes" not in r[1] and "bad file" in r[1]["errors"][0],
      "one judge failing leaves its key out and says why; the others still score")
check(r[2] == {}, "no voice clip: no speaker score")
w = tone(_tmp / "t.wav", d=40)
check(len(AJ.load(str(w), 16000)) == 16000 * 30, "a judge hears at most the middle 30 s")

# ---- a stand-in singer service for the score round trip
seen_items = []


class Singer(BaseHTTPRequestHandler):
    jobs: dict = {}

    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["kind"] == "score" and body["device"] == "cpu"
        for it in body["items"]:
            assert Path(it["file"]).is_file(), "takes are copied into the shared singer folder"
            assert it["file"].startswith(str(S.SINGER_DIR))
        seen_items.extend(body["items"])
        scores = [{"speaker": 0.95 if "take1" in it["file"] else 0.8, "aes": {"PQ": 6.0, "CE": 5.0}} if it.get("ref")
                  else {"aes": {"PQ": 5.0 + (1.5 if "take5" in it["file"] else 0), "CE": 5.0},
                        **({"clap": 0.3 if "take3" in it["file"] else 0.1} if it.get("text") else {})}
                  for it in body["items"]]
        Singer.jobs[body["id"]] = {"state": "done", "result": {"scores": scores}}
        self._send(202, {"ok": True})

    def do_GET(self):
        jid = self.path.rsplit("/", 1)[-1]
        if jid in Singer.jobs:
            return self._send(200, Singer.jobs[jid])
        self._send(404, {})

    def do_DELETE(self):
        Singer.jobs.pop(self.path.rsplit("/", 1)[-1], None)
        self._send(200, {})


srv = ThreadingHTTPServer(("127.0.0.1", 0), Singer)
threading.Thread(target=srv.serve_forever, daemon=True).start()
S.SINGER_URL = f"http://127.0.0.1:{srv.server_address[1]}"

# ---- speech: 2 lines, 3 takes; line 1's first take mishears the words
out_root = S.OUTPUT_ROOT / S.COMFY_OUTPUT_SUBDIR
ref = tone(_tmp / "voice_ref.wav", 220)
_n = {"k": 0}


def speech_entry(take):
    outs = {}
    for i in range(2):
        sub = f"mcp/jspeech00001/speech_t{take}"
        (out_root / sub).mkdir(parents=True, exist_ok=True)
        fn = f"l{i}.flac"
        tone(out_root / sub / fn, 300 + 50 * take + i)
        heard = "the cat sat on the mat" if not (i == 0 and take == 0) else "the hat sat on a map"
        outs[str(300 + i)] = {"audio": [{"filename": fn, "subfolder": sub, "type": "output"}]}
        outs[f"asrp{i}"] = {"text": [heard if i == 0 else "hello there friend"]}
    return {"outputs": outs}


def fake_exec(client, jid, tag, graph):
    _n["k"] += 1
    return speech_entry(int(tag.replace("take", "")))


S._comfy_exec = fake_exec
S.BUILDERS["fake_speech"] = lambda p, prefix, names: {}
job = {"id": "jspeech00001", "tool": "generate_dialogue", "workflow": "fake_speech", "kind": "speech",
       "library": "personal", "name": "dlg", "status": "running",
       "params": {"seed": 10, "quality_level": "best", "inputs": {"v0": str(ref)},
                  "lines": [{"text": "the cat sat on the mat", "voice_key": "v0"},
                            {"text": "hello there friend"}]}}
S._jobs["jspeech00001"] = dict(job)
combined = S._best_of_speech(None, "jspeech00001", S._get("jspeech00001"), speech_entry(0))
q = S._get("jspeech00001")["quality"]
check(_n["k"] == 2 and q["candidates"] == 3, f"3 takes in all (2 more renders) ({q['candidates']})")
check(q["judge"] == "voice match + production quality", q["judge"])
l1, l2 = q["lines"]
check(l1["kept_take"] == 2, f"line 1: take 1 misheard the words, take 2 matches the voice best ({l1})")
check(l2["kept_take"] == 3, f"line 2 (designed voice): the cleanest take wins ({l2})")
check(combined["outputs"]["300"]["audio"][0]["subfolder"].endswith("speech_t1")
      and combined["outputs"]["301"]["audio"][0]["subfolder"].endswith("speech_t2"),
      "the combined entry holds each line's chosen take")
check(combined["outputs"]["asrp0"]["text"][0] == "the cat sat on the mat", "the chosen take's words check goes with it")
left = sorted(str(x.relative_to(out_root)) for x in out_root.rglob("*.flac"))
check(left == ["mcp/jspeech00001/speech_t1/l0.flac", "mcp/jspeech00001/speech_t2/l1.flac"],
      f"the losing takes are deleted ({left})")
check(any(it.get("ref") for it in seen_items) and sum(1 for it in seen_items if it.get("ref")) == 3,
      "only the cloned line's takes are compared with the voice clip")
check(not list((S.SINGER_DIR / "work").glob("*")), "the judges' copies are cleaned up")
check(any("kept take 2, 3 (line by line)" in n for n in S._get("jspeech00001").get("notes") or []),
      S._get("jspeech00001").get("notes"))

# judges unavailable: the words check alone decides
S.SINGER_URL = ""
S._jobs["jspeech00002"] = dict(job, id="jspeech00002")
_n["k"] = 0
S._best_of_speech(None, "jspeech00002", S._get("jspeech00002"), speech_entry(0))
q2 = S._get("jspeech00002")["quality"]
check(q2["judge"] == "words check only" and q2["lines"][0]["kept_take"] == 2 and q2["lines"][1]["kept_take"] == 1,
      f"no judges: the words check still drops the misheard take, otherwise the first stays ({q2['lines']})")
S.SINGER_URL = f"http://127.0.0.1:{srv.server_address[1]}"

# a pipeline's line (child job) and standard level: one take
S._jobs["jspeech00003"] = dict(job, id="jspeech00003", parent="jparent00001")
_n["k"] = 0
e0 = speech_entry(0)
check(S._best_of_speech(None, "jspeech00003", S._get("jspeech00003"), e0) is e0 and _n["k"] == 0,
      "a pipeline's speech stays at one take")

# ---- SFX: 4 takes; take 3 matches the text
def sfx_entry(take):
    sub = f"mcp/jsfx00000001/sfx_t{take}"
    (out_root / sub).mkdir(parents=True, exist_ok=True)
    tone(out_root / sub / "s.flac", 500 + take * 100)
    return {"outputs": {"5": {"audio": [{"filename": "s.flac", "subfolder": sub, "type": "output"}]}}}


S._comfy_exec = lambda c, j, tag, g: sfx_entry(int(tag.replace("take", "")))
S.BUILDERS["fake_sa3"] = lambda p, prefix, names: {}
sjob = {"id": "jsfx00000001", "tool": "generate_sfx", "workflow": "fake_sa3", "kind": "sfx", "library": "game",
        "name": "boom", "model": "fake", "created": "2026-12-18T00:00:00+00:00", "status": "running",
        "params": {"prompt": "a big wooden door slamming", "duration": 1.0, "seed": 3, "quality_level": "best", "post": {}}}
S._jobs["jsfx00000001"] = dict(sjob)
seen_items.clear()
win, alts, rep = S._best_of_audio(None, "jsfx00000001", S._get("jsfx00000001"), sfx_entry(0))
check(rep["candidates"] == 4 and rep["judge"] == "text match + production quality", rep)
check(win["outputs"]["5"]["audio"][0]["subfolder"].endswith("sfx_t3") and len(alts) == 3,
      "the take that matches its text wins; three alternates")
check(all(it["text"] == "a big wooden door slamming" and it["want"] == ["clap", "aes"] for it in seen_items),
      "sound takes are judged against their prompt")
S.finish_audio("jsfx00000001", win, alternates=alts, quality_report=rep)
js = S._get("jsfx00000001")
check({"alt1_flac", "alt2_flac", "alt3_flac"} <= set(js["files"]) and all(S._url_to_path(u).is_file() for u in js["files"].values()),
      f"alternates are kept as FLAC in the library ({list(js['files'])})")
check(js["quality"]["kept_seed"] == (3 + 7919 * 3) % (2 ** 63), "the kept seed is recorded")

# music on a slow engine: one take
mjob = dict(sjob, id="jmusic000001", tool="generate_music", kind="music", workflow="minimax_music",   # 5.61.1: the
            params={"prompt": "x", "seed": 1, "duration": 180, "quality_level": "best"})          # real job shape
S._jobs["jmusic000001"] = mjob
e = sfx_entry(0)
w2, a2, r2 = S._best_of_audio(None, "jmusic000001", S._get("jmusic000001"), e)
check(w2 is e and r2 == {"level": "best", "candidates": 1}, "long MiniMax songs stay at one take")

# singer side wiring and the image
_sj = open(Path(S.__file__).resolve().parents[2] / "singer" / "singer_job.py").read()
_sa = open(Path(S.__file__).resolve().parents[2] / "singer" / "singer_api.py").read()
_df = open(Path(S.__file__).resolve().parents[2] / "singer" / "Dockerfile").read()
check('"score": do_score' in _sj and '"sing", "score")' in _sa, "the singer service takes score jobs")
check("audio_judge.py" in _df and "audiobox_aesthetics==0.0.4" in _df and "--no-deps" in _df,
      "the singer image carries the judges without touching its torch")
srv.shutdown()
print(f"check_553: {ok} checks passed")
