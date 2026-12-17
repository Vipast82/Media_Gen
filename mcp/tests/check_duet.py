"""5.45.8: make_duet_song (duet.py): parts from the lyrics headers, their times from the sung words, the mix."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
from pathlib import Path
import numpy as np
import soundfile as sf
import server as S
import duet

ok = 0
def check(c, msg):
    global ok
    assert c, msg
    ok += 1

here = Path(__file__).parent / "data"
ly = (here / "duet_lyrics.txt").read_text()
words = json.loads((here / "duet_words.json").read_text())["words"]
parts = duet.parse_parts(ly)
check([p["who"] for p in parts] == ["a", "b", "both", "a", "b", "both", "both"], "who sings each part")
check(duet.parse_parts("[Verse - Sherry]\nla la\n[Verse - Rodney]\nda da", "Sherry", "Rodney")[1]["who"] == "b",
      "names in the headers")
check(duet.parse_parts("[Verse 1 - Ann]\nla\n[Verse 2 - Bea]\nda", "Ann", "Bea", "female", "female")[1]["who"] == "b",
      "two women: told apart by name")
spans = duet.align_parts(parts, words, 150.0)
want = [(0, 36.85, "a"), (36.85, 55.6, "b"), (55.6, 75.7, "both"), (75.7, 95.8, "a"), (95.8, 115.2, "b"),
        (115.2, 150, "both")]
check([w for _a, _b, w in spans] == [w for _a, _b, w in want], f"part order {spans}")
check(all(abs(a - a2) < 1.5 for (a, _b, _w), (a2, _b2, _w2) in zip(spans, want)),
      f"the hand-overs within 1.5 s of the hand-made mix: {spans}")
# the mix: A only, B only, both
tmp = Path(tempfile.mkdtemp())
sr = 44100
t = np.arange(sr * 6) / sr
sf.write(tmp / "inst.wav", np.stack([0.05 * np.sin(2 * np.pi * 110 * t)] * 2, 1), sr)
sf.write(tmp / "a.wav", np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2, 1), sr)
sf.write(tmp / "b.wav", 0.1 * np.sin(2 * np.pi * 220 * t), 24000 if False else sr)
info = duet.mix_duet(tmp / "inst.wav", tmp / "a.wav", tmp / "b.wav", [(0, 2, "a"), (2, 4, "b"), (4, 6, "both")],
                     tmp / "mix.wav")
y, _ = sf.read(tmp / "mix.wav")
def band(x, f):
    sp = np.abs(np.fft.rfft(x[:, 0]))
    fr = np.fft.rfftfreq(len(x), 1 / sr)
    return sp[(fr > f - 5) & (fr < f + 5)].sum()
seg = lambda a, b: y[int(a * sr):int(b * sr)]
check(band(seg(0.3, 1.7), 440) > 20 * band(seg(0.3, 1.7), 220), "A alone at first")
check(band(seg(2.3, 3.7), 220) > 20 * band(seg(2.3, 3.7), 440), "then B alone")
check(band(seg(4.3, 5.7), 220) > 0.3 * band(seg(4.3, 5.7), 440), "then both")
check(abs(info["b_level_db"] - 9.5) < 1.5, f"B matched to A's level ({info['b_level_db']} dB)")
check(S.mcp._tool_manager.get_tool("make_duet_song") is not None and "duet" in S.LOCAL_RUNNERS, "tool registered")
_t = S.mcp._tool_manager.get_tool("make_duet_song").fn
_fn = getattr(_t, "__wrapped__", _t)
try:
    _fn(caption="country", lyrics="[Verse - Female]\nla la", voice_b="x",
                                                       voice_consent=True)
    check(False, "no B part refused")
except ValueError as exc:
    check("singer B" in str(exc), "no B part refused")
try:
    _fn(caption="country", lyrics=ly, voice_b="x", voice_consent=False)
    check(False, "consent needed")
except ValueError as exc:
    check("voice_consent" in str(exc), "consent needed")
job = S.capture_job("make_duet_song", caption="country christmas", lyrics=ly, voice_b="x", voice_consent=True)
check(job["params"]["pitch_shift_b"] == -12 and "female lead vocal" in job["params"]["caption"], "defaults")
print(f"check_duet: {ok} checks passed")

# the whole job with the steps faked (each child returns files made here)
words_file = tmp / "words.json"
words_file.write_text(json.dumps({"words": [{"w": "la", "s": 0.5, "e": 0.8}, {"w": "la", "s": 1.0, "e": 1.3},
                                            {"w": "da", "s": 2.5, "e": 2.8}, {"w": "da", "s": 3.0, "e": 3.3},
                                            {"w": "oh", "s": 4.5, "e": 4.8}]}))
fake = {"generate_music": {"id": "song1", "files": {}},
        "analyze_song": {"id": "an1", "files": {"instrumental_flac": str(tmp / "inst.wav"), "vocals_flac": str(tmp / "a.wav")}},
        "transcribe_media": {"id": "tr1", "files": {"words_json": str(words_file)}},
        "generate_parody_song": {"id": "cv1", "files": {"vocal_only_flac": str(tmp / "b.wav")}}}
store = {"d1": {"id": "d1", "name": "duet", "library": "personal", "status": "queued", "params": {
    "caption": "c", "lyrics": "[V - Female]\nla la\n[V - Male]\nda da\n[C - Duet]\noh", "voice_b": "x", "singer_a": "female",
    "singer_b": "male", "name_a": None, "name_b": None, "pitch_shift_b": -12, "duration": 6, "seed": 1}}}
asked = []
S.capture_job = lambda tool, **kw: (asked.append((tool, kw)), {"tool": tool})[1]
S.create_child = lambda jid, spec: spec["tool"]
S.run_child = lambda client, key, label: fake[key]
S._get = lambda jid: store.get(jid)
S._update = lambda jid, **kw: store[jid].update(kw)
S._url_to_path = lambda u: Path(u)
S._url = lambda p: str(p)
S._dest = lambda lib, kind: tmp
S._sidecar = lambda *a, **k: None
S.STATE_DIR = tmp
duet.run_duet(None, "d1")
d = store["d1"]
check(d["status"] == "done" and Path(d["files"]["flac"]).is_file() and "parts_json" in d["files"], "the duet job finishes")
check(any(t == "generate_parody_song" and kw["mode"] == "cover" and kw["pitch_shift"] == -12 for t, kw in asked),
      "B is a cover at -12")
check(any(t == "transcribe_media" and kw["media"] == "an1#vocals_flac" for t, kw in asked), "words timed on the vocal")
spans_done = json.loads(Path(d["files"]["parts_json"]).read_text())["spans"]
check([s["who"] for s in spans_done] == ["a", "b", "both"], f"parts in the job {spans_done}")
print(f"check_duet (with the job): {ok} checks passed")
