"""Checks for review_playthrough part A (pt_ingest.py and studio.transcribe_words' new options).

Run: python mcp/tests/check_pt_ingest.py   (needs ffmpeg/ffprobe; espeak-ng makes a real voice track if installed,
otherwise a fake voice finder is used). No GPU, no network, no model downloads: Whisper is replaced by stubs."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "build"))

import pt_ingest  # noqa: E402

FF = shutil.which("ffmpeg") or "ffmpeg"


def ff(*args):
    r = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def make_media(d: Path) -> dict:
    out = {}
    # a voice: espeak-ng if there, else a tone switched on and off like speech (the fake finder handles it)
    voice = d / "voice.wav"
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if espeak:
        subprocess.run([espeak, "-w", str(voice), "-s", "150",
                        "This door is clipping through the floor. I expected it to open when I walk up. "
                        "Bug. The health bar is wrong here. It should be a bigger prompt."], check=True,
                       capture_output=True)
    else:
        ff("-f", "lavfi", "-i", "sine=f=220:d=6", "-af", "volume='if(lt(mod(t,1),0.6),1,0)':eval=frame", str(voice))
    # 1) 30 fps MKV, 20 s, two audio tracks: game (tone + noise) and mic (voice + faint hiss)
    mkv = d / "obs30.mkv"
    ff("-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=20",
       "-f", "lavfi", "-i", "sine=f=440:d=20", "-f", "lavfi", "-i", "anoisesrc=d=20:c=pink:a=0.15",
       "-i", str(voice), "-f", "lavfi", "-i", "anoisesrc=d=20:c=white:a=0.003",
       "-filter_complex", "[1][2]amix=inputs=2:normalize=0,volume=0.5[game];"
                          "[3]adelay=2000,apad=whole_dur=20[v];[v][4]amix=inputs=2:normalize=0[mic]",
       "-map", "0:v", "-map", "[game]", "-map", "[mic]", "-c:v", "libx264", "-preset", "ultrafast",
       "-c:a", "aac", "-metadata:s:a:0", "title=Game", "-metadata:s:a:1", "title=Mic", "-t", "20", str(mkv))
    out["mkv"] = mkv
    # 2) 60 fps MP4, 10 s, one mixed track
    mp4 = d / "p60.mp4"
    ff("-f", "lavfi", "-i", "testsrc=size=640x360:rate=60:duration=10", "-f", "lavfi", "-i", "sine=f=300:d=10",
       "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(mp4))
    out["mp4"] = mp4
    # 3) VFR: 4 s at 30 fps then 4 s at 12 fps, timestamps kept as they are
    a, b = d / "a30.mkv", d / "b12.mkv"
    ff("-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=4", "-c:v", "libx264", "-preset", "ultrafast", str(a))
    ff("-f", "lavfi", "-i", "testsrc=size=320x240:rate=12:duration=4", "-c:v", "libx264", "-preset", "ultrafast", str(b))
    lst = d / "list.txt"
    lst.write_text(f"file '{a}'\nfile '{b}'\n")
    vfr = d / "vfr.mkv"
    ff("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(vfr))
    out["vfr"] = vfr
    # 4) a crash-cut MKV: the first 60 % of the bytes of (1)
    cut = d / "crashed.mkv"
    data = mkv.read_bytes()
    cut.write_bytes(data[: int(len(data) * 0.6)])
    out["cut"] = cut
    # 5) a silent track next to a loud one, for game_loudness
    sil = d / "silent.mkv"
    ff("-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=6", "-f", "lavfi", "-i", "sine=f=500:d=6",
       "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-map", "0", "-map", "1", "-map", "2", "-t", "6",
       "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(sil))
    out["sil"] = sil
    out["espeak"] = bool(espeak)
    return out


def check_probe(m):
    p = pt_ingest.probe(m["mkv"])
    assert p["video"]["fps"] == 30 and not p["video"]["vfr"], p["video"]
    assert len(p["audio"]) == 2 and p["audio"][0]["title"] == "Game" and p["audio"][1]["title"] == "Mic", p["audio"]
    assert [t["n"] for t in p["audio"]] == [0, 1]
    assert 19.5 < p["duration"] < 20.5 and not p["damaged_tail"], p
    p60 = pt_ingest.probe(m["mp4"])
    assert p60["video"]["fps"] == 60 and not p60["video"]["vfr"] and len(p60["audio"]) == 1, p60
    pv = pt_ingest.probe(m["vfr"])
    assert pv["video"]["vfr"], pv["video"]
    pc = pt_ingest.probe(m["cut"])
    assert pc["damaged_tail"], pc
    assert 3 < pc["duration"] < 19.9, pc["duration"]
    print("probe ok: 30/60 fps, VFR found, damaged tail found (readable to %.1f s)" % pc["duration"])
    return p


def check_tracks(m, info):
    if m["espeak"]:
        got = pt_ingest.pick_tracks(m["mkv"], info)
    else:
        fake = {0: {"speech": 0.05, "background": 0.2}, 1: {"speech": 0.4, "background": 0.01}}
        got = pt_ingest.pick_tracks(m["mkv"], info, score=lambda n: fake[n])
    assert got["mic"] == 1 and got["game"] == 0 and not got["mixed"], got
    assert "Mic" in got["how"] and "most speech" in got["how"], got["how"]
    # a tie on speech goes to the track with less background (the mic alone, not OBS's mix)
    info3 = {"audio": [{"n": 0, "title": "Mix"}, {"n": 1, "title": "Mic"}, {"n": 2, "title": "Desktop"}],
             "duration": 60}
    fake3 = {0: {"speech": 0.42, "background": 0.12}, 1: {"speech": 0.40, "background": 0.01},
             2: {"speech": 0.02, "background": 0.2}}
    g3 = pt_ingest.pick_tracks("x", info3, score=lambda n: fake3[n])
    assert g3["mic"] == 1 and g3["game"] == 2, g3
    one = pt_ingest.pick_tracks(m["mp4"], pt_ingest.probe(m["mp4"]))
    assert one["mixed"] and one["game"] is None and "ONLY ONE AUDIO TRACK" in one["how"], one
    given = pt_ingest.pick_tracks(m["mkv"], info, mic_track=0, game_track=1)
    assert given["mic"] == 0 and given["game"] == 1 and given["scores"] == {}, given
    try:
        pt_ingest.pick_tracks(m["mkv"], info, mic_track=5)
        raise AssertionError("mic_track 5 accepted")
    except ValueError as e:
        assert "between 0 and 1" in str(e)
    # speech_score with a fake voice finder: half of each sample is voice
    sc = pt_ingest.speech_score(m["mkv"], 1, duration=20, vad=lambda a: [(0.0, a.size / 16000 / 2)])
    assert abs(sc["speech"] - 0.5) < 0.02, sc
    print("tracks ok:", got["how"][:90])


def check_audio(m, d):
    work = d / "work"
    w0 = pt_ingest.extract_audio(m["mkv"], 1, work)
    assert abs(pt_ingest.wav_seconds(w0) - 20) < 0.3, pt_ingest.wav_seconds(w0)
    mt = w0.stat().st_mtime
    assert pt_ingest.extract_audio(m["mkv"], 1, work) == w0 and w0.stat().st_mtime == mt      # cached
    later = pt_ingest.extract_audio(m["mkv"], 1, work, offset=1.0)
    early = pt_ingest.extract_audio(m["mkv"], 1, work, offset=-1.5)
    assert abs(pt_ingest.wav_seconds(later) - 21) < 0.3 and abs(pt_ingest.wav_seconds(early) - 18.5) < 0.3
    # in pieces (a long recording): 7 s pieces join to the same length
    old = pt_ingest.CHUNK_S
    pt_ingest.CHUNK_S = 7
    try:
        wp = pt_ingest.extract_audio(m["mkv"], 0, d / "work_chunks", duration=20)
        assert abs(pt_ingest.wav_seconds(wp) - 20) < 0.3, pt_ingest.wav_seconds(wp)
    finally:
        pt_ingest.CHUNK_S = old
    # the levelled mic is louder than the raw one (a quiet mic comes up)
    import numpy as np
    import wave
    with wave.open(str(w0)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float)
    raw = pt_ingest._pcm(str(m["mkv"]), 1) * 32768
    assert np.sqrt((a ** 2).mean()) > np.sqrt((raw ** 2).mean()), "not levelled"
    series, silent = pt_ingest.game_loudness(m["sil"], 0, 1.0, 4.0)
    assert series and silent is False and all(1.0 <= p["t"] <= 4.6 for p in series), series[:3]
    s2, silent2 = pt_ingest.game_loudness(m["sil"], 1, 1.0, 4.0)
    assert silent2 is True, s2[:3]
    assert pt_ingest.game_loudness(m["sil"], None, 0, 3) == ([], None)
    print(f"audio ok: levelled, offset +1/-1.5 s, 3 pieces joined, game loudness {len(series)} points")
    return w0


def check_glossary():
    g = pt_ingest.parse_glossary("Animal Uprising\n- ani mal up rising -> Animal Uprising\nheard as gnome hall => "
                                 "Gnome Hall\nKettlebottom")
    assert g["terms"] == ["Animal Uprising", "Gnome Hall", "Kettlebottom"], g
    assert ("ani mal up rising", "Animal Uprising") in g["replace"] and ("gnome hall", "Gnome Hall") in g["replace"]
    assert pt_ingest.parse_glossary("Wedgie, Capo, King Coon")["terms"] == ["Wedgie", "Capo", "King Coon"]
    words = [{"w": "the", "s": 0.0, "e": 0.2, "p": 0.9}, {"w": "Gnome", "s": 0.2, "e": 0.5, "p": 0.6},
             {"w": "hall,", "s": 0.5, "e": 0.8, "p": 0.4}, {"w": "in", "s": 0.9, "e": 1.0, "p": 0.9},
             {"w": "Ani", "s": 1.0, "e": 1.2, "p": 0.3}, {"w": "mal", "s": 1.2, "e": 1.4, "p": 0.5},
             {"w": "up", "s": 1.4, "e": 1.5, "p": 0.8}, {"w": "rising.", "s": 1.5, "e": 1.9, "p": 0.7}]
    out = pt_ingest.apply_glossary(words, g)
    assert [w["w"] for w in out] == ["the", "Gnome Hall,", "in", "Animal Uprising."], out
    assert out[1]["s"] == 0.2 and out[1]["e"] == 0.8 and out[1]["p"] == 0.4 and out[3]["e"] == 1.9
    prompt, hot = pt_ingest.glossary_prompt(g)
    assert prompt.startswith("Game terms: Animal Uprising, Gnome Hall") and "Kettlebottom" in hot
    print("glossary ok:", prompt)
    return g


def check_transcribe(w0, d, g):
    calls = []

    def fake(media, work, language, progress, vad, speech_only, **kw):
        calls.append(kw)
        return [{"w": "gnome", "s": 2.0, "e": 2.3, "p": 0.5}, {"w": "hall", "s": 2.3, "e": 2.6, "p": 0.6},
                {"w": "bug", "s": 3.0, "e": 3.2, "p": 0.95}]

    work = d / "work"
    info = {}
    w1 = pt_ingest.transcribe(w0, work, "en", "small", g, transcribe_fn=fake, info_out=info)
    assert [w["w"] for w in w1] == ["Gnome Hall", "bug"] and not info["cached"], (w1, info)
    assert calls[0]["initial_prompt"].startswith("Game terms:") and calls[0]["keep_prob"] and calls[0]["model"] == "small"
    w2 = pt_ingest.transcribe(w0, work, "en", "small", g, transcribe_fn=fake, info_out=info)
    assert len(calls) == 1 and info["cached"] and w2 == w1                     # whisper ran once
    pt_ingest.transcribe(w0, work, "en", "medium", None, transcribe_fn=fake)
    assert len(calls) == 2                                                      # another model listens again
    assert pt_ingest.whisper_cost("small", 3600) == 1440 and pt_ingest.whisper_cost("large-v3", 100) == 250
    print("transcribe ok: cached on re-run, glossary prompt and fixes applied")


def check_transcribe_words(m, d):
    """studio.transcribe_words: the old call is unchanged; the new options reach faster-whisper."""
    import numpy as np  # noqa: F401
    server = types.SimpleNamespace(FFMPEG=FF, STATE_DIR=d, log=types.SimpleNamespace(info=lambda *a, **k: None))

    def ffok(*args, what="ffmpeg"):
        r = subprocess.run([FF, "-y", "-loglevel", "error", *args], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr)
    server._ffmpeg_ok = ffok
    import studio
    studio.S = server
    seen = []

    class W:
        def __init__(self, word, s, e, p):
            self.word, self.start, self.end, self.probability = word, s, e, p

    class Seg:
        no_speech_prob, avg_logprob = 0.01, -0.2

        def __init__(self, words):
            self.words = words

    class FakeModel:
        def transcribe(self, audio, **kw):
            seen.append(kw)
            return [Seg([W(" Hello", 0.1, 0.4, 0.91), W(" bug", 0.5, 0.8, 0.88)])], None

    real = studio._whisper_model
    studio._whisper_model = lambda name, progress=None: (seen.append({"model": name}), FakeModel())[1]
    try:
        work = d / "tw"
        work.mkdir()
        old = studio.transcribe_words(str(m["mkv"]), work, "en", None, True, False)
        assert old == [{"w": "Hello", "s": 0.1, "e": 0.4}, {"w": "bug", "s": 0.5, "e": 0.8}], old
        assert "initial_prompt" not in seen[1] and "hotwords" not in seen[1]
        new = studio.transcribe_words(str(m["mkv"]), work, "en", None, True, False, initial_prompt="Game terms: X.",
                                      hotwords="X", model="medium", keep_prob=True, audio_stream=1)
        assert new[0]["p"] == 0.91 and seen[2] == {"model": "medium"}, (new, seen)
        assert seen[3]["initial_prompt"] == "Game terms: X." and seen[3]["hotwords"] == "X"
        assert (work / "speech16k_a1.wav").is_file()
    finally:
        studio._whisper_model = real
    print("transcribe_words ok: old call unchanged; prompt, hotwords, model, probability, audio track pass through")


def main():
    d = Path(tempfile.mkdtemp(prefix="ptingest_"))
    try:
        m = make_media(d)
        info = check_probe(m)
        check_tracks(m, info)
        w0 = check_audio(m, d)
        g = check_glossary()
        check_transcribe(w0, d, g)
        check_transcribe_words(m, d)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("ok")


if __name__ == "__main__":
    main()
