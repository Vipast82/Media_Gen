"""review_playthrough, part A: reading a playthrough recording and transcribing the player's commentary.

OBS recordings are long (30-120 min), often MKV with separate audio tracks (mic, game, a mix), sometimes variable
frame rate, and a crash-safe MKV can end with a damaged tail. This module:
  * probe(path): streams, real frame rate, whether it is VFR, every audio track with its title, a damaged tail;
  * pick_tracks(): which track is the commentary (most speech, least background) and which the game sound; a single
    track is a mix, said loudly;
  * extract_audio(): the commentary as 16 kHz mono, levelled for a quiet mic, shifted by audio_offset, in 20-minute
    pieces so no single ffmpeg call nears the 1800 s limit; cached in the job's work folder;
  * transcribe(): faster-whisper words with timings and per-word probability, cached per audio + model, the game's
    glossary as the prompt; parse_glossary() / apply_glossary() for "heard as -> correct" fixes;
  * game_loudness(): the game track's loudness around a moment (for "no sound when I hit it");
  * whisper_cost(): how long a model takes for a given length.
Everything runs locally on the CPU. Functions work with the server bound (bind(server)) or standalone (tests), where
ffmpeg/ffprobe are called directly."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import wave
from pathlib import Path
from typing import Callable, Optional

S = None                       # the server module when running inside media-mcp (bind)

CHUNK_S = 1200                 # audio is extracted in pieces of this many seconds (each ffmpeg call well under 1800 s)
SR = 16000
MODEL_COST = {"tiny": 0.15, "base": 0.25, "small": 0.4, "medium": 1.0, "distil-large-v3": 1.2, "large-v2": 2.5,
              "large-v3": 2.5, "large": 2.5}     # seconds of CPU time per second of audio (int8, 8 threads)


def bind(server) -> None:
    global S
    S = server


def _ffmpeg_bin() -> str:
    return getattr(S, "FFMPEG", None) or os.environ.get("FFMPEG_BIN", "ffmpeg")


def _ffprobe_bin() -> str:
    return getattr(S, "FFPROBE", None) or os.environ.get("FFPROBE_BIN", "ffprobe")


def _run(args: list, timeout: int = 1700, text: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=text, timeout=timeout)


def _rate(v) -> Optional[float]:
    try:
        a, _, b = str(v).partition("/")
        r = float(a) / float(b or 1)
        return r if r > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def mmss(t: float) -> str:
    t = max(0.0, float(t))
    h, rem = divmod(int(t), 3600)
    return f"{h}:{rem // 60:02d}:{rem % 60:02d}" if h else f"{rem // 60:02d}:{rem % 60:02d}"


# ---------------------------------------------------------------- probe

def probe(path) -> dict:
    """{"duration", "format", "video": {w, h, fps, fps_avg, fps_r, vfr, codec} or None, "audio": [{n, stream, codec,
    channels, title, language, duration}], "damaged_tail"}. n is the 0-based index among the audio streams (what
    mic_track / game_track mean); stream is ffprobe's overall index."""
    path = str(path)
    r = _run([_ffprobe_bin(), "-v", "error", "-show_entries",
              "format=format_name,duration:stream=index,codec_type,codec_name,width,height,r_frame_rate,"
              "avg_frame_rate,channels,duration:stream_disposition=attached_pic:stream_tags=title,language,handler_name",
              "-of", "json", path], timeout=120)
    try:
        data = json.loads(r.stdout or "{}")
    except json.JSONDecodeError:
        data = {}
    streams = data.get("streams") or []
    if not streams:
        raise ValueError("the file has no video or audio streams that can be read (is it a video file?)")
    fmt = data.get("format") or {}
    video, audio = None, []
    for st in streams:
        tags = st.get("tags") or {}
        if st.get("codec_type") == "video" and video is None and not (st.get("disposition") or {}).get("attached_pic"):
            fr, fa = _rate(st.get("r_frame_rate")), _rate(st.get("avg_frame_rate"))
            video = {"w": int(st.get("width") or 0), "h": int(st.get("height") or 0), "fps_r": fr, "fps_avg": fa,
                     "fps": round(fa or fr or 0.0, 3), "codec": st.get("codec_name"), "stream": int(st["index"]),
                     "vfr": False}
        elif st.get("codec_type") == "audio":
            audio.append({"n": len(audio), "stream": int(st["index"]), "codec": st.get("codec_name"),
                          "channels": int(st.get("channels") or 0),
                          "title": (tags.get("title") or tags.get("handler_name") or "").strip(),
                          "language": (tags.get("language") or "").strip(),
                          "duration": float(st["duration"]) if st.get("duration") not in (None, "N/A") else None})
    try:
        duration = float(fmt.get("duration"))
    except (TypeError, ValueError):
        duration = 0.0
    damaged = False
    if video:
        pts = _packet_times(path, "v:0", 600)
        video["vfr"] = _is_vfr(video, pts)
        if not video["fps"] and len(pts) > 2:          # no rate in the header: from the packets
            d = sorted(b - a for a, b in zip(pts, pts[1:]) if b > a)
            if d:
                video["fps"] = round(1.0 / d[len(d) // 2], 3)
    # a crash-safe MKV that never got its header finished has no duration, or ends in a damaged packet
    tail = _tail_check(path, duration)
    if tail["last"] and (duration <= 0 or tail["damaged"]):
        duration = tail["last"]
    damaged = tail["damaged"]
    return {"duration": round(duration, 3), "format": fmt.get("format_name"), "video": video, "audio": audio,
            "damaged_tail": damaged}


def _packet_times(path: str, sel: str, n: int) -> list:
    r = _run([_ffprobe_bin(), "-v", "error", "-select_streams", sel, "-read_intervals", f"%+#{n}",
              "-show_entries", "packet=pts_time", "-of", "csv=p=0", path], timeout=120)
    out = []
    for ln in (r.stdout or "").splitlines():
        try:
            out.append(float(ln.strip().strip(",")))
        except ValueError:
            pass
    return sorted(out)


def _is_vfr(video: dict, pts: list) -> bool:
    """VFR when the header's two rates disagree by over 1 %, or the packet spacing varies (OBS can drop or repeat)."""
    fr, fa = video.get("fps_r"), video.get("fps_avg")
    if fr and fa and abs(fr - fa) / max(fr, fa) > 0.01:
        return True
    d = [b - a for a, b in zip(pts, pts[1:]) if b > a]
    if len(d) < 10:
        return False
    d.sort()
    med = d[len(d) // 2]
    off = sum(1 for x in d if abs(x - med) > 0.25 * med)
    return off / len(d) > 0.05


def _all_packet_times(path: str, read_intervals: Optional[str] = None, timeout: int = 1700) -> list:
    args = [_ffprobe_bin(), "-v", "quiet"]
    if read_intervals:
        args += ["-read_intervals", read_intervals]
    args += ["-show_entries", "packet=pts_time", "-of", "csv=p=0", path]
    r = _run(args, timeout=timeout)
    out = []
    for ln in (r.stdout or "").splitlines():
        try:
            out.append(float(ln.strip().strip(",")))
        except ValueError:
            pass
    return out


def _tail_check(path: str, duration: float) -> dict:
    """{"last": time of the last readable packet or None, "damaged": the file ends early or in a broken packet}.
    A crash-cut MKV keeps the length its header claims (or none), so look for packets near the claimed end; if
    they are missing, or decoding the end reports errors, scan the packets for where the readable part stops."""
    damaged = False
    if duration > 0:
        near = _all_packet_times(path, f"{max(0.0, duration - 6):.3f}%+10", timeout=300)
        damaged = not near or max(near) < duration - 3.0
        if not damaged:
            args = [_ffmpeg_bin(), "-hide_banner", "-v", "error", "-ss", f"{max(0.0, duration - 4):.3f}",
                    "-i", path, "-map", "0", "-f", "null", "-"]
            try:
                r = _run(args, timeout=600)
                err = (r.stderr or "").lower()
                damaged = r.returncode != 0 or any(k in err for k in ("truncat", "corrupt", "invalid data",
                                                                      "end of file", "incomplete", "partial"))
            except subprocess.TimeoutExpired:
                pass
    last = None
    if duration <= 0 or damaged:
        pts = _all_packet_times(path)
        last = max(pts) if pts else None
        if duration > 0 and last is not None and last >= duration - 3.0:
            last = None                              # it does reach the end: only the last packet is broken
    return {"last": last, "damaged": damaged}


# ---------------------------------------------------------------- tracks

def _pcm(path: str, audio_n: int, t0: float = 0.0, dur: Optional[float] = None, timeout: int = 1700):
    import numpy as np
    args = [_ffmpeg_bin(), "-hide_banner", "-loglevel", "error"]
    if t0 > 0:
        args += ["-ss", f"{t0:.3f}"]
    if dur:
        args += ["-t", f"{dur:.3f}"]
    args += ["-i", str(path), "-map", f"0:a:{int(audio_n)}", "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    r = subprocess.run(args, capture_output=True, timeout=timeout)
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0


def _vad_segments(audio) -> list:
    """[(start, end)] seconds of voice (Silero VAD from faster-whisper); an energy fallback when it can't load."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        ts = get_speech_timestamps(audio, VadOptions(threshold=0.5, min_speech_duration_ms=250,
                                                     min_silence_duration_ms=300, speech_pad_ms=0))
        return [(t["start"] / SR, t["end"] / SR) for t in ts]
    except Exception:  # noqa: BLE001
        return _energy_segments(audio)


def _energy_segments(audio) -> list:
    """A rough voice finder: 30 ms frames clearly above the noise floor with a speech-like zero-crossing rate."""
    import numpy as np
    n = int(SR * 0.03)
    if audio.size < n * 4:
        return []
    fr = audio[: audio.size // n * n].reshape(-1, n)
    rms = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
    zcr = (np.abs(np.diff(np.sign(fr), axis=1)) > 0).mean(axis=1)
    floor = np.percentile(rms, 20)
    on = (rms > max(floor * 3, 0.01)) & (zcr > 0.02) & (zcr < 0.35)
    segs, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= 8:
                segs.append((start * 0.03, i * 0.03))
            start = None
    if start is not None and len(on) - start >= 8:
        segs.append((start * 0.03, len(on) * 0.03))
    return segs


def speech_score(path, audio_n: int, work=None, duration: Optional[float] = None, chunks: int = 3,
                 chunk_s: float = 60.0, vad: Optional[Callable] = None) -> dict:
    """{"speech": share of sampled time that is voice, "background": rms level outside the voice (0-1)} from up to
    `chunks` samples of chunk_s seconds spread over the file. vad(audio) -> [(s, e)] can be given (tests)."""
    import numpy as np
    vad = vad or _vad_segments
    dur = float(duration or 0) or chunk_s
    starts = [0.0] if dur <= chunk_s * 1.5 else [dur * (i + 1) / (chunks + 1) - chunk_s / 2 for i in range(chunks)]
    total = voiced = 0.0
    bg = []
    for t0 in starts:
        a = _pcm(str(path), audio_n, max(0.0, t0), chunk_s, timeout=300)
        if a.size < SR:
            continue
        segs = vad(a)
        secs = a.size / SR
        total += secs
        voiced += sum(min(e, secs) - max(s, 0.0) for s, e in segs if e > s)
        mask = np.ones(a.size, bool)
        for s, e in segs:
            mask[int(s * SR):int(e * SR)] = False
        if mask.any():
            bg.append(float(np.sqrt((a[mask] ** 2).mean())))
    return {"speech": round(voiced / total, 3) if total else 0.0,
            "background": round(float(np.mean(bg)), 4) if bg else 0.0}


def pick_tracks(path, info: dict, mic_track: Optional[int] = None, game_track: Optional[int] = None,
                work=None, score: Optional[Callable] = None) -> dict:
    """{"mic", "game", "mixed", "how", "scores"}: the commentary track and the game-sound track. With several
    tracks the one with the most speech (ties: the least background sound, i.e. the mic alone rather than OBS's
    mix) is the commentary unless mic_track says; the game track is the one with the least speech among the rest
    unless game_track says. One track is a mix: game voices will be transcribed as the player's."""
    tracks = info.get("audio") or []
    if not tracks:
        raise ValueError("the recording has no audio track, so there is no commentary to read")
    for k, v in (("mic_track", mic_track), ("game_track", game_track)):
        if v is not None and not (0 <= int(v) < len(tracks)):
            raise ValueError(f"{k} must be between 0 and {len(tracks) - 1} (the file has {len(tracks)} audio "
                             f"track{'s' if len(tracks) > 1 else ''})")

    def label(n):
        t = tracks[n]
        return f"track {n}" + (f" ({t['title']})" if t.get("title") else "")

    if len(tracks) == 1:
        return {"mic": 0, "game": None, "mixed": True, "scores": {},
                "how": ("ONLY ONE AUDIO TRACK: the commentary and the game sound are mixed. Game dialogue and NPC "
                        "voices will be transcribed as if the player said them, so only speech near a marker word "
                        "(bug, issue, wrong, expected, should...) is taken as an issue, and the game-sound checks are "
                        "unreliable. Record the mic on its own OBS track next time")}
    score = score or (lambda n: speech_score(path, n, work, info.get("duration")))
    scores = {}
    if mic_track is None or game_track is None:
        for t in tracks:
            if t["n"] not in (mic_track, game_track):
                scores[t["n"]] = score(t["n"])
    if mic_track is None:
        best = max(scores.values(), key=lambda s: s["speech"])["speech"]
        near = [n for n, s in scores.items() if s["speech"] >= best - 0.05]
        mic = min(near, key=lambda n: scores[n]["background"])
        how = (f"{len(tracks)} audio tracks: {label(mic)} has the most speech ({scores[mic]['speech']:.0%} of the "
               "sampled time"
               + (f", and the least background sound of the {len(near)} with about as much speech" if len(near) > 1
                  else "") + ") and is used as the commentary")
    else:
        mic = int(mic_track)
        how = f"{len(tracks)} audio tracks: {label(mic)} is the commentary (mic_track)"
    if game_track is None:
        rest = [n for n in scores if n != mic]
        game = min(rest, key=lambda n: scores[n]["speech"]) if rest else None
        if game is not None:
            how += f"; {label(game)} is used as the game sound (the least speech)"
    else:
        game = int(game_track)
        how += f"; {label(game)} is the game sound (game_track)"
    how += ". Pass mic_track / game_track (0-based) to choose others"
    return {"mic": mic, "game": game, "mixed": False, "how": how,
            "scores": {str(k): v for k, v in scores.items()}}


# ---------------------------------------------------------------- audio

def _key(path, *parts) -> str:
    st = Path(path).stat()
    raw = "|".join([str(Path(path).resolve()), str(st.st_size), str(int(st.st_mtime))] + [str(p) for p in parts])
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def extract_audio(path, audio_n: int, work, offset: float = 0.0, duration: Optional[float] = None,
                  progress: Optional[Callable] = None) -> Path:
    """The commentary track as 16 kHz mono WAV, levelled (high-pass, dynamic normalising: a quiet mic comes up, a
    shout doesn't clip) and shifted by offset seconds (positive: the sound moves later against the picture, as when
    OBS records the audio early; negative: earlier). Pieces of CHUNK_S seconds, so no ffmpeg call nears its time
    limit on a long recording. Cached in work by file, track and offset."""
    import numpy as np
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    out = work / f"mic_{_key(path, audio_n, round(float(offset), 3))}.wav"
    if out.is_file() and out.stat().st_size > 44:
        return out
    dur = float(duration or 0) or (probe(path)["duration"] or 0.0)
    tmp = out.with_suffix(".part")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        if offset > 0:                                         # sound later: silence first
            w.writeframes(np.zeros(int(round(offset * SR)), np.int16).tobytes())
        skip = int(round(-offset * SR)) if offset < 0 else 0   # sound earlier: drop its start
        t0, k, n = 0.0, 0, max(1, int((dur + CHUNK_S - 1) // CHUNK_S)) if dur else 1
        while True:
            if progress and n > 1:
                progress(f"reading the commentary track ({k + 1} of {n})")
            args = [_ffmpeg_bin(), "-hide_banner", "-loglevel", "error"]
            if t0 > 0:
                args += ["-ss", f"{t0:.3f}"]
            args += ["-t", f"{CHUNK_S:.3f}", "-i", str(path), "-map", f"0:a:{int(audio_n)}", "-vn",
                     "-af", "highpass=f=80,dynaudnorm=f=250:g=15:p=0.9", "-ac", "1", "-ar", str(SR),
                     "-f", "s16le", "-"]
            r = subprocess.run(args, capture_output=True, timeout=1700)
            data = r.stdout
            if skip:
                cut = min(skip, len(data) // 2)
                data, skip = data[cut * 2:], skip - cut
            w.writeframes(data)
            k += 1
            t0 += CHUNK_S
            # stop after the last piece: a short read, or past the known length
            if len(r.stdout) < int(CHUNK_S * SR * 2 * 0.98) or (dur and t0 >= dur):
                break
    os.replace(tmp, out)
    return out


def wav_seconds(wav) -> float:
    with wave.open(str(wav), "rb") as w:
        return w.getnframes() / float(w.getframerate() or SR)


# ---------------------------------------------------------------- glossary

def parse_glossary(text: Optional[str]) -> dict:
    """{"terms": [...], "replace": [(heard, correct)]} from one term per line, "heard as -> correct" lines
    ("->", "=>" or "→"), or a single comma-separated line. Bullets and blank lines are ignored."""
    terms, repl = [], []
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    if len(lines) == 1 and "," in lines[0] and not re.search(r"->|=>|→", lines[0]):
        lines = [x.strip() for x in lines[0].split(",") if x.strip()]
    for ln in lines:
        ln = re.sub(r"^[-*•\d.)\s]+", "", ln).strip()
        if not ln or ln.startswith("#"):
            continue
        m = re.match(r"(.+?)\s*(?:->|=>|→)\s*(.+)$", ln)
        if m:
            heard = re.sub(r"(?i)^heard\s+as\s+", "", m.group(1)).strip().strip("\"'")
            right = m.group(2).strip().strip("\"'")
            if heard and right:
                repl.append((heard, right))
                if right not in terms:
                    terms.append(right)
        elif ln not in terms:
            terms.append(ln)
    return {"terms": terms, "replace": repl}


def _norm(w: str) -> str:
    return re.sub(r"[^\w']+", "", w.lower())


def apply_glossary(words: list, g: Optional[dict]) -> list:
    """Words with each "heard -> correct" phrase replaced (case and punctuation ignored, a phrase may span several
    words; the longest phrases first). The replacement keeps the first word's start, the last word's end, the
    trailing punctuation and the lowest probability."""
    if not g or not g.get("replace") or not words:
        return list(words or [])
    rules = sorted(((([_norm(x) for x in h.split() if _norm(x)]), c) for h, c in g["replace"]),
                   key=lambda r: -len(r[0]))
    rules = [r for r in rules if r[0]]
    out, i = [], 0
    while i < len(words):
        for heard, right in rules:
            n = len(heard)
            if i + n <= len(words) and [_norm(w["w"]) for w in words[i:i + n]] == heard:
                last = words[i + n - 1]
                tail = re.search(r"[^\w']+$", last["w"])
                nw = {"w": right + (tail.group(0) if tail else ""), "s": words[i]["s"], "e": last["e"]}
                ps = [w.get("p") for w in words[i:i + n] if w.get("p") is not None]
                if "p" in words[i] or ps:
                    nw["p"] = min(ps) if ps else None
                out.append(nw)
                i += n
                break
        else:
            out.append(dict(words[i]))
            i += 1
    return out


def glossary_prompt(g: Optional[dict]) -> tuple:
    """(initial_prompt, hotwords) for faster-whisper from the glossary's terms (kept short: a long prompt makes
    Whisper repeat it)."""
    terms = list((g or {}).get("terms") or [])
    if not terms:
        return None, None
    prompt, hot = "Game terms:", []
    for t in terms:
        if len(prompt) + len(t) + 2 > 220:
            break
        prompt += (" " if prompt.endswith(":") else ", ") + t
        hot.append(t)
    return prompt + ".", " ".join(hot)


# ---------------------------------------------------------------- transcription

def transcribe(wav, work, language: str = "auto", model: Optional[str] = None, glossary=None,
               progress: Optional[Callable] = None, transcribe_fn: Optional[Callable] = None,
               info_out: Optional[dict] = None) -> list:
    """Words [{w, s, e, p}] of the commentary (faster-whisper, voice filter on, probable non-speech dropped), with
    the glossary as the prompt and its replacements applied. Cached in work per audio file + model: a re-run with
    other markers, severities, frame settings or glossary replacements reuses it (a changed glossary prompt alone
    doesn't re-listen; pass a different model or delete the cache to do that). info_out gets {"cached", "prompt",
    "model", "file"}. transcribe_fn (tests) replaces studio.transcribe_words with the same signature."""
    work = Path(work)
    g = glossary if isinstance(glossary, dict) else parse_glossary(glossary)
    name = model or _default_model()
    cache = work / f"words_{re.sub(r'[^a-z0-9.-]', '', name.lower())}_{_key(wav, name, language)}.json"
    prompt, hot = glossary_prompt(g)
    cached = cache.is_file()
    if cached:
        raw = json.loads(cache.read_text())
    else:
        fn = transcribe_fn
        if fn is None:
            import importlib
            import sys
            st = sys.modules.get("studio") or importlib.import_module("studio")
            fn = st.transcribe_words
        raw = fn(str(wav), work, language, progress, True, True, initial_prompt=prompt, hotwords=hot, model=name,
                 keep_prob=True)
        tmp = cache.with_suffix(".part")
        tmp.write_text(json.dumps(raw))
        os.replace(tmp, cache)
    if info_out is not None:
        info_out.update(cached=cached, prompt=prompt, model=name, file=cache.name)
    return apply_glossary(raw, g)


def _default_model() -> str:
    import sys
    st = sys.modules.get("studio")
    return getattr(st, "CAPTION_MODEL", None) or os.environ.get("CAPTION_MODEL", "small")


def whisper_cost(model: Optional[str], duration: float) -> float:
    """Seconds of CPU time faster-whisper needs for `duration` seconds of audio (int8, 8 threads; measured small at
    about 0.4x real time; medium about 2.5x slower, large-v3 about 6x)."""
    return float(duration or 0) * MODEL_COST.get((model or _default_model()).lower(), 0.4)


# ---------------------------------------------------------------- game sound

def game_loudness(path, game_n: Optional[int], t0: float, t1: float, step: float = 0.5) -> tuple:
    """([{"t", "lufs"}], silent) for the game track between t0 and t1: momentary loudness (EBU R128, 400 ms) every
    `step` seconds, and whether it stayed under -60 LUFS throughout (no game sound). ([], None) without a game
    track."""
    if game_n is None or t1 <= t0:
        return [], None
    args = [_ffmpeg_bin(), "-hide_banner", "-nostats", "-v", "verbose", "-ss", f"{max(0.0, t0):.3f}", "-t", f"{t1 - t0:.3f}",
            "-i", str(path), "-map", f"0:a:{int(game_n)}", "-vn", "-af", "ebur128=framelog=verbose", "-f", "null", "-"]
    try:
        r = _run(args, timeout=300)
    except subprocess.TimeoutExpired:
        return [], None
    series, nxt = [], 0.4
    for m in re.finditer(r"t:\s*([\d.]+)\s+.*?M:\s*(-?[\d.]+|-inf|nan)", r.stderr or ""):
        t = float(m.group(1))
        if t < 0.39 or t + 1e-6 < nxt:          # the 400 ms window is still filling: not a real reading
            continue
        try:
            v = float(m.group(2))
        except ValueError:
            v = -120.0
        series.append({"t": round(max(0.0, t0) + t, 2), "lufs": round(max(v, -120.0), 1)})
        nxt = t + step
    silent = bool(series) and all(p["lufs"] < -60 for p in series)
    return series, (silent if series else None)
