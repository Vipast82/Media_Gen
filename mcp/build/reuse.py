"""Batch-4 pipelines (v5.26) built from the server's existing engines.

dub_video     transcribe (faster-whisper) -> translate line by line with the prompt LLM, fitted to each line's time ->
              speak with VoxCPM2 (the speaker's own voice only with their consent, or a registered or described voice)
              -> lay the lines back at their times (gently sped up when longer than the original) over the
              background (the instrumental from the singer service's stem split when it is set up, else the original
              ducked under the new voice) -> captions (.srt, or burned in with add_captions).
create_podcast topic / text / documents -> outline and a two-host script with the prompt LLM -> generate_dialogue per
              segment -> intro and outro music (Stable Audio) -> one episode levelled to -16 LUFS with chapters, plus
              transcript and show notes.
image_to_svg  vtracer (MIT) with presets for logos, illustrations, pixel art, line art and single strokes; optional BiRefNet cut-out
              first; a PNG preview drawn from the SVG.
paint_image   FLUX 3 Klein repaints a masked part of a picture (inpaint) or new canvas around it (outpaint); the
              rest of the picture stays pixel for pixel."""
from __future__ import annotations

import base64
import html
import json
import logging
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from PIL import Image, ImageFilter

S = None
log = logging.getLogger("media-mcp")

# caption / transcription language codes for common target languages
LANG_CODES = {"english": "en", "spanish": "es", "french": "fr", "german": "de", "italian": "it", "portuguese": "pt",
              "dutch": "nl", "polish": "pl", "russian": "ru", "ukrainian": "uk", "turkish": "tr", "arabic": "ar",
              "hindi": "hi", "japanese": "ja", "korean": "ko", "chinese": "zh", "mandarin": "zh", "cantonese": "yue",
              "vietnamese": "vi", "thai": "th", "indonesian": "id", "swedish": "sv", "norwegian": "no", "danish": "da",
              "finnish": "fi", "greek": "el", "czech": "cs", "romanian": "ro", "hungarian": "hu", "hebrew": "he",
              "tagalog": "tl", "filipino": "tl", "malay": "ms"}
MAX_DUB_SECONDS = 900
PODCAST_WPM = 150


def _studio():
    import studio
    return studio


def _insight():
    import insight
    return insight


def _base(job: dict, jid: str) -> str:
    return f"{job['name']}_{jid[:8]}"


def _progress(jid: str, msg: str) -> None:
    S._update(jid, progress=msg[:300])


def _records(job: dict, files: dict, **extra) -> None:
    seen = set()
    for key, url in files.items():
        path = S._url_to_path(url)
        if not path or path.suffix.lower() in (".json", ".srt", ".vtt", ".txt", ".md") or path.stem in seen:
            continue
        seen.add(path.stem)
        S._sidecar(path, job, part=key, **extra)


def _child(jid: str, key: str, tool: str, **kwargs) -> str:
    """A child job made once per key (a resumed parent reuses it)."""
    prod = dict((S._get(jid) or {}).get("prod") or {})
    if not prod.get(key):
        prod[key] = S.create_child(jid, S.capture_job(tool, **kwargs))
        kids = list((S._get(jid) or {}).get("children") or [])
        S._update(jid, prod=prod, children=kids + [prod[key]])
    return prod[key]


def _run(client, jid: str, cid: str, label: str) -> dict:
    out = S.run_child(client, cid, label)
    if (S._get(jid) or {}).get("status") == "cancelled":
        raise S.JobCancelled()
    return out


def _file(job: dict, key: str) -> Optional[Path]:
    url = (job.get("files") or {}).get(key)
    return S._url_to_path(url) if url else None


def _as_upload(src: Path, name: str) -> str:
    """Copy a work file into the upload folder, so a child tool can take it as an upload: reference."""
    S.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = S.UPLOAD_DIR / name
    shutil.copyfile(src, dest)
    return f"upload:{dest.name}"


def _level_two_pass(src: Path, dest: Path, target: float, what: str) -> Optional[float]:
    """5.63.0: sound levelled to `target` LUFS in two passes, as studio.level_final does: measured first, then one
    gain for the whole programme (linear) and a true-peak limit. The one-pass loudnorm used before rides the volume
    as it goes: music into speech pumps, and its LRA target of 11 squeezes an episode. src -> dest (48 kHz WAV).
    Returns the loudness measured before, or None when it could not be measured (dest is then a plain copy)."""
    import studio
    probe = S._ffmpeg("-hide_banner", "-i", str(src), "-map", "0:a:0", "-af",
                      f"loudnorm=I={target}:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", probe.stderr or "")
    try:
        st = json.loads(m.group(0)) if m else {}
        measured = float(st["input_i"])
        if not (math.isfinite(measured) and measured > -70):
            raise ValueError("silent")
        lra = min(20.0, max(11.0, math.ceil(float(st["input_lra"]))))          # keep the mix's own dynamics
        ln = (f"loudnorm=I={target}:TP=0:LRA={lra:g}:measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
              f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:offset={st['target_offset']}:"
              f"linear=true,{studio.TP_CHAIN}")
        S._ffmpeg_ok("-y", "-i", str(src), "-af", ln, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", str(dest), what=what)
        return measured
    except Exception as exc:  # noqa: BLE001
        log.warning("%s: two-pass levelling skipped (%s); the sound is kept as mixed", what, exc)
        S._ffmpeg_ok("-y", "-i", str(src), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", str(dest), what=what)
        return None


def _ready_take(raw: Path, dest: Path) -> Path:
    """5.63.0: a dubbed line ready to place: silence cut off both ends (0.05 s kept before the first sound) and
    brought to the level every voice line gets (producer.level_filter), as producer.take_line does for the other
    pipelines. The raw master was used before: its leading and trailing silence counted as the line's length, so
    lines were sped up or started late without need, and each line was as loud as the voice engine made it.
    On any problem the raw take is used."""
    try:
        import producer
        span = S._sound_span(raw, -50.0, 0.05, 0.12)
        cut = f"atrim=start={span[0]:.3f}:end={span[1]:.3f},asetpts=PTS-STARTPTS," if span else ""
        trimmed = dest.with_name(dest.stem + "_trim.flac")
        S._ffmpeg_ok("-y", "-i", str(raw), "-af", cut + "afade=t=in:d=0.01,aresample=48000,"
                     "aformat=sample_fmts=s32:channel_layouts=mono", "-c:a", "flac", str(trimmed), what="trimming a dubbed line")
        lufs, tp = producer._lufs_peak(trimmed)
        mean = mpk = None
        if lufs is None:
            mean, mpk = producer._mean_peak_db(trimmed)
        flt, _gain, _how = producer.level_filter(lufs, tp, mean, mpk)
        if flt:
            S._ffmpeg_ok("-y", "-i", str(trimmed), "-af", flt, "-c:a", "flac", str(dest), what="levelling a dubbed line")
            trimmed.unlink(missing_ok=True)
        else:
            trimmed.replace(dest)
        return dest
    except Exception as exc:  # noqa: BLE001
        log.warning("dubbed line %s used as rendered (%s)", raw, exc)
        return raw


def _dur(path) -> float:
    return float(S._probe(path).get("duration") or 0)


def _srt_time(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(int(t * 1000), 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _write_srt(path: Path, cues: list[tuple[float, float, str]]) -> Path:
    path.write_text("".join(f"{i}\n{_srt_time(a)} --> {_srt_time(b)}\n{t}\n\n" for i, (a, b, t) in enumerate(cues, 1)),
                    encoding="utf-8")
    return path


# ================================================================== dub_video
DUB_SYSTEM = """You translate the spoken lines of a video for a voice-over dub into {lang}.
Rules:
- Translate each numbered line on its own; keep its meaning, tone, names, numbers and who is addressed.
- The new line must be speakable in the same time as the original ("seconds"): use natural, spoken {lang},
  shorten or simplify wording when a literal translation would run long. Aim for "max_syllables" or fewer by
  dropping filler and picking shorter words. Every fact stays (who, what, where, numbers, names): go over the
  target sooner than drop one. Never add content.
- Keep a line that is already in {lang} as it is (fix nothing).
- Write numbers and units the way a speaker would say them. No stage directions, no brackets, no notes.
Answer with JSON only: {{"lines": [{{"n": 1, "text": "..."}}, ...]}} with one entry for every input line, same n."""


SYLLABLES_PER_SECOND = 6.5   # a target, not a limit: 5.63.1's 5.6 as a hard limit made "Welcome to the workshop" "Bienvenidos"
SHORTEN_FLOOR = 0.75         # a line said again in fewer words keeps at least this share of its syllables
OWN_SLOT_STRETCH = 1.0       # 5.63.4: a dubbed line gets the speaker's own time for it (was 1.15 times it) ...
OWN_SLOT_EXTRA = 0.2         # ... plus this many seconds into the pause after it (was 0.25)
DUB_MAX_TEMPO = 1.25         # speech at a normal pace: faster than this sounds rushed
DUB_SLOW_TEMPO = 1.5         # ... but a slow take may be sped up this far, up to a normal pace and no further


def tempo_cap(text: str, seconds: float) -> float:
    """5.63.4: how far one spoken line may be sped up. The cloned voice copies the speaker's pace, and a slow speaker
    gives slow takes: live, "Bienvenidos al taller" took 2.1 s (under 4 syllables a second), and at the fixed limit of
    1.25 it still ended 0.4 s after her "Welcome to the workshop" and pushed the next line 0.3 s late. A take slower
    than a normal pace (SYLLABLES_PER_SECOND) may be brought up to that pace, at most DUB_SLOW_TEMPO; a take at a
    normal pace keeps the old limit."""
    rate = syllables(text) / max(float(seconds), 0.05)
    return round(max(DUB_MAX_TEMPO, min(DUB_SLOW_TEMPO, SYLLABLES_PER_SECOND / max(rate, 0.1))), 3)


def syllables(text: str) -> int:
    """A rough count that is good enough to compare two lines in one language: groups of vowels in scripts that
    write them, characters in scripts that do not (Chinese, Japanese, Korean)."""
    t = str(text or "").lower()
    cjk = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", t))
    groups = len(re.findall(r"[aeiouyáàâäãåéèêëíìîïóòôöõúùûüýœæøıəаеёиоуыэюяіїєαεηιουω]+", t))
    return max(1, cjk + groups)


def _budget(seconds: float) -> int:
    return max(3, int(round(float(seconds) * SYLLABLES_PER_SECOND)))


def shorten_lines(items: list[dict], lang: str) -> dict:
    """5.63.1: dubbed lines that came out longer than the speaker's own time, said again more briefly.
    items: [{"n", "text" (the dub), "original", "max_syllables"}]. -> {n: shorter text}; a line the model did not
    shorten is left out."""
    if not items:
        return {}
    system = (f"These {lang} voice-over lines are too long for the time the speaker has. Rewrite each one in natural, "
              f"spoken {lang}, aiming for its \"max_syllables\". Every fact of \"original\" stays (who, what, where, "
              "numbers, names): cut filler and use shorter words, and stay over the target sooner than drop a fact. "
              "Never add content. No notes, no brackets.\n"
              'Answer with JSON only: {"lines": [{"n": 1, "text": "..."}, ...]} with one entry per input line, same n.')
    try:
        data = S._llm_json(system, json.dumps({"lines": items}, ensure_ascii=False),
                           max_tokens=300 + 90 * len(items), temperature=0.2)
    except Exception as exc:  # noqa: BLE001
        log.warning("dub: the long lines were not shortened: %s", exc)
        return {}
    out = {}
    for x in (data or {}).get("lines") or []:
        try:
            n, t = int(x.get("n")), str(x.get("text") or "").strip()
        except Exception:  # noqa: BLE001
            continue
        src = next((i for i in items if i["n"] == n), None)
        if src and t and syllables(t) < syllables(src["text"]):
            out[n] = t
    return out


def speech_onsets(audio: Path, lines: list[dict]) -> list[float]:
    """5.63.1: where each line is really first heard. The transcript's start of a line can lie well before the
    voice (live: 0.34 s for a line first heard at 0.7 s), and the dubbed line then began before the mouth opened.
    Looks at the loudness in 20 ms steps from the transcript's start to at most 0.8 s later (never past the line's
    middle); the transcript's own time when nothing clear is found."""
    import numpy as np
    try:
        import subprocess
        raw = subprocess.run([S.FFMPEG, "-hide_banner", "-nostdin", "-v", "error", "-i", str(audio), "-ac", "1",
                              "-ar", "16000", "-f", "f32le", "-"], capture_output=True, timeout=600).stdout
        x = np.frombuffer(raw, np.float32)
    except Exception as exc:  # noqa: BLE001
        log.info("dub: onsets not measured: %s", exc)
        return [float(l["start"]) for l in lines]
    hop = 320
    n = len(x) // hop
    if n < 5:
        return [float(l["start"]) for l in lines]
    env = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    out = []
    for l in lines:
        a, b = float(l["start"]), float(l["end"])
        i0, i1 = int(a * 50), min(n, int(b * 50))
        if i1 - i0 < 5:
            out.append(a)
            continue
        level = float(np.percentile(env[i0:i1], 90))
        last = min(i1, int(min(a + 0.8, (a + b) / 2) * 50))
        hit = next((i for i in range(i0, last) if env[i] > 0.2 * level and env[min(i + 1, n - 1)] > 0.2 * level), None)
        out.append(round(hit / 50, 3) if hit is not None and level > 1e-4 else a)
    return out


def speech_ends(audio: Path, lines: list[dict]) -> list[float]:
    """5.63.3: where each line is last heard. The transcript ends lines early too (live: 1.68 s for a line heard until
    1.9, 5.12 for one heard until 5.3), which took a fifth off the time a dubbed line was given. Looks from the
    transcript's end to at most 0.6 s later, never past the next line's start; the transcript's time when the voice
    does not carry on."""
    import numpy as np
    try:
        import subprocess
        raw = subprocess.run([S.FFMPEG, "-hide_banner", "-nostdin", "-v", "error", "-i", str(audio), "-ac", "1",
                              "-ar", "16000", "-f", "f32le", "-"], capture_output=True, timeout=600).stdout
        x = np.frombuffer(raw, np.float32)
    except Exception as exc:  # noqa: BLE001
        log.info("dub: line ends not measured: %s", exc)
        return [float(l["end"]) for l in lines]
    hop = 320
    n = len(x) // hop
    if n < 5:
        return [float(l["end"]) for l in lines]
    env = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    out = []
    for k, l in enumerate(lines):
        a, b = float(l["start"]), float(l["end"])
        i0, i1 = int(a * 50), min(n, int(b * 50))
        if i1 - i0 < 5:
            out.append(b)
            continue
        level = float(np.percentile(env[i0:i1], 90))
        stop = min(n, int(min(b + 0.6, (lines[k + 1]["start"] - 0.05) if k + 1 < len(lines) else b + 0.6) * 50))
        end = i1
        quiet = 0
        for i in range(i1, stop):                       # carry on while the voice does (a gap of 0.1 s ends it)
            if env[i] > 0.2 * level:
                end, quiet = i + 1, 0
            else:
                quiet += 1
                if quiet >= 5:
                    break
        out.append(round(end / 50, 3) if level > 1e-4 else b)
    return out


def tighten_take(take: Path, dest: Path) -> Optional[Path]:
    """5.63.3: a spoken line with its inner pauses shortened to 0.12 s. The voice engine pauses between phrases (live:
    2.0 s of speech in a 3.15 s line), and those pauses, not the words, made dubbed lines overrun. Used only for a
    line that does not fit its time. None when nothing was gained (under 0.1 s) or on any problem."""
    try:
        S._ffmpeg_ok("-y", "-i", str(take), "-af",
                     "silenceremove=stop_periods=-1:stop_duration=0.2:stop_threshold=-40dB:stop_silence=0.12",
                     "-c:a", "flac", str(dest), what="tightening a dubbed line")
        if dest.is_file() and 0.3 < _dur(dest) < _dur(take) - 0.1:
            return dest
        dest.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        log.info("dub: a line's pauses were not tightened: %s", exc)
    return None


def _utterances(words: list[dict], max_secs: float = 12.0) -> list[dict]:
    """Words -> spoken lines: sentence-sized segments, merged while the pause between them is short."""
    segs = _insight()._segments(words, max_words=22, gap=0.7)
    out = []
    for s in segs:
        if out and s["start"] - out[-1]["end"] < 0.3 and s["end"] - out[-1]["start"] <= max_secs \
                and not re.search(r"[.!?]$", out[-1]["text"]):
            out[-1]["end"] = s["end"]
            out[-1]["text"] += " " + s["text"]
        else:
            out.append(dict(s))
    return [u for u in out if u["text"].strip()]


def translate_lines(lines: list[dict], lang: str) -> list[str]:
    out: list[str] = []
    for i in range(0, len(lines), 30):
        part = lines[i:i + 30]
        payload = [{"n": k + 1, "seconds": round(l["end"] - l["start"], 1), "max_syllables": _budget(l["end"] - l["start"]),
                    "text": l["text"]} for k, l in enumerate(part)]
        data = None
        for attempt in range(2):
            try:
                data = S._llm_json(DUB_SYSTEM.format(lang=lang), json.dumps({"lines": payload}, ensure_ascii=False),
                                   max_tokens=400 + 90 * len(part), temperature=0.2)
                got = {int(x.get("n")): str(x.get("text") or "").strip() for x in data.get("lines") or []}
                if all(got.get(k + 1) for k in range(len(part))):
                    out += [got[k + 1] for k in range(len(part))]
                    break
            except Exception as exc:  # noqa: BLE001
                log.warning("dub translation chunk %d attempt %d failed: %s", i, attempt + 1, exc)
            if attempt == 1:
                raise RuntimeError(f"the prompt LLM did not translate lines {i + 1}-{i + len(part)}")
    return out


def _voice_reference(src_audio: Path, lines: list[dict], work: Path) -> tuple[Path, str]:
    """Up to ~15 s of the speaker's clearest (longest) lines, joined: the reference VoxCPM2 clones."""
    # 5.63.2: by the transcript's own times ("said_from"). 5.63.1 moved each line's start to where the voice is first
    # heard, which made a 1.3 s line 1.0 s long: too short to count here, and a clip with 4.3 s of speech was refused
    # as having "under 3 s"
    def span(l):
        return float(l.get("said_from", l["start"])), float(l["end"])
    picks, total = [], 0.0
    for l in sorted(lines, key=lambda x: span(x)[1] - span(x)[0], reverse=True):
        d = span(l)[1] - span(l)[0]
        if d < 1.2:
            continue
        picks.append(l)
        total += d
        if total >= 15:
            break
    if total < 3:
        raise RuntimeError("the video has too little clear speech (under 3 s) to copy the speaker's voice; pass a "
                           "registered voice or a voice description instead")
    picks.sort(key=lambda x: x["start"])
    parts = []
    for i, l in enumerate(picks):
        p = work / f"ref{i}.wav"
        a0, a1 = span(l)
        S._ffmpeg_ok("-ss", f"{max(0, a0 - 0.05):.3f}", "-i", str(src_audio), "-t",
                     f"{a1 - a0 + 0.1:.3f}", "-ac", "1", "-ar", "48000", str(p), what="voice reference")
        parts.append(p)
    lst = work / "ref.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    ref = work / "voice_ref.wav"
    S._ffmpeg_ok("-f", "concat", "-safe", "0", "-i", str(lst), "-ac", "1", "-ar", "48000", str(ref), what="voice reference")
    return ref, " ".join(l["text"] for l in picks)


def own_room(slot: dict) -> float:
    """How long a dubbed line may be: the speaker's own time for it, a little stretched, plus a little of the pause."""
    return (float(slot["end"]) - float(slot["start"])) * OWN_SLOT_STRETCH + OWN_SLOT_EXTRA


def place_lines(slots: list[dict], durs: list[float], total: float, max_tempo: float = DUB_MAX_TEMPO,
                caps: Optional[list] = None) -> list[dict]:
    """Where each dubbed line goes: at its original start, sped up (up to max_tempo) when it is longer than its room;
    a line that still runs over pushes the next one back (never overlapping).
    5.63.1: the room is the speaker's own time for the line (own_room), not everything up to the next line. Live, a
    4.3 s line stood in for 2.9 s of speech at the end of a clip: it had the clip's last 4.5 s as its room, was not
    sped up, and went on 1.2 s after the speaker's mouth had closed. "over": seconds it still runs past its room."""
    out, cursor = [], 0.0
    for i, (s, d) in enumerate(zip(slots, durs)):
        start = max(s["start"], cursor)
        gap = (slots[i + 1]["start"] if i + 1 < len(slots) else total) - start - 0.08
        room = min(gap, own_room(s)) if gap > 0 else own_room(s)
        tempo = 1.0
        if d > room > 0:
            tempo = min(float(caps[i]) if caps else max_tempo, d / room)       # caps: each line's own limit (tempo_cap)
        length = d / tempo
        out.append({"start": round(start, 3), "tempo": round(tempo, 3), "length": round(length, 3),
                    "over": round(max(0.0, length - room), 3)})
        cursor = start + length + 0.08
    return out


def run_dub(client, jid: str) -> None:
    st = _studio()
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    src = Path(p["inputs"]["video"])
    work = st._work(jid)
    info = S._probe(src)
    total = float(info.get("duration") or 0)
    audio = work / "audio.wav"
    S._ffmpeg_ok("-i", str(src), "-vn", "-ac", "2", "-ar", "48000", str(audio), what="the video's sound")
    # 1. what is said, and when
    _progress(jid, "step 1 of 5: listening (faster-whisper)")
    cached = (S._get(jid) or {}).get("dub_lines")
    if cached:
        lines = cached
    else:
        words = st.transcribe_words(str(src), work, p.get("source_language") or "auto",
                                    progress=lambda m: _progress(jid, "step 1 of 5: " + m))
        lines = _utterances(words)
        if not lines:
            raise RuntimeError("no speech was found in the video")
        _progress(jid, f"step 2 of 5: translating {len(lines)} lines into {p['language']} (prompt LLM)")
        for l, on in zip(lines, speech_onsets(audio, lines)):      # 5.63.1: where the voice is first heard
            if l["end"] - on > 0.3 and on > l["start"]:
                l["said_from"], l["start"] = l["start"], on        # 5.63.2: the transcript's time is kept
        for l, off in zip(lines, speech_ends(audio, lines)):       # 5.63.3: ... and where it is last heard
            if off > l["end"]:
                l["said_to"], l["end"] = l["end"], off
        for l, t in zip(lines, translate_lines(lines, p["language"])):
            l["dub"] = t
        S._update(jid, dub_lines=lines)
    # 2. background: the instrumental when the singer service can split the sound, else the original ducked
    bg_mode = p["background"]
    bg = None
    if bg_mode in ("auto", "music") and S.SINGER_URL and total >= 5:
        _progress(jid, "step 3 of 5: separating the voice from the music and sound (Mel-Band RoFormer)")
        try:
            cid = _child(jid, "stems", "separate_stems", song=_as_upload(audio, f"{jid}_dubsrc.wav"),
                         library=job["library"], name=job["name"] + "_stems")
            sj = _run(client, jid, cid, "the stem split")
            bg = _file(sj, "instrumental_flac")
            vocals = _file(sj, "vocals_dry_flac") or _file(sj, "vocals_flac")
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            if bg_mode == "music":
                raise
            log.warning("job %s: stem split failed, ducking instead: %s", jid, exc)
            bg, vocals = None, None
    else:
        vocals = None
    # 3. the voice
    voice = p["voice"]
    cast = {"style": p.get("style")} if p.get("style") else {}
    if voice["mode"] == "original":
        ref, ref_text = _voice_reference(vocals or audio, lines, work)
        cast.update(voice=_as_upload(ref, f"{jid}_dubvoice.wav"), reference_text=ref_text)
    elif voice["mode"] == "voice":
        cast["voice"] = voice["value"]
    else:
        cast["description"] = voice["value"]
    # 4. speak every line (scenes of up to 60 lines)
    durs, takes = [], []
    chunks = [lines[i:i + 60] for i in range(0, len(lines), 60)]
    for ci, chunk in enumerate(chunks):
        _progress(jid, f"step 4 of 5: speaking {len(lines)} lines in {p['language']} (VoxCPM2)"
                       + (f", part {ci + 1} of {len(chunks)}" if len(chunks) > 1 else ""))
        script = "\n".join(f"Voice: {l['dub']}" for l in chunk)
        cid = _child(jid, f"speech{ci}", "generate_dialogue", script=script, cast={"Voice": cast},
                     library=job["library"], pause_seconds=0.2, seed=p["seed"], name=f"{job['name']}_lines{ci + 1}")
        dj = _run(client, jid, cid, "the dubbed lines")
        for k in range(len(chunk)):
            f = _file(dj, "flac" if len(chunk) == 1 else f"line{k + 1:02d}_flac")
            if not f or not f.is_file():
                raise RuntimeError(f"line {ci * 60 + k + 1} was not spoken")
            f = _ready_take(f, work / f"dub{ci * 60 + k + 1:03d}.flac")      # 5.63.0: trimmed and levelled
            takes.append(f)
            durs.append(_dur(f))
    # 5.63.3: a line that does not fit first loses its inner pauses (tighten_take); the words are untouched
    tightened = 0
    for i, (l, d) in enumerate(zip(lines, durs)):
        if d > own_room(l):
            t = tighten_take(takes[i], work / f"dub{i + 1:03d}_tight.flac")
            if t:
                takes[i], durs[i] = t, _dur(t)
                tightened += 1
    # 5.63.1: lines much longer than the speaker's own time are said again in fewer words (once)
    # (a line a quarter longer than the speaker took: speeding it up alone would still end after the mouth closes)
    shortened = 0
    long_ = [i for i, (l, d) in enumerate(zip(lines, durs)) if d > own_room(l) * tempo_cap(l["dub"], d) + 0.1]
    if long_ and not (S._get(jid) or {}).get("dub_shortened"):
        _progress(jid, f"step 4 of 5: {len(long_)} line(s) run longer than the speaker did: saying them more briefly")
        items = [{"n": k + 1, "text": lines[i]["dub"], "original": lines[i]["text"],
                  # 5.63.3: never under three quarters of the line (5.63.1 asked for as little as fitted, and got
                  # "We fix an old chair" for "Today we fix a chair that has outlived three owners")
                  "max_syllables": max(3, int(syllables(lines[i]["dub"]) * SHORTEN_FLOOR),
                                       int(syllables(lines[i]["dub"]) * own_room(lines[i])
                                           * tempo_cap(lines[i]["dub"], durs[i]) / durs[i]))}
                 for k, i in enumerate(long_)]
        short = shorten_lines(items, p["language"])
        redo = [(i, short[k + 1]) for k, i in enumerate(long_) if short.get(k + 1)]
        if redo:
            try:
                script = "\n".join(f"Voice: {t}" for _, t in redo)
                cid = _child(jid, "speech_short", "generate_dialogue", script=script, cast={"Voice": cast},
                             library=job["library"], pause_seconds=0.2, seed=p["seed"], name=f"{job['name']}_lines_short")
                dj = _run(client, jid, cid, "the shortened lines")
                for k, (i, t) in enumerate(redo):
                    f = _file(dj, "flac" if len(redo) == 1 else f"line{k + 1:02d}_flac")
                    if f and f.is_file():
                        f = _ready_take(f, work / f"dub{i + 1:03d}_short.flac")
                        f = tighten_take(f, work / f"dub{i + 1:03d}_short_tight.flac") or f
                        if _dur(f) < durs[i] - 0.05:                 # only a take that really is shorter
                            takes[i], durs[i] = f, _dur(f)
                            lines[i]["dub_long"], lines[i]["dub"] = lines[i]["dub"], t
                            shortened += 1
            except S.JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: the shortened lines were not spoken: %s", jid, exc)
        S._update(jid, dub_lines=lines, dub_shortened=True)
    # 5. lay the lines back at their times, over the background
    _progress(jid, "step 5 of 5: mixing the new voice over the background")
    places = place_lines(lines, durs, total, caps=[tempo_cap(l["dub"], d) for l, d in zip(lines, durs)])
    voice_track = work / "voice.wav"
    inputs, chains, labels = [], [], []
    for i, (f, pl) in enumerate(zip(takes, places)):
        inputs += ["-i", str(f)]
        tempo = f",atempo={pl['tempo']:.3f}" if pl["tempo"] > 1.001 else ""
        chains.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo{tempo},adelay={int(pl['start'] * 1000)}:all=1[v{i}]")
        labels.append(f"[v{i}]")
    fc = ";".join(chains) + f";{''.join(labels)}amix=inputs={len(labels)}:normalize=0:dropout_transition=0," \
                            f"apad,atrim=0:{total:.3f}[out]"
    S._ffmpeg_ok(*inputs, "-filter_complex", fc, "-map", "[out]", "-ac", "2", "-ar", "48000", str(voice_track),
                 what="placing the dubbed lines")
    if bg is not None:
        bed, how = str(bg), "the original music and sound under the new voice (voice removed with Mel-Band RoFormer)"
        bed_filter = "volume=1.0"
    elif bg_mode == "none":
        bed, how, bed_filter = None, "no background (voice only)", None
    else:
        spans = [(pl["start"] - 0.15, pl["start"] + pl["length"] + 0.25) for pl in places]
        spans += [(l["start"] - 0.1, l["end"] + 0.15) for l in lines]
        cond = "+".join(f"between(t,{a:.2f},{b:.2f})" for a, b in spans) or "0"
        bed, how = str(audio), "the original sound, turned down to 12% wherever anyone speaks"
        bed_filter = f"volume='if({cond},0.12,1)':eval=frame"
    mixed = work / "mix.wav"
    if bed:
        S._ffmpeg_ok("-i", bed, "-i", str(voice_track), "-filter_complex",
                     f"[0:a]aresample=48000,aformat=channel_layouts=stereo,{bed_filter}[b];[b][1:a]amix=inputs=2:"
                     f"normalize=0:duration=longest,alimiter=limit=0.95,atrim=0:{total:.3f}[out]",
                     "-map", "[out]", str(mixed), what="the dub mix")
    else:
        shutil.copyfile(voice_track, mixed)
    # 5.63.0: the mix is levelled in two passes to the original's own loudness (it only had a 0.95 limiter, so the dub
    # came out as loud as the voice engine's takes happened to be)
    try:
        import studio
        target = studio._integrated(audio)
        target = max(-24.0, min(-9.0, target)) if target is not None else -16.0
        levelled = work / "mix_lev.wav"
        if _level_two_pass(mixed, levelled, target, "the dub mix") is not None:
            mixed = levelled
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: the dub mix was not levelled: %s", jid, exc)
    folder = S._dest(job["library"], "video")
    base = _base(job, jid)
    dest = folder / f"{base}.mp4"
    lip_note = None
    lip_fail = None
    if p.get("lip_sync"):
        try:
            lip_note = _lip_resync(client, jid, job, src, voice_track, mixed, total, dest, work)
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001   the dub itself is finished: deliver it without the re-sync
            lip_note = None
            lip_fail = f"The lip re-sync failed ({str(exc)[:160]}), so the original picture is used with the new sound."
    if not lip_note:
        S._ffmpeg_ok("-i", str(src), "-i", str(mixed), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                     "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(dest), what="the dubbed video")
    srt = _write_srt(folder / f"{base}.srt", [(pl["start"], pl["start"] + pl["length"], l["dub"]) for l, pl in zip(lines, places)])
    src_srt = _write_srt(folder / f"{base}_original.srt", [(l["start"], l["end"], l["text"]) for l in lines])
    vo = folder / f"{base}_voice.flac"
    S._ffmpeg_ok("-i", str(voice_track), str(vo), what="voice track")
    files = {"mp4": S._url(dest), "srt": S._url(srt), "original_srt": S._url(src_srt), "voice_flac": S._url(vo)}
    sped = sum(1 for pl in places if pl["tempo"] > 1.01)
    over = [pl["over"] for pl in places if pl.get("over", 0) > 0.3]
    late = sum(1 for l, pl in zip(lines, places) if pl["start"] > l["start"] + 0.5)
    notes = [f"{len(lines)} lines dubbed into {p['language']} with VoxCPM2 ("
             + {"original": "the speaker's own voice, cloned from the video", "voice": f"voice '{voice['value']}'",
                "description": "a designed voice"}[voice["mode"]] + f"); background: {how}",
             (f"timing: {sped} line(s) sped up to fit (the most: {max(pl['tempo'] for pl in places):.2f} times; "
              f"slow takes go up to a normal speaking pace), {late} started more than 0.5 s later than the original"
              if (sped or late) else "timing: every line fits the speaker's own time")
             + (f"; {tightened} line(s) had their pauses shortened to fit" if tightened else "")
             + (f"; {shortened} line(s) said in fewer words to fit (the fuller wording is in the job's dub_lines)"
                if shortened else "")
             + (f"; {len(over)} line(s) still run past the moment the speaker stops (by up to {max(over):.1f} s): "
                "the mouth is closed while the voice goes on, which lip_sync=true fixes" if over else ""),
             lip_note or lip_fail or "The lips are not re-synced (lip_sync=true does that); the translation is in srt (the "
                         "original transcript in original_srt)."]
    if p.get("from_uncaptioned"):
        notes.append("dubbed from the video's clean copy (the original had its captions burned in); captioned_mp4 has "
                     f"the {p['language']} captions burned in the same way")
    if p["captions"] == "burn":
        _progress(jid, "burning in the captions")
        try:
            cid = _child(jid, "captions", "add_captions", video=S._url(dest), library=job["library"], style="clean",
                         lyrics="\n".join(l["dub"] for l in lines), language=LANG_CODES.get(p["language"].lower(), "auto"),
                         name=job["name"] + "_captioned")
            cj = _run(client, jid, cid, "the captions")
            cap = _file(cj, "mp4")
            if cap:
                files["captioned_mp4"] = S._url(cap)
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            notes.append(f"burning in the captions failed ({str(exc)[:120]}); the .srt is there")
    _records(job, files)
    st._done(jid, job, files, dest, notes=notes, dub=[{"start": l["start"], "text": l["text"], "dub": l["dub"]} for l in lines])
    shutil.rmtree(work, ignore_errors=True)

def _uncaptioned_copy(local: str) -> Optional[str]:
    """The clean copy of a video this server burned captions into (its job's uncaptioned_mp4), or None."""
    try:
        target = Path(local).resolve()
        with S._lock:
            jobs = [dict(j) for j in S._jobs.values() if j.get("status") == "done"]
        for j in jobs:
            files = j.get("files") or {}
            if not files.get("uncaptioned_mp4") or not files.get("mp4"):
                continue
            main = S._url_to_path(files["mp4"])
            if not main or Path(main).resolve() != target:
                continue
            clean = S._url_to_path(files["uncaptioned_mp4"])
            if clean and Path(clean).is_file():
                a = S._probe(str(target)).get("duration") or 0
                b = S._probe(str(clean)).get("duration") or 0
                if a and abs(a - b) <= 0.5:
                    return str(clean)
    except Exception:  # noqa: BLE001        best effort: the captioned copy still dubs
        pass
    return None


def _lip_resync(client, jid: str, job: dict, src: Path, voice_track: Path, mixed: Path, total: float, dest: Path,
                work: Path) -> str:
    """dub_video lip_sync=true (5.45.0): InfiniteTalk renders the video again in 81-frame windows, each keyed to the
    source frame where it starts, with the mouth driven by the clean new voice track; the soundtrack is the dub mix.
    InfiniteTalk renders at 480p; sources of 720p and more are brought back up with upscale_video (up to 600 s)."""
    info = S._probe(src)
    w, h = int(info.get("width") or 16), int(info.get("height") or 9)
    import math
    sizes = S.engines26.IT_SIZES if getattr(S, "engines26", None) else {"480p": (832, 480), "480p_vertical": (480, 832),
                                                                         "square": (624, 624)}
    res = min(sizes, key=lambda k: abs(math.log((w / h) / (sizes[k][0] / sizes[k][1]))))   # nearest shape: least crop
    keep = S.STATE_DIR / "work" / f"{jid}_lips"          # outlives this run's work folder, for a resumed job
    keep.mkdir(parents=True, exist_ok=True)
    drive, sound, key = keep / "voice.wav", keep / "mix.wav", keep / "first.png"
    shutil.copyfile(voice_track, drive)
    shutil.copyfile(mixed, sound)
    S._ffmpeg_ok("-i", str(src), "-frames:v", "1", str(key), what="the first frame")
    prod = dict((S._get(jid) or {}).get("prod") or {})
    if not prod.get("lips"):
        params = {"prompt": "the person speaks naturally to the camera, clear mouth movement, natural expression, "
                            "steady framing", "duration": round(min(total, float(S.IT_MAX_SECONDS)), 2),
                  "audio_start": 0.0, "resolution": res, "seed": int(job["params"].get("seed") or 0),
                  "clean_drive": True,
                  "inputs": {"image": str(key), "audio": str(drive), "video": str(src), "soundtrack": str(sound)}}
        prod["lips"] = S.create_child(jid, {"tool": "dub_video", "workflow": "it_long", "kind": "video",
                                            "library": job["library"], "name": f"{job['name']}_lips",
                                            "model_label": "InfiniteTalk (Wan 2.1 14B, 480p)", "params": params})
        kids = list((S._get(jid) or {}).get("children") or [])
        S._update(jid, prod=prod, children=kids + [prod["lips"]])
    _progress(jid, "re-syncing the lips to the new voice (InfiniteTalk)")
    lj = _run(client, jid, prod["lips"], "the lip re-sync")
    lips = _file(lj, "mp4")
    if not lips or not lips.is_file():
        raise RuntimeError("the lip re-sync left no video")
    note = f"lips re-synced to the new voice with InfiniteTalk ({res}, keyed to the source frames)"
    if h >= 720 and total <= getattr(sys.modules.get("gameassets"), "UPSCALE_VIDEO_MAX_SECONDS", 120):
        try:
            cid = _child(jid, "lips_up", "upscale_video", video=S._url(lips), library=job["library"], scale=2,
                         name=job["name"] + "_lips_hd")
            uj = _run(client, jid, cid, "bringing the re-synced video back up to size")
            up = _file(uj, "mp4")
            if up and up.is_file():
                lips = up
                note += ", then upscaled 2x"
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            note += f" (the upscale failed: {str(exc)[:100]}; the 480p version is used)"
    shutil.copyfile(lips, dest)
    shutil.rmtree(keep, ignore_errors=True)
    return note + ". The translation is in srt (the original transcript in original_srt)."


# ================================================================== create_podcast
OUTLINE_SYSTEM = """You plan an audio podcast episode with two hosts, {a} and {b}.
Tone: {tone}. Language of the episode: {lang}. Length: about {minutes} minutes ({words} spoken words in all).
Base it ONLY on the source material when there is any (do not invent facts, figures or quotes beyond it); with only a
topic, keep to well-known, uncontroversial facts and say so when something is uncertain.
Answer with JSON only: {{"title": "...", "summary": "two sentences for show notes",
"segments": [{{"title": "...", "points": ["what this part covers", ...]}}, ...]}} with exactly {n} segments; the first
opens the show and introduces the topic, the last wraps up."""

SCRIPT_SYSTEM = """You write one segment of a two-host podcast as natural spoken dialogue between {a} and {b}.
Tone: {tone}. Language: {lang}. About {words} words for this segment.
- Real conversation: short turns, reactions, questions, the occasional light joke; each host has a point of view. No
  monologues over about 80 words. Both hosts speak in every segment.
- Spoken style: no lists, headings, URLs or symbols; write numbers as words a person would say.
- Only facts from the source material (or common knowledge when there is none). Never invent quotes or statistics.
- {position}
- A turn may start with a short delivery note in brackets, e.g. "(laughing) No way." Use it rarely.
Answer with JSON only: {{"turns": [{{"speaker": "{a}" or "{b}", "text": "..."}}, ...]}}"""


def read_document(path: Path, limit: int = 60000) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        text = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages[:200])
    elif ext == ".docx":
        import docx
        d = docx.Document(str(path))
        text = "\n".join(p.text for p in d.paragraphs)
    elif ext in (".html", ".htm"):
        raw = path.read_text(errors="replace")
        raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
        text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    else:
        text = path.read_text(errors="replace")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:limit]


def run_podcast(client, jid: str) -> None:
    st = _studio()
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    a, b = p["hosts"]
    work = st._work(jid)
    plan = (S._get(jid) or {}).get("podcast_plan")
    if not plan:
        source = p.get("text") or ""
        for d in (p.get("inputs") or {}).get("documents") or []:
            source += f"\n\n--- {Path(d).name} ---\n" + read_document(Path(d))
        source = source.strip()
        cut = len(source) > 24000
        source = source[:24000]
        minutes = float(p["minutes"])
        words = int(minutes * PODCAST_WPM)
        n = max(2, min(8, round(minutes / 2.5)))
        _progress(jid, "step 1 of 4: planning the episode (prompt LLM)")
        ask = (f"Topic: {p.get('topic') or '(from the source)'}\n" + (f"\nSOURCE MATERIAL:\n{source}" if source else ""))
        outline = S._llm_json(OUTLINE_SYSTEM.format(a=a, b=b, tone=p["tone"], lang=p["language"], minutes=minutes,
                                                    words=words, n=n), ask, max_tokens=1500, temperature=0.5)
        segs = [s for s in outline.get("segments") or [] if s.get("title")][:8]
        if len(segs) < 2:
            raise RuntimeError("the prompt LLM did not plan the episode")
        per = max(80, words // len(segs))
        scripts = []
        for i, sgm in enumerate(segs):
            _progress(jid, f"step 2 of 4: writing segment {i + 1} of {len(segs)}: {sgm['title'][:60]}")
            pos = ("This is the opening: greet the listener, introduce yourselves by name and the episode's topic."
                   if i == 0 else "This is the last segment: sum up the key points and say goodbye."
                   if i == len(segs) - 1 else "This is a middle segment: carry on naturally, no greetings.")
            ask = (f"Episode: {outline.get('title')}\nThis segment: {sgm['title']}\nCover: {'; '.join(map(str, sgm.get('points') or []))}"
                   + (f"\n\nSOURCE MATERIAL:\n{source}" if source else ""))
            data = S._llm_json(SCRIPT_SYSTEM.format(a=a, b=b, tone=p["tone"], lang=p["language"], words=per, position=pos),
                               ask, max_tokens=min(6000, 300 + per * 3), temperature=0.7)
            turns = [{"speaker": a if str(t.get("speaker", "")).strip().lower() == a.lower() else b,
                      "text": re.sub(r"\s+", " ", str(t.get("text") or "")).strip()}
                     for t in data.get("turns") or [] if str(t.get("text") or "").strip()]
            if not turns:
                raise RuntimeError(f"the prompt LLM wrote no lines for segment {i + 1}")
            scripts.append(turns)
        plan = {"title": outline.get("title") or p.get("title") or "Episode", "summary": outline.get("summary") or "",
                "segments": [{"title": s["title"], "turns": t} for s, t in zip(segs, scripts)], "cut": cut}
        S._update(jid, podcast_plan=plan)
    # voices
    cast = {}
    for host, spec in zip((a, b), p["voices"]):
        cast[host] = spec
    # speak each segment (generate_dialogue holds 60 lines)
    pieces = []
    for i, sgm in enumerate(plan["segments"]):
        turns = sgm["turns"]
        for k in range(0, len(turns), 60):
            part = turns[k:k + 60]
            _progress(jid, f"step 3 of 4: voicing segment {i + 1} of {len(plan['segments'])} (VoxCPM2)")
            script = "\n".join(f"{t['speaker']}: {t['text']}" for t in part)
            cid = _child(jid, f"seg{i}_{k}", "generate_dialogue", script=script, cast=cast, library=job["library"],
                         pause_seconds=0.3, seed=p["seed"] + i, name=f"{job['name']}_part{i + 1}")
            dj = _run(client, jid, cid, f"segment {i + 1}")
            f = _file(dj, "scene_flac") or _file(dj, "flac")
            if not f:
                raise RuntimeError(f"segment {i + 1} was not voiced")
            pieces.append((i, f, [dict(t, seconds=x.get("seconds")) for t, x in zip(part, dj.get("lines") or [])]))
    # music
    music = None
    if p["music"]:
        _progress(jid, "step 4 of 4: intro and outro music (Stable Audio)")
        try:
            cid = _child(jid, "music", "generate_bgm", prompt=f"short podcast theme music, {p['tone']}, warm and "
                         "modern, clean mix, no vocals", duration_seconds=20, library=job["library"],
                         seed=p["seed"], name=job["name"] + "_theme")
            mj = _run(client, jid, cid, "the theme music")
            music = _file(mj, "flac") or _file(mj, "mp3")
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: podcast music skipped: %s", jid, exc)
    _progress(jid, "putting the episode together")
    gap = work / "gap.wav"
    S._ffmpeg_ok("-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "0.7", str(gap), what="silence")
    seq, chapters, t = [], [], 0.0
    intro = outro = None
    if music:
        intro, outro = work / "intro.wav", work / "outro.wav"
        S._ffmpeg_ok("-i", str(music), "-t", "8", "-af", "afade=t=in:d=0.3,afade=t=out:st=5.5:d=2.5,aresample=48000,"
                     "aformat=channel_layouts=stereo,volume=0.8", str(intro), what="intro music")
        S._ffmpeg_ok("-sseof", "-10", "-i", str(music), "-af", "afade=t=in:d=2,afade=t=out:st=7:d=3,aresample=48000,"
                     "aformat=channel_layouts=stereo,volume=0.8", str(outro), what="outro music")
        seq.append(intro)
        t += _dur(intro)
    transcript, last_seg = [], None
    for i, f, turns in pieces:
        if i != last_seg:
            chapters.append((0.0 if not chapters else t, plan["segments"][i]["title"]))      # chapter 1 holds the intro
            transcript.append(f"\n## {plan['segments'][i]['title']}  [{_insight()._clock(t)}]\n")
            last_seg = i
        norm = work / f"p{len(seq)}.wav"
        S._ffmpeg_ok("-i", str(f), "-ar", "48000", "-ac", "2", str(norm), what="segment audio")
        seq += [norm, gap]
        t += _dur(norm) + 0.7
        transcript += [f"**{x['speaker']}:** {x['text']}" for x in turns]
    if outro:
        seq.append(outro)
    lst = work / "seq.txt"
    lst.write_text("".join(f"file '{x}'\n" for x in seq))
    raw = work / "episode.wav"
    S._ffmpeg_ok("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "pcm_s16le", str(raw), what="joining the episode")
    level = work / "episode_lev.wav"
    _level_two_pass(raw, level, -16.0, "levelling")       # 5.63.0: two passes (one-pass loudnorm pumps)
    total = _dur(level)
    meta = work / "chapters.txt"
    title = p.get("title") or plan["title"]
    lines = [";FFMETADATA1", f"title={title}", "genre=Podcast"]
    for k, (c0, name) in enumerate(chapters):
        c1 = chapters[k + 1][0] if k + 1 < len(chapters) else total
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(c0 * 1000)}", f"END={int(c1 * 1000)}",
                  "title=" + name.replace("=", "-").replace(";", ",")]
    meta.write_text("\n".join(lines) + "\n")
    folder = S._dest(job["library"], "audio")
    base = _base(job, jid)
    mp3 = folder / f"{base}.mp3"
    S._ffmpeg_ok("-i", str(level), "-i", str(meta), "-map_metadata", "1", "-map_chapters", "1", "-c:a", "libmp3lame",
                 "-b:a", "160k", "-id3v2_version", "3", str(mp3), what="the mp3")
    flac = folder / f"{base}.flac"
    S._ffmpeg_ok("-i", str(level), str(flac), what="the master")
    tr = folder / f"{base}_transcript.md"
    tr.write_text(f"# {title}\n\n" + "\n\n".join(transcript) + "\n", encoding="utf-8")
    notes_md = folder / f"{base}_shownotes.md"
    notes_md.write_text(f"# {title}\n\n{plan.get('summary', '')}\n\n## Chapters\n"
                        + "".join(f"- {_insight()._clock(c0)} {name}\n" for c0, name in chapters)
                        + f"\nHosts: {a} and {b} (AI voices). Made with Media_Gen.\n", encoding="utf-8")
    files = {"mp3": S._url(mp3), "flac": S._url(flac), "transcript_md": S._url(tr), "shownotes_md": S._url(notes_md)}
    notes = [f"\"{title}\": {total / 60:.1f} minutes, {len(chapters)} chapters, hosts {a} and {b}; levelled to -16 LUFS "
             "(podcast apps' standard), chapters in the mp3"]
    if plan.get("cut"):
        notes.append("the source material was longer than about 24,000 characters; only the first part was used")
    if p["music"] and not music:
        notes.append("no theme music (Stable Audio 3 Medium is not installed or failed)")
    notes.append("The facts come from the language model and the source given: check them before publishing.")
    _records(job, files)
    st._done(jid, job, files, mp3, notes=notes, chapters=[{"start": round(c, 1), "title": n} for c, n in chapters])
    shutil.rmtree(work, ignore_errors=True)


# ================================================================== image_to_svg
# 5.73.0: vtracer 1.1 (a rewrite: other option names, max_colors, simplify, centre lines). "speckle" is in pixels of the
# picture as given; a picture enlarged k times gets k times as much.
SVG_PRESETS = {
    "logo": dict(clustering="color-cluster", hierarchical="stacked", mode="spline", simplify=1.0),
    "illustration": dict(clustering="color-cluster", hierarchical="stacked", mode="spline", filter_speckle=4,
                         color_precision=6, layer_difference=16, simplify=0.5),
    "photo": dict(clustering="color-cluster", hierarchical="stacked", mode="spline", filter_speckle=6, color_precision=7,
                  layer_difference=8, simplify=0.5),
    "pixel_art": dict(clustering="color-cluster", hierarchical="cutout", mode="pixel", filter_speckle=0,
                      color_precision=8, layer_difference=0),
    "line_art": dict(clustering="bw", mode="spline", simplify=1.0),
    "strokes": dict(clustering="bw", mode="lineart", simplify=0.5),
}
SVG_SIDE = 2048                  # pictures are traced at up to this size, small flat ones enlarged up to 4 times
SVG_FLAT = 0.5                   # at least this share in even patches: flat art, not shaded or photographed


def _lab(rgb) -> np.ndarray:
    import cv2
    return cv2.cvtColor((np.asarray(rgb, np.float32) / 255).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def _color_bins(px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The colours of some pixels in steps of 8: mean colour and number of pixels of each step."""
    q = (px >> 3).astype(np.int32)
    key = q[:, 0] << 10 | q[:, 1] << 5 | q[:, 2]
    cnt = np.bincount(key, minlength=1 << 15)
    tot = np.stack([np.bincount(key, weights=px[:, i], minlength=1 << 15) for i in range(3)], 1)
    idx = np.flatnonzero(cnt)
    return tot[idx] / cnt[idx, None], cnt[idx].astype(float)


def _color_groups(cols: np.ndarray, cnt: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Colours that look the same (Lab distance under `reach`) taken together, the most common first."""
    labs, left, out = _lab(cols), np.ones(len(cols), bool), []
    while left.any():
        i = int(np.argmax(np.where(left, cnt, -1)))
        near = left & (np.linalg.norm(labs - labs[i], axis=1) < reach)
        near[i] = True
        out.append((cnt[near].sum(), (cols[near] * cnt[near, None]).sum(0) / cnt[near].sum()))
        left &= ~near
    out.sort(key=lambda t: -t[0])
    return np.array([c for _, c in out]), np.array([w for w, _ in out])


def _off_blends(cols: np.ndarray, pal: np.ndarray) -> np.ndarray:
    """How far each colour is from the nearest blend of two palette colours. The soft edge between two shapes is such a
    blend; a colour far from all of them is one of the picture's own."""
    best = np.linalg.norm(cols[:, None] - pal[None], axis=2).min(1)
    for i in range(len(pal)):
        for j in range(i):
            d = pal[j] - pal[i]
            t = np.clip(((cols - pal[i]) @ d) / max(1e-6, d @ d), 0, 1)
            best = np.minimum(best, np.linalg.norm(cols - pal[i] - t[:, None] * d, axis=1))
    return best


def _even_patches(rgb: np.ndarray, opaque: np.ndarray) -> np.ndarray:
    import cv2
    k = np.ones((3, 3), np.uint8)
    return ((cv2.dilate(rgb, k).astype(np.int16) - cv2.erode(rgb, k)).max(axis=2) <= 10) & opaque


def _palette(rgb: np.ndarray, opaque: np.ndarray, n: int, flat: bool) -> tuple[np.ndarray, int]:
    """Up to n colours that stand for the picture, and how many of them fill areas (the rest are only in thin strokes).

    Median cut (until 5.72) splits by how many pixels there are, so a small sun got the colour of the mountains and an
    orange fox came out brown. Here the even patches name the colours, few pixels count for more than their number, and
    soft edges and JPEG noise get none."""
    total = max(1, int(opaque.sum()))
    even = _even_patches(rgb, opaque)
    pal, w = _color_groups(*_color_bins(rgb[even] if flat and even.any() else rgb[opaque]), 9)
    keep = w >= max(4, total * 0.0002)
    keep[0] = True
    pal, w = pal[keep], w[keep]
    if flat:
        own = [0]
        for i in range(1, len(pal)):
            if w[i] >= total * 0.005 or _off_blends(pal[i:i + 1], pal[own])[0] > 40:
                own.append(i)
        pal, w = pal[own], w[own]
    if len(pal) > n:
        labs, weight, pick = _lab(pal), np.sqrt(w), [0]
        while len(pick) < n:
            d = np.min([np.linalg.norm(labs - labs[i], axis=1) for i in pick], axis=0)
            pick.append(int(np.argmax(d * d * weight)))
        cen = labs[pick]
        for _ in range(12):
            who = np.linalg.norm(labs[:, None] - cen[None], axis=2).argmin(1)
            cen = np.array([np.average(labs[who == i], axis=0, weights=weight[who == i]) if (who == i).any() else cen[i]
                            for i in range(n)])
        pal = np.array([np.average(pal[who == i], axis=0, weights=w[who == i]) for i in range(n) if (who == i).any()])
        return pal, len(pal)
    solid = len(pal)
    if flat:                     # small text and hairlines have no even patch: look for what no blend explains
        cols, cnt = _color_bins(rgb[opaque])
        while len(pal) < n:
            far = _off_blends(cols, pal)
            odd = (far > 60) & (np.linalg.norm(_lab(cols)[:, None] - _lab(pal)[None], axis=2).min(1) > 25)
            if cnt[odd].sum() < max(12, total * 0.0002):
                break
            order = np.flatnonzero(odd)[np.argsort(far[odd])]
            edge = far[order[np.searchsorted(np.cumsum(cnt[order]), 0.6 * cnt[order].sum())]]
            sel = odd & (far >= edge)
            pal = np.vstack([pal, _color_groups(cols[sel], cnt[sel], 15)[0][:1]])
    return pal, solid


def _snap(rgb: np.ndarray, opaque: np.ndarray, pal: np.ndarray, solid: int, reach: int) -> np.ndarray:
    """The palette number of every pixel. A colour can only be given near a real patch of it, so the soft edge between
    two shapes goes to one of the two and never to a third colour that happens to lie between them."""
    import cv2
    h, w = rgb.shape[:2]
    flat = rgb.reshape(-1, 3).astype(np.float32)
    dist = np.stack([((flat - c.astype(np.float32)) ** 2).sum(1) for c in pal]).reshape(len(pal), h, w)
    near, sure = dist.argmin(0), (dist.min(0) < 24 ** 2) & opaque
    k3 = np.ones((3, 3), np.uint8)
    grow, wide = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (m * reach + 1,) * 2) for m in (2, 4))
    for i in range(len(pal)):
        if i < solid:
            m = cv2.dilate(cv2.morphologyEx((sure & (near == i)).astype(np.uint8), cv2.MORPH_OPEN, k3), grow)
        else:                    # a thin stroke is half blend: look further, and let it win a little early
            m = cv2.dilate(cv2.morphologyEx(((dist[i] < 60 ** 2) & opaque).astype(np.uint8), cv2.MORPH_OPEN, k3), wide)
            dist[i] *= 0.35
        dist[i][m == 0] += 1e6
    return dist.argmin(0)


def _solid_edges(im: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """RGB and the see-through mask. The colour under see-through pixels (often black) is replaced by the nearest
    visible one, so it doesn't bleed into the edge when the picture is resized."""
    from scipy import ndimage
    a = np.asarray(im.convert("RGBA"))
    rgb, alpha = a[..., :3].copy(), a[..., 3]
    if alpha.min() < 255 and alpha.max() >= 128:
        idx = ndimage.distance_transform_edt(alpha < 250 if (alpha >= 250).any() else alpha < 128,
                                             return_distances=False, return_indices=True)
        rgb = rgb[tuple(idx)]
    return rgb, alpha


def vectorize(src: Path, dest: Path, preset: str, colors: Optional[int], work: Path, max_side: int = SVG_SIDE) -> dict:
    import vtracer
    with Image.open(src) as f:
        im = f.convert("RGBA")
    W, H = im.size
    cfg, k, shaded = dict(SVG_PRESETS[preset]), 1.0, False
    if max(W, H) > max_side:
        k = max_side / max(W, H)
        im = im.resize((max(1, round(W * k)), max(1, round(H * k))),
                       Image.NEAREST if preset == "pixel_art" else Image.LANCZOS)
    if preset in ("line_art", "strokes"):        # what is see-through is paper, not ink
        paper = Image.new("RGBA", im.size, "white")
        paper.alpha_composite(im)
        im = paper
    flatten = bool(colors) and preset in ("logo", "illustration")
    rgb, alpha = _solid_edges(im)
    if flatten:
        opaque = alpha >= 128
        if not opaque.any():
            raise RuntimeError("the picture is empty (every pixel is see-through)")
        shaded = _even_patches(rgb, opaque).sum() < SVG_FLAT * opaque.sum()
    if preset in ("line_art", "strokes") or (flatten and not shaded):
        # 5.73.0: small text and thin strokes keep their shape when the picture is enlarged before it is traced
        up = min(4, max_side // max(im.size))
        if up > 1:
            size = (im.width * up, im.height * up)
            rgb = np.asarray(Image.fromarray(rgb).resize(size, Image.LANCZOS))
            alpha = np.asarray(Image.fromarray(alpha).resize(size, Image.LANCZOS))
            k = float(up)
    if flatten:
        if shaded:
            rgb = np.asarray(Image.fromarray(rgb).filter(ImageFilter.MedianFilter(5)))
        opaque = alpha >= 128
        pal, solid = _palette(rgb, opaque, int(colors), not shaded)
        pal8 = np.clip(np.round(pal), 0, 255).astype(np.uint8)
        rgb = pal8[_snap(rgb, opaque, pal, solid, max(2, int(k) + 1))]
        cfg.update(palette=["#%02x%02x%02x" % tuple(c) for c in pal8], filter_speckle=max(4, int(2 * k)))
        for key in ("color_precision", "layer_difference"):
            cfg.pop(key, None)
    elif preset in ("line_art", "strokes"):
        cfg["filter_speckle"] = max(6, int(4 * k)) if preset == "line_art" else max(4, int(2 * k))
    alpha = np.where(alpha >= 128, 255, 0).astype(np.uint8)
    h, w = alpha.shape
    text = vtracer.convert_pixels(np.dstack([rgb, alpha]).tobytes(), w, h,
                                  vtracer.Config(optimize=2, path_precision=1 if k > 1 else 2, **cfg))
    # the size of the picture as given; the drawing's own units may be finer
    text, n = re.subn(r'(<svg\b[^>]*?) width="[^"]*" height="[^"]*"',
                      rf'\1 width="{W}" height="{H}" viewBox="0 0 {w} {h}"', text, count=1)
    if n != 1:
        raise RuntimeError("the tracer's file has no size (another version of vtracer?)")
    dest.write_text(text, encoding="utf-8")
    return {"paths": text.count("<path"), "bytes": dest.stat().st_size, "width": W, "height": H, "shaded": bool(shaded),
            "colors": len(set(re.findall(r"#[0-9a-fA-F]{6}\b", text)))}


def svg_preview(svg: Path, dest: Path, size: int = 1024) -> Optional[Path]:
    try:
        from playwright.sync_api import sync_playwright
        data = base64.b64encode(svg.read_bytes()).decode()
        page_html = (f"<html><body style='margin:0;background:#fff;display:grid;place-items:center;height:100vh'>"
                     f"<img src='data:image/svg+xml;base64,{data}' style='width:96vw;height:96vh;object-fit:contain'></body></html>")
        with sync_playwright() as pw:
            b = pw.chromium.launch(args=["--disable-gpu", "--disable-dev-shm-usage"])
            try:
                pg = b.new_page(viewport={"width": size, "height": size})
                pg.set_content(page_html)
                pg.wait_for_timeout(300)
                pg.screenshot(path=str(dest))
            finally:
                b.close()
        return dest
    except Exception as exc:  # noqa: BLE001
        log.warning("svg preview failed: %s", exc)
        return None


def run_svg(client, jid: str) -> None:
    st = _studio()
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    src = Path(p["inputs"]["image"])
    work = st._work(jid)
    if p.get("cutout"):
        _progress(jid, "cutting out the subject (BiRefNet)")
        if src.parent == S.UPLOAD_DIR:
            ref = f"upload:{src.name}"
        else:
            try:
                ref = S._url(src)
            except ValueError:
                ref = _as_upload(src, f"{jid}_svgsrc{src.suffix.lower()}")
        cid = _child(jid, "cutout", "remove_background", image=ref, library=job["library"], name=job["name"] + "_cutout")
        cj = _run(client, jid, cid, "the cut-out")
        src = _file(cj, "png") or src
    _progress(jid, "tracing the shapes (vtracer)")
    folder = S._dest(job["library"], "image")
    base = _base(job, jid)
    svg = folder / f"{base}.svg"
    stats = vectorize(src, svg, p["preset"], p.get("colors"), work)
    files = {"svg": S._url(svg)}
    pv = svg_preview(svg, folder / f"{base}_preview.png")
    if pv:
        files["preview_png"] = S._url(pv)
    notes = [f"{stats['paths']:,} shapes, {max(1, round(stats['bytes'] / 1024))} KB, {stats['width']}x{stats['height']} canvas, "
             f"preset \"{p['preset']}\"" + (f", {stats['colors']} colours" if p.get("colors") else "")]
    if stats["shaded"]:
        notes.append(f"This picture is shaded or photographed, so flattening it to {p['colors']} colours loses detail. "
                     "Preset \"illustration\" with no number of colours keeps the shading.")
    if min(stats["width"], stats["height"]) < 256 and p["preset"] != "pixel_art":
        notes.append("The picture is small: tiny text and fine lines can come out rough. A larger copy gives a cleaner SVG.")
    if stats["bytes"] > 2_000_000:
        notes.append("WARNING: a large SVG (many small shapes). For a cleaner file use preset \"logo\" with fewer "
                     "colours, or a simpler picture.")
    notes.append("Roblox can't use SVG directly: for UI use the PNG (or rasterise the SVG at the size you need).")
    _records(job, files)
    st._done(jid, job, files, svg, notes=notes, svg=stats)
    shutil.rmtree(work, ignore_errors=True)


# ================================================================== paint_image (inpaint / outpaint)
def _fit16(w: int, h: int, mp: float = 1.4) -> tuple[int, int]:
    k = min(1.0, math.sqrt(mp * 1e6 / (w * h)))
    return max(16, int(w * k) // 16 * 16), max(16, int(h * k) // 16 * 16)


def run_paint(client, jid: str) -> None:
    st = _studio()
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    work = st._work(jid)
    src = Image.open(p["inputs"]["image"]).convert("RGB")
    W, H = src.size
    ex = p["expand"]
    canvas_w, canvas_h = W + ex["left"] + ex["right"], H + ex["top"] + ex["bottom"]
    # the picture on its (bigger) canvas; new canvas starts as the stretched, blurred edge colours
    arr = np.asarray(src)
    padded = np.pad(arr, ((ex["top"], ex["bottom"]), (ex["left"], ex["right"]), (0, 0)), mode="edge")
    base_img = Image.fromarray(padded)
    if any(ex.values()):
        blur = base_img.filter(ImageFilter.GaussianBlur(max(8, max(ex.values()) // 6)))
        keep = Image.new("L", base_img.size, 0)
        keep.paste(255, (ex["left"], ex["top"], ex["left"] + W, ex["top"] + H))
        base_img = Image.composite(base_img, blur, keep)
    mask = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    if any(ex.values()):
        mask[:, :] = 1.0
        f = int(p["feather"])
        inner = np.zeros_like(mask)
        inner[ex["top"] + f:ex["top"] + H - f, ex["left"] + f:ex["left"] + W - f] = 1.0
        mask = 1.0 - inner
    if p.get("inputs", {}).get("mask"):
        src_m = Image.open(p["inputs"]["mask"])
        if src_m.mode in ("RGBA", "LA", "PA") or (src_m.mode == "P" and "transparency" in src_m.info):
            a = src_m.convert("RGBA").getchannel("A")
            # 5.51: strokes on a transparent sheet: the painted part is where the alpha is (as grey it read ~30%)
            m = a if a.getextrema()[0] < 250 else src_m.convert("L")
        else:
            m = src_m.convert("L")
        m = m.resize((W, H), Image.BILINEAR)
        mm = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        mm[ex["top"]:ex["top"] + H, ex["left"]:ex["left"] + W] = np.asarray(m, dtype=np.float32) / 255.0
        mask = np.maximum(mask, mm)
    if p.get("region"):
        x, y, w, h = p["region"]
        mask[int(ex["top"] + y * H):int(ex["top"] + (y + h) * H), int(ex["left"] + x * W):int(ex["left"] + (x + w) * W)] = 1.0
    if mask.max() <= 0:
        raise RuntimeError("nothing to paint: the mask is empty")
    from scipy import ndimage
    soft = np.clip(ndimage.gaussian_filter(mask, max(1.0, p["feather"] / 2)), 0, 1)
    soft = np.maximum(soft, (mask > 0.5) * 1.0)
    # 5.45.3: a small area is painted on a close-up crop (the area plus context, brought up to about 1 MP) and put
    # back, so the model works at full detail and the prompt is about what is in the crop: a "small yellow butterfly"
    # in a quarter of the picture came back as more leaves when painted at the whole picture's scale
    box = (0, 0, canvas_w, canvas_h)
    ys, xs = np.nonzero(soft > 0.02)
    if not any(ex.values()) and len(xs):
        bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        if (bx1 - bx0) * (by1 - by0) < 0.45 * canvas_w * canvas_h:
            side = max(bx1 - bx0, by1 - by0)
            pad = max(int(side * 0.6), 96)
            cx0, cy0 = max(0, bx0 - pad), max(0, by0 - pad)
            cx1, cy1 = min(canvas_w, bx1 + pad), min(canvas_h, by1 + pad)
            box = (int(cx0), int(cy0), int(cx1), int(cy1))
    bw, bh = box[2] - box[0], box[3] - box[1]
    up = min(4.0, max(1.0, (1024 * 1024 / max(1, bw * bh)) ** 0.5)) if box != (0, 0, canvas_w, canvas_h) else 1.0
    gw, gh = _fit16(int(bw * up), int(bh * up))
    gin = work / "paint_in.png"
    base_img.crop(box).resize((gw, gh), Image.LANCZOS).save(gin)
    gm = work / "paint_mask.png"
    Image.fromarray((soft * 255).astype(np.uint8)).crop(box).resize((gw, gh), Image.BILINEAR).save(gm)
    ga = __import__("sys").modules.get("gameassets")
    if ga is None:
        raise RuntimeError("the masked-repaint graph (gameassets.py) is not loaded")
    out = []
    for v in range(int(p["variations"])):
        takes = int(p["variations"])
        _progress(jid, "repainting (FLUX 3 Klein)" + (f", take {v + 1} of {takes}" if takes > 1 else ""))
        got = ga._comfy_step(client, jid, f"paint{v}", ga.build_klein_inpaint,
                             {"prompt": p["prompt"], "seed": p["seed"] + v, "denoise": float(p["strength"])},
                             {"image": gin, "mask": gm})
        gen = base_img.copy()
        gen.paste(Image.open(got).convert("RGB").resize((bw, bh), Image.LANCZOS), box[:2])
        # outside the mask the original pixels stay exactly as they were
        m3 = soft[..., None]
        final = (np.asarray(gen, dtype=np.float32) * m3 + np.asarray(base_img, dtype=np.float32) * (1 - m3))
        out.append(Image.fromarray(np.clip(final + 0.5, 0, 255).astype(np.uint8)))
    folder = S._dest(job["library"], "image")
    base = _base(job, jid)
    files = {}
    for v, im in enumerate(out):
        path = folder / (f"{base}.png" if len(out) == 1 else f"{base}_{v + 1}.png")
        im.save(path, optimize=True)
        files["png" if len(out) == 1 else f"png{v + 1}"] = S._url(path)
    what = []
    if any(ex.values()):
        what.append(f"canvas extended to {canvas_w}x{canvas_h} (" + ", ".join(f"{k} +{v}px" for k, v in ex.items() if v) + ")")
    if p.get("inputs", {}).get("mask") or p.get("region"):
        what.append("the masked area repainted" if p.get("inputs", {}).get("mask") else "the region repainted")
    notes = ["; ".join(what) + f" with FLUX 3 Klein (strength {p['strength']:g}); everything outside the mask is the "
             "original, pixel for pixel"]
    _records(job, files)
    st._done(jid, job, files, S._url_to_path(next(iter(files.values()))), notes=notes)
    shutil.rmtree(work, ignore_errors=True)


# ================================================================== tools
DOC_DUB = """Dub a video into another language: the speech is transcribed, translated line by line by the server's
language model (fitted to each line's time), spoken again with VoxCPM2, and laid back at the same moments over the
original music and sound (the old voice is removed with the singer service's stem split when it is set up, otherwise
the original is turned down under the new voice). Gives the dubbed video, captions (.srt) and the voice track.
video: a job_id, upload: or link (up to 15 minutes, one main speaker works best; all lines get one voice).
language: the target language in words, e.g. "Spanish", "Japanese", "German" (VoxCPM2 speaks about 30 languages).
voice: "original" (the speaker's own voice, cloned from the video: speaker_consent defaults to true:
  the owner's videos, personal use), a registered voice name, or a description of a new voice ("calm deep male narrator").
style: optional delivery, e.g. "energetic", "calm". source_language: "auto" or a code like "en".
background: "auto" (default), "music" (insist on removing the old voice), "duck" (turn the original down) or "none".
captions: "srt" (default, a caption file), "burn" (also a copy with captions in the picture) or "none". A video this
  server burned captions into (presenter, explainer) is dubbed from its clean copy, with the new captions burned in.
lip_sync: also re-sync the lips to the new voice (InfiniteTalk renders the video again, keyed to the original frames;
  best for one speaker facing the camera; works for animated and cartoon characters too). It changes how the person
  looks while speaking (speaker_consent defaults to true; false refuses).
  Renders at 480p and upscales 720p+ sources back up (up to 600 s); adds about 1-2 minutes per second of video.
Takes a few minutes per minute of video without lip_sync."""

DOC_PODCAST = """Make a two-host podcast episode (or an audio overview of documents): the server's language model plans
it and writes a natural conversation, VoxCPM2 voices both hosts, Stable Audio makes short intro and outro music, and
the episode is levelled to -16 LUFS with chapters, plus a transcript and show notes.
topic: what it is about; and/or text: source text; and/or documents: up to 5 files (txt, md, pdf, docx, html; job_ids
  or upload: references). With documents the hosts stick to them.
minutes: 1-30 (default 5). hosts: two names (default ["Alex", "Sam"]).
voices: two voices, one per host, each a registered voice name or a description (default: a warm female host and a
  relaxed male co-host). tone: e.g. "friendly and curious" (default), "serious news", "comedic".
language: e.g. "English" (default). music: intro/outro music (default true).
About 2-4 minutes of work per minute of episode."""

DOC_SVG = """Turn a picture into a scalable vector graphic (SVG) with vtracer (MIT): logos, icons, stickers, flat
illustrations, pixel art. Gives the .svg and a PNG preview drawn from it.
image: a job_id, upload: or link. preset: "logo" (default: few flat colours, smooth curves), "illustration",
"photo" (many layers, large file), "pixel_art" (exact square pixels), "line_art" (black and white, filled outlines),
"strokes" (a black-and-white line drawing as single lines with a width, for pen plotters and engraving).
colors: for logo/illustration, flatten to at most this many colours (2-32; default 8 for logo).
remove_background: cut the subject out first (BiRefNet) so the SVG has no background.
Seconds on the CPU (a few more with remove_background)."""

DOC_PAINT = """Repaint part of a picture (inpaint) or extend it beyond its edges (outpaint) with FLUX 3 Klein; everything
outside the painted area stays exactly as it was.
image: the picture (a job_id, upload: or link).
prompt: what the painted area should show, e.g. "a red wooden door" or, for outpainting, the wider scene
  "a sunny beach with palm trees continuing to the left".
mask: a black-and-white picture the same shape as image, white = repaint (the console has a mask painter), and/or
region: [x, y, width, height] as fractions of the picture (0-1), e.g. [0.6, 0.1, 0.3, 0.4].
expand_left / expand_right / expand_top / expand_bottom: pixels of new canvas to add on each side (outpainting,
  0-1024 each).
strength: 0.3-1 (default 1: paint fresh; lower keeps more of what was there). feather: soft edge in px (default 24).
variations: 1-4 (default 1; more only when asked). About 1 minute per take."""


def register(server) -> None:
    global S
    S = server
    S.LOCAL_RUNNERS.update({"dub": run_dub, "podcast": run_podcast, "svg": run_svg, "svg_cut": run_svg,
                            "paint": run_paint})
    S.LIGHT_WORKFLOWS.add("svg")
    for wf in ("dub", "podcast"):
        S.RUN_TIMEOUTS[wf] = 4 * 3600
    S.MODEL_LICENSES.update({"vtracer": "MIT or Apache-2.0"})
    mcp = S.mcp
    lib_note = "\n" + S.LIBRARY_NOTE + "\nseed, name: optional."

    def need_llm(what: str) -> None:
        if not S._llm_ready():
            raise ValueError(f"{what} needs the server's prompt language model (PROMPT_LLM_URL), which is not set up "
                             "or not answering. Nothing was queued.")

    @mcp.tool(description=DOC_DUB + lib_note)
    def dub_video(video: str, language: str, library: str, voice: str = "original", speaker_consent: bool = True,
                  style: Optional[str] = None, source_language: str = "auto",
                  background: Literal["auto", "music", "duck", "none"] = "auto",
                  captions: Literal["srt", "burn", "none"] = "srt", seed: Optional[int] = None,
                  name: Optional[str] = None, lip_sync: bool = False) -> str:
        lib = S._check_library(library)
        if lip_sync and not speaker_consent:
            raise ValueError("lip_sync changes the mouth of the person in the video to say the new words, which needs "
                             "their consent: pass speaker_consent=true only if it is the user, someone who agreed, or "
                             "an invented / animated character. Nothing was queued.")
        need_llm("dub_video")
        local = S._media(video, "video", "video")
        clean, burned = _uncaptioned_copy(local), False
        if clean:
            # 5.51: a video with captions burned in (a presenter, an explainer) is dubbed from its clean copy, so
            # the old language's words don't stay in the picture under the new voice; the new captions are burned
            # in instead (the sweep's Spanish dub kept "Today we look at three ways to keep bread fresh")
            local, burned = clean, True
            if captions == "srt":
                captions = "burn"
        info = S._probe(local)
        if not info.get("has_audio"):
            raise ValueError("video: it has no sound to dub")
        if (info.get("duration") or 0) > MAX_DUB_SECONDS:
            raise ValueError(f"video: {info.get('duration'):.0f} s is longer than {MAX_DUB_SECONDS // 60} minutes; cut it "
                             "with edit_video first. Nothing was queued.")
        lang = S._check_text("language", language, 40)
        v = (voice or "original").strip()
        if v.lower() == "original":
            if not speaker_consent:
                raise ValueError("voice \"original\" copies the voice of the person speaking in the video, which needs "
                                 "their consent: pass speaker_consent=true only if it is the user's own voice or the "
                                 "speaker agreed. Otherwise use a registered voice or a voice description. Nothing was "
                                 "queued.")
            spec = {"mode": "original", "value": None}
        elif S._load_voice(lib, v):
            spec = {"mode": "voice", "value": v}
        elif S._is_media_ref(v):
            raise ValueError("voice: give \"original\", a registered voice name or a description (to clone another clip, "
                             "register it first with register_voice). Nothing was queued.")
        else:
            spec = {"mode": "description", "value": S._check_text("voice", v, 400)}
        if background == "music" and not S.SINGER_URL:
            raise ValueError("background \"music\" needs the singer service (SINGER_URL) for the voice/music split; use "
                             "\"auto\" or \"duck\". Nothing was queued.")
        params = {"inputs": {"video": local}, "language": lang, "voice": spec, "from_uncaptioned": burned,
                  "style": S._check_text("style", style or "", 200, required=False) or None,
                  "source_language": (source_language or "auto").strip().lower(), "background": background,
                  "captions": captions, "seed": S._seed(seed), "lip_sync": bool(lip_sync)}
        mins = (info.get("duration") or 60) / 60
        if lip_sync:
            if (info.get("duration") or 0) > S.IT_MAX_SECONDS:
                raise ValueError("lip_sync: the video is longer than 10 minutes; cut it with edit_video first. "
                                 "Nothing was queued.")
            mins += (info.get("duration") or 60) * 1.5 / 60
        return S.submit(tool="dub_video", workflow="dub", kind="video", library=lib,
                        name=S.slug(name or f"{Path(local).stem}_{lang}", "dub"), params=params,
                        model_label="faster-whisper + prompt LLM + VoxCPM2" + (" + Mel-Band RoFormer" if S.SINGER_URL and background in ("auto", "music") else "") + (" + InfiniteTalk" if lip_sync else ""),
                        eta=f"about {max(2, round(mins * 2))}-{max(4, round(mins * 5))} minutes")

    @mcp.tool(description=DOC_PODCAST + lib_note)
    def create_podcast(library: str, topic: Optional[str] = None, text: Optional[str] = None,
                       documents: Optional[list[str]] = None, minutes: float = 5, hosts: Optional[list[str]] = None,
                       voices: Optional[list[str]] = None, tone: str = "friendly and curious", language: str = "English",
                       music: bool = True, title: Optional[str] = None, seed: Optional[int] = None,
                       name: Optional[str] = None) -> str:
        lib = S._check_library(library)
        need_llm("create_podcast")
        docs = [S._media(d, "document", f"documents[{i}]") for i, d in enumerate(documents or [])]
        if len(docs) > 5:
            raise ValueError("documents: at most 5")
        topic = S._check_text("topic", topic or "", 500, required=False)
        text = S._check_text("text", text or "", 60000, required=False)
        if not (topic or text or docs):
            raise ValueError("give a topic, some text or documents")
        hs = [S._check_text("hosts", str(h), 30) for h in (hosts or ["Alex", "Sam"])]
        if len(hs) != 2 or hs[0].lower() == hs[1].lower():
            raise ValueError("hosts must be two different names")
        vs = list(voices or ["warm, friendly woman in her thirties, clear podcast voice, natural pace",
                             "relaxed, curious man in his thirties, light humour, conversational"])
        if len(vs) != 2:
            raise ValueError("voices must hold two entries, one per host")
        cast = []
        for h, v in zip(hs, vs):
            v = S._check_text(f"voice for {h}", str(v), 400)
            cast.append({"voice": v} if S._load_voice(lib, v) else {"description": v})
        params = {"topic": topic or None, "text": text or None, "inputs": {"documents": docs} if docs else {},
                  "minutes": round(S._check_range("minutes", minutes, 1, 30), 1), "hosts": hs, "voices": cast,
                  "tone": S._check_text("tone", tone, 120), "language": S._check_text("language", language, 40),
                  "music": bool(music), "title": S._check_text("title", title or "", 120, required=False) or None,
                  "seed": S._seed(seed)}
        m = params["minutes"]
        return S.submit(tool="create_podcast", workflow="podcast", kind="speech", library=lib,
                        name=S.slug(name or title or topic or "podcast", "podcast"), params=params,
                        model_label="prompt LLM + VoxCPM2" + (" + Stable Audio" if music else ""),
                        eta=f"about {max(3, round(m * 2))}-{max(6, round(m * 4))} minutes")

    @mcp.tool(description=DOC_SVG + lib_note)
    def image_to_svg(image: str, library: str,
                     preset: Literal["logo", "illustration", "photo", "pixel_art", "line_art", "strokes"] = "logo",
                     colors: Optional[int] = None, remove_background: bool = False, name: Optional[str] = None) -> str:
        local = S._media(image, "image", "image")
        if colors is not None:
            colors = int(S._check_range("colors", colors, 2, 32))
        elif preset == "logo":
            colors = 8
        cut = bool(remove_background)
        return S.submit(tool="image_to_svg", workflow="svg_cut" if cut else "svg", kind="image",
                        library=S._check_library(library), name=S.slug(name or Path(local).stem + "_svg", "svg"),
                        params={"inputs": {"image": local}, "preset": preset, "colors": colors, "cutout": cut, "seed": 0},
                        model_label="vtracer" + (" + BiRefNet" if cut else ""),
                        eta="about 5-20 seconds" + (" plus the cut-out" if cut else ""))

    @mcp.tool(description=DOC_PAINT + lib_note)
    def paint_image(image: str, prompt: str, library: str, mask: Optional[str] = None,
                    region: Optional[list[float]] = None, expand_left: int = 0, expand_right: int = 0,
                    expand_top: int = 0, expand_bottom: int = 0, strength: float = 1.0, feather: int = 24,
                    variations: int = 1, seed: Optional[int] = None, name: Optional[str] = None) -> str:
        local = S._media(image, "image", "image")
        ex = {k: int(S._check_range(f"expand_{k}", v, 0, 1024)) for k, v in
              (("left", expand_left), ("right", expand_right), ("top", expand_top), ("bottom", expand_bottom))}
        params = {"inputs": {"image": local}, "prompt": S._check_text("prompt", prompt, 2000), "expand": ex,
                  "strength": round(S._check_range("strength", strength, 0.3, 1.0), 2),
                  "feather": int(S._check_range("feather", feather, 0, 128)),
                  "variations": int(S._check_range("variations", variations, 1, 4)), "seed": S._seed(seed)}
        if mask:
            params["inputs"]["mask"] = S._media(mask, "image", "mask")
        if region:
            if len(region) != 4 or any(not 0 <= float(r) <= 1 for r in region) or float(region[2]) <= 0 or float(region[3]) <= 0:
                raise ValueError("region must be [x, y, width, height] as fractions between 0 and 1")
            params["region"] = [float(r) for r in region]
        if not (mask or region or any(ex.values())):
            raise ValueError("say where to paint: a mask, a region, or expand_* for outpainting")
        with Image.open(local) as im:
            w, h = im.size
        cw, ch = w + ex["left"] + ex["right"], h + ex["top"] + ex["bottom"]
        if cw * ch > 16e6:
            raise ValueError(f"the canvas would be {cw}x{ch}; keep it under 16 megapixels")
        return S.submit(tool="paint_image", workflow="paint", kind="image", library=S._check_library(library),
                        name=S.slug(name or prompt, "paint"), params=params, model_label="FLUX 3 Klein (masked)",
                        eta=f"about {params['variations']}-{2 * params['variations']} minute(s)")
