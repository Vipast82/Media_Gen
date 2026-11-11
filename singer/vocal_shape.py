"""
Shaping a parody vocal so it flows: legato note joins, a natural pitch curve for "smooth" control, and pitch
correction toward the known notes (from natural correction up to the hard "auto-tune" sound).

All of it works on SoulX note metadata (parallel space-separated lists per segment) and plain numpy audio, so it
is testable without the models. Pitch correction uses Praat (parselmouth): pitch analysis, a new pitch tier, and
overlap-add resynthesis, which keeps the voice's character and words.
"""
from __future__ import annotations

import math

import numpy as np

FPS = 50                    # SoulX frames per second (hop 480 at 24 kHz)
UNVOICED_ONSETS = {"P", "T", "K", "F", "S", "SH", "CH", "TH", "HH"}


def _lists(seg: dict) -> dict:
    return {k: seg[k].split() for k in ("text", "phoneme", "note_pitch", "note_type", "duration")}


def _is_rest(text: str, ph: str, typ: str) -> bool:
    return text == "<SP>" or ph == "<SP>" or typ == "1"


def legato(meta: list[dict], max_gap: float = 0.12) -> list[dict]:
    """Inside a phrase, a rest shorter than max_gap between two sung notes is given to the note before it, so the
    words join instead of stopping and starting (lines are already split at rests of 0.3 s and more)."""
    out = []
    for seg in meta:
        L = _lists(seg)
        n = min(len(v) for v in L.values())
        keep = [True] * n
        dur = [float(x) for x in L["duration"][:n]]
        for i in range(1, n - 1):
            if (_is_rest(L["text"][i], L["phoneme"][i], L["note_type"][i]) and dur[i] < max_gap
                    and not _is_rest(L["text"][i - 1], L["phoneme"][i - 1], L["note_type"][i - 1])
                    and not _is_rest(L["text"][i + 1], L["phoneme"][i + 1], L["note_type"][i + 1])):
                j = i - 1
                while not keep[j]:
                    j -= 1
                dur[j] += dur[i]
                keep[i] = False
        new = dict(seg)
        for k in ("text", "phoneme", "note_pitch", "note_type"):
            new[k] = " ".join(v for v, ok in zip(L[k][:n], keep) if ok)
        new["duration"] = " ".join(f"{d:.4f}" for d, ok in zip(dur, keep) if ok)
        out.append(new)
    return out


def note_timeline(seg: dict) -> list[tuple[float, float, int, str, str]]:
    """(start s, end s, midi pitch, phoneme, note type) for every note of a segment, relative to its start."""
    L = _lists(seg)
    t, out = 0.0, []
    for text, ph, p, typ, d in zip(L["text"], L["phoneme"], L["note_pitch"], L["note_type"], L["duration"]):
        d = float(d)
        out.append((t, t + d, 0 if _is_rest(text, ph, typ) else int(p), ph, typ))
        t += d
    return out


def _hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def target_curve(notes, frames: int, glide_s: float = 0.07, vibrato: float = 0.25, vib_hz: float = 5.5,
                 onset_gaps: bool = True) -> np.ndarray:
    """A singer-like pitch curve (MIDI, 0 = unvoiced) per frame: each note held at its pitch, cosine glides between
    joined notes, gentle vibrato that fades in on notes longer than 0.35 s, and a short unvoiced moment at words
    that start with an unvoiced consonant (p, t, k, f, s, sh, ch, th, h) as in real singing."""
    m = np.zeros(frames, dtype=np.float64)
    for (s, e, p, ph, typ) in notes:
        a, b = int(round(s * FPS)), min(frames, int(round(e * FPS)))
        if p <= 0 or b <= a:
            continue
        m[a:b] = p
        length = (b - a) / FPS
        if vibrato > 0 and length > 0.35:
            k = np.arange(b - a) / FPS
            ramp = np.clip((k - 0.15) / 0.25, 0, 1)
            m[a:b] += vibrato * ramp * np.sin(2 * math.pi * vib_hz * k)
    # glides where one sung note runs straight into the next
    g = max(1, int(round(glide_s * FPS / 2)))
    for (s0, e0, p0, *_), (s1, e1, p1, *_) in zip(notes, notes[1:]):
        if p0 <= 0 or p1 <= 0 or p0 == p1:
            continue
        c = int(round(e0 * FPS))
        a, b = max(0, c - g), min(frames, c + g)
        if b - a < 2:
            continue
        w = (1 - np.cos(np.linspace(0, math.pi, b - a))) / 2
        base_a, base_b = m[a], m[b - 1]
        m[a:b] = base_a + (base_b - base_a) * w
    if onset_gaps:
        for (s, e, p, ph, typ) in notes:
            if p <= 0 or typ != "2" or not ph.startswith("en_"):
                continue
            first = ph[3:].split("-")[0].rstrip("012")
            if first in UNVOICED_ONSETS:
                a = int(round(s * FPS))
                m[max(0, a - 1):min(frames, a + 3)] = 0
    return m


def smooth_f0(seg: dict, **kw) -> str:
    """f0 string (Hz, 0 = unvoiced) for SoulX's melody control, built from the segment's notes."""
    notes = note_timeline(seg)
    frames = int(sum(e - s for s, e, *_ in notes) * FPS) + 1
    m = target_curve(notes, frames, **kw)
    return " ".join("0.0" if v <= 0 else f"{_hz(v):.2f}" for v in m)


def tune(audio: np.ndarray, sr: int, seg: dict, strength: float, floor: float = 60.0, ceiling: float = 900.0) -> np.ndarray:
    """Pull the sung pitch toward the notes. strength 0 = untouched, ~0.5 = natural correction (vibrato and slides
    kept, drift fixed), 1 = hard tune (every voiced moment snapped to its note: the "auto-tune" sound).
    The voice's own key offset (SoulX may sing the song higher or lower to suit the voice) is detected and kept."""
    if strength <= 0 or len(audio) < sr // 4:
        return audio
    import parselmouth
    from parselmouth.praat import call
    strength = float(min(1.0, strength))
    snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceiling)
    times = pitch.xs()
    f0 = pitch.selected_array["frequency"]
    notes = note_timeline(seg)
    curve = target_curve(notes, int(len(audio) / sr * FPS) + 2, vibrato=0.0, onset_gaps=False, glide_s=0.05)

    def note_at(t: float) -> float:
        i = int(t * FPS)
        return curve[i] if 0 <= i < len(curve) else 0.0

    voiced = [(t, 69 + 12 * math.log2(f / 440.0), note_at(t)) for t, f in zip(times, f0) if f > 0]
    pairs = [(m, n) for _, m, n in voiced if n > 0]
    if len(pairs) < 10:
        return audio
    shift = round(float(np.median([m - n for m, n in pairs])))       # whole semitones the model sang the song at
    tier = call("Create PitchTier", "tuned", 0.0, snd.duration)
    for t, m, n in voiced:
        if n <= 0:
            new = m                                                  # between notes: leave as sung
        else:
            target = n + shift
            dev = m - target
            if abs(dev) > 3:                                         # a pitch-tracking slip, not singing: leave it
                new = m
            else:
                new = target + (1 - strength) * dev
        call(tier, "Add point", t, _hz(new))
    manip = call(snd, "To Manipulation", 0.01, floor, ceiling)
    call([tier, manip], "Replace pitch tier")
    out = call(manip, "Get resynthesis (overlap-add)").values[0].astype(np.float32)
    if len(out) < len(audio):
        out = np.pad(out, (0, len(audio) - len(out)))
    return out[:len(audio)]


def edge_fade(audio: np.ndarray, sr: int, ms: float = 12.0) -> np.ndarray:
    n = min(len(audio) // 2, int(sr * ms / 1000))
    if n < 2:
        return audio
    a = audio.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    a[:n] *= ramp
    a[-n:] *= ramp[::-1]
    return a
