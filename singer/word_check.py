"""
Word check for parody singing: listen to each newly sung line with speech recognition and score how much of the
intended lyric can be heard, so unclear lines can be re-sung and the clearest take of each line kept.

Speech recognition is trained on speech, so it hears even a clean human singer imperfectly (SoulX's paper measures
~20% word errors on real singers). The clarity score is a guide, not a grade: ~0.8+ is clear, under ~0.6 a listener
will likely miss words too.

Pure functions (normalize, clarity, splice) are testable without a GPU; Listener wraps the ASR model the SoulX
preprocess already ships (NVIDIA Parakeet-TDT 0.6B v2, English).
"""
from __future__ import annotations

import difflib
import re

import numpy as np

CLEAR = 0.7          # below this a line is re-sung (when takes are left) and reported as unclear

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _num_words(n % 100))
    if 1100 <= n < 10000 and n % 100 != 0 and not 2000 <= n < 2010:          # years: 1999, 2028
        return _num_words(n // 100) + " " + (_num_words(n % 100) if n % 100 >= 10 else "oh " + _ONES[n % 10])
    if n < 1_000_000:
        return _num_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + _num_words(n % 1000))
    return str(n)


def normalize(text: str) -> list[str]:
    """Lowercase words without punctuation; numbers spelled out; a few sung contractions folded."""
    t = text.lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"\d+", lambda m: " " + _num_words(int(m.group())) + " ", t)
    t = re.sub(r"[-–—/]", " ", t)
    t = re.sub(r"in'(?=\s|$|[,.!?;:])", "ing", t)   # singin' -> singing
    t = re.sub(r"[^a-z' ]+", " ", t)
    words = [w.strip("'") for w in t.split()]
    return [w for w in words if w]


def clarity(intended: str, heard: str) -> float:
    """0..1: 30% the share of intended words recognised in order, 70% letter-level similarity with the spaces
    removed, so a word heard split or joined ("fundraising" / "fun raising") or slightly off still counts, while
    a garbled line (different sounds altogether) scores low."""
    ref, hyp = normalize(intended), normalize(heard)
    if not ref:
        return 1.0
    if not hyp:
        return 0.0
    words = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    word_score = sum(b.size for b in words.get_matching_blocks()) / len(ref)
    chars = difflib.SequenceMatcher(a="".join(ref), b="".join(hyp), autojunk=False).ratio()
    return round(max(0.0, min(1.0, 0.3 * word_score + 0.7 * chars)), 3)


def windows(lines: list[tuple[float, float]], total: float, pad: float = 0.12) -> list[tuple[float, float]]:
    """Cut window per line (seconds in the segment): the line plus up to `pad` on each side, never reaching past
    the middle of the gap to the neighbouring line."""
    out = []
    order = sorted(range(len(lines)), key=lambda i: lines[i][0])
    bounds = {}
    for k, i in enumerate(order):
        s, e = lines[i]
        prev_e = lines[order[k - 1]][1] if k > 0 else 0.0
        next_s = lines[order[k + 1]][0] if k + 1 < len(order) else total
        lo = max(0.0, s - pad, (prev_e + s) / 2 if k > 0 else 0.0)
        hi = min(total, e + pad, (e + next_s) / 2 if k + 1 < len(order) else total)
        bounds[i] = (lo, max(lo, hi))
    for i in range(len(lines)):
        out.append(bounds[i])
    return out


def splice(takes: list[np.ndarray], choice: list[int], lines: list[tuple[float, float]], sr: int,
           fade_s: float = 0.015) -> np.ndarray:
    """One segment from several takes: the take that is best overall as the base, and each line swapped in from
    the take where that line was clearest, with short crossfades. Lines sit between rests, so the joins are quiet."""
    n = min(len(t) for t in takes)
    takes = [t[:n] for t in takes]
    base_idx = max(set(choice), key=choice.count) if choice else 0
    out = takes[base_idx].copy()
    fade = max(1, int(fade_s * sr))
    for (lo, hi), take in zip(windows(lines, n / sr), choice):
        if take == base_idx:
            continue
        a, b = int(lo * sr), min(n, int(hi * sr))
        if b - a <= 2 * fade:
            continue
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        src = takes[take]
        out[a + fade:b - fade] = src[a + fade:b - fade]
        out[a:a + fade] = out[a:a + fade] * (1 - ramp) + src[a:a + fade] * ramp
        out[b - fade:b] = out[b - fade:b] * ramp + src[b - fade:b] * (1 - ramp)
    return out


class Listener:
    """English speech recognition on short line clips (Parakeet-TDT 0.6B v2 from the SoulX preprocess models)."""

    def __init__(self, model_path: str, device: str, tmp_dir):
        import nemo.collections.asr as nemo_asr
        from pathlib import Path
        self.model = nemo_asr.models.ASRModel.restore_from(restore_path=model_path, map_location=device)
        self.model.eval()
        self.tmp = Path(tmp_dir)
        self.tmp.mkdir(parents=True, exist_ok=True)

    def hear(self, clips: list[np.ndarray], sr: int) -> list[str]:
        import librosa
        import soundfile as sf
        paths = []
        for k, clip in enumerate(clips):
            p = self.tmp / f"line_{k}.wav"
            audio = librosa.resample(clip.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else clip
            peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
            if peak > 0:
                audio = audio / peak * 0.9                  # quiet takes otherwise come back empty
            sf.write(p, audio, 16000)
            paths.append(str(p))
        if not paths:
            return []
        try:
            outs = self.model.transcribe(paths, batch_size=min(8, len(paths)), num_workers=0, verbose=False)
        except TypeError:                                    # older NeMo without verbose
            outs = self.model.transcribe(paths, batch_size=min(8, len(paths)), num_workers=0)
        if isinstance(outs, tuple):                          # some NeMo versions return (best, all)
            outs = outs[0]
        return [(getattr(o, "text", o) or "").strip() for o in outs]

    def score(self, audio: np.ndarray, sr: int, spans: list[tuple[float, float]], texts: list[str]) -> list[dict]:
        clips = [audio[max(0, int((s - 0.05) * sr)):int((e + 0.1) * sr)] for s, e in spans]
        heard = self.hear(clips, sr)
        return [{"clarity": clarity(t, h), "heard": h} for t, h in zip(texts, heard)]
