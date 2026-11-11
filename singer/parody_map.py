"""
Parody lyrics -> SoulX-Singer note metadata, keeping the original melody and rhythm.

SoulX-Singer metadata (one entry per vocal segment, from its preprocess pipeline) is note based:
  text / phoneme / note_pitch / note_type / duration are parallel, space-separated lists, one item per note.
  note_type 1 = rest (<SP>), 2 = a word starts on this note, 3 = the previous word continues (held / melisma).
  One note can carry a whole multi-syllable word ("pretty" on one note), and a word held over several notes
  repeats its token on each of them. The frame-level f0 curve is separate and is kept untouched, so the new
  vocal follows the original singer's pitch and timing exactly.

What this module does:
  phrases(meta)            split segments into sung lines (a rest of >= GAP_S ends a line), with syllable counts
  apply_lyrics(meta, map)  put new words on each line's notes: word boundaries are placed where the original
                           syllables fall, held notes become continuations, and a line with more new words than
                           notes gets its longest notes split in two (same pitch). Rests stay where they were.

No model code here: syllable counting and grapheme-to-phoneme are passed in, so this is testable anywhere.
"""
from __future__ import annotations

import re
from typing import Callable, Optional

GAP_S = 0.30          # a rest at least this long ends a line
FRAME_S = 0.02        # SoulX frame: hop 480 at 24 kHz; f0 has one value per frame
MIN_SPLIT_S = 0.24    # never split a note into halves shorter than 0.12 s (a word needs phonemes + 3 frames)
SP = "<SP>"
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|[一-鿿]")


def _notes(seg: dict) -> list[dict]:
    text = seg["text"].split()
    ph = seg["phoneme"].split()
    pitch = [int(x) for x in seg["note_pitch"].split()]
    typ = [int(x) for x in seg["note_type"].split()]
    dur = [float(x) for x in seg["duration"].split()]
    n = min(len(text), len(ph), len(pitch), len(typ), len(dur))
    return [{"text": text[i], "ph": ph[i], "pitch": pitch[i], "type": typ[i], "dur": dur[i]} for i in range(n)]


def _pack(seg: dict, notes: list[dict]) -> dict:
    out = dict(seg)
    out["text"] = " ".join(n["text"] for n in notes)
    out["phoneme"] = " ".join(n["ph"] for n in notes)
    out["note_pitch"] = " ".join(str(n["pitch"]) for n in notes)
    out["note_type"] = " ".join(str(n["type"]) for n in notes)
    # keep the exact total length: the f0 curve and the segment's audio window depend on it
    out["duration"] = " ".join(f"{n['dur']:.4f}" for n in notes)
    return out


def _is_rest(n: dict) -> bool:
    return n["text"] == SP or n["ph"] == SP or n["type"] == 1


def _groups(notes: list[dict], idx: list[int]) -> list[list[int]]:
    """Original words of a line: a start note plus the continuation notes that repeat it."""
    groups: list[list[int]] = []
    for i in idx:
        n = notes[i]
        if _is_rest(n):
            continue
        if groups and n["type"] == 3 and notes[groups[-1][0]]["text"] == n["text"]:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def split_lines(notes: list[dict], gap_s: float = GAP_S) -> list[list[int]]:
    """Note indexes per sung line (rests inside a line stay inside it; long rests separate lines)."""
    lines, cur = [], []
    for i, n in enumerate(notes):
        if _is_rest(n) and n["dur"] >= gap_s:
            if any(not _is_rest(notes[j]) for j in cur):
                while cur and _is_rest(notes[cur[-1]]):
                    cur.pop()
                lines.append(cur)
            cur = []
            continue
        if not cur and _is_rest(n):
            continue
        cur.append(i)
    while cur and _is_rest(notes[cur[-1]]):
        cur.pop()
    if any(not _is_rest(notes[j]) for j in cur):
        lines.append(cur)
    return lines


def phrases(meta: list[dict], syllables: Callable[[str], int], gap_s: float = GAP_S) -> list[dict]:
    """Every sung line of the song, numbered from 1, with timing and syllable counts."""
    out = []
    for si, seg in enumerate(meta):
        notes = _notes(seg)
        t0 = float(seg["time"][0]) / 1000.0
        starts, acc = [], 0.0
        for n in notes:
            starts.append(acc)
            acc += n["dur"]
        for li, idx in enumerate(split_lines(notes, gap_s)):
            groups = _groups(notes, idx)
            words = [notes[g[0]]["text"] for g in groups]
            syl = sum(max(1, syllables(w)) for w in words)
            start = t0 + starts[idx[0]]
            end = t0 + starts[idx[-1]] + notes[idx[-1]]["dur"]
            out.append({
                "n": len(out) + 1, "seg": si, "line": li, "start": round(start, 2), "end": round(end, 2),
                "text": " ".join(words), "words": len(words), "syllables": syl,
                "notes": sum(1 for i in idx if not _is_rest(notes[i])),
                "syl_per_s": round(syl / max(0.1, end - start), 2),
            })
    return out


def tokenize(line: str, language: str = "English") -> list[str]:
    line = line.replace("’", "'").replace("‘", "'")
    words = WORD_RE.findall(line)
    if language != "English":
        return words
    return [w for w in words if not re.fullmatch(r"[一-鿿]", w)]


def _place(new_words: list[str], weights: list[float], new_syl: list[int]) -> list[int]:
    """End note (exclusive index into the line's voiced notes) for each new word.
    weights = syllables carried by each voiced note of the original line."""
    n, m = len(weights), len(new_words)
    cum = [0.0]
    for w in weights:
        cum.append(cum[-1] + w)
    total_old = cum[-1] or float(n)
    total_new = float(sum(new_syl)) or float(m)
    ends, prev, acc = [], 0, 0
    for i in range(m):
        acc += new_syl[i]
        target = acc / total_new * total_old
        lo = prev + 1                 # every word needs at least one note
        hi = n - (m - i - 1)          # leave one note for each word still to come
        best = min(range(lo, hi + 1), key=lambda k: (abs(cum[k] - target), k))
        if i == m - 1:
            best = n
        ends.append(best)
        prev = best
    return ends


def map_line(notes: list[dict], idx: list[int], new_line: str, syllables: Callable[[str], int],
             g2p: Callable[[str], str], language: str = "English") -> tuple[list[dict], dict]:
    """Return replacement notes for one line (same total duration) and a small fit report."""
    words = tokenize(new_line, language)
    if not words:
        raise ValueError("no singable words in the new line (write numbers and symbols as words)")
    old_groups = _groups(notes, idx)
    old_syl = sum(max(1, syllables(notes[g[0]]["text"])) for g in old_groups)
    # syllables carried by each voiced note: a word's syllables spread evenly over the notes it is held on
    weight_by_idx = {}
    for g in old_groups:
        s = max(1, syllables(notes[g[0]]["text"]))
        for i in g:
            weight_by_idx[i] = s / len(g)
    line = [dict(notes[i]) for i in idx]
    weights = [0.0 if _is_rest(line[k]) else weight_by_idx.get(i, 1.0) for k, i in enumerate(idx)]
    # more new words than notes: split the longest note in two (same pitch), as a singer would
    splits = 0
    while sum(1 for n in line if not _is_rest(n)) < len(words):
        j = max((k for k, n in enumerate(line) if not _is_rest(n)), key=lambda k: line[k]["dur"])
        if line[j]["dur"] < MIN_SPLIT_S:
            raise ValueError(f"too many words for this line: {len(words)} words but only "
                             f"{sum(1 for n in line if not _is_rest(n))} notes and none long enough to split; use fewer words")
        half = dict(line[j], dur=line[j]["dur"] / 2)
        line[j:j + 1] = [half, dict(half)]
        weights[j:j + 1] = [weights[j] / 2, weights[j] / 2]
        splits += 1
    voiced = [k for k, n in enumerate(line) if not _is_rest(n)]
    new_syl = [max(1, syllables(w)) for w in words]
    ends = _place(words, [weights[k] for k in voiced], new_syl)
    start = 0
    short = []
    for w, end in zip(words, ends):
        ph = g2p(w)
        # SoulX writes a note's phonemes only if the note has room for them (phonemes + 3 frames); otherwise the word
        # is silently skipped. Report those so the line can be reworded.
        n_ph = len(ph[3:].split("-")) if ph.startswith("en_") else 1
        if line[voiced[start]]["dur"] < (n_ph + 3) * FRAME_S:
            short.append(w)
        for q in range(start, end):
            k = voiced[q]
            line[k]["text"] = w
            line[k]["ph"] = ph
            line[k]["type"] = 2 if q == start else 3
        start = end
    report = {"old_syllables": old_syl, "new_syllables": sum(new_syl), "new_words": len(words),
              "notes": len(voiced), "split_notes": splits}
    if short:
        report["too_short"] = short
    return line, report


def mute_line(notes: list[dict], idx: list[int]) -> list[dict]:
    out = []
    for i in idx:
        n = dict(notes[i])
        n.update(text=SP, ph=SP, pitch=0, type=1)
        out.append(n)
    return out


def apply_lyrics(meta: list[dict], new_lines: dict[int, Optional[str]], syllables: Callable[[str], int],
                 g2p: Callable[[str], str], language: str = "English", gap_s: float = GAP_S,
                 keep_range: Optional[tuple[float, float]] = None) -> tuple[list[dict], list[dict]]:
    """new_lines: phrase number -> new text, "=" (or missing) keeps the original words, "-" mutes the line.
    keep_range (seconds): only segments overlapping it are returned (for a quick preview of one section).
    Returns (new metadata, per-line report)."""
    out_meta, reports, n = [], [], 0
    for seg in meta:
        notes = _notes(seg)
        seg_t0 = float(seg["time"][0]) / 1000
        in_range = not keep_range or not (float(seg["time"][1]) / 1000 <= keep_range[0] or seg_t0 >= keep_range[1])
        out_index = len(out_meta) if in_range else None      # where this segment lands in the returned list
        lines = split_lines(notes, gap_s)
        replace: dict[int, list[dict]] = {}
        muted_spans: list[tuple[float, float]] = []
        starts, acc = [], 0.0
        for nt in notes:
            starts.append(acc)
            acc += nt["dur"]
        for idx in lines:
            n += 1
            text = new_lines.get(n)
            if text is None or text.strip() in ("", "="):
                reports.append({"n": n, "kept": True})
                continue
            if text.strip() == "-":
                replace[idx[0]] = mute_line(notes, idx)
                muted_spans.append((starts[idx[0]], starts[idx[-1]] + notes[idx[-1]]["dur"]))
                reports.append({"n": n, "muted": True})
            else:
                try:
                    new_notes, rep = map_line(notes, idx, text, syllables, g2p, language)
                except ValueError as exc:      # keep the original words on this line rather than failing the song
                    reports.append({"n": n, "kept": True, "error": str(exc)})
                    continue
                replace[idx[0]] = new_notes
                # where the line sits (absolute seconds; the new notes keep the line's exact length) for the word check
                reports.append({"n": n, **rep, "text": text.strip(), "seg": out_index,
                                "start": round(seg_t0 + starts[idx[0]], 3),
                                "end": round(seg_t0 + starts[idx[-1]] + notes[idx[-1]]["dur"], 3)})
            for i in idx[1:]:
                replace[i] = []
        if not in_range:
            continue
        rebuilt = []
        for i, note in enumerate(notes):
            if i in replace:
                rebuilt.extend(replace[i])
            else:
                rebuilt.append(note)
        packed = _pack(seg, rebuilt)
        if muted_spans:
            f0 = packed.get("f0", "").split()
            for a, b in muted_spans:
                for f in range(int(a / FRAME_S), min(len(f0), int(b / FRAME_S) + 1)):
                    f0[f] = "0.0"
            packed["f0"] = " ".join(f0)
        out_meta.append(packed)
    return out_meta, reports


# ------------------------------------------------------------------ syllables without a model (tests, UI hints)
def rough_syllables(word: str) -> int:
    w = word.lower().strip("'")
    if not w:
        return 0
    if re.fullmatch(r"[一-鿿]", w):
        return 1
    w = re.sub(r"'s$|'d$|'ll$|'ve$|'re$|'m$|n't$", "", w) or w
    groups = re.findall(r"[aeiouy]+", w)
    count = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and count > 1:
        count -= 1
    if w.endswith("ed") and not w.endswith(("ted", "ded")) and count > 1:
        count -= 1
    return max(1, count)
