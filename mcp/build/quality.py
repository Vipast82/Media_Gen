"""5.52.0: the quality system (claude/media-gen-quality-design-2026-12-18.md in the project).

Every tool can run at a quality level: "fast" (one take, today's defaults), "standard" (one take, all checks) or
"best" (several candidates, judged against each other, the winner kept and the runners-up saved as alternates).
The level comes from the call (quality_level=...) or the console setting (prefs "quality", default "best").

Pictures are judged by the prompt LLM's vision model (Strata, on its own GPUs, so the judging costs the 4060 Ti
nothing): all candidates on one lettered contact sheet, scored on a rubric (match to the brief, flaws and how bad
they are, look), and when the top two are close, a side-by-side look at both in more detail decides. When the judge
cannot be asked, sharpness picks, and the job says so.
"""
from __future__ import annotations

import base64
import io
import logging
import math
from pathlib import Path
from typing import Callable, Optional, Sequence

log = logging.getLogger("media-mcp.quality")

LEVELS = ("best", "standard", "fast")
DEFAULT_LEVEL = "best"
# candidates per tool at the best level (standard and fast: one)
CANDIDATES = {"generate_image": 4, "edit_image": 3, "create_character_sheet": 2,
              # 5.53: audio, judged by the singer service's CPU judges (speaker match, Audiobox Aesthetics, CLAP)
              "generate_speech": 3, "generate_dialogue": 3, "generate_sfx": 4, "generate_bgm": 2, "generate_music": 2}
SLOW_MUSIC_ENGINES = ("minimax", "yue2")     # 15-20 min a song on the 4060 Ti: one take until measured
SHEET_TILE = 640              # px, the longer side of each candidate on the contact sheet
PAIR_SIDE = 1024              # px, the longer side of each picture in the close look
CLOSE_CALL = 1.0              # composite points: closer than this and the close look decides
W_MATCH, W_CLEAN, W_LOOK = 0.45, 0.35, 0.20
RANK_BONUS = 1.5              # points for first place in the judge's own ranking (5.52.1: its scores bunch up)


def resolve_level(asked: Optional[str], setting: Optional[str]) -> str:
    """The level a job runs at: the call's own choice, else the console setting, else best."""
    for v in (asked, setting):
        if v in LEVELS:
            return v
    return DEFAULT_LEVEL


def candidate_count(tool: str, level: str) -> int:
    return CANDIDATES.get(tool, 1) if level == "best" else 1


# ------------------------------------------------------------------ cheap measures (no model)
def sharpness(path) -> float:
    """Variance of the Laplacian of the grey picture at 512 px: higher is crisper. 0 when unreadable."""
    try:
        import numpy as np
        from PIL import Image
        im = Image.open(path).convert("L")
        im.thumbnail((512, 512))
        a = np.asarray(im, dtype=np.float32)
        lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
        return float(lap.var())
    except Exception:  # noqa: BLE001
        return 0.0


def _rank_norm(values: Sequence[float]) -> list:
    """0..1 by rank (ties share), so one very sharp noise picture cannot dominate."""
    order = sorted(set(values))
    if len(order) < 2:
        return [0.5 for _ in values]
    return [order.index(v) / (len(order) - 1) for v in values]


# ------------------------------------------------------------------ pictures for the judge
def _letters(n: int) -> list:
    return [chr(ord("A") + i) for i in range(n)]


def _jpeg_url(im) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def contact_sheet(paths: Sequence, tile: int = SHEET_TILE, labels: Optional[Sequence[str]] = None):
    """The candidates side by side (2 per row from 3 up), each with a big letter in its corner."""
    from PIL import Image, ImageDraw, ImageFont
    labels = list(labels or _letters(len(paths)))
    ims = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((tile, tile))
        ims.append(im)
    cols = len(ims) if len(ims) <= 2 else 2
    rows = math.ceil(len(ims) / cols)
    cw, ch = max(i.width for i in ims), max(i.height for i in ims)
    pad = 12
    sheet = Image.new("RGB", (cols * (cw + pad) + pad, rows * (ch + pad) + pad), (128, 128, 128))
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 44)
    except OSError:
        font = ImageFont.load_default()
    for i, im in enumerate(ims):
        x = pad + (i % cols) * (cw + pad) + (cw - im.width) // 2
        y = pad + (i // cols) * (ch + pad) + (ch - im.height) // 2
        sheet.paste(im, (x, y))
        d.rectangle([x, y, x + 64, y + 60], fill=(0, 0, 0))
        d.text((x + 14, y + 6), labels[i], fill=(255, 255, 0), font=font)
    return sheet


def pair_view(a, b, side: int = PAIR_SIDE):
    from PIL import Image, ImageDraw, ImageFont
    ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    ia.thumbnail((side, side))
    ib.thumbnail((side, side))
    pad = 12
    out = Image.new("RGB", (ia.width + ib.width + 3 * pad, max(ia.height, ib.height) + 2 * pad), (128, 128, 128))
    out.paste(ia, (pad, pad))
    out.paste(ib, (2 * pad + ia.width, pad))
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 36)
    except OSError:
        font = ImageFont.load_default()
    for x, t in ((pad, "LEFT"), (2 * pad + ia.width, "RIGHT")):
        d.rectangle([x, pad, x + 130, pad + 50], fill=(0, 0, 0))
        d.text((x + 10, pad + 6), t, fill=(255, 255, 0), font=font)
    return out


JUDGE_SYSTEM = """You are a strict art director choosing the best of several AI-made pictures for one brief.
The pictures are on one sheet, each marked with a yellow letter in its top-left corner.{refs}
For every letter give:
  match: 0-10, how completely and exactly it shows what the brief asks (subjects, how many, actions, setting, style,
         any written text spelled right{refmatch})
  flaws: short list of visible defects (extra or missing fingers or limbs, broken anatomy, melted or doubled faces,
         garbled text, duplicated or merged objects, smears, noise, cut-off subject, wrong colours); [] if none
  severity: 0-10, how much the flaws spoil it (0 none, 3 small, 6 obvious, 10 ruined)
  look: 0-10, composition, lighting, detail and finish
Use the whole scale: 10 is flawless professional work, a typical good AI picture is 6-8, and pictures of the same
brief must not all get the same numbers. Look closely at hands, faces, eyes, small objects and any lettering.
Then rank every letter from best to worst.
Answer only with JSON: {{"pictures": {{"A": {{"match": 0, "flaws": [], "severity": 0, "look": 0}}, ...}},
"ranking": ["A", ...], "best": "A", "why": "<one short sentence>"}}"""

PAIR_SYSTEM = """You are a strict art director. Two AI-made pictures for the same brief are side by side, marked LEFT
and RIGHT.{refs} Look closely at faces, hands, text and small details, then say which one is better for the brief.
Answer only with JSON: {{"better": "left" | "right" | "same", "why": "<one short sentence>"}}"""


def _refs_text(n_refs: int, ref_note: str) -> tuple:
    if not n_refs:
        return "", ""
    what = ref_note or "the reference picture(s) the result must stay true to"
    return (f"\nBefore the sheet you get {n_refs} reference picture(s): {what}.",
            "; and how faithfully it keeps the reference's character, face, outfit and colours")


def judge_pictures(paths: Sequence, brief: str, ask: Optional[Callable] = None, refs: Sequence = (),
                   ref_note: str = "") -> dict:
    """Rank candidate pictures for a brief. ask(system, content, max_tokens) -> dict is the vision LLM call (None:
    judge with sharpness only). Returns {"order": [indexes best first], "scores": [...], "details": [...],
    "judge": "...", "why": "...", "close_look": bool}."""
    n = len(paths)
    sharp = [sharpness(p) for p in paths]
    sharp_r = _rank_norm(sharp)
    out = {"judge": "sharpness only", "why": "", "close_look": False,
           "details": [{"sharpness": round(s, 1)} for s in sharp]}
    if n == 1:
        out.update(order=[0], scores=[None])
        return out
    scores = [round(3.0 * r, 2) for r in sharp_r]            # fallback: sharpness alone, scaled like a tie-break
    if ask is not None:
        try:
            letters = _letters(n)
            refs_line, refmatch = _refs_text(len(refs), ref_note)
            content = []
            for r in refs:
                from PIL import Image
                im = Image.open(r)
                im.thumbnail((SHEET_TILE, SHEET_TILE))
                content.append({"type": "image_url", "image_url": {"url": _jpeg_url(im)}})
            content.append({"type": "image_url", "image_url": {"url": _jpeg_url(contact_sheet(paths))}})
            content.append({"type": "text", "text": f"The brief: {brief.strip()[:1500]}"})
            ans = ask(JUDGE_SYSTEM.format(refs=refs_line, refmatch=refmatch), content, 1500) or {}
            pics = ans.get("pictures") or {}
            got = 0
            for i, L in enumerate(letters):
                v = pics.get(L) or pics.get(L.lower()) or {}
                if not isinstance(v, dict) or "match" not in v:
                    continue
                m = _num(v.get("match"))
                sev = _num(v.get("severity"))
                look = _num(v.get("look"))
                comp = W_MATCH * m + W_CLEAN * (10 - sev) + W_LOOK * look + 0.3 * sharp_r[i]
                rank = [str(x).strip().upper()[:1] for x in (ans.get("ranking") or [])]
                if sorted(rank) == letters and len(rank) == n:     # a full, valid ranking: worth up to 1.5 points
                    comp += RANK_BONUS * (n - 1 - rank.index(L)) / (n - 1)
                scores[i] = round(comp, 2)
                flaws = [str(f)[:80] for f in (v.get("flaws") or []) if str(f).strip()][:6]
                out["details"][i].update(match=m, severity=sev, look=look, flaws=flaws)
                got += 1
            if got == n:
                out["judge"] = "vision rubric"
                out["why"] = str(ans.get("why") or "")[:200]
                best_letter = str(ans.get("best") or "").strip().upper()[:1]
                if best_letter in letters:
                    bi = letters.index(best_letter)
                    if scores[bi] >= max(scores) - CLOSE_CALL:       # the judge's own pick wins a close call
                        scores[bi] = round(max(scores) + 0.01, 2)
            else:
                scores = [round(3.0 * r, 2) for r in sharp_r]
                out["why"] = f"the judge scored {got} of {n} pictures; sharpness picked"
        except Exception as exc:  # noqa: BLE001
            log.warning("picture judge failed: %s", exc)
            out["why"] = f"the judge did not answer ({str(exc)[:80]}); sharpness picked"
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    if ask is not None and out["judge"] == "vision rubric" and scores[order[0]] - scores[order[1]] < CLOSE_CALL:
        try:
            a, b = order[0], order[1]
            refs_line, _ = _refs_text(len(refs), ref_note)
            content = []
            for r in refs:
                from PIL import Image
                im = Image.open(r)
                im.thumbnail((SHEET_TILE, SHEET_TILE))
                content.append({"type": "image_url", "image_url": {"url": _jpeg_url(im)}})
            content.append({"type": "image_url", "image_url": {"url": _jpeg_url(pair_view(paths[a], paths[b]))}})
            content.append({"type": "text", "text": f"The brief: {brief.strip()[:1500]}"})
            ans = ask(PAIR_SYSTEM.format(refs=refs_line), content, 400) or {}
            better = str(ans.get("better") or "").strip().lower()
            out["close_look"] = True
            if better == "right":
                order[0], order[1] = b, a
                out["why"] = str(ans.get("why") or out["why"])[:200]
            elif better == "left":
                out["why"] = str(ans.get("why") or out["why"])[:200]
        except Exception as exc:  # noqa: BLE001
            log.warning("close look failed: %s", exc)
    out.update(order=order, scores=scores)
    return out


def _num(v) -> float:
    try:
        return max(0.0, min(10.0, float(v)))
    except (TypeError, ValueError):
        return 5.0


def summary(report: dict, n: int, labels: Optional[Sequence[str]] = None) -> str:
    """One line for the job's notes."""
    if n <= 1:
        return ""
    labels = list(labels or [f"take {i + 1}" for i in range(n)])
    win = report["order"][0]
    d = report["details"][win]
    bits = [f"best of {n} ({report['judge']}): kept {labels[win]}"]
    if "match" in d:
        bits.append(f"match {d['match']:g}/10, flaws {d['severity']:g}/10, look {d['look']:g}/10")
    if report.get("close_look"):
        bits.append("close call settled side by side")
    if report.get("why"):
        bits.append(report["why"].rstrip("."))
    return "; ".join(bits) + "."


# ------------------------------------------------------------------ audio (5.53)
def audio_score(kind: str, s: dict, wer: Optional[float] = None) -> Optional[float]:
    """One number per take from the judges' scores (see the singer's audio_judge.py), higher is better; None when
    nothing was scored.
      speech: speaker match to the voice clip (x20: 0.03 of cosine is worth 0.6) + production quality, minus the
              words check's error rate (x10)
      sfx / bgm: text match (CLAP cosine x10) + production quality
      music: production quality + content enjoyment"""
    if not s:
        return None
    aes = s.get("aes") or {}
    pq, ce = aes.get("PQ"), aes.get("CE")
    if kind == "speech":
        parts = []
        if s.get("speaker") is not None:
            parts.append(20.0 * float(s["speaker"]))
        if pq is not None:
            parts.append(float(pq))
        if not parts:
            return None
        return round(sum(parts) - 10.0 * float(wer or 0.0), 3)
    if kind in ("sfx", "bgm"):
        parts = ([10.0 * float(s["clap"])] if s.get("clap") is not None else []) + ([float(pq)] if pq is not None else [])
        return round(sum(parts), 3) if parts else None
    parts = [float(x) for x in (pq, ce) if x is not None]
    return round(sum(parts), 3) if parts else None


def rank_takes(kind: str, scores: Sequence, wers: Optional[Sequence] = None, wer_limit: float = 0.25) -> list:
    """Order of takes, best first. Speech: a take whose words check is over the limit only wins when every take is;
    then judge scores; ties keep the first take."""
    n = len(scores)
    wers = list(wers) if wers is not None else [None] * n
    ok = [w is None or w <= wer_limit for w in wers]
    vals = [audio_score(kind, scores[i], wers[i]) for i in range(n)]

    def key(i):
        return (0 if ok[i] else 1, -(vals[i] if vals[i] is not None else -1e9), i)
    return sorted(range(n), key=key)
