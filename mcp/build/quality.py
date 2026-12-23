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
import json
import io
import logging
import math
from pathlib import Path
from typing import Callable, Optional, Sequence

log = logging.getLogger("media-mcp.quality")

LEVELS = ("best", "standard", "fast")
DEFAULT_LEVEL = "best"
# candidates per tool at the best level (standard and fast: one)
CANDIDATES = {"generate_image": 4, "edit_image": 3, "relight_image": 2, "create_character_sheet": 2,
              # 5.53: audio, judged by the singer service's CPU judges (speaker match, Audiobox Aesthetics, CLAP)
              "generate_speech": 3, "generate_dialogue": 3, "generate_sfx": 4, "generate_bgm": 2, "generate_music": 2,
              # 5.54: short video clips, judged as frame strips
              "generate_video": 2}
VIDEO_BEST_MAX_S = 10.0       # longer clips stay at one take (4-5 min a clip on the 4060 Ti)
STRIP_FRAMES = 6
SLOW_MUSIC_ENGINES = ("minimax", "yue2")     # 15-20 min a song on the 4060 Ti: one take until measured
SLOW_MUSIC_WORKFLOWS = ("minimax_music", "yue2")
SLOW_MUSIC_SECONDS = 90.0     # 5.61.1: a 45 s MiniMax take renders in about 2 min (live); longer songs stay at one take
SHEET_TILE = 640              # px, the longer side of each candidate on the contact sheet
PAIR_SIDE = 1024              # px, the longer side of each picture in the close look
CLOSE_CALL = 1.0              # composite points: closer than this and the close look decides
W_MATCH, W_CLEAN, W_LOOK = 0.45, 0.35, 0.20
DEFAULT_WEIGHTS = {"image": (W_MATCH, W_CLEAN, W_LOOK), "video": (W_MATCH, W_CLEAN, W_LOOK)}
WEIGHTS_FILE = None           # 5.60: set by bench.init; weights fitted to Victor's votes on the compare page


def weights(kind: str) -> tuple:
    """(match, clean, look) for "image" or "video": fitted ones when the compare page has enough votes."""
    try:
        if WEIGHTS_FILE is not None and WEIGHTS_FILE.is_file():
            w = (json.loads(WEIGHTS_FILE.read_text()) or {}).get(kind)
            if w:
                return float(w["match"]), float(w["clean"]), float(w["look"])
    except Exception:  # noqa: BLE001
        pass
    return DEFAULT_WEIGHTS.get(kind, DEFAULT_WEIGHTS["image"])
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


def _open_rgb(path):
    """5.63.0: a picture for the judge. A cut-out is laid on mid-grey: convert("RGB") alone dropped the alpha and
    showed the judge the picture before the cut, so a take with a broken cut-out could win."""
    from PIL import Image
    im = Image.open(path)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (128, 128, 128, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def contact_sheet(paths: Sequence, tile: int = SHEET_TILE, labels: Optional[Sequence[str]] = None,
                  cols: Optional[int] = None):
    """The candidates side by side (2 per row from 3 up; cols=1 stacks them, for video strips), each with a big
    letter in its corner."""
    from PIL import Image, ImageDraw, ImageFont
    labels = list(labels or _letters(len(paths)))
    ims = []
    for p in paths:
        im = _open_rgb(p)
        im.thumbnail((tile, tile))
        ims.append(im)
    cols = cols or (len(ims) if len(ims) <= 2 else 2)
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
    ia, ib = _open_rgb(a), _open_rgb(b)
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
Left and right always mean the subject's own: a figure facing the camera has its right hand on the viewer's left.
Then rank every letter from best to worst.
Answer only with JSON: {{"pictures": {{"A": {{"match": 0, "flaws": [], "severity": 0, "look": 0}}, ...}},
"ranking": ["A", ...], "best": "A", "why": "<one short sentence>"}}"""

PAIR_SYSTEM = """You are a strict art director. Two AI-made pictures for the same brief are side by side, marked LEFT
and RIGHT.{refs} Look closely at faces, hands, text and small details, then say which one is better for the brief.
LEFT and RIGHT only name the two pictures; for hands and sides, left and right always mean the subject's own: a figure facing the camera has its right hand on the viewer's left.
Answer only with JSON: {{"better": "left" | "right" | "same", "why": "<one short sentence>"}}"""


VIDEO_SYSTEM = """You are a strict film editor choosing the best of several AI-made video clips for one brief.
Each clip is shown as one row of {frames} frames in time order, left to right, marked with a yellow letter.{refs}
For every letter give:
  match: 0-10, how completely it shows what the brief asks (subjects, action and motion, camera, setting, style{refmatch})
  flaws: short list of visible defects (faces or bodies melting or changing between frames, extra or missing limbs,
         objects appearing or vanishing, broken hands, warped background, no motion where motion was asked, garbled
         text); [] if none
  severity: 0-10, how much the flaws spoil it (0 none, 3 small, 6 obvious, 10 ruined)
  look: 0-10, composition, lighting, detail and how natural the motion reads across the frames
Use the whole scale: 10 is flawless, a typical good AI clip is 6-8. Compare the same subject across frames: a face or
outfit that changes between frames is a serious flaw. Left and right always mean the subject's own: a figure facing the camera has its right hand on the viewer's left. Then rank every letter from best to worst.
Answer only with JSON: {{"pictures": {{"A": {{"match": 0, "flaws": [], "severity": 0, "look": 0}}, ...}},
"ranking": ["A", ...], "best": "A", "why": "<one short sentence>"}}"""

VIDEO_PAIR_SYSTEM = """You are a strict film editor. Two AI-made clips for the same brief are shown as two rows of
frames in time order, the top row marked LEFT and the bottom row RIGHT.{refs} Look for faces or bodies that change
between frames, broken hands, objects that appear or vanish, and motion that does not match the brief, then say which
clip is better. LEFT and RIGHT here only name the two rows; for hands and sides, left and right always mean the subject's own: a figure facing the camera has its right hand on the viewer's left.
Answer only with JSON: {{"better": "left" | "right" | "same", "why": "<one short sentence>"}}"""


FLAW_SYSTEM = """You are a strict film editor checking one AI-made video clip for a fault that re-rendering a short
stretch of it could fix. The frames are in time order, left to right and top to bottom, each marked with its time in
seconds. The brief is given.{refs}
Look for: a face or body that melts, warps or changes identity; hands or fingers that smear, multiply or vanish;
limbs appearing or disappearing; objects that morph, appear or vanish; a sudden jump or glitch. Ignore small softness,
ordinary motion blur and anything that is the same in every frame (that is not fixable by re-rendering a stretch).
Answer only with JSON: {{"flaw": true or false, "severity": 0-10 (6 obvious, 10 ruined), "start": <seconds where it
begins>, "end": <seconds where it is over>, "what": "<the fault, under 20 words>"}}"""


def timed_sheet(frames: Sequence, times: Sequence[float], cols: int = 4, tile: int = 360):
    """Frames in a grid, each marked with its time in seconds."""
    from PIL import Image, ImageDraw
    ims = [Image.open(f).convert("RGB") for f in frames]
    if not ims:
        return Image.new("RGB", (64, 36))
    k = tile / max(ims[0].size)
    w, h = int(ims[0].width * k), int(ims[0].height * k)
    rows = -(-len(ims) // cols)
    sheet = Image.new("RGB", (cols * w, rows * h), (16, 16, 16))
    d = ImageDraw.Draw(sheet)
    for i, (im, t) in enumerate(zip(ims, times)):
        x, y = (i % cols) * w, (i // cols) * h
        sheet.paste(im.resize((w, h)), (x, y))
        d.rectangle((x, y, x + 64, y + 22), fill=(0, 0, 0))
        d.text((x + 5, y + 4), f"{t:.1f} s", fill=(255, 230, 0))
    return sheet


def find_flaw(frames: Sequence, times: Sequence[float], brief: str, ask: Optional[Callable],
              refs: Sequence = ()) -> Optional[dict]:
    """5.59: the worst fixable fault in one clip as {"start", "end", "what", "severity"}, or None (clean, minor, or the
    judge cannot be asked)."""
    if ask is None or not frames:
        return None
    try:
        system = FLAW_SYSTEM.format(refs=(" The first picture is the start picture the clip begins from."
                                          if refs else ""))
        content = []
        for r in refs[:1]:
            from PIL import Image
            im = Image.open(r).convert("RGB")
            im.thumbnail((512, 512))
            content.append({"type": "image_url", "image_url": {"url": _jpeg_url(im)}})
        content.append({"type": "image_url", "image_url": {"url": _jpeg_url(timed_sheet(frames, times))}})
        content.append({"type": "text", "text": f"The brief: {brief.strip()[:1200]}"})
        ans = ask(system, content, 400) or {}
        flaw = ans.get("flaw")
        if isinstance(flaw, str):
            flaw = flaw.strip().lower() in ("true", "yes")
        sev = _num(ans.get("severity"))
        if not flaw or sev < REPAIR_MIN_SEVERITY:
            return None
        start, end = _num(ans.get("start")), _num(ans.get("end"))
        if end <= start:
            end = start + 0.5
        return {"start": start, "end": end, "what": str(ans.get("what") or "")[:160], "severity": sev}
    except Exception:  # noqa: BLE001
        return None


JUMP_RATIO = 6.0          # 5.61.1: a frame-to-frame change this many times the clip's median change...
JUMP_MIN = 8.0            # ...and at least this big (mean absolute grey difference, 0-255, at 64x36) is a "jump"
JUMP_EDGE_S = 0.15        # the first and last instants are left out (fades, encoder start-up)


def frame_jumps(video, max_jumps: int = 3) -> list:
    """5.61.1: sudden frame-to-frame jumps in one clip (a flash frame, a pop, an unwanted cut), found without any
    model: every frame at 64x36 grey, the mean change from the frame before, and changes far above the clip's own
    median. Returns [{"t": seconds, "ratio": size against the median, "snap_back": the next frame returns to the one
    before (a single bad frame)}], biggest first; [] when the clip is smooth or cannot be read."""
    try:
        import subprocess
        import numpy as np
        w, h = 64, 36
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=avg_frame_rate", "-of", "csv=p=0", str(video)], capture_output=True, text=True)
        num, _, den = (probe.stdout.strip() or "24/1").partition("/")
        fps = float(num) / float(den or 1) if float(den or 1) else 24.0
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"scale={w}:{h}:flags=area,format=gray",
                              "-f", "rawvideo", "-"], capture_output=True, timeout=300).stdout
        n = len(raw) // (w * h)
        if n < 8:
            return []
        f = np.frombuffer(raw[:n * w * h], np.uint8).reshape(n, h, w).astype(np.float32)
        d = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))           # d[i]: frame i+1 against frame i
        med = float(np.median(d)) or 0.01
        edge = int(JUMP_EDGE_S * fps)
        out = []
        for i in range(edge, len(d) - edge):
            if d[i] >= JUMP_MIN and d[i] >= JUMP_RATIO * med:
                back = float(np.abs(f[i + 2] - f[i]).mean()) if i + 2 < n else d[i]
                out.append({"t": round((i + 1) / fps, 3), "ratio": round(float(d[i]) / med, 1),
                            "snap_back": back < 0.5 * float(d[i])})
        keep = []
        for j in out:                       # one entry per moment: a flash frame is a jump in and a jump out
            near = next((k for k in keep if abs(j["t"] - k["t"]) <= 0.25), None)
            if near is None:
                keep.append(j)
            else:
                near["ratio"] = max(near["ratio"], j["ratio"])
                near["snap_back"] = near["snap_back"] or j["snap_back"]
        keep.sort(key=lambda j: -j["ratio"])
        return keep[:max_jumps]
    except Exception:  # noqa: BLE001
        return []


BIAS_FILE = None              # 5.61.2: set by bench.init; how often each kind of pairwise judgement splits


def _note_order(kind: str, outcome: str) -> None:
    """Count one both-ways judgement (agree / split / tie) for kind; a split means the judge was guessing."""
    if not BIAS_FILE or not kind:
        return
    try:
        import threading
        global _bias_lock
        try:
            _bias_lock
        except NameError:
            _bias_lock = threading.Lock()
        with _bias_lock:
            p = Path(BIAS_FILE)
            data = json.loads(p.read_text()) if p.is_file() else {}
            row = data.setdefault(kind, {"agree": 0, "split": 0, "tie": 0})
            row[outcome] = int(row.get(outcome, 0)) + 1
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1))
            tmp.replace(p)
    except Exception:  # noqa: BLE001
        pass


def both_orders(ask_once: Callable[[bool], dict], kind: str = "") -> tuple:
    """5.61.2: a pairwise judgement asked with the two sides both ways round, against the judge's side bias. ask_once
    (swapped) shows A on the LEFT when swapped is False and on the RIGHT when it is True, and returns the judge's
    answer ({"better": "left"|"right"|"same", "why": ...}). Returns ("a" | "b" | None, why): a side wins only when it
    wins both times; a tie, a split or no answer is None (the caller keeps what it had)."""
    first = ask_once(False) or {}
    v1 = str(first.get("better", "")).strip().lower()
    if v1 not in ("left", "right"):
        _note_order(kind, "tie")
        return None, str(first.get("why") or "")[:200]
    second = ask_once(True) or {}
    v2 = str(second.get("better", "")).strip().lower()
    win1 = "a" if v1 == "left" else "b"
    win2 = "a" if v2 == "right" else "b" if v2 == "left" else None
    if win2 == win1:
        _note_order(kind, "agree")
        return win1, str(first.get("why") or second.get("why") or "")[:200]
    _note_order(kind, "split")
    return None, "the judge changed its pick when the sides were swapped"


def compare_clips(before_frames: Sequence, after_frames: Sequence, brief: str, ask: Optional[Callable]) -> str:
    """'after' when the judge prefers the repaired stretch, else 'before' (also on a tie or when it cannot be asked)."""
    if ask is None or not before_frames or not after_frames:
        return "before"
    try:
        from PIL import Image
        strips = (frame_strip(before_frames), frame_strip(after_frames))

        def once(swapped: bool) -> dict:
            top, bottom = (strips[1], strips[0]) if swapped else strips
            w = max(top.width, bottom.width)
            both = Image.new("RGB", (w, top.height + bottom.height + 8), (0, 0, 0))
            both.paste(top, (0, 0))
            both.paste(bottom, (0, top.height + 8))
            content = [{"type": "image_url", "image_url": {"url": _jpeg_url(both)}},
                       {"type": "text", "text": f"The brief: {brief.strip()[:1200]}"}]
            return ask(VIDEO_PAIR_SYSTEM.format(refs=""), content, 300) or {}
        win, _why = both_orders(once, "video repair")  # 5.61.2: the repair has to win with the rows both ways round
        return "after" if win == "b" else "before" if win == "a" else "undecided"     # 5.61.3: a split is not "before"
    except Exception:  # noqa: BLE001
        return "before"


def frame_strip(frames: Sequence, height: int = 288):
    """A clip's frames in one row, in time order."""
    from PIL import Image
    ims = []
    for f in frames:
        im = Image.open(f).convert("RGB")
        im = im.resize((max(1, round(im.width * height / im.height)), height))
        ims.append(im)
    strip = Image.new("RGB", (sum(i.width for i in ims) + 6 * (len(ims) - 1), height), (40, 40, 40))
    x = 0
    for im in ims:
        strip.paste(im, (x, 0))
        x += im.width + 6
    return strip


def motion_level(frames: Sequence) -> float:
    """Mean absolute change between consecutive frames (0-255 grey, at 160 px): near 0 is a frozen clip."""
    import numpy as np
    from PIL import Image
    prev, diffs = None, []
    for f in frames:
        im = Image.open(f).convert("L")
        im.thumbnail((160, 160))
        a = np.asarray(im, dtype=np.float32)
        if prev is not None and prev.shape == a.shape:
            diffs.append(float(np.abs(a - prev).mean()))
        prev = a
    return round(sum(diffs) / len(diffs), 2) if diffs else 0.0


FROZEN_MOTION = 0.6           # below this the clip is treated as frozen (a hard flaw)
REPAIR_MIN_SEVERITY = 6.0     # 5.59: only an obvious fault is worth a Retake of its stretch
REPAIR_FRAMES = 12


EXTEND_SYSTEM = """You check a picture that was widened by an AI painter. Inside the RED frame is the original photo;
everything outside the red frame was newly painted to extend it. Look only at the newly painted parts.
They must be plain continuation of the surroundings (wall, floor, sky, furniture, scenery).
A FAIL is any of: a person or part of a person (arm, hand, sleeve, shoulder, head, hair) in the new parts; a second
copy of the subject or of anything the subject wears or holds; a body part of the subject that ends in the wrong place
or grows into the new parts the wrong way; text or a logo; a clear seam, smear or a change of lighting at the frame.
Answer only with JSON: {"clean": true or false, "problem": "<what and where, under 25 words, empty when clean>"}"""


def extension_view(path, box: Sequence[int], side: int = 1024):
    """The widened picture with a red frame around the original photo's area (box = left, top, right, bottom)."""
    from PIL import Image, ImageDraw
    im = Image.open(path).convert("RGB")
    k = min(1.0, side / max(im.size))
    im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))))
    d = ImageDraw.Draw(im)
    l, t, r, b = (int(v * k) for v in box)
    w = max(3, int(min(im.size) / 160))
    d.rectangle((l, t, r - 1, b - 1), outline=(255, 0, 0), width=w)
    return im


def check_extension(path, box: Sequence[int], ask: Optional[Callable]) -> dict:
    """5.59: {"clean": bool|None, "problem": str}. None when the judge cannot be asked (the caller keeps the picture)."""
    if ask is None:
        return {"clean": None, "problem": ""}
    try:
        content = [{"type": "image_url", "image_url": {"url": _jpeg_url(extension_view(path, box))}},
                   {"type": "text", "text": "Is everything outside the red frame clean?"}]
        ans = ask(EXTEND_SYSTEM, content, 300) or {}
        clean = ans.get("clean")
        if isinstance(clean, str):
            clean = clean.strip().lower() in ("true", "yes", "1")
        return {"clean": bool(clean) if clean is not None else None, "problem": str(ans.get("problem") or "")[:200]}
    except Exception as exc:  # noqa: BLE001
        return {"clean": None, "problem": f"judge failed: {exc}"[:200]}


def _refs_text(n_refs: int, ref_note: str) -> tuple:
    if not n_refs:
        return "", ""
    what = ref_note or "the reference picture(s) the result must stay true to"
    return (f"\nBefore the sheet you get {n_refs} reference picture(s): {what}.",
            "; and how faithfully it keeps the reference's character, face, outfit and colours")


def judge_pictures(paths: Sequence, brief: str, ask: Optional[Callable] = None, refs: Sequence = (),
                   ref_note: str = "", video: bool = False) -> dict:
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
            sheet = contact_sheet(paths, tile=1600, cols=1) if video else contact_sheet(paths)
            content.append({"type": "image_url", "image_url": {"url": _jpeg_url(sheet)}})
            content.append({"type": "text", "text": f"The brief: {brief.strip()[:1500]}"})
            system = (VIDEO_SYSTEM.format(frames=STRIP_FRAMES, refs=refs_line, refmatch=refmatch) if video
                      else JUDGE_SYSTEM.format(refs=refs_line, refmatch=refmatch))
            ans = ask(system, content, 1500) or {}
            pics = ans.get("pictures") or {}
            got = 0
            for i, L in enumerate(letters):
                v = pics.get(L) or pics.get(L.lower()) or {}
                if not isinstance(v, dict) or "match" not in v:
                    continue
                m = _num(v.get("match"))
                sev = _num(v.get("severity"))
                look = _num(v.get("look"))
                wm, wc, wl = weights("video" if video else "image")
                comp = wm * m + wc * (10 - sev) + wl * look + 0.3 * sharp_r[i]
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
            def once(swapped: bool) -> dict:
                l, r = (paths[b], paths[a]) if swapped else (paths[a], paths[b])
                pv = contact_sheet([l, r], tile=2000, cols=1, labels=["L", "R"]) if video else pair_view(l, r)
                c = list(content) + [{"type": "image_url", "image_url": {"url": _jpeg_url(pv)}},
                                     {"type": "text", "text": f"The brief: {brief.strip()[:1500]}"}]
                return ask((VIDEO_PAIR_SYSTEM if video else PAIR_SYSTEM).format(refs=refs_line), c, 400) or {}
            win, why = both_orders(once, "video close call" if video else "picture close call")   # 5.61.2: a split keeps the scores' order
            out["close_look"] = True
            if win == "b":
                order[0], order[1] = b, a
            if win and why:
                out["why"] = why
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
CLIP_LEVEL = 0.995          # 5.61.2: |sample| at or above this, in a run of CLIP_RUN or more, is clipped
CLIP_RUN = 3
CLIP_MAX_FRACTION = 0.0005  # more than 0.05 % of samples in clipped runs: audibly clipped
GAP_DB = -50.0              # a 50 ms window this quiet counts as silence
GAP_MAX_S = {"music": 2.5, "bgm": 3.0}     # an internal silence longer than this in a take is a dropout
DEFECT_PENALTY = 4.0        # points off a take's score per defect (about the spread between good and poor takes)


def audio_defects(path, kind: str) -> dict:
    """5.61.2: model-free checks on one take: clipping (runs of full-scale samples) and, for music and BGM, internal
    dropouts (a long silence away from the start and end). {"clipped": fraction of samples, "gap_s": longest internal
    silence, "defects": ["clipped", "dropout"]}; {} when the file cannot be read."""
    try:
        import subprocess
        import numpy as np
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
                             "-of", "csv=p=0", str(path)], capture_output=True, text=True)
        ch = max(1, int((pr.stdout.strip() or "1").split(",")[0]))
        # native channels and rate: ffmpeg's mono-to-stereo upmix is -3 dB and resampling smooths peaks (both hide clips)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-"],
                             capture_output=True, timeout=300).stdout
        x = np.frombuffer(raw[:len(raw) // (4 * ch) * (4 * ch)], np.float32).reshape(-1, ch)
        rate = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                   "stream=sample_rate", "-of", "csv=p=0", str(path)],
                                  capture_output=True, text=True).stdout.strip() or 48000)
        if len(x) < rate // 10:
            return {}
        hot = (np.abs(x) >= CLIP_LEVEL).any(axis=1).astype(np.int8)
        clipped = 0
        if hot.any():
            edges = np.diff(np.concatenate(([0], hot, [0])))
            starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
            runs = ends - starts
            clipped = int(runs[runs >= CLIP_RUN].sum())
        frac = clipped / len(x)
        out = {"clipped": round(frac, 6), "defects": []}
        if frac > CLIP_MAX_FRACTION:
            out["defects"].append("clipped")
        if kind in GAP_MAX_S:
            w = max(1, rate // 20)                               # 50 ms
            m = x.mean(axis=1)[: len(x) // w * w].reshape(-1, w)
            db = 20 * np.log10(np.sqrt((m ** 2).mean(axis=1)) + 1e-9)
            quiet = db < GAP_DB
            loud = np.where(~quiet)[0]
            gap = 0.0
            if len(loud) > 1:                                    # only between the first and last sound
                inner = quiet[loud[0]:loud[-1] + 1].astype(np.int8)
                e = np.diff(np.concatenate(([0], inner, [0])))
                lens = np.where(e == -1)[0] - np.where(e == 1)[0]
                gap = float(lens.max()) * 0.05 if len(lens) else 0.0
            out["gap_s"] = round(gap, 2)
            if gap > GAP_MAX_S[kind]:
                out["defects"].append("dropout")
        return out
    except Exception:  # noqa: BLE001
        return {}


def audio_score(kind: str, s: dict, wer: Optional[float] = None) -> Optional[float]:
    """One number per take; 5.61.2: minus DEFECT_PENALTY for each model-free defect found (s["defects"]).
    """
    v = _audio_score(kind, s, wer)
    bad = len((s or {}).get("defects") or [])
    return None if v is None else round(v - DEFECT_PENALTY * bad, 3)


UNJUDGED_PENALTY = 2.0      # 5.63.0: points off a take for each check that failed on it but worked on another take


def audio_terms(kind: str, s: dict, wer: Optional[float] = None) -> dict:
    """5.63.0: the terms of a take's score by name (see _audio_score for the weights); a judge that did not answer
    for this take leaves its term out."""
    s = s or {}
    aes = s.get("aes") or {}
    pq, ce = aes.get("PQ"), aes.get("CE")
    out = {}
    if kind == "speech":
        if s.get("speaker") is not None:
            out["speaker"] = 20.0 * float(s["speaker"])
        if pq is not None:
            out["pq"] = float(pq)
        if wer is not None:
            out["words"] = -10.0 * float(wer)
        return out
    if kind in ("sfx", "bgm"):
        if s.get("clap") is not None:
            out["clap"] = 10.0 * float(s["clap"])
        if pq is not None:
            out["pq"] = float(pq)
        return out
    if pq is not None:
        out["pq"] = float(pq)
    if ce is not None:
        out["ce"] = float(ce)
    song = (s.get("song") or {}).get("mean")
    if song is not None:                          # 5.62: SongEval 1-5, centred on 3 (x2: a full point is worth 2)
        out["song"] = 2.0 * (float(song) - 3.0)
    if s.get("lyrics") is not None:               # words read back 0-1: garbled lyrics cost up to 6 points
        out["lyrics"] = -6.0 * (1.0 - float(s["lyrics"]))
    return out


TERM_NAMES = {"speaker": "voice match", "pq": "production quality", "ce": "enjoyment", "clap": "text match",
              "song": "SongEval", "lyrics": "the word check", "words": "the words check"}


def uneven_terms(kind: str, scores: Sequence, wers: Optional[Sequence] = None) -> list:
    """5.63.0: the score terms some takes have and others lack (left out of the ranking), by name."""
    n = len(scores)
    wers = list(wers) if wers is not None else [None] * n
    terms = [audio_terms(kind, scores[i], wers[i]) for i in range(n)]
    names = set().union(*terms) if terms else set()
    return sorted(k for k in names if not all(k in t for t in terms))


def _audio_score(kind: str, s: dict, wer: Optional[float] = None) -> Optional[float]:
    """One number per take from the judges' scores (see the singer's audio_judge.py), higher is better; None when
    nothing was scored.
      speech: speaker match to the voice clip (x20: 0.03 of cosine is worth 0.6) + production quality, minus the
              words check's error rate (x10)
      sfx / bgm: text match (CLAP cosine x10) + production quality
      music: production quality + content enjoyment (5.62: + SongEval and, for songs with words, how clearly they
             are sung)"""
    if not s:
        return None
    t = audio_terms(kind, s, wer)
    if not any(k != "words" for k in t):          # the words check alone is not a judge score
        return None
    return round(sum(t.values()), 3)


def rank_takes(kind: str, scores: Sequence, wers: Optional[Sequence] = None, wer_limit: float = 0.25) -> list:
    """Order of takes, best first. Speech: a take whose words check is over the limit only wins when every take is;
    then judge scores; ties keep the first take.
    5.63.0: the takes are compared on the terms every take has. The score used to be the sum of whatever came back,
    so a song whose lyric judge failed on one take escaped the up-to-6-point lyric penalty and beat a better, fully
    judged take, and a speech take without its speaker score lost 9 points to a worse clone. A term some takes lack
    is left out for all; a take that lacks a term another take has loses UNJUDGED_PENALTY for it (its check failed, so
    it is the less certain choice), and the model-free defects count whether or not any judge answered."""
    n = len(scores)
    wers = list(wers) if wers is not None else [None] * n
    ok = [w is None or w <= wer_limit for w in wers]
    terms = [audio_terms(kind, scores[i], wers[i]) for i in range(n)]
    names = set().union(*terms) if terms else set()
    common = [k for k in names if all(k in t for t in terms)]
    vals = []
    for i in range(n):
        bad = len((scores[i] or {}).get("defects") or [])
        vals.append(sum(terms[i][k] for k in common) - DEFECT_PENALTY * bad
                    - UNJUDGED_PENALTY * sum(1 for k in names if k not in terms[i]))

    def key(i):
        return (0 if ok[i] else 1, -vals[i], i)
    return sorted(range(n), key=key)


# ------------------------------------------------------------------ pictures: model-free warnings (5.63.0)
FLAT_STD = 3.0              # grey spread (0-255) below this: a blank or nearly flat picture
BLOWN_SHARE = 0.45          # this share of the picture pure white (or pure black, CRUSHED_SHARE) and not its background
CRUSHED_SHARE = 0.70
NEON_SHARE = 0.35           # this share of the picture at full saturation and full brightness: oversaturated
ALPHA_SEEN = 16             # alpha above this counts as visible
ALPHA_EMPTY = 0.005         # less than this share of a cut-out visible: nearly all transparent


def picture_checks(path) -> list:
    """5.63.0: model-free warnings about one picture, never a reason to reject it: [{"check", "text"}] for a blank or
    nearly flat picture, large blown-out or crushed areas, heavy oversaturation, and a cut-out with almost nothing
    left in it. Conservative: a white or black background (read from the corners) is not counted as clipping. [] when
    the picture is fine or cannot be read."""
    try:
        import numpy as np
        from PIL import Image
        im = Image.open(path)
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        im = im.convert("RGBA")
        im.thumbnail((256, 256))
        a = np.asarray(im, dtype=np.float32)
        rgb, alpha = a[..., :3], a[..., 3]
        seen = alpha > ALPHA_SEEN
        out = []
        if has_alpha and seen.mean() < ALPHA_EMPTY:
            return [{"check": "cutout", "text": f"the cut-out is almost empty ({seen.mean():.1%} of it is visible): the "
                                                "background removal may have taken the subject too"}]
        px = rgb[seen] if has_alpha else rgb.reshape(-1, 3)
        if len(px) < 64:
            return out
        grey = px @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        if float(grey.std()) < FLAT_STD and float(px.std(axis=0).max()) < FLAT_STD:
            return [{"check": "flat", "text": f"the picture is blank or nearly one flat colour (spread {grey.std():.1f} of "
                                              "255)"}]
        corners = np.stack([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]])
        white_bg = bool((corners.min(axis=1) >= 250).sum() >= 3)
        black_bg = bool((corners.max(axis=1) <= 5).sum() >= 3)
        blown = float((px.min(axis=1) >= 254).mean())
        crushed = float((px.max(axis=1) <= 1).mean())
        if blown > BLOWN_SHARE and not white_bg and not has_alpha:
            out.append({"check": "clipping", "text": f"{blown:.0%} of the picture is blown out to pure white"})
        if crushed > CRUSHED_SHARE and not black_bg and not has_alpha:
            out.append({"check": "clipping", "text": f"{crushed:.0%} of the picture is crushed to pure black"})
        neon = float(((px.max(axis=1) >= 254) & (px.min(axis=1) <= 2)).mean())
        if neon > NEON_SHARE:
            out.append({"check": "saturation", "text": f"{neon:.0%} of the picture is at full saturation (colours "
                                                       "clipped)"})
        return out
    except Exception:  # noqa: BLE001
        return []
