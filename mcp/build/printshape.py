"""5.69.0: exact shapes and lettering for 3D printing (print3d.py is the tool side).

A design is plain data: up to four filament colours and a list of parts (boxes, cylinders, outlines, words, traced
pictures, an existing model), each added, cut out or let in, worked off in order. The language model writes the data;
this module builds the solids with manifold3d, so what comes out is always closed and the letters are the font's own.
No generated code is run anywhere.

Millimetres. X to the right, Y away from the viewer, Z up; the front of an object looks towards -Y. A shape is centred
on X and Y and stands on z = 0 before `rotate` (degrees about X, Y, Z) and `at` move it.

Every solid belongs to one colour and they never overlap: a later part takes the room from the earlier ones.
"""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Optional

import numpy as np

import printparts

log = logging.getLogger("media-mcp.printshape")
FONT_DIRS = [Path(__file__).with_name("fonts"), Path("/usr/local/share/fonts/media-gen")]
FONTS = {                                  # name -> (file, weight for a variable font)
    "bold": ("Montserrat[wght].ttf", 800), "sans": ("Inter[opsz,wght].ttf", 700), "heavy": ("ArchivoBlack-Regular.ttf", None),
    "narrow": ("Oswald[wght].ttf", 600), "poster": ("BebasNeue-Regular.ttf", None), "comic": ("Bangers-Regular.ttf", None),
    "rounded": ("ComicNeue-Bold.ttf", None), "serif": ("DMSerifDisplay-Regular.ttf", None),
    "mono": ("JetBrainsMono[wght].ttf", 800), "tech": ("SpaceGrotesk[wght].ttf", 700)}
SHAPES = ("box", "cylinder", "cone", "tube", "sphere", "outline", "polygon", "wedge", "revolve", "path", "hole", "text", "picture", "model",
          "qr", "relief", "thread", "gear", "gridfinity")
ON_FACE = ("text", "picture", "qr")        # put on a side of an earlier part, and following it
SCREWS = {                                 # free hole, countersunk head, cylinder head and its height, heat-set insert, nut across flats (mm)
    "M2": (2.4, 4.4, 4.4, 2.0, 3.2, 4.0), "M2.5": (2.9, 5.5, 5.0, 2.5, 3.8, 5.0), "M3": (3.4, 6.5, 6.0, 3.0, 4.2, 5.5), "M4": (4.5, 8.6, 7.6, 4.0, 5.6, 7.0),
    "M5": (5.5, 10.6, 9.0, 5.0, 6.4, 8.0), "M6": (6.6, 12.8, 10.6, 6.0, 8.0, 10.0), "M8": (9.0, 17.0, 13.6, 8.0, 10.2, 13.0),
    "#4": (3.2, 6.0, 5.2, 2.9, 4.4, 6.4), "#6": (3.9, 7.4, 6.3, 3.6, 5.2, 7.9), "#8": (4.6, 8.8, 7.4, 4.2, 5.8, 8.7), "#10": (5.2, 10.2, 8.4, 4.9, 6.6, 9.5),
    "1/4": (6.9, 13.4, 10.2, 6.4, 8.4, 11.1)}
FITS = ("free", "countersunk", "cylinder_head", "insert", "nut")
OUTLINES = ("rect", "oval", "heart", "star", "hexagon", "octagon", "shield", "triangle", "tag")
OPS = ("add", "cut")
FACES = {"top": ((0, 0, 1), (0, 1, 0)), "bottom": ((0, 0, -1), (0, 1, 0)), "front": ((0, -1, 0), (0, 0, 1)),
         "back": ((0, 1, 0), (0, 0, 1)), "left": ((-1, 0, 0), (0, 0, 1)), "right": ((1, 0, 0), (0, 0, 1))}
STYLES = ("raised", "inlay", "engraved")
MAX_PARTS = 80
MAX_MM = 1000.0
SEG = 96                                   # sides of a full circle


class DesignError(ValueError):
    """The design cannot be built as written; the text says which part and why (the language model gets it back)."""


# ================================================================== checking a design
def _num(v, what: str, lo: float, hi: float, dflt: Optional[float] = None) -> float:
    if v is None and dflt is not None:
        return float(dflt)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise DesignError(f"{what} must be a number")
    if not lo <= v <= hi:
        raise DesignError(f"{what} is {v:g}; it must be between {lo:g} and {hi:g}")
    return float(v)


def _vec(v, what: str, n: int, lo: float, hi: float, dflt=None) -> list:
    if v is None and dflt is not None:
        return list(dflt)
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise DesignError(f"{what} must be a list of {n} numbers")
    return [_num(x, what, lo, hi) for x in v]


def hex_colour(v) -> Optional[str]:
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(v or "").strip())
    return "#" + m[1].upper() if m else None


def normalise(design: dict, colours: Optional[list] = None, has_model: bool = False, has_picture: bool = False) -> dict:
    """The design with every value checked and every default filled in. colours: the user's own list, which wins.
    Raises DesignError naming the part."""
    if not isinstance(design, dict):
        raise DesignError("the design must be an object with colors and parts")
    cols, mixed = [], []
    for i, c in enumerate(colours or design.get("colors") or []):
        c = c if isinstance(c, dict) else {"hex": c}
        h = hex_colour(c.get("hex"))
        if not h:
            raise DesignError(f"color {i + 1} needs a hex value like #D02020")
        cols.append({"name": str(c.get("name") or h)[:40], "hex": h, **({"material": str(c["material"])[:20]} if c.get("material") else {}),
                     **({"slot": c["slot"]} if c.get("slot") in (1, 2, 3, 4) else {})})
        if c.get("mix"):                               # 5.71.0: layers of two or three of the others in turns (printmix.py); they stand behind the real ones
            mixed.append((i, [int(x) for x in c["mix"]]))
            cols[-1] = {"name": cols[-1]["name"], "hex": h, "mix": mixed[-1][1]}
    solid = len(cols) - len(mixed)
    if not 1 <= solid <= 4 or len(mixed) > 12:
        raise DesignError("a design needs 1 to 4 colors, one per filament")
    if any(i < solid or not 2 <= len(set(m)) <= 3 or not all(1 <= x <= solid for x in m) for i, m in mixed):
        raise DesignError("a mixed color names 2 or 3 of the filaments and stands behind them in the list")
    parts, ids = [], set()
    raw = design.get("parts")
    if not isinstance(raw, list) or not raw:
        raise DesignError("the design has no parts")
    if len(raw) > MAX_PARTS:
        raise DesignError(f"{len(raw)} parts; at most {MAX_PARTS}")
    for i, q in enumerate(raw):
        if not isinstance(q, dict):
            raise DesignError(f"part {i + 1} is not an object")
        pid = re.sub(r"[^a-z0-9_]+", "_", str(q.get("id") or f"part{i + 1}").lower()).strip("_")[:32] or f"part{i + 1}"
        while pid in ids:
            pid += "_"
        ids.add(pid)
        w = f"part {pid}"
        shape = str(q.get("shape") or "").lower()
        if shape not in SHAPES:
            raise DesignError(f"{w}: shape must be one of {', '.join(SHAPES)}")
        op = str(q.get("op") or "add").lower()
        if op not in OPS:
            raise DesignError(f"{w}: op must be add or cut")
        col = q.get("color", 1)
        if isinstance(col, bool) or not isinstance(col, int) or not 1 <= col <= len(cols):
            raise DesignError(f"{w}: color must be a whole number from 1 to {len(cols)}")
        o = {"id": pid, "shape": shape, "op": op, "color": col, "at": _vec(q.get("at"), f"{w}: at", 3, -MAX_MM, MAX_MM, (0, 0, 0)),
             "rotate": _vec(q.get("rotate"), f"{w}: rotate", 3, -360, 360, (0, 0, 0))}
        if shape in ("box", "wedge"):
            o["size"] = _vec(q.get("size"), f"{w}: size", 3, 0.1, MAX_MM)
            if shape == "box":
                o["round"] = _num(q.get("round"), f"{w}: round", 0, min(o["size"][:2]) / 2, 0)
                o["chamfer"] = _num(q.get("chamfer"), f"{w}: chamfer", 0, min(o["size"]) / 2.01, 0)
        elif shape in ("cylinder", "cone", "tube"):
            o["d"] = _num(q.get("d"), f"{w}: d", 0.2, MAX_MM)
            o["h"] = _num(q.get("h"), f"{w}: h", 0.1, MAX_MM)
            if shape == "cone":
                o["d2"] = _num(q.get("d2"), f"{w}: d2", 0, MAX_MM, 0)
            if shape == "tube":
                o["hole"] = _num(q.get("hole"), f"{w}: hole", 0.1, o["d"] - 0.1)
            if shape == "cylinder":
                o["chamfer"] = _num(q.get("chamfer"), f"{w}: chamfer", 0, min(o["d"], o["h"]) / 2.01, 0)
        elif shape == "sphere":
            o["d"] = _num(q.get("d"), f"{w}: d", 0.2, MAX_MM)
        elif shape == "outline":
            o["outline"] = str(q.get("outline") or "").lower()
            if o["outline"] not in OUTLINES:
                raise DesignError(f"{w}: outline must be one of {', '.join(OUTLINES)}")
            o["size"] = _vec(q.get("size"), f"{w}: size", 2, 0.5, MAX_MM)
            o["h"] = _num(q.get("h"), f"{w}: h", 0.1, MAX_MM)
            o["round"] = _num(q.get("round"), f"{w}: round", 0, min(o["size"]) / 2.01, 0)
        elif shape == "polygon":
            pts = q.get("points")
            if not isinstance(pts, list) or not 3 <= len(pts) <= 400:
                raise DesignError(f"{w}: points needs 3 to 400 [x, y] pairs")
            o["points"] = [_vec(p, f"{w}: points", 2, -MAX_MM, MAX_MM) for p in pts]
            o["h"] = _num(q.get("h"), f"{w}: h", 0.1, MAX_MM)
        elif shape == "revolve":
            pts = q.get("points")
            if not isinstance(pts, list) or not 3 <= len(pts) <= 200:
                raise DesignError(f"{w}: points needs 3 to 200 [radius, height] pairs")
            o["points"] = [[_num(_vec(p, f"{w}: points", 2, -MAX_MM, MAX_MM)[0], f"{w}: radius", 0, MAX_MM), float(p[1])] for p in pts]
        elif shape == "path":
            pts = q.get("points")
            if not isinstance(pts, list) or not 2 <= len(pts) <= 60:
                raise DesignError(f"{w}: points needs 2 to 60 [x, y, z] places")
            o["points"] = [_vec(p, f"{w}: points", 3, -MAX_MM, MAX_MM) for p in pts]
            o["d"] = _num(q.get("d"), f"{w}: d", 0.4, MAX_MM)
        elif shape == "hole":
            op = o["op"] = "cut"
            o["screw"] = str(q.get("screw") or "").upper().replace('"', "").strip()
            if o["screw"] not in SCREWS:
                raise DesignError(f"{w}: screw must be one of {', '.join(SCREWS)}; for any other hole cut a cylinder")
            o["fit"] = str(q.get("fit") or "free").lower()
            if o["fit"] not in FITS:
                raise DesignError(f"{w}: fit must be one of {', '.join(FITS)}")
            o["h"] = _num(q.get("h"), f"{w}: h", 0.5, MAX_MM)
        elif shape == "relief":
            if not has_picture:
                raise DesignError(f"{w}: there is no picture to make a relief from")
            o["mode"] = str(q.get("mode") or "relief").lower()
            if o["mode"] not in ("relief", "lithophane"):
                raise DesignError(f"{w}: mode must be relief or lithophane")
            o["size"] = _vec(q.get("size"), f"{w}: size", 2, 10, MAX_MM)
            o["thin"] = _num(q.get("thin"), f"{w}: thin", 0.4, 20, 0.8 if o["mode"] == "lithophane" else 1.6)
            o["thick"] = _num(q.get("thick"), f"{w}: thick", o["thin"] + 0.4, 60, max(3.0, o["thin"] + 1.4))
            o["stand"] = q.get("stand") is True
            o["border"] = _num(q.get("border"), f"{w}: border", 0, 50, 2)
        elif shape == "thread":
            o["profile"] = str(q.get("profile") or "print").lower()
            if o["profile"] not in ("print", "metric"):
                raise DesignError(f"{w}: profile must be print or metric")
            o["d"] = _num(q.get("d"), f"{w}: d", 5, 250)
            o["h"] = _num(q.get("h"), f"{w}: h", 2, 250)
            o["pitch"] = _num(q.get("pitch"), f"{w}: pitch", 0.8, 12, printparts.thread_pitch(o["d"], o["profile"] == "metric"))
            o["gap"] = _num(q.get("gap"), f"{w}: gap", 0, 1.5, printparts.PRINT_GAP)
        elif shape == "gear":
            o["module"] = _num(q.get("module"), f"{w}: module", 0.8, 20)
            o["teeth"] = int(_num(q.get("teeth"), f"{w}: teeth", 8, 200))
            o["h"] = _num(q.get("h"), f"{w}: h", 1, MAX_MM)
            o["hole"] = _num(q.get("hole"), f"{w}: hole", 0, max(0.1, o["module"] * (o["teeth"] - 2.5) - 2), 0)
            # 5.70.2: a gear alone and without an axle is there to be looked at. Teeth that mesh are pointed and read as a sun: this one gets blunt teeth and a hole
            if q.get("look") is True or not o["hole"] and op == "add" and sum(isinstance(x, dict) and str(x.get("shape")).lower() == "gear" for x in raw) == 1:
                o["look"], o["hole"] = True, o["hole"] or round(0.36 * o["module"] * (o["teeth"] + 2), 2)
        elif shape == "gridfinity":
            o["kind"] = str(q.get("kind") or "bin").lower()
            if o["kind"] not in ("bin", "plate"):
                raise DesignError(f"{w}: kind must be bin or plate")
            o["units"] = [int(x) for x in _vec(q.get("units"), f"{w}: units", 2, 1, 12)]
            o["high"] = int(_num(q.get("high"), f"{w}: high", 2, 30, 3))
            o["divide"] = [int(x) for x in _vec(q.get("divide"), f"{w}: divide", 2, 1, 12, (1, 1))]
            o["lip"], o["magnets"] = q.get("lip") is not False, q.get("magnets") is True
        elif shape in ON_FACE:
            if shape == "qr":
                o["text"] = str(q.get("text") or "").strip()
                if not o["text"] or len(o["text"]) > 300:
                    raise DesignError(f"{w}: text needs 1 to 300 characters")
                o["size"] = _num(q.get("size"), f"{w}: size", 10, 260)
            elif shape == "text":
                o["text"] = str(q.get("text") or "").replace("\\n", "\n").strip()
                if not o["text"] or len(o["text"]) > 200:
                    raise DesignError(f"{w}: text needs 1 to 200 characters")
                o["height"] = _num(q.get("height"), f"{w}: height", 1, 300)       # of a capital letter
                o["font"] = str(q.get("font") or "bold").lower()
                if o["font"] not in FONTS:
                    raise DesignError(f"{w}: font must be one of {', '.join(FONTS)}")
                o["arc"] = _num(q.get("arc"), f"{w}: arc", -MAX_MM, MAX_MM, 0)     # radius; + curves over, - under
            else:
                if not has_picture:
                    raise DesignError(f"{w}: there is no picture to trace; use other shapes")
                o["size"] = _vec(q.get("size"), f"{w}: size", 2, 2, MAX_MM)
            o["style"] = str(q.get("style") or ("inlay" if shape == "qr" else "raised")).lower()
            if o["style"] not in STYLES:
                raise DesignError(f"{w}: style must be raised, inlay or engraved")
            o["depth"] = _num(q.get("depth"), f"{w}: depth", 0.2, 50, 0.8)
            o["on"] = re.sub(r"[^a-z0-9_]+", "_", str(q.get("on") or "").lower()).strip("_")
            solid = [x["id"] for x in parts if x["shape"] not in ON_FACE and x["op"] == "add"]
            if o["on"] not in solid:
                raise DesignError(f"{w}: on must name an earlier solid part ({', '.join(solid) or 'none yet'})")
            o["face"] = str(q.get("face") or "top").lower()
            if o["face"] not in FACES:
                raise DesignError(f"{w}: face must be one of {', '.join(FACES)}")
            o["offset"] = _vec(q.get("offset"), f"{w}: offset", 2, -MAX_MM, MAX_MM, (0, 0))
            o["turn"] = _num(q.get("turn"), f"{w}: turn", -360, 360, 0)
        elif shape == "model":
            if not has_model:
                raise DesignError(f"{w}: there is no model to use")
            if any(x["shape"] == "model" for x in parts):
                raise DesignError(f"{w}: the model can be used once")
            o["scale"] = _num(q.get("scale"), f"{w}: scale", 0.01, 100, 1)
        if q.get("on") and shape not in (*ON_FACE, "model", "relief", "gridfinity"):     # 5.70.2: any shape can be put on a side, like lettering
            o["on"] = re.sub(r"[^a-z0-9_]+", "_", str(q["on"]).lower()).strip("_")
            solid = [x["id"] for x in parts if x["shape"] not in ON_FACE and x["op"] == "add"]
            if o["on"] not in solid:
                raise DesignError(f"{w}: on must name an earlier solid part ({', '.join(solid) or 'none yet'})")
            o["face"] = str(q.get("face") or "top").lower()
            if o["face"] not in FACES:
                raise DesignError(f"{w}: face must be one of {', '.join(FACES)}")
            o["offset"] = _vec(q.get("offset"), f"{w}: offset", 2, -MAX_MM, MAX_MM, (0, 0))
            o["turn"] = _num(q.get("turn"), f"{w}: turn", -360, 360, 0)
            o["at"], o["rotate"] = [0.0] * 3, [0.0] * 3
        if q.get("repeat") and shape not in (*ON_FACE, "model", "relief"):
            r = q["repeat"]
            if not isinstance(r, dict):
                raise DesignError(f"{w}: repeat must be an object")
            if r.get("ring"):
                o["repeat"] = {"ring": _num(r.get("ring"), f"{w}: repeat ring", 0.1, MAX_MM), "count": int(_num(r.get("count"), f"{w}: repeat count", 1, 72))}
            else:
                c = _vec(r.get("count"), f"{w}: repeat count", 2, 1, 40)
                if c[0] * c[1] > 200:
                    raise DesignError(f"{w}: repeat makes more than 200 pieces")
                o["repeat"] = {"count": [int(x) for x in c], "step": _vec(r.get("step"), f"{w}: repeat step", 2, -MAX_MM, MAX_MM)}
        if op == "cut":
            f = q.get("from")
            o["from"] = [re.sub(r"[^a-z0-9_]+", "_", str(x).lower()).strip("_") for x in (f if isinstance(f, list) else [f] if f else [])]
            unknown = [x for x in o["from"] if x not in ids or x == pid]
            if unknown:
                raise DesignError(f"{w}: from names no earlier part ({', '.join(unknown)})")
        parts.append(o)
    if parts[0]["op"] == "cut":
        raise DesignError("the first part is a cut: there is nothing to cut from yet")
    turn = _vec(design.get("turn"), "turn", 3, -360, 360, (0, 0, 0))              # how the finished thing lies on the plate
    return {"title": str(design.get("title") or "print")[:80], "colors": cols, "parts": parts, **({"turn": turn} if any(turn) else {}),
            "notes": str(design.get("notes") or "")[:600],
            "measures": [{"dim": str(m.get("dim") or "")[:8], "is": str(m.get("is") or "")[:80]} for m in design.get("measures") or [] if isinstance(m, dict)][:60]}


# ================================================================== flat outlines (shapely)
def _circle(d: float, n: int = SEG) -> list:
    return [(d / 2 * math.cos(2 * math.pi * i / n), d / 2 * math.sin(2 * math.pi * i / n)) for i in range(n)]


def outline(kind: str, w: float, h: float, r: float = 0):
    from shapely import affinity
    from shapely.geometry import Point, Polygon, box
    if kind == "rect":
        p = box(-w / 2, -h / 2, w / 2, h / 2)
    elif kind == "oval":
        return Polygon([(x * w, y * h) for x, y in _circle(1)])
    elif kind == "heart":
        t = np.linspace(0, 2 * math.pi, 200, endpoint=False)
        p = Polygon(np.c_[16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)]).buffer(0)
    elif kind == "star":
        p = Polygon([((1 if i % 2 == 0 else 0.45) * math.sin(math.pi * i / 5), (1 if i % 2 == 0 else 0.45) * math.cos(math.pi * i / 5))
                     for i in range(10)])
    elif kind in ("hexagon", "octagon", "triangle"):
        n = {"hexagon": 6, "octagon": 8, "triangle": 3}[kind]
        a0 = 0 if kind == "triangle" else math.pi / n
        p = Polygon([(math.sin(a0 + 2 * math.pi * i / n), math.cos(a0 + 2 * math.pi * i / n)) for i in range(n)])
    elif kind == "shield":
        t = np.linspace(0, math.pi / 2, 24)
        side = np.c_[0.5 * np.cos(t), -0.05 - 0.55 * np.sin(t)]
        p = Polygon([(-0.5, 0.5), *[(-x, y) for x, y in side], *side[::-1], (0.5, 0.5)]).buffer(0)
    else:                                            # tag: a rectangle with one end pointed towards the ring
        p = Polygon([(-w / 2, -h / 4), (-w / 2 + h / 4, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2 + h / 4, h / 2), (-w / 2, h / 4)])
    x0, y0, x1, y1 = p.bounds
    p = affinity.translate(p, -(x0 + x1) / 2, -(y0 + y1) / 2)
    p = affinity.scale(p, w / (x1 - x0), h / (y1 - y0), origin=(0, 0))
    r = min(r, 0.495 * min(w, h))                    # exactly half the side would leave a line, not an outline
    return p.buffer(-r).buffer(r, quad_segs=16) if r > 0 else p


_font_cache: dict = {}


def _font(name: str):
    """(glyph set, character map, units per em, capital height, kerning is not read)."""
    if name in _font_cache:
        return _font_cache[name]
    from fontTools.ttLib import TTFont
    file, wght = FONTS[name]
    path = next((d / file for d in FONT_DIRS if (d / file).is_file()), None)
    if path is None:
        raise RuntimeError(f"font file {file} is missing")
    f = TTFont(str(path))
    gs = f.getGlyphSet(location={"wght": wght}) if wght and "fvar" in f else f.getGlyphSet()
    cap = getattr(f["OS/2"], "sCapHeight", 0) or 0.7 * f["head"].unitsPerEm
    _font_cache[name] = (gs, f.getBestCmap(), f["head"].unitsPerEm, float(cap))
    return _font_cache[name]


def _glyph(gs, gname: str, tol: float):
    """One letter as a polygon (font units). Contours are combined by the non-zero rule: overlapping strokes of a
    variable font stay filled and the counters stay open."""
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    pen = DecomposingRecordingPen(gs)
    gs[gname].draw(pen)
    rings, cur = [], []

    def bez(pts):
        n = max(3, min(24, int(math.sqrt(sum(math.dist(a, b) for a, b in zip(pts, pts[1:])) / max(tol, 1e-6)) + 1)))
        for i in range(1, n + 1):
            t, q = i / n, [np.array(p, float) for p in pts]
            while len(q) > 1:
                q = [a * (1 - t) + b * t for a, b in zip(q, q[1:])]
            cur.append(tuple(q[0]))
    for op, args in pen.value:
        if op == "moveTo":
            cur = [args[0]]
        elif op == "lineTo":
            cur.append(args[0])
        elif op == "curveTo":
            bez([cur[-1], *args])
        elif op == "qCurveTo":
            if args[-1] is None:                       # a closed contour with no point on the curve
                a = list(args[:-1])
                start = tuple((np.array(a[-1]) + np.array(a[0])) / 2)
                cur, args = [start], (*a, start)
            offs, end = list(args[:-1]), args[-1]
            for i, c in enumerate(offs):
                to = end if i == len(offs) - 1 else tuple((np.array(c) + np.array(offs[i + 1])) / 2)
                bez([cur[-1], c, to])
            if not offs:
                cur.append(end)
        elif op in ("closePath", "endPath"):
            if len(cur) >= 3:
                rings.append(cur)
            cur = []
    solid, holes = [], []
    area = lambda r: 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(r, r[1:] + r[:1]))      # noqa: E731
    if not rings:
        return None
    main = max(rings, key=lambda r: abs(area(r)))
    sign = math.copysign(1, area(main))
    for r in rings:
        (solid if math.copysign(1, area(r)) == sign else holes).append(Polygon(r).buffer(0))
    g = unary_union(solid)
    return g.difference(unary_union(holes)) if holes else g


def text_shape(text: str, height: float, font: str = "bold", arc: float = 0):
    """(outline centred on the origin, characters the font lacks). height: a capital letter's, in mm. Under 8 mm the
    letters stand 7% further apart so that they do not close up."""
    from shapely import affinity
    from shapely.ops import unary_union
    gs, cmap, upm, cap = _font(font)
    k = height / cap
    gap = 0.07 * height * 0.7 if height < 8 else 0.0
    missing, lines = [], []
    for line in text.split("\n"):
        x, glyphs = 0.0, []
        for ch in line:
            name = cmap.get(ord(ch))
            if name is None:
                missing.append(ch)
                continue
            g = _glyph(gs, name, 0.05 / k)
            adv = gs[name].width * k
            if g is not None and not g.is_empty:
                glyphs.append((affinity.scale(g, k, k, origin=(0, 0)), x, adv))
            x += adv + gap
        lines.append((glyphs, x - gap if line else 0.0))
    out = []
    pitch = height * 1.45
    for n, (glyphs, width) in enumerate(lines):
        y = -n * pitch
        for g, x, adv in glyphs:
            if arc:
                r = abs(arc) + (y if arc > 0 else -y)
                a = (x + adv / 2 - width / 2) / max(r, 1.0)
                g = affinity.translate(g, -adv / 2, 0)
                if arc > 0:
                    g = affinity.rotate(affinity.translate(g, 0, r), -math.degrees(a), origin=(0, 0))
                else:
                    g = affinity.rotate(affinity.translate(g, 0, -r), math.degrees(a), origin=(0, 0))
            else:
                g = affinity.translate(g, x - width / 2, y)
            out.append(g)
    if not out:
        raise DesignError(f"the font has none of the letters in {text!r}")
    s = unary_union(out)
    x0, y0, x1, y1 = s.bounds
    return affinity.translate(s, -(x0 + x1) / 2, -(y0 + y1) / 2), "".join(dict.fromkeys(missing))


def min_stroke(shape, hi: float = 3.0) -> float:
    """The width below which strokes of the outline vanish: the widest opening that keeps 97% of the area."""
    if shape.area <= 0:
        return 0.0
    lo = 0.0
    for _ in range(8):
        mid = (lo + hi) / 2
        kept = shape.buffer(-mid / 2, join_style=2).buffer(mid / 2 * 1.02, join_style=2).intersection(shape).area
        lo, hi = (mid, hi) if kept >= 0.97 * shape.area else (lo, mid)
    return lo


def picture_shapes(path: Path, w: float, h: float, colours: list, nozzle: float = 0.4) -> list:
    """[(colour number, outline)] of a logo or drawing traced for printing: the background (transparent, or the colour
    of the border) is left out, every other pixel goes to the nearest filament, specks under about 1.5 lines are
    dropped and the edges are smoothed to what the nozzle can follow."""
    import cv2
    from PIL import Image
    from shapely import affinity
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    im = Image.open(path).convert("RGBA")
    k = min(w / im.width, h / im.height)
    px = 0.08                                        # mm per pixel worked at
    im = im.resize((max(8, round(im.width * k / px)), max(8, round(im.height * k / px))), Image.LANCZOS)
    a = np.asarray(im)
    rgb, alpha = a[..., :3], a[..., 3]
    lab = _lab(rgb)
    pal = np.array([_lab(np.array([[_rgb(c["hex"])]], np.uint8))[0, 0] for c in colours])
    if (alpha < 128).mean() > 0.02:
        fg = alpha >= 128
    else:
        edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        bg = np.median(edge, 0)
        if np.median(np.linalg.norm(edge - bg, axis=1)) > 12:      # no plain border: the whole picture counts
            fg = np.ones(alpha.shape, bool)
        else:
            near = (np.linalg.norm(lab - bg, axis=2) < 14).astype(np.uint8)
            n, comp = cv2.connectedComponents(near)
            touch = np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))
            fg = ~np.isin(comp, touch[touch > 0])
    label = np.argmin(((lab[:, :, None] - pal[None, None]) ** 2).sum(-1), -1)
    k5 = max(3, int(nozzle / px) | 1)
    votes = np.stack([cv2.GaussianBlur((fg & (label == i)).astype(np.float32), (k5, k5), 0) for i in range(len(colours))]
                     + [cv2.GaussianBlur((~fg).astype(np.float32), (k5, k5), 0)], -1)
    label = votes.argmax(-1)
    out = []
    H, W = label.shape
    for i in range(len(colours)):
        cs, hier = cv2.findContours((label == i).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        solid, holes = [], []
        for n, c in enumerate(cs):
            if len(c) < 4:
                continue
            p = Polygon(((c[:, 0] + 0.5 - [W / 2, H / 2]) * [px, -px])).buffer(0)
            p = p.buffer(px / 2) if hier[0][n][3] < 0 else p.buffer(-px / 2)
            (solid if hier[0][n][3] < 0 else holes).append(p)
        if not solid:
            continue
        g = unary_union(solid).difference(unary_union(holes)) if holes else unary_union(solid)
        g = g.buffer(-0.4 * nozzle).buffer(0.4 * nozzle).simplify(0.03)      # a line thinner than the nozzle goes
        g = unary_union([p for p in getattr(g, "geoms", [g]) if p.area > (1.5 * nozzle) ** 2])
        if not g.is_empty:
            out.append((i + 1, affinity.translate(g, 0, 0)))
    if not out:
        raise DesignError("nothing in the picture stands out from its background at this size")
    # neighbours were grown towards each other by a hair: the earlier colour gives way
    done = []
    for n, (c, g) in enumerate(out):
        for _, later in out[n + 1:]:
            g = g.difference(later)
        done.append((c, g.buffer(0)))
    return [(c, g) for c, g in done if not g.is_empty]


# ================================================================== colour helpers
def _rgb(h: str) -> tuple:
    return tuple(int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))


def _lab(rgb: np.ndarray) -> np.ndarray:
    """CIELAB (D65) of an 8-bit RGB array of any shape."""
    c = np.asarray(rgb, np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]], np.float32)
    xyz = xyz / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


# ================================================================== solids
def _extrude(shape, h: float):
    import manifold3d as mf
    rings = []
    for p in getattr(shape, "geoms", [shape]):
        if p.geom_type != "Polygon" or p.area < 1e-4:
            continue
        rings.append(np.array(p.exterior.coords[:-1]) if p.exterior.is_ccw else np.array(p.exterior.coords[:-1])[::-1])
        rings += [np.array(r.coords[:-1]) if not r.is_ccw else np.array(r.coords[:-1])[::-1] for r in p.interiors]
    if not rings:
        raise DesignError("an outline is empty")
    return mf.CrossSection(rings).extrude(h)


def _frustum(shape, h: float, c: float):
    """An extruded outline whose bottom and top edges are bevelled by c."""
    import manifold3d as mf
    if c <= 0:
        return _extrude(shape, h)
    steps = [_extrude(shape, h - 2 * c).translate((0, 0, c))]
    inner = shape.buffer(-c, join_style=1)
    if inner.is_empty:
        raise DesignError("the chamfer is larger than the shape")
    for z0, z1 in ((0, c), (h, h - c)):              # a hull is right for a convex outline, which boxes and discs are
        a = _extrude(inner, 0.01).translate((0, 0, min(z0, h - 0.01)))
        b = _extrude(shape, 0.01).translate((0, 0, z1 - 0.005))
        steps.append(mf.Manifold.batch_hull([a, b]))
    return mf.Manifold.batch_boolean(steps, mf.OpType.Add)


def _place(m, q: dict):
    r = q["rotate"]
    if any(r):
        m = m.rotate(tuple(r))
    return m.translate(tuple(q["at"])) if any(q["at"]) else m


def _bounds(m) -> tuple:
    b = m.bounding_box()
    return np.array(b[:3]), np.array(b[3:])


def _basic(q: dict):
    import manifold3d as mf
    from shapely.geometry import Polygon, box
    s = q["shape"]
    if s == "box":
        w, d, h = q["size"]
        g = outline("rect", w, d, q["round"]) if q["round"] else box(-w / 2, -d / 2, w / 2, d / 2)
        return _frustum(g, h, q["chamfer"])
    if s == "wedge":                                 # full height at the back, nothing at the front
        w, d, h = q["size"]
        return mf.Manifold.hull_points(np.array([(x, y, z) for x in (-w / 2, w / 2) for y, z in ((-d / 2, 0), (d / 2, 0), (d / 2, h))]))
    if s == "cylinder":
        return _frustum(Polygon(_circle(q["d"])), q["h"], q["chamfer"])
    if s == "cone":
        return mf.Manifold.cylinder(q["h"], q["d"] / 2, q["d2"] / 2, SEG)
    if s == "tube":
        return _extrude(Polygon(_circle(q["d"]), [_circle(q["hole"])]), q["h"])
    if s == "sphere":
        return mf.Manifold.sphere(q["d"] / 2, SEG).translate((0, 0, q["d"] / 2))
    if s == "revolve":
        g = Polygon(q["points"])
        if not g.is_valid or g.area < 0.01:
            raise DesignError(f"part {q['id']}: its points cross each other or enclose nothing")
        ring = np.array(q["points"]) if g.exterior.is_ccw else np.array(q["points"])[::-1]
        return mf.CrossSection([ring]).revolve(SEG)
    if s == "path":
        ball = mf.Manifold.sphere(q["d"] / 2, 32)
        at = [ball.translate(tuple(p)) for p in q["points"]]
        return mf.Manifold.batch_boolean([mf.Manifold.batch_hull([a, b]) for a, b in zip(at, at[1:])], mf.OpType.Add)
    if s == "hole":
        free, sunk, head, head_h, insert, nut = SCREWS[q["screw"]]
        h, fit = q["h"], q["fit"]
        # the head's end is the top; 0.01 more, so that the cut leaves no skin on the surface
        m = mf.Manifold.cylinder(h + 0.01, (insert if fit == "insert" else free) / 2, -1, 48)
        if fit == "countersunk":
            c = (sunk - free) / 2
            if c >= h:
                raise DesignError(f"part {q['id']}: the plate is too thin for a countersunk {q['screw']}: {c + 1:.1f} mm or more")
            m += mf.Manifold.cylinder(c + 0.01, free / 2, sunk / 2, 48).translate((0, 0, h - c))
        elif fit == "cylinder_head":
            if head_h + 1 > h:
                raise DesignError(f"part {q['id']}: the plate is too thin for a sunk {q['screw']} head: {head_h + 1.5:.1f} mm or more")
            m += mf.Manifold.cylinder(head_h + 0.31, head / 2 + 0.2, -1, 48).translate((0, 0, h - head_h - 0.3))
        elif fit == "nut":
            deep = min(0.8 * nut * 0.6 + 0.3, h - 0.8)
            if deep <= 0.5:
                raise DesignError(f"part {q['id']}: the plate is too thin for a {q['screw']} nut")
            m += mf.Manifold.cylinder(deep + 0.01, (nut + printparts.PRINT_GAP) / math.sqrt(3), -1, 6).translate((0, 0, h - deep))
        return m
    if s == "thread":
        return printparts.thread(q, q["op"] == "cut")
    if s == "gear":
        g = printparts.gear_picture(q["module"], q["teeth"]) if q.get("look") else printparts.gear_outline(q["module"], q["teeth"], 0.5 * printparts.PRINT_GAP)
        return _extrude(g.difference(Polygon(_circle(q["hole"]))) if q["hole"] else g, q["h"])
    if s == "gridfinity":
        return printparts.gridfinity(q)
    if s == "outline":
        return _extrude(outline(q["outline"], *q["size"], q["round"]), q["h"])
    p = Polygon(q["points"])
    if not p.is_valid:
        raise DesignError(f"part {q['id']}: its points cross each other")
    return _extrude(p, q["h"])


def _repeat(m, q: dict):
    """The copies of a part: a grid round its place, or a ring round the middle of the design's origin at its height."""
    import manifold3d as mf
    r = q.get("repeat")
    if not r:
        return m
    if "ring" in r:
        x = m.translate((r["ring"] / 2, 0, 0))
        out = [x.rotate((0, 0, 360 * i / r["count"])) for i in range(r["count"])]
    else:
        (nx, ny), (sx, sy) = r["count"], r["step"]
        out = [m.translate(((i - (nx - 1) / 2) * sx, (j - (ny - 1) / 2) * sy, 0)) for i in range(nx) for j in range(ny)]
    return mf.Manifold.batch_boolean(out, mf.OpType.Add)


def part_solid(q: dict, model=None, picture: Optional[Path] = None):
    """One part of a design (not lettering) as it stands before other parts change it."""
    if q["shape"] == "relief":
        if picture is None:
            raise DesignError(f"part {q['id']}: there is no picture to make a relief from")
        m = printparts.relief(picture, *q["size"], q["thin"], q["thick"], q["mode"] == "lithophane", q["border"])
        if q["stand"]:
            m = m.rotate((90, 0, 0))
            m = m.translate((0, 0, -m.bounding_box()[2]))
        return _place(m, q)
    m = ((model.scale((q["scale"],) * 3) if q["scale"] != 1 else model) if q["shape"] == "model" else _basic(q))
    return _place(_repeat(m, q), q)


def _on_face(m, face: str, shape, offset: list, turn: float, depth: float, style: str):
    """The solid of a flat outline put on one side of a solid, following its surface where that is curved. Raised: what
    the outline covers of the solid moved out by `depth`, without the solid itself. Inlay and engraved: what it covers of
    the solid down to `depth` below the surface."""
    import manifold3d as mf
    n, up = (np.array(v, float) for v in FACES[face])
    right = np.cross(up, n)
    lo, hi = _bounds(m)
    mid = (lo + hi) / 2
    far = float(max(np.dot(lo, n), np.dot(hi, n)))
    reach = far - float(np.dot(mid, n))              # from the outside to the middle: the far side is never touched
    prism = _extrude(shape, reach + depth + 1.0)
    if turn:
        prism = prism.rotate((0, 0, turn))
    org = mid + right * offset[0] + up * offset[1]
    org = org - n * np.dot(mid, n) + n * (far - reach)
    prism = prism.transform(np.c_[right, up, n, org])
    if style == "raised":
        return (prism ^ m.translate(tuple(n * depth))) - m, prism
    return (prism ^ m) - m.translate(tuple(-n * depth)), prism


SINK = 0.6                                  # mm: how deep a part put on a side goes into it, so that the two are one


def _stand_on(host, m, q: dict):
    """A part (as built: standing on z = 0) put on a side of a solid, its foot SINK deep in the surface, also where that is curved. A cut goes in from the surface."""
    n, up = (np.array(v, float) for v in FACES[q["face"]])
    right = np.cross(up, n)
    lo, hi = _bounds(host)
    mid = (lo + hi) / 2
    far = float(max(np.dot(lo, n), np.dot(hi, n)))
    org = mid - n * np.dot(mid, n) + n * far + right * q["offset"][0] + up * q["offset"][1]
    m = m.rotate((0, 0, q["turn"])) if q["turn"] else m
    turn = np.c_[right, up, n]
    if q["op"] == "cut":
        return m.translate((0, 0, 0.02 - _bounds(m)[1][2])).transform(np.c_[turn, org])
    there = host.transform(np.c_[turn.T, -turn.T @ org])                        # the solid as the side sees it: the surface at z = 0
    foot = m.slice(_bounds(m)[0][2] + 0.01) ^ there.project()
    if not foot.is_empty():
        import manifold3d as mf
        reach = float(np.dot(hi - lo, np.abs(n))) / 2
        m = m + (mf.Manifold.extrude(foot, reach + 0.01).translate((0, 0, -reach)) - there.translate((0, 0, -SINK)))
    return m.transform(np.c_[turn, org])


NEAR = 1.2                                  # mm: a part this close beside another was meant to touch it


def _closed_up(m, others: list):
    """(the part moved against what it stands beside, how far), or (m, 0): a part placed by numbers that misses the surface it belongs on by a hair hangs in
    the air (the sign of 5.70.1: a gear 0.5 mm in front of its board). Not one with the same room on both sides (an axle), nor one on the plate or above."""
    import manifold3d as mf
    if not others:
        return m, 0.0
    rest = mf.Manifold.batch_boolean(others, mf.OpType.Add) if len(others) > 1 else others[0]
    lo, hi = _bounds(m)
    if abs(lo[2] - _bounds(rest)[0][2]) < 0.05 or (m ^ rest).volume() > 0.01:
        return m, 0.0
    face = lambda d, by: (m.translate(tuple(np.array(d, float) * by)) ^ rest).volume() / by                                   # noqa: E731
    best = None
    for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        a = face(d, NEAR)
        across = m.volume() / max(float(np.dot(hi - lo, np.abs(d))), 0.1)
        if a > max(15.0 * 0.1, 0.1 * across) and (best is None or a > best[0]):
            best = (a, d)
    if best is None or face(best[1], 0.05) > 1.0 or face([-x for x in best[1]], NEAR) > 0.1 * best[0]:
        return m, 0.0
    by = float(m.min_gap(rest, NEAR + 0.1)) + SINK
    return m.translate(tuple(np.array(best[1], float) * by)), by


def face_size(m, face: str) -> tuple:
    lo, hi = _bounds(m)
    d = hi - lo
    return {"top": (d[0], d[1]), "bottom": (d[0], d[1]), "front": (d[0], d[2]), "back": (d[0], d[2])}.get(face, (d[1], d[2]))


def build(design: dict, model=None, picture: Optional[Path] = None, nozzle: float = 0.4) -> dict:
    """{"solids": [{"id", "color", "solid", "model": bool}], "notes": [...], "warnings": [...]}. design: normalised.
    model: the manifold3d solid that shape "model" stands for."""
    solids: list = []
    notes, warns, whole, words, covered = [], [], {}, {}, []
    want = 2 * nozzle                                # two lines side by side: the thinnest stroke that prints well

    def give_way(new, only=None):
        for s in solids:
            if only is None or s["id"] in only or s["of"] in only:
                s["solid"] = s["solid"] - new

    for q in design["parts"]:
        w = f"part {q['id']}"
        try:
            if q["shape"] in ON_FACE:
                host = next((s for s in solids if s["id"] == q["on"]), None)
                if host is None or host["solid"].is_empty():
                    raise DesignError(f"{w}: nothing is left of {q['on']} to put it on")
                fw, fh = face_size(host["solid"], q["face"])
                if q["shape"] == "text":
                    g, missing = text_shape(q["text"], q["height"], q["font"], q["arc"])
                    if missing:
                        warns.append(f"the font has no {' '.join(missing)}: left out of {q['text']!r}")
                    x0, y0, x1, y1 = g.bounds
                    rot = abs(q["turn"]) % 180 > 45 and abs(q["turn"]) % 180 < 135
                    aw, ah = (fh, fw) if rot else (fw, fh)
                    k = min(1.0, 0.94 * aw / (x1 - x0), 0.94 * ah / (y1 - y0))
                    if k < 0.999:
                        from shapely import affinity
                        g = affinity.scale(g, k, k, origin=(0, 0))
                        notes.append(f"{q['text']!r} was made {q['height'] * k:.1f} mm high instead of {q['height']:g} mm to fit its place")
                        x0, y0, x1, y1 = g.bounds
                    if not q["turn"]:                      # 5.70.2: letters pushed over the edge were cut off there
                        far = [max(0.0, (side - 1.0 - (b - a)) / 2) for side, a, b in ((fw, x0, x1), (fh, y0, y1))]
                        mids = ((x0 + x1) / 2, (y0 + y1) / 2)
                        put = [min(max(o + c, -f), f) - c for o, c, f in zip(q["offset"], mids, far)]
                        if max(abs(a - b) for a, b in zip(put, q["offset"])) > 0.05:
                            notes.append(f"{q['text']!r} was moved so that it does not run over the edge")
                            q = {**q, "offset": put}
                    q = {**q, "height": q["height"] * k}
                    st = min_stroke(g)
                    if st < want:
                        grow = min((want - st) / 2, 0.15 * nozzle / 0.4)
                        g = g.buffer(grow, join_style=1)
                        if st + 2 * grow < want - 0.06:
                            warns.append(f"the letters of {q['text']!r} have strokes of about {st:.2f} mm; a {nozzle:g} mm nozzle needs "
                                         f"{want:g} mm. Make them about {want / max(st, 0.05) * q['height']:.0f} mm high, or use a heavier font")
                        else:
                            notes.append(f"the strokes of {q['text']!r} were thickened by {2 * grow:.2f} mm so that they print")
                    layers = [(q["color"], g)]
                elif q["shape"] == "qr":
                    g, m1 = printparts.qr_shape(q["text"], q["size"], nozzle)
                    ink, ground = (_lab(np.array([[_rgb(design["colors"][c - 1]["hex"])]], np.uint8))[0, 0][0] for c in (q["color"], host["color"]))
                    if q["style"] == "engraved" or ground - ink < 40:
                        raise DesignError(f"{w}: a phone needs a dark code on a light ground, as inlay or raised: give it a dark color and put it on a light part")
                    if min(fw, fh) < q["size"] + 8 * m1 - 0.01:
                        raise DesignError(f"{w}: a code needs {4 * m1:.1f} mm of free light ground on every side, so {q['on']} must be at least {q['size'] + 8 * m1:.0f} mm "
                                          f"wide and deep there, or the code smaller")
                    notes.append(f"the QR code was read back: {q['text'] if not q['text'].upper().startswith('WIFI:') else 'your Wi-Fi'}")
                    layers = [(q["color"], g)]
                else:
                    if picture is None:
                        raise DesignError(f"{w}: there is no picture to trace")
                    layers = picture_shapes(picture, min(q["size"][0], fw), min(q["size"][1], fh), design["colors"], nozzle)
                pieces = [(c, *_on_face(host["solid"], q["face"], g, q["offset"], q["turn"], q["depth"], q["style"])) for c, g in layers]
                for n, (c, piece, _) in enumerate(pieces):
                    if piece.is_empty() or piece.volume() < 0.01:
                        raise DesignError(f"{w}: it misses {q['on']}; its place is off the {q['face']} side")
                    if q["style"] != "raised":
                        host["solid"] = host["solid"] - piece
                    if q["style"] != "engraved":
                        give_way(piece)
                        solids.append({"id": q["id"] + (f"_{n + 1}" if len(pieces) > 1 else ""), "of": q["id"], "color": c,
                                       "solid": piece, "model": False, "lettering": q["depth"] if q["style"] == "raised" else 0.0})
                        if q["shape"] == "qr":
                            whole[q["id"]] = piece.volume()
                        elif q["style"] == "raised" and q["shape"] == "text":
                            words[q["id"]] = (q, piece, host["solid"], g.bounds)
                continue
            m = part_solid(q, model, picture)
            if m.is_empty():
                raise DesignError(f"{w} came out empty")
            if q.get("face"):
                host = next((s for s in solids if s["id"] == q["on"]), None)
                if host is None or host["solid"].is_empty():
                    raise DesignError(f"{w}: nothing is left of {q['on']} to put it on")
                m = _stand_on(host["solid"], m, q)
            elif q["op"] == "add" and q["shape"] != "model" and not any(s["model"] for s in solids):
                m, by = _closed_up(m, [s["solid"] for s in solids if "lettering" not in s and not s["solid"].is_empty()])
                if by:
                    notes.append(f"{q['id']} was moved {by:.1f} mm so that it is joined to what it stood beside")
            for t, piece, board, gb in words.values():        # what comes later must not hide the user's words
                n = np.array(FACES[t["face"]][0], float)
                front = piece.translate(tuple(n * 0.2)) + piece
                if (front ^ m).volume() > 0.02 * front.volume():
                    right = np.cross(np.array(FACES[t["face"]][1], float), n)
                    ends = [sorted((float(np.dot(b[0], right)), float(np.dot(b[1], right)))) for b in (_bounds(piece), _bounds(m), _bounds(board))]
                    if not t["turn"]:
                        at = (ends[2][0] + ends[2][1]) / 2 + t["offset"][0]
                        ends[0] = [at + gb[0], at + gb[2]]
                    covered.append({"height": t["height"], "text": t["id"], "words": t["text"], "part": q["id"], "right": right.tolist(), "ends": ends})
            if q["op"] == "cut":
                before = sum(s["solid"].volume() for s in solids)
                give_way(m, set(q["from"]) or None)
                if before - sum(s["solid"].volume() for s in solids) < 0.01:
                    raise DesignError(f"{w}: the cut touches nothing; check where it is")
                continue
            give_way(m)
            solids.append({"id": q["id"], "of": q["id"], "color": q["color"], "solid": m, "model": q["shape"] == "model", **({"relief": True} if q["shape"] == "relief" else {})})
        except DesignError as exc:
            raise exc if str(exc).startswith("part ") else DesignError(f"{w}: {exc}") from exc
    for s in solids:
        if s["of"] in whole and s["solid"].volume() < 0.995 * whole[s["of"]]:
            raise DesignError(f"part {s['of']}: a later part covers or cuts the QR code")
    left = [s for s in solids if not s["solid"].is_empty() and s["solid"].volume() > 0.01]
    gone = [s["id"] for s in solids if s not in left]
    if gone:
        warns.append(f"nothing is left of {', '.join(gone)}: later parts cover it completely")
    if not left:
        raise DesignError("the design came out empty")
    return {"solids": left, "notes": notes, "warnings": warns, "covered": covered}


def said_covered(c: dict) -> str:
    (a, b), (d, e), (g, h) = c["ends"]
    mid = (g + h) / 2
    return (f"part {c['part']} covers a part of the words {c['words']!r}: seen from that side the words reach from {a - mid:.0f} to {b - mid:.0f} mm and it from "
            f"{d - mid:.0f} to {e - mid:.0f} mm of the middle; put them side by side or make them smaller")


def side_by_side(design: dict, covered: list) -> Optional[dict]:
    """The design with a part that covers words moved beside them, both centred, the words made smaller where there is no room; None when that cannot work."""
    import copy
    if not covered:
        return None
    c, d = covered[0], copy.deepcopy(design)
    t, q = (next(x for x in d["parts"] if x["id"] == c[k]) for k in ("text", "part"))
    if t["turn"] or t["arc"] or q["op"] == "cut":
        return None
    (a, b), (e, f), (g, h) = c["ends"]
    room, gap = 0.92 * (h - g), max(2.0, 0.03 * (h - g))
    k = min(1.0, (room - gap - (f - e)) / (b - a))
    if k < 0.4:
        return None
    wt, wq = k * (b - a), f - e
    left = (g + h - (wt + gap + wq)) / 2
    first = (e + f) < (a + b)                                                    # which of them was more to the left stays there
    dt = left + (wq + gap if first else 0) + wt / 2 - (a + b) / 2
    dq = left + (0 if first else wt + gap) + wq / 2 - (e + f) / 2
    t["height"] = round(c["height"] * k, 2)
    t["offset"][0] = round((a + b) / 2 + dt - (g + h) / 2, 2)
    if q.get("face"):
        if FACES[q["face"]] != FACES[t["face"]]:
            return None
        q["offset"][0] = round(q["offset"][0] + dq, 2)
    else:
        q["at"] = [round(x + dq * r, 2) for x, r in zip(q["at"], c["right"])]
    return d


def scaled(design: dict, k: float) -> dict:
    """A normalised design at k times its size. The depth of lettering stays (it is set by the layers), and so do screw holes
    and the thickness of a relief."""
    import copy
    d = copy.deepcopy(design)
    for q in d["parts"]:
        if q["shape"] == "gridfinity":
            raise DesignError("a Gridfinity part has fixed sizes and cannot be scaled; change its units instead")
        for key in ("at", "size", "offset"):
            if key in q:
                q[key] = [x * k for x in q[key]] if isinstance(q[key], list) else q[key] * k
        for key in ("d", "d2", "h", "hole", "round", "chamfer", "height", "arc", "scale", "module", "pitch", "border"):
            if q.get(key):
                q[key] *= k
        if "points" in q:
            q["points"] = [[x * k for x in p] for p in q["points"]]
        r = q.get("repeat")
        if r and "ring" in r:
            r["ring"] *= k
        elif r:
            r["step"] = [x * k for x in r["step"]]
    return d


def ground(solids: list) -> tuple:
    """The whole print centred on X and Y and standing on z = 0. Returns how far it was moved."""
    lo = np.min([_bounds(s["solid"])[0] for s in solids], 0)
    hi = np.max([_bounds(s["solid"])[1] for s in solids], 0)
    t = (-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])
    for s in solids:
        s["solid"] = s["solid"].translate(t)
    return t
