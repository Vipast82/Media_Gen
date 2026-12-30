"""5.69.0: sizes that have to be right (print3d.py is the tool side).

Sizes come from the size fields, from the words, or from a drawing with dimension lines. Each becomes a dimension {"id" "D1", "name", "mm", "of":
width | depth | height | other, "kind"}. The language model says for each one what it is in its design ("measures"), and check() measures that on
the solids: a wrong size goes back to the model with both numbers. The finished print comes with a drawing of its own, to compare by eye.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np

import printshape as P

log = logging.getLogger("media-mcp.printsize")
UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "inch": 25.4, "inches": 25.4, '"': 25.4, "\u201d": 25.4, "''": 25.4, "ft": 304.8, "'": 304.8, "feet": 304.8,
         "millimeter": 1.0, "millimeters": 1.0, "millimetres": 1.0, "centimeters": 10.0, "centimetres": 10.0}
OVERALL = ("width", "depth", "height")
_N = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:[.,]\d+)?|\.\d+)"
_U = r"(?:millimet(?:er|re)s?|centimet(?:er|re)s?|inch(?:es)?|feet|mm|cm|in\b|ft|''|\"|\u201d|')"
TOLERANCE = 0.2                            # mm: a print is not truer than that


def number(t: str) -> float:
    t = t.strip().replace(",", ".")
    m = re.fullmatch(r"(?:(\d+)\s+)?(\d+)/(\d+)", t)
    if m:
        if int(m[3]) == 0:
            raise ValueError(f"{t} is not a number")
        return int(m[1] or 0) + int(m[2]) / int(m[3])
    return float(t)


def factor(unit: Optional[str], default: str = "mm") -> float:
    u = str(unit or default).strip().lower().rstrip(".")
    if u not in UNITS:
        raise ValueError(f"{unit!r} is not a unit I know: mm, cm or in")
    return UNITS[u]


def length(v, what: str, units: str = "mm") -> Optional[float]:
    """Millimetres from 90, "90 mm", "3.5 in", "3 1/2\"" or "9 cm"; a bare number is in `units`."""
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        mm = float(v) * factor(None, units)
    else:
        m = re.fullmatch(rf"({_N})\s*({_U})?", str(v).strip(), re.I)
        if not m:
            raise ValueError(f"{what}: {v!r} is not a size; write for example \"90 mm\" or \"3 1/2 in\"")
        mm = number(m[1]) * factor(m[2], units)
    if not 0.2 <= mm <= 2000:
        raise ValueError(f"{what}: {mm:g} mm is out of range")
    return round(mm, 3)


def dim(name: str, mm: float, of: str = "other", kind: str = "length", said: str = "") -> dict:
    return {"name": " ".join(str(name).split())[:80], "mm": round(float(mm), 2), "of": of if of in OVERALL else "other", "kind": kind, **({"said": said[:40]} if said else {})}


def from_text(t: str, units: str = "mm") -> list:
    """The overall sizes a text states plainly: "120 x 40 x 8 mm" (width, depth, height), "4 in wide", "height 90 mm"."""
    out: dict = {}
    m = re.search(rf"({_N})\s*({_U})?\s*(?:x|\u00d7|by)\s*({_N})\s*({_U})?\s*(?:x|\u00d7|by)\s*({_N})\s*({_U})?", t, re.I)
    if m:
        last = m[6] or m[4] or m[2] or units
        for of, a, b in zip(OVERALL, (m[1], m[3], m[5]), (m[2], m[4], m[6])):
            out[of] = dim(f"overall {of}", number(a) * factor(b or last), of, said=m[0])
    words = {"width": "wide|width", "depth": "deep|depth", "height": "tall|high|height"}
    for of, w in words.items():
        g = re.search(rf"\b(?:overall|total)\s+(?:{w})\b\s*(?:is|of|:|=)?\s*({_N})\s*({_U})?", t, re.I) \
            or re.fullmatch(rf"\s*(?:{w})\s*(?:is|of|:|=)?\s*({_N})\s*({_U})?\s*", t, re.I)
        if g and of not in out:
            out[of] = dim(f"overall {of}", number(g[1]) * factor(g[2], units), of, said=g[0])
    return list(out.values())


def from_answer(rows, text: Optional[str], units: str = "mm") -> list:
    """The dimensions a language model found. With `text`, a number that is not in it is left out: none is made up."""
    out = []
    for q in rows if isinstance(rows, list) else []:
        if not isinstance(q, dict):
            continue
        try:
            v = q.get("value")
            n = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else number(str(v))
            kind = str(q.get("kind") or "length").lower()
            if text is not None and not any(abs(n - x) < 1e-3 for x in numbers(text)):
                continue
            mm = n if kind == "angle" else n * factor(q.get("unit"), units)
        except (ValueError, TypeError):
            continue
        if kind == "radius":
            mm, kind = 2 * mm, "diameter"
        if not 0.1 <= mm <= 2000:
            continue
        out.append(dim(q.get("name") or q.get("of") or "size", mm, str(q.get("of") or "other").lower(), kind, f"{v} {q.get('unit') or units}"))
    return out[:40]


def numbers(t: str) -> list:
    return [number(m) for m in re.findall(_N, t)]


def merge(*lists) -> list:
    """One list with ids; the first to name an overall size wins, and the same size under the same name counts once."""
    out, have = [], set()
    for rows in lists:
        for d in rows:
            key = d["of"] if d["of"] != "other" else (re.sub(r"\W+", "", d["name"].lower()), round(d["mm"], 1))
            if key not in have:
                have.add(key)
                out.append(dict(d))
    for i, d in enumerate(out):
        d["id"] = f"D{i + 1}"
    return out


READ_SYSTEM = """You read a drawing with dimensions: a technical drawing, a sketch by hand with sizes written on it, or a photo with measurements.
List EVERY number that states a size, with what it measures. Follow each dimension line to its two ends before you name it.
Width goes left to right in the front view, height goes up in the front view, depth goes away from the viewer (up in the top view).
Answer with JSON only: {"unit": "mm"|"cm"|"in" (as noted on the drawing, else null), "shape": "the object in three or four plain sentences: its
parts, where they sit, what is a hole and what sticks out", "dimensions": [{"name": "what it measures, e.g. hole diameter, plate thickness, hole
to left edge", "value": number as written (fractions as text, "3 1/2"), "unit": unit written beside it or null, "of": "width"|"depth"|"height" ONLY for
the overall size of the whole object, else "other", "kind": "length"|"diameter"|"radius"|"angle"}], "words": "lettering that is to be ON the object itself (a name, a logo's text), or
empty: titles, names of views, notes, sizes and units describe the drawing and never belong here", "unclear": ["what you cannot read or is missing"]}
Never guess a number: one you cannot read goes into "unclear"."""


CAPTION = re.compile(r"""(?ix) \d | [\u00d8\u2300\u00b0"] | \b(?: views? | section | detail | elevation | plan | isometric | scale | sizes? | dimensions? | units? | mm | cm | inch(?:es)? |
    millimet(?:er|re)s? | thro?u(?:gh)? | holes? | title | drawn | date | sheet | rev | material | tolerances? | drawing | not\s+to )\b
    | ^\s*(?:top|front|side|back|rear|left|right|bottom)\s*$""")


def lettering(words: str) -> str:
    """The words a drawing wants on the thing, without the drawing's own captions: a plate was found "not ready" because "TOP VIEW" was not on it (5.70.2)."""
    rows = [x.strip() for x in re.split(r"[,;\n]", str(words or ""))]
    if any(CAPTION.search(x) for x in rows):                                    # a sheet with captions: the rest of its text is its title and notes
        return ""
    return ", ".join(x for x in rows if x)


def pages(path: Path, side: int = 1024) -> list:
    """The drawing cut into four overlapping, enlarged quarters: small figures are easier to read there."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    k = max(1.0, side / (0.58 * max(w, h)))
    out = []
    for x in (0, 0.42):
        for y in (0, 0.42):
            c = im.crop((int(x * w), int(y * h), int((x + 0.58) * w), int((y + 0.58) * h)))
            out.append(c.resize((max(1, int(c.width * k)), max(1, int(c.height * k))), Image.LANCZOS))
    return out


def read_drawing(path: Path, ask, part, units: Optional[str], work: Path) -> dict:
    """{"dims", "shape", "words", "unclear", "unit"}: the drawing read twice, once whole and once with its quarters
    enlarged. A size that only one reading has is used, and named so that the user can check it."""
    first = ask(READ_SYSTEM, [part(path, 2048), {"type": "text", "text": "Read this drawing."}], 0.0)
    more = [part(path, 1280)]
    for i, c in enumerate(pages(path)):
        f = work / f"quarter{i}.png"
        c.save(f)
        more.append(part(f, 1280))
    try:
        second = ask(READ_SYSTEM, [*more, {"type": "text", "text": "The first picture is the whole drawing, the others are its quarters enlarged (left top, left "
                                                          "bottom, right top, right bottom). Read all dimensions."}], 0.1)
    except Exception as exc:  # noqa: BLE001
        log.info("second reading failed: %s", exc)
        second = None
    unit = units or first.get("unit") or (second or {}).get("unit") or "mm"
    if str(unit).lower() not in UNITS:
        unit = "mm"
    a = from_answer(first.get("dimensions"), None, unit)
    unclear = [str(x)[:160] for x in first.get("unclear") or []][:6]
    if second is None:
        unclear.append("the drawing was read once only")
    else:
        b = from_answer(second.get("dimensions"), None, unit)
        left = [d["mm"] for d in b]
        for d in a:
            i = next((i for i, x in enumerate(left) if abs(x - d["mm"]) < 0.02 * d["mm"] + 0.01), None)
            if i is None:
                unclear.append(f"{d['name']} {d['mm']:g} mm was found in one of two readings only")
            else:
                left.pop(i)
        for d in b:
            if d["mm"] in left and not any(abs(d["mm"] - x["mm"]) < 0.02 * d["mm"] + 0.01 for x in a):
                left.remove(d["mm"])
                a.append(d)
                unclear.append(f"{d['name']} {d['mm']:g} mm was found in one of two readings only")
        for of in OVERALL:
            one, two = (next((d["mm"] for d in r if d["of"] == of), None) for r in (a, b))
            if one and two and abs(one - two) > 0.02 * one + 0.01:
                unclear.append(f"overall {of} was read as {one:g} and as {two:g} mm; {one:g} was used")
    return {"dims": a, "shape": str(first.get("shape") or "")[:1500], "words": str(first.get("words") or "").strip()[:120], "unclear": unclear[:8], "unit": unit}


# ================================================================== what the language model is told, and the check
MEASURES = """Sizes that must be right are listed as D1, D2... Add "measures" to the design: for EACH of them {"dim": "D1", "is": "..."}, where "is" says
what it is in your design, as one of:
  width | depth | height                      of the whole object (X, Y, Z)
  width(part) | depth(part) | height(part)    of one part, by its id, as it stands
  part.d, part.d2, part.hole, part.h, part.height, part.round, part.size.0 (.1, .2), part.depth, part.arc      a value you wrote
  wall(part)                                  the wall of a tube
  distance(a,b), distance_x(a,b), distance_y(a,b), distance_z(a,b)     between the middles of two parts
  gap(a,b)                                    the free room between two parts
  left(part), right(part), front(part), back(part), bottom(part), top(part)    from the middle of the part to that side of the whole object
They are measured. A size that is off by more than 0.2 mm comes back to you. All sizes are in mm, whatever the user wrote."""


def text(dims: list) -> str:
    return ("Sizes that must be right:\n" + "\n".join(
        f"{d['id']} {d['name']} = {d['mm']:g} {'degrees' if d['kind'] == 'angle' else 'mm'}" + (" (diameter)" if d["kind"] == "diameter" else "")
        for d in dims)) if dims else ""


def _measure(expr: str, design: dict, built: dict, model) -> float:
    whole = [P._bounds(s["solid"]) for s in built["solids"]]
    bare = [P._bounds(s["solid"]) for s in built["solids"] if not s.get("lettering")] or whole
    lo, hi = np.min([b[0] for b in bare], 0), np.max([b[1] for b in bare], 0)
    axis = {"width": 0, "depth": 1, "height": 2}
    e = re.sub(r"\s+", "", expr.lower())
    if e in axis:
        return float((hi - lo)[axis[e]])
    parts = {q["id"]: q for q in design["parts"]}
    move = np.array(built.get("moved") or (0, 0, 0))

    def box(pid: str) -> tuple:
        q = parts.get(pid)
        if not q:
            raise ValueError(f"there is no part {pid}")
        if q["shape"] in P.ON_FACE:
            b = [P._bounds(s["solid"]) for s in built["solids"] if s["of"] == pid]
            if not b:
                raise ValueError(f"{pid} is engraved and has no size of its own")
            return np.min([x[0] for x in b], 0), np.max([x[1] for x in b], 0)
        a, b = P._bounds(P.part_solid(q, model, built.get("picture")))
        return a + move, b + move
    m = re.fullmatch(r"(\w+)\(([\w,]+)\)", e)
    if m:
        fn, ids = m[1], m[2].split(",")
        if fn == "wall":
            q = parts.get(ids[0]) or {}
            if q.get("shape") != "tube":
                raise ValueError(f"{ids[0]} is not a tube")
            return (q["d"] - q["hole"]) / 2
        a = box(ids[0])
        mid = (a[0] + a[1]) / 2
        if fn in axis:
            return float((a[1] - a[0])[axis[fn]])
        side = {"left": (0, lo), "right": (0, hi), "front": (1, lo), "back": (1, hi), "bottom": (2, lo), "top": (2, hi)}.get(fn)
        if side:
            return float(abs(side[1][side[0]] - mid[side[0]]))
        if len(ids) == 2:
            b = box(ids[1])
            d = np.abs((b[0] + b[1]) / 2 - mid)
            if fn == "distance":
                return float(np.linalg.norm(d))
            if fn in ("distance_x", "distance_y", "distance_z"):
                return float(d["xyz".index(fn[-1])])
            if fn == "gap":
                return float(np.linalg.norm(np.maximum(0, np.maximum(a[0] - b[1], b[0] - a[1]))))
        raise ValueError(f"{expr} is not a measure")
    m = re.fullmatch(r"(\w+)\.(\w+)(?:\.(\d))?", e)
    if m and m[1] in parts:
        v = parts[m[1]].get(m[2])
        if isinstance(v, list) and m[3] and int(m[3]) < len(v):
            v = v[int(m[3])]
        if isinstance(v, (int, float)):
            return float(v)
    raise ValueError(f"{expr} is not a measure of this design")


def check(dims: list, design: dict, built: dict, model=None) -> tuple:
    """(findings, rows): what is off, and every dimension with what was measured."""
    said = {m["dim"].upper(): m["is"] for m in design.get("measures") or []}
    finds, rows = [], []
    for d in dims:
        expr = d["of"] if d["of"] in OVERALL else said.get(d["id"], "")
        row = {**d, "is": expr, "measured": None, "ok": None}
        rows.append(row)
        if d["kind"] == "angle":
            continue
        if not expr:
            finds.append({"check": "dimension", "level": "warn", "what": f"{d['id']} ({d['name']}, {d['mm']:g} mm) was not measured: the design does not say where it is"})
            continue
        try:
            got = _measure(expr, design, built, model)
        except (ValueError, KeyError, P.DesignError) as exc:
            finds.append({"check": "dimension", "level": "warn", "what": f"{d['id']} ({d['name']}, {d['mm']:g} mm) could not be measured: {exc}"})
            continue
        row["measured"] = round(got, 2)
        row["ok"] = abs(got - d["mm"]) <= max(TOLERANCE, 0.002 * d["mm"])
        if not row["ok"]:
            finds.append({"check": "dimension", "level": "fail", "what": f"{d['name']} should be {d['mm']:g} mm and is {got:.2f} mm ({expr})"})
    return finds, rows


def fit(size: list, dims: list) -> Optional[float]:
    """How much to scale something that must keep its proportions so that it fits the overall sizes asked for."""
    k = [d["mm"] / size[OVERALL.index(d["of"])] for d in dims if d["of"] in OVERALL and size[OVERALL.index(d["of"])] > 0]
    return min(k) if k else None


# ================================================================== a drawing of the result
def sheet(built: dict, rows: list, colours: list, title: str, dest: Path) -> Optional[Path]:
    """Front, top and right view with the overall sizes, and a table of the sizes asked for. Never fails the job."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        import printmodel as M
        W, H = 2000, 1400
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im)
        file = next((x / "Inter[opsz,wght].ttf" for x in P.FONT_DIRS if (x / "Inter[opsz,wght].ttf").is_file()), None)
        font = lambda n: ImageFont.truetype(str(file), n) if file else ImageFont.load_default(n)         # noqa: E731
        lo = np.min([P._bounds(s["solid"])[0] for s in built["solids"]], 0)
        hi = np.max([P._bounds(s["solid"])[1] for s in built["solids"]], 0)
        w, dp, h = hi - lo
        table = [r for r in rows if r["measured"] is not None or r["kind"] == "angle" or not r["is"]]
        area = 1300 if table else 1900
        k = min((area - 330) / (w + dp), (H - 380) / (h + dp))
        x0, y0 = 150, 130 + dp * k + 110                          # top view above the front view, the right view beside it
        views = [("front", x0, y0, 0, 2, (0, -1, 0)), ("top", x0, 130, 0, 1, (0, 0, 1)), ("right", x0 + w * k + 130, y0, 1, 2, (1, 0, 0))]
        size = {"front": (w, h), "top": (w, dp), "right": (dp, h)}
        meshes = []
        for s in built["solids"]:
            v, f = M.mesh_of(s["solid"])
            t = v[f]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
            meshes.append((s, v, f, t, n))
        for name, ox, oy, a, b, look in views:
            look = np.array(look, float)
            tris = []
            for s, v, f, t, n in meshes:
                see = n @ look > 0.02
                base = np.array(P._rgb(colours[s["color"] - 1]["hex"]), float)
                for tri, shade in zip(t[see], (n[see] @ look)):
                    c = 0.35 * base + 0.65 * np.array([238.0] * 3)
                    tris.append((float((tri @ look).mean()), tri, tuple(int(x) for x in c * (0.72 + 0.28 * shade))))
            tris.sort(key=lambda q: q[0])
            hgt = size[name][1]
            pt = lambda p: (ox + (p[a] - lo[a]) * k, oy + (hgt - (p[b] - lo[b])) * k)                  # noqa: E731
            for _, tri, c in tris:
                d.polygon([pt(p) for p in tri], fill=c)
            for s, v, f, t, n in meshes:                              # sharp edges that face the viewer
                if len(f) > 20000:
                    continue
                edges: dict = {}
                for i, q in enumerate(f):
                    for e in ((q[0], q[1]), (q[1], q[2]), (q[2], q[0])):
                        edges.setdefault((min(e), max(e)), []).append(i)
                for (p, q), fs in edges.items():
                    if len(fs) == 2 and n[fs[0]] @ n[fs[1]] < 0.8 and max(n[fs[0]] @ look, n[fs[1]] @ look) > 0.02:
                        d.line([pt(v[p]), pt(v[q])], fill="#5a6068", width=1)
            d.text((ox, oy - 34 if name != "front" else oy - 34), name, fill="#30363d", font=font(24))
        ink = "#1f4fc4"

        def across(x1, x2, y, t):
            d.line([(x1, y), (x2, y)], fill=ink, width=2)
            for x, s in ((x1, 1), (x2, -1)):
                d.polygon([(x, y), (x + 12 * s, y - 5), (x + 12 * s, y + 5)], fill=ink)
                d.line([(x, y - 24), (x, y + 8)], fill=ink, width=1)
            d.text(((x1 + x2) / 2, y + 22), t, fill=ink, font=font(26), anchor="mm")

        def up(y1, y2, x, t):
            d.line([(x, y1), (x, y2)], fill=ink, width=2)
            for y, s in ((y1, 1), (y2, -1)):
                d.polygon([(x, y), (x - 5, y + 12 * s), (x + 5, y + 12 * s)], fill=ink)
                d.line([(x - 8, y), (x + 24, y)], fill=ink, width=1)
            d.text((x - 14, (y1 + y2) / 2), t, fill=ink, font=font(26), anchor="rm")
        across(x0, x0 + w * k, y0 + h * k + 30, f"{w:.1f}")
        up(y0, y0 + h * k, x0 - 30, f"{h:.1f}")
        up(130, 130 + dp * k, x0 - 30, f"{dp:.1f}")
        d.text((40, 24), f"{title}: {w:.1f} x {dp:.1f} x {h:.1f} mm (width x depth x height)", fill="black", font=font(32))
        if table:
            y = 120
            d.text((1340, y), "asked for (mm)          measured", fill="black", font=font(24))
            for r in table[:34]:
                y += 34
                got = "not measured" if r["measured"] is None else f"{r['measured']:g}"
                d.text((1340, y), f"{r['mm']:g}", fill="black", font=font(22))
                d.text((1440, y), r["name"][:34], fill="#444c56", font=font(20))
                d.text((W - 40, y), got, fill="#1a7f37" if r["ok"] else "#b35900" if r["measured"] is None else "#cf222e", font=font(22), anchor="ra")
        im.save(dest)
        return dest
    except Exception as exc:  # noqa: BLE001
        log.warning("dimension drawing failed: %s", exc)
        return None
