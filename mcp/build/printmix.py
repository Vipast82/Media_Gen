"""5.71.0: colours mixed from the filaments that are loaded (Snapmaker calls it Full Spectrum).

Nothing is melted together: whole layers of two or three filaments take turns, and the eye blends them on the print's upright sides. Snapmaker Orca
2.4.1 keeps each mix as a filament of its own behind the real ones (number 5 and up) in the setting "mixed_filament_definitions", one row a mix:
    a,b,enabled,custom,percent of b,0,g,w,m2,d0,o0,u<id>,<pattern>
where the pattern names the filament of each layer in turn: "332" is two layers of filament 3, then one of 2. Learned by slicing test cubes with it on
2026-12-29 and reading the G-code's tool changes; a row with only the first five fields works too.

What a mix looks like: MODEL below was fitted to the photos of Snapmaker's 60 two-filament and 8 three-filament swatches (cyan, magenta, yellow with white or
grey) and to Orca's own preview for yellow, black and red. It is off by 9 (CIELAB) on average where a plain average of the colours is off by 33:
yellow and black make olive green, not mustard. The swatches were translucent; ordinary PLA is more opaque, so a printed chart (kind "color_chart") tells more.
"""
from __future__ import annotations

import itertools
from typing import Optional

import numpy as np

import printshape as P

MODEL = (-0.3983, 0.0186, 0.0361, 0.0179, 0.0267, 0.0638, 0.0176, 0.0073)
REAL = 4                                     # the printer's places: a mix is filament 5 and up
MOST = 12                                    # mixes in one print
# how the layers take turns; short turns, or the eye sees stripes
PAIRS = (("ab", 0), ("aab", 1), ("abb", 1), ("aaab", 4), ("abbb", 4))
TRIPLES = (("abc", 4), ("abac", 5), ("babc", 5), ("cacb", 5))
PRICE = 5.0                                  # a mix has to be this much nearer (CIELAB) than a spool to be worth its thin layers
NAMES = {"white": "F4F4F0", "light grey": "C8CACC", "grey": "8C8F92", "gun metal grey": "53565A", "dark grey": "3E4042", "black": "1A1A1A", "red": "D02020", "dark red": "7A1A1A",
         "maroon": "4F2024", "orange": "EC6A1E", "dark orange": "C2501C", "salmon": "E9826B", "coral": "E3604B", "pink": "F08CB0", "rose": "E0567A", "light pink": "F3BFC8", "magenta": "C8267E",
         "purple": "6E3FA3", "dark purple": "43285E", "lilac": "B79AD0", "blue": "1F4FC4", "light blue": "6CB8E6", "dark blue": "16305E", "slate blue": "4E6484", "teal": "1F7F80",
         "turquoise": "35B8B0", "green": "2E8B3A", "light green": "8CCB6E", "dark green": "1D4F2B", "lime green": "A6CF2F", "olive green": "5C5A2A", "dark olive green": "3D3E28",
         "moss green": "7A7D3A", "sage green": "8E9A7A", "khaki": "A39A6A", "yellow": "F6CF1C", "light yellow": "F6E787", "mustard": "C19A22", "cream": "F3E9D2", "beige": "E6D3B3",
         "tan": "C9A878", "light brown": "9C6B43", "brown": "6B4226", "dark brown": "402A22", "gold": "C9A227"}
# what people print: for "which four give the most" when nothing is said about the object
COMMON = ("white", "light grey", "grey", "black", "red", "dark red", "orange", "pink", "purple", "blue", "light blue", "dark blue", "teal", "green", "light green", "dark green", "olive green",
          "yellow", "beige", "tan", "light brown", "brown", "dark brown")


def _lin(h) -> np.ndarray:
    c = np.asarray(P._rgb(h), float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _hex(lin: np.ndarray) -> str:
    s = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.maximum(lin, 0) ** (1 / 2.4) - 0.055)
    return "#%02X%02X%02X" % tuple(int(round(255 * float(np.clip(x, 0, 1)))) for x in s)


def _labs(hexes) -> np.ndarray:
    return P._lab(np.array([[P._rgb(h) for h in hexes]], np.uint8))[0]


def blend(hexes: list, shares: Optional[list] = None) -> str:
    """The colour that layers of these filaments make together."""
    p, low, a, b, c, d, e, f = MODEL
    m = np.array([[1 - a - b, a, b], [c, 1 - c - d, d], [e, f, 1 - e - f]])
    w = np.asarray(shares or [1] * len(hexes), float)
    x = np.maximum(np.array([_lin(h) for h in hexes]) @ m.T, low)
    return _hex(np.clip(np.linalg.solve(m, ((w / w.sum()) @ x ** p) ** (1 / p)), 0, 1))


def name_of(hex_: str) -> str:
    d = np.linalg.norm(_labs(["#" + h for h in NAMES.values()]) - _labs([hex_])[0], axis=1)
    return list(NAMES)[int(d.argmin())]


def real(cols: list) -> list:
    return [c for c in cols if not c.get("mix")]


def recipes(n: int) -> list:
    """[(turns as places 0..n-1, what it costs)] of every mix of n filaments."""
    out = []
    for a, b in itertools.combinations(range(n), 2):
        out += [([{"a": a, "b": b}[x] for x in t], PRICE + k) for t, k in PAIRS]
    for a, b, c in itertools.combinations(range(n), 3):
        out += [([{"a": a, "b": b, "c": c}[x] for x in t], PRICE + k) for t, k in TRIPLES]
    return out


def fits(cols: list, mat: str = "PLA") -> bool:
    """Only one kind of plastic can be mixed: Orca refuses the others."""
    from printsetup import family
    return len(cols) > 1 and len({family(c.get("material") or mat) for c in cols}) == 1


def entry(cols: list, turns: list) -> dict:
    """The colour a design knows a mix by; turns: numbers (1..) of the real filaments in cols."""
    h = blend([cols[i - 1]["hex"] for i in turns])
    return {"name": name_of(h), "hex": h, "mix": [int(i) for i in turns]}


def refresh(cols: list) -> list:
    """The mixes of a list whose real filaments were exchanged; one that names a missing filament goes."""
    base = real(cols)
    return base + apart_names(base, [entry(base, c["mix"]) for c in cols if c.get("mix") and max(c["mix"]) <= len(base)])


def offer(cols: list, most: int = MOST, apart: float = 13.0) -> list:
    """The mixes that differ most from the filaments and from each other, short turns before long ones."""
    base = real(cols)
    rec = recipes(len(base))
    ents = [entry(base, [i + 1 for i in t]) for t, _ in rec]
    out: list = []
    if ents:
        ml, cost = _labs([e["hex"] for e in ents]), np.array([c for _, c in rec])
        near = np.linalg.norm(ml[:, None] - _labs([c["hex"] for c in base])[None], axis=2).min(1)
        while len(out) < most:
            i = int(np.where(near >= apart, near - 1.5 * cost, -99).argmax())
            if near[i] < apart:
                break
            out.append(ents[i])
            near = np.minimum(near, np.linalg.norm(ml - ml[i], axis=1))
    return apart_names(base, out)


def apart_names(base: list, mixes: list) -> list:
    """Two browns get their hex value into the name."""
    said = [c["name"].lower() for c in [*base, *mixes]]
    return [{**e, "name": f"{e['name']} {e['hex']}"} if said.count(e["name"].lower()) > 1 and e["hex"] not in e["name"] else e for e in mixes]


def choose(cols: list, targets: list, most: int = MOST, gain: float = 6.0) -> list:
    """The mixes this print needs: for every wanted colour [(hex, weight)] that a real filament meets badly, the nearest mix."""
    base = real(cols)
    if len(base) < 2 or not targets:
        return []
    rec = recipes(len(base))
    ents = [entry(base, [i + 1 for i in t]) for t, _ in rec]
    rl, ml, cost = _labs([c["hex"] for c in base]), _labs([e["hex"] for e in ents]), np.array([k for _, k in rec])
    out: list = []
    for h, _ in sorted(targets, key=lambda t: -t[1]):
        x = _labs([h])[0]
        have = float(np.linalg.norm(rl - x, axis=1).min())
        have = min([have] + [float(np.linalg.norm(_labs([e["hex"]])[0] - x)) for e in out])
        d = np.linalg.norm(ml - x, axis=1) + cost
        i = int(d.argmin())
        if d[i] + gain < have and len(out) < most:
            out.append(ents[i])
    return apart_names(base, out)


def best(owned: list, targets: list, k: int = 4, keep: Optional[list] = None, mat: str = "PLA", mix: bool = True) -> dict:
    """Which k of the owned filaments come nearest to the wanted colours, their mixes included. keep: what is loaded now, which wins when it is
    about as good. {"filaments": [...], "off": mean distance, "loaded_off": the same for what is loaded or None}."""
    from printsetup import family
    from collections import Counter
    if not owned:
        return {"filaments": [], "off": None, "loaded_off": None}
    fam = Counter(family(q.get("material") or mat) for q in owned).most_common(1)[0][0]
    pool = [q for q in owned if family(q.get("material") or mat) == fam]
    want = _labs([h for h, _ in targets])
    w = np.array([max(float(s), 1e-3) for _, s in targets])
    w = w / w.sum()
    if len(pool) > 18:                                 # all sets of four of forty spools would take minutes
        near = np.linalg.norm(want[:, None] - _labs([q["hex"] for q in pool])[None], axis=2)
        score = (near * w[:, None]).sum(0) * 0.3 + near.min(0)
        ends = {int(_labs([q["hex"] for q in pool])[:, 0].argmin()), int(_labs([q["hex"] for q in pool])[:, 0].argmax())}
        ids = sorted(set(np.argsort(score)[:16].tolist()) | ends)
        pool = [pool[i] for i in ids]
    n, k = len(pool), min(k, len(pool))
    rec = [([i], 0.0) for i in range(n)] + (recipes(n) if mix else [])
    d = np.linalg.norm(want[:, None] - _labs([blend([pool[i]["hex"] for i in t]) if len(t) > 1 else pool[t[0]]["hex"] for t, _ in rec])[None], axis=2)
    d = np.minimum(d + np.array([c for _, c in rec])[None], 70)
    bits = np.array([sum(1 << i for i in set(t)) for t, _ in rec])
    in_rack = [any(q["hex"] == r["hex"] and (q.get("material") or mat) == (r.get("material") or mat) for r in keep or []) for q in pool]

    def off(group) -> float:
        m = sum(1 << i for i in group)
        return float(w @ d[:, (bits & ~m) == 0].min(1))
    rows = [(off(g) - 0.5 * sum(in_rack[i] for i in g), g) for g in itertools.combinations(range(n), k)]
    top = min(rows)
    now = [i for i in range(n) if in_rack[i]][:k]
    loaded_off = off(now) if now else None
    if loaded_off is not None and len(now) == min(k, len(keep or [])) and loaded_off <= off(top[1]) + 2.5:
        top = (loaded_off, tuple(now))
    return {"filaments": [dict(pool[i]) for i in top[1]], "off": round(off(top[1]), 1), "loaded_off": None if loaded_off is None else round(loaded_off, 1)}


def in_words(c: dict, cols: list) -> str:
    """"2 layers yellow, 1 layer black" for a mix."""
    base = real(cols)
    n = {i: c["mix"].count(i) for i in dict.fromkeys(c["mix"])}
    if len(set(n.values())) == 1:
        return " and ".join(base[i - 1]["name"] for i in n) + " in turns"
    return " and ".join(f"{k} layer{'s' if k > 1 else ''} {base[i - 1]['name']}" for i, k in n.items())


def price(c: dict) -> float:
    """What a colour costs when a sculpture's skin is sorted: a grey more than an olive, because highlights on black look grey."""
    if not c.get("mix"):
        return 0.0
    grey = float(np.linalg.norm(_labs([c["hex"]])[0][1:])) < 8
    return (PRICE - 1 if len(set(c["mix"])) == 2 else PRICE + 2) + (3 if grey else 0)


def rows(mixes: list) -> str:
    """Orca's setting. mixes: the turns of each, as numbers of the printer's places."""
    out = []
    for n, t in enumerate(mixes):
        two = list(dict.fromkeys(t))
        if not 2 <= len(two) <= 3 or not all(isinstance(i, int) and 1 <= i <= REAL for i in t) or len(t) > 9:
            raise ValueError(f"mix {n + 1}: name 2 or 3 of the printer's filaments")
        out.append(f"{two[0]},{two[1]},1,1,{round(100 * t.count(two[1]) / len(t))},0,g,w,m2,d0,o0,u{n + 1},{''.join(map(str, t))}")
    return ";".join(out)


def turns_of(text: str) -> list:
    """The mixes of a project file (its setting read back); one without a pattern by its percentage."""
    out = []
    for r in str(text or "").split(";"):
        q = r.split(",")
        try:
            a, b, on, share = int(q[0]), int(q[1]), q[2] == "1", int(float(q[4]))
        except (ValueError, IndexError):
            continue
        if not on or "d1" in q:
            continue
        last = q[-1] if len(q) > 11 and q[-1].isdigit() else ""
        k = max(1, min(3, round(4 * share / 100)))
        out.append([int(c) for c in last] if last else [a] * (4 - k) + [b] * k if share != 50 else [a, b])
    return out


def chart(cols: list) -> dict:
    """A small plate with a block for every filament and every mix, numbered: how they look on this printer."""
    cols = real(cols) + offer(cols, MOST)
    n = len(cols)
    per = 8 if n > 8 else n
    lines = -(-n // per)
    w, dp = per * 12 + 3.0, lines * 15 + 3.0
    lum = _labs([c["hex"] for c in real(cols)])[:, 0]
    light, dark = int(lum.argmax()) + 1, int(lum.argmin()) + 1
    parts = [{"id": "plate", "shape": "box", "color": light, "size": [w, dp, 2], "round": 2}]
    for i in range(n):
        x, y = (i % per - (per - 1) / 2) * 12, ((lines - 1) / 2 - i // per) * 15
        parts.append({"id": f"block{i + 1}", "shape": "box", "color": i + 1, "size": [9, 5, 8.4], "at": [x, y + 3.2, 1.6]})
        parts.append({"id": f"number{i + 1}", "shape": "text", "color": dark if dark != light else light, "text": str(i + 1), "height": 6, "font": "bold", "depth": 0.8 if dark != light else 0.6,
                      "style": "raised" if dark != light else "engraved", "on": "plate", "face": "top", "offset": [x, y - 3.8]})
    return {"title": "color chart", "colors": cols, "parts": parts}
