"""5.69.0: what is loaded in the printer and how a print is set up (print3d.py is the tool side).

Four spools are not always four colours: one can be a support that dissolves in water (PVA, BVOH) or snaps off (Support for PLA, or PETG under
PLA). A filament here is {"slot" 1-4, "name", "hex", "material", "use": "color" | "support"}; designs only ever see the colours.

Where the support rules come from: the slicer's own advice for support material (no gap, closed interface, support layers at the model's
height), Snapmaker's page on its PVA (sticks to PLA, PETG and TPU), and users who found that a PVA skin on a PLA support comes loose, so a
dissolving filament makes the whole support unless it is asked to make only the skin.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np

import printshape as P

COLOR_MATERIALS = ("PLA", "PLA Matte", "PLA Silk", "PETG", "PETG HF", "TPU", "ABS", "ASA")
# support filament -> does water dissolve it, and which plastics it holds without ruining them
SUPPORT_MATERIALS = {"PVA": {"dissolves": True, "for": ("PLA", "PETG", "TPU"), "nozzles": (0.4, 0.6, 0.8)},
                     "BVOH": {"dissolves": True, "for": ("PLA", "PETG"), "nozzles": (0.4,)},
                     "Support For PLA": {"dissolves": False, "for": ("PLA",), "nozzles": (0.2, 0.4, 0.6, 0.8)}}
PAIRS = {("PETG", "PLA"), ("PLA", "PETG")}              # two model plastics that let go of each other
SOLUBLE = re.compile(r"(?i)\b(?:dissolv\w*|(?:water[- ]?)?solub\w*|pva|bvoh)\b")
BREAKAWAY = re.compile(r"(?i)\b(?:break[- ]?away|support for pla|snap[- ]?off)\b")
NAMED = {                                  # filament colours as people say them; anything else goes by the CSS names
    "black": "#1A1A1A", "white": "#F4F4F0", "red": "#D02020", "blue": "#1F4FC4", "green": "#2E8B3A", "yellow": "#F6CF1C",
    "orange": "#F47A1A", "purple": "#6E3FA3", "pink": "#F08CB0", "grey": "#8C8F92", "gray": "#8C8F92", "brown": "#6B4226",
    "beige": "#E6D3B3", "tan": "#C9A878", "gold": "#C9A227", "silver": "#B8BCC0", "light blue": "#6CB8E6", "dark blue": "#16305E",
    "navy": "#16305E", "light green": "#8CCB6E", "dark green": "#1D4F2B", "cream": "#F3E9D2", "skin": "#E8B998", "bronze": "#8C5A2B",
    "copper": "#B4683A", "light grey": "#C8CACC", "light gray": "#C8CACC", "dark grey": "#4A4D50", "dark gray": "#4A4D50",
    "natural": "#EDE4B0", "clear": "#E8ECEE", "transparent": "#E8ECEE"}
_MAT = re.compile(r"(?i)\b(pla\s+matte|matte\s+pla|pla\s+silk|silk\s+pla|petg\s+hf|petg|pla|tpu|abs|asa)\b")


def family(material: str) -> str:
    return "Support" if material in SUPPORT_MATERIALS else str(material).split()[0].upper()


def material(v: Optional[str], default: str = "PLA") -> str:
    t = " ".join(str(v or default).split())
    m = next((x for x in COLOR_MATERIALS if x.lower() == t.lower()), None)
    if not m:
        raise ValueError(f"material must be one of {', '.join(COLOR_MATERIALS)}")
    return m


def colour(v) -> dict:
    """{"name", "hex"} from "#D02020", "red", "matte black", "Snow White #F4F4F0"."""
    t = " ".join(str(v or "").split())
    m = re.search(r"#?\b([0-9a-fA-F]{6})\b", t)
    if m:
        name = (t[:m.start()] + t[m.end():]).strip(" ()-,:#")
        return {"name": name[:40] or "#" + m[1].upper(), "hex": "#" + m[1].upper()}
    words = t.lower().split()
    for i in range(len(words)):                       # "matte dark blue" -> "dark blue"
        k = " ".join(words[i:])
        if k in NAMED:
            return {"name": t[:40], "hex": NAMED[k]}
    try:
        from PIL import ImageColor
        return {"name": t[:40], "hex": "#%02X%02X%02X" % ImageColor.getrgb("".join(words))[:3]}
    except ValueError:
        raise ValueError(f"filaments: {t!r} is not a colour I know; give its hex value, e.g. \"#D02020\"") from None


def filament(v) -> dict:
    """One spool: "red", "black PETG", "matte white PLA #F4F4F0", "dissolvable support", "PVA", "white PETG for supports", or
    {"color"/"name"/"hex", "material", "use"}."""
    if isinstance(v, dict):
        kind = str(v.get("material") or "").strip()
        use = str(v.get("use") or ("support" if v.get("support") is True else "")).lower()
        t = " ".join(str(x) for x in (v.get("color") or v.get("name") or "", v.get("hex") or "") if x)
        got = filament(" ".join(x for x in (t, kind, "for supports" if use == "support" else "") if x) or "")
        if v.get("name"):
            got["name"] = str(v["name"])[:40]
        if use == "color" and got["use"] == "support":
            raise ValueError(f"filaments: {got['material']} is a support material, not a colour")
        if isinstance(v.get("slot"), int) and 1 <= v["slot"] <= 4:
            got["slot"] = v["slot"]
        return got
    t = " ".join(str(v or "").split())
    if not t:
        raise ValueError("filaments: one of them is empty")
    support = bool(re.search(r"(?i)\bsupports?\b", t)) or bool(SOLUBLE.search(t)) or bool(BREAKAWAY.search(t))
    m = _MAT.search(re.sub(r"(?i)support for pla", "", t))
    hx = re.search(r"#[0-9a-fA-F]{6}\b", t)
    if support:
        if re.search(r"(?i)\bbvoh\b", t):
            mat = "BVOH"
        elif SOLUBLE.search(t):
            mat = "PVA"                                     # what a dissolving support for PLA is unless it says otherwise
        elif BREAKAWAY.search(t) or not m:
            mat = "Support For PLA"
        else:
            mat = _mat(m[1])
        return {"name": f"{'dissolvable' if SUPPORT_MATERIALS.get(mat, {}).get('dissolves') else 'break-away'} support", "hex": hx[0].upper() if hx else
                ("#EDE4B0" if mat in ("PVA", "BVOH") else "#EBF7FF"), "material": mat, "use": "support"}
    rest = t
    out = {}
    if m:
        out["material"] = _mat(m[1])
        rest = (t[:m.start()] + t[m.end():]).strip(" ,()-") if m[1].lower() != t.lower() else ""
        if not rest:
            raise ValueError(f"filaments: {t!r} has no colour; say for example \"red {out['material']}\"")
    for w in ("matte", "silk"):                         # "matte white PLA" is PLA Matte
        if out.get("material") == "PLA" and re.search(rf"(?i)\b{w}\b", rest):
            out["material"] = "PLA " + w.title()
    return {**colour(rest), **out, "use": "color"}


def _mat(t: str) -> str:
    w = t.lower().split()
    fam = next(x for x in w if x not in ("matte", "silk", "hf")).upper()
    return fam + (" Matte" if "matte" in w else " Silk" if "silk" in w else " HF" if "hf" in w else "")


def filaments(v) -> tuple:
    """(colours, support or None) from a list or a text separated by commas, each with its place in the printer."""
    if isinstance(v, str):
        v = [x for x in re.split(r"[,;\n&]|\band\b", v, flags=re.I) if x.strip()]         # "red, white, black, and yellow"
    got = [filament(x) for x in v or []]
    if len(got) > 4:
        raise ValueError(f"filaments: {len(got)} given; the printer holds 4")
    for i, q in enumerate(got):
        q.setdefault("slot", i + 1)
    if len({q["slot"] for q in got}) < len(got):
        raise ValueError("filaments: two of them name the same slot")
    sup = [q for q in got if q["use"] == "support"]
    if len(sup) > 1:
        raise ValueError("filaments: only one of them can be the support")
    return [q for q in got if q["use"] == "color"], (sup[0] if sup else None)


def many(v, most: int = 40) -> list:
    """The colour spools of a collection, as many as there are; supports are left out."""
    if isinstance(v, str):
        v = [x for x in re.split(r"[,;\n&]|\band\b", v, flags=re.I) if x.strip()]
    out: list = []
    for x in v or []:
        q = filament(x)
        q.pop("slot", None)
        if q["use"] == "color" and not any(q["hex"] == o["hex"] and q.get("material") == o.get("material") for o in out):
            out.append(q)
    if len(out) > most:
        raise ValueError(f"filaments: {len(out)} given; at most {most} are kept")
    return out


def spool_text(q: dict) -> str:
    """A spool as the setting keeps it: filament() reads the same spool back from it."""
    if q["use"] == "support":
        mat = q["material"]
        return mat if mat in ("PVA", "BVOH") else "support for PLA" if mat == "Support For PLA" else f"{mat} for supports"
    name = re.sub(r"[,;&\n]", " ", q["name"])
    if colour_hex(name) != q["hex"] and q["hex"].lower() not in name.lower():
        name = f"{name} {q['hex']}"
    kind = q.get("material") or ""
    if kind.lower() in name.lower():
        kind = ""
    return " ".join(f"{name} {kind}".split())


def colour_hex(name: str) -> Optional[str]:
    try:
        return colour(name)["hex"]
    except ValueError:
        return None


def swap(now: str, slot: int, new) -> list:
    """The spools of the setting with the one in this place exchanged, or one put behind the last."""
    cols, sup = filaments(now)
    rows = sorted([*cols, *([sup] if sup else [])], key=lambda q: q["slot"])
    if isinstance(new, (list, tuple)):
        if len(new) != 1:
            raise ValueError("filaments: with slot, name the one spool that is in it now")
        new = new[0]
    if slot > len(rows) + 1:
        raise ValueError(f"slot {slot}: only {len(rows)} filaments are remembered; name all that are loaded, in order")
    one = {**filament(new), "slot": slot}
    return [q for q in rows if q["slot"] != slot][:slot - 1] + [one] + [q for q in rows if q["slot"] > slot]


def place(cols: list, sup: Optional[dict]) -> tuple:
    """Colours and support with a slot each: what has one keeps it, the others take the lowest free one. Mixed colours come behind the printer's
    four places, where the slicer numbers them."""
    mixes = [dict(c) for c in cols if c.get("mix")]
    cols, sup = [dict(c) for c in cols if not c.get("mix")], dict(sup) if sup else None
    taken = {sup["slot"]} if sup and sup.get("slot") else set()
    for c in cols:
        if c.get("slot") in taken:
            c.pop("slot")
        elif c.get("slot"):
            taken.add(c["slot"])
    for q in [*cols, *([sup] if sup else [])]:
        if not q.get("slot"):
            q["slot"] = min({1, 2, 3, 4} - taken)
            taken.add(q["slot"])
    return cols + [{**c, "slot": 5 + i} for i, c in enumerate(mixes)], sup


def turns(cols: list) -> list:
    """The mixes of placed colours as the slicer wants them: the printer's place of every layer in turn."""
    return [[cols[i - 1]["slot"] for i in c["mix"]] for c in cols if c.get("mix")]


def onto(rack: list, cols: list, sup: Optional[dict] = None) -> tuple:
    """(colours, support, what has to be loaded first) with the places of the spools that are in the printer (rack). 5.70.2: "in black" was put on
    filament 1, where the user has white. A colour that is not loaded gets a free place, else that of a spool this print does not use."""
    if not rack or any(c.get("said_slot") for c in cols):
        return cols, sup, []
    left = {q["slot"]: q for q in rack}
    out, new, odd = [None] * len(cols), [], []
    last = lambda q: str(q.get("name") or "").lower().split()[-1:]                                      # noqa: E731
    for i, c in enumerate(cols):
        fits = [(0 if last(q) == last(c) else contrast(q["hex"], c["hex"]), s) for s, q in left.items() if q["use"] == "color"
                and (not c.get("material") or family(c["material"]) == family(q.get("material") or "PLA"))]
        best = min(fits, default=(99, 0))
        if best[0] < 15:
            q = left.pop(best[1])
            out[i] = {**c, "name": q["name"], "hex": q["hex"], "slot": q["slot"], **({"material": q["material"]} if q.get("material") else {})}
        else:
            odd.append(i)
    if sup:
        s = next((s for s, q in left.items() if q["use"] == "support" and q["material"] == sup["material"]), None)
        if s:
            left.pop(s)
            sup = {**sup, "slot": s}
        else:
            odd.append(-1)
    free = [s for s in (1, 2, 3, 4) if s not in {q["slot"] for q in rack}] + sorted((s for s, q in left.items() if q["use"] == "color"), reverse=True) \
        + [s for s, q in left.items() if q["use"] != "color"]
    for i in odd:
        c, s = sup if i < 0 else cols[i], free.pop(0)
        c = {**c, "slot": s}
        new.append(f"{c['name']}{' ' + c['material'] if c.get('material') else ''} is not one of the filaments you have loaded: put it in slot {s}"
                   + (f" in place of {left[s]['name']}" if s in left else ""))
        if i < 0:
            sup = c
        else:
            out[i] = c
    return out, sup, new


def loaded(cols: list, sup: Optional[dict], mat: str, rack: Optional[list] = None) -> list:
    """Every slot up to the last one in use, for the slicer: one this print does not use is written as what is loaded there (rack), else as white."""
    real = [q for q in [*cols, *([sup] if sup else [])] if not q.get("mix")]
    by = {**{q["slot"]: q for q in rack or []}, **{q["slot"]: q for q in real}}
    return [{"slot": i, "material": by.get(i, {}).get("material") or mat, "hex": by.get(i, {}).get("hex", "#FFFFFF"), "name": by.get(i, {}).get("name", "empty"),
             "use": by.get(i, {}).get("use") or "color"} for i in range(1, (4 if len(real) < len(cols) + bool(sup) else max(by)) + 1)]


def problems(cols: list, sup: Optional[dict], mat: str, nozzle: float) -> list:
    """What does not go together, in plain sentences: [(level, text)]."""
    out = []
    fams = list(dict.fromkeys(family(c.get("material") or mat) for c in cols if not c.get("mix")))
    if len(fams) > 1:
        soft = {tuple(sorted(p)) for p in PAIRS}
        bad = [p for i, a in enumerate(fams) for b in fams[i + 1:] if (p := tuple(sorted((a, b)))) in soft]
        if bad:
            out.append(("warn", f"{bad[0][0]} and {bad[0][1]} do not stick to each other: parts of the two come apart unless they lock into each other"))
    if sup:
        m = sup["material"]
        rule = SUPPORT_MATERIALS.get(m)
        if rule:
            odd = [f for f in fams if f not in rule["for"]]
            if odd:
                out.append(("warn", f"{m} is not made for {' or '.join(odd)}: it goes with {', '.join(rule['for'])}"))
            if nozzle not in rule["nozzles"]:
                out.append(("fail", f"the printer has no {m} profile for a {nozzle:g} mm nozzle; use {' or '.join(f'{x:g}' for x in rule['nozzles'])}"))
        elif any((family(m), f) not in PAIRS for f in fams):
            out.append(("warn", f"{m} as a support sticks fast to {', '.join(f for f in fams if (family(m), f) not in PAIRS)}: it will not come off "
                        "cleanly. PETG under PLA, or PLA under PETG, does"))
    return out


# ================================================================== supports
SUPPORTS = ("auto", "none", "everywhere", "plate_only")


def support_plan(p: dict, sup: Optional[dict], needed: bool, step: int = 0) -> dict:
    """What the slicer is told. step 1 is the second try, after the first left something hanging: ordinary supports, a lower
    threshold and small spots included."""
    mode = p.get("supports") or "auto"
    if mode == "none" or (mode == "auto" and not needed):
        return {"on": False}
    style = p.get("support_style") or "auto"
    angle = p.get("support_angle") or 40
    out = {"on": True, "type": "normal(auto)" if style == "normal" or (step and style == "auto") else "tree(auto)",
           "angle": int(min(angle + 10, 60) if step else angle), "plate_only": mode == "plate_only", "small": bool(step)}
    if sup:
        soluble = SUPPORT_MATERIALS.get(sup["material"], {}).get("dissolves", False)
        use = p.get("support_use") or "auto"
        whole = use == "all" or (use == "auto" and soluble)
        out.update(slot=sup["slot"], whole=whole, soluble=soluble)
        if whole and style == "auto":
            out["type"] = "normal(auto)"                    # a thin dissolving tree snaps; the slicer says the same of PVA profiles
    return out


def support_words(plan: dict, sup: Optional[dict]) -> str:
    if not plan.get("on"):
        return "no supports"
    kind = "tree supports" if plan["type"].startswith("tree") else "ordinary supports"
    if plan.get("plate_only"):
        kind += ", from the plate only"
    if not sup:
        return kind + " in the model's own filament"
    if plan["whole"]:
        return f"{kind}, all of {sup['material']} (filament {sup['slot']})" + ("; soak the print in water to remove them" if plan["soluble"] else "")
    return f"{kind} with a {sup['material']} skin (filament {sup['slot']}) where they touch the print"


# ================================================================== print options
QUALITY = {"draft": 0.7, "standard": 0.5, "fine": 0.3}                       # layer height as a share of the nozzle
STRENGTH = {"light": {"infill": 8, "walls": 2}, "normal": {}, "strong": {"infill": 35, "walls": 4, "pattern": "gyroid"},
            "solid": {"infill": 100, "walls": 4}}


def contrast(a: str, b: str) -> float:
    la, lb = (P._lab(np.array([[P._rgb(x)]], np.uint8))[0, 0] for x in (a, b))
    return float(np.linalg.norm((la - lb) * np.array([1.4, 1, 1])))


def setup_text(p: dict, cols: list, sup: Optional[dict]) -> str:
    """The set-up of this print for the language model: what it has to design for."""
    noz, mat = float(p["nozzle"]), p["material"]
    rows = [f"Printer: Snapmaker U1, 270 x 270 x 270 mm, {noz:g} mm nozzle, {p['layer']:g} mm layers. Thinnest wall {2 * noz:g} mm, "
            f"smallest bold capitals about {15 * noz:.0f} mm."]
    if cols:
        rows.append("Color filaments, to be used in this order as color 1, 2...: " + ", ".join(
            f"{i + 1} = {c['name']} {c['hex']} ({c.get('material') or mat})" for i, c in enumerate(cols) if not c.get("mix")) + ". Not every one has to be used.")
        mixes = [(i + 1, c) for i, c in enumerate(cols) if c.get("mix")]
        if mixes:                                    # 5.71.0
            rows.append("Mixed colors, made by the printer from thin layers of those filaments in turns; use them as further color numbers: " + ", ".join(
                f"{i} = {c['name']} {c['hex']}" for i, c in mixes) + ". They look right only on upright sides at least 3 mm high; a flat top, thin lettering lying flat and "
                "anything lower than 2 mm shows a single filament. Every mix costs time, so use one where the object needs that color (olive, orange, brown, grey, pink ...) "
                "and a real filament where that is near enough. Copy the whole color list into your answer unchanged.")
    else:
        n = min(4 - (1 if sup else 0), int(p.get("max_colors") or 4))
        rows.append(f"Choose 1 to {n} colors that suit it." if n > 1 else "Use one color.")
    if sup:
        s = SUPPORT_MATERIALS.get(sup["material"], {})
        rows.append(f"One more filament is the support ({sup['material']}{', dissolves in water' if s.get('dissolves') else ', snaps off'}). It is NOT a color: never "
                    "put it on a part and do not draw supports. The slicer places them. " + ("Overhangs, arches and hollows are therefore fine where the "
                                                                                          "object needs them." if s.get("dissolves") else ""))
    elif p.get("supports") == "none":
        rows.append("There will be NO supports: nothing may hang over by more than 45 degrees, and nothing may start in the air.")
    else:
        rows.append("Supports are made of the model's own plastic and leave marks: avoid overhangs steeper than 45 degrees where you can.")
    if p.get("strength") in ("strong", "solid"):
        rows.append("It has to be strong: walls 3 mm or more, thick joints, rounded inner corners.")
    return "\n".join(rows)
