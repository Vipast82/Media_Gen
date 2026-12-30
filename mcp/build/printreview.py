"""5.70.0: the complete check of a 3D print before it is handed over.

Two kinds of eyes. Measured on the solid: holes that go right through and that nobody asked for (find_holes; on a sculpture they are plugged). Seen by the
vision model: the print from 16 sides and from close up, four large pictures at a time so that small faults are not lost on one crowded sheet. What it
reports is asked again with that one picture before it counts, because a model that is asked to find faults finds some that are not there.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import printshape as P

log = logging.getLogger("media-mcp.printreview")
KINDS = ("hole", "broken", "missing", "floating", "deformed", "color", "text", "other")
SERIOUS = ("hole", "broken", "missing", "floating", "deformed")          # what makes a sculpture worth making again
SMALL_HOLE = 2.5                           # mm: a hole through a sculpture this narrow is a fault of the mesh, not a shape

REVIEW_SYSTEM = """You inspect a 3D print before it is made. You see it from four sides, each picture with its name. Go through the pictures one by one, from
top to bottom of each, and report every real fault:
"hole": an opening or dent through the surface that does not belong to the thing (openings that belong to it are named below: they are right);
"broken": a part that is cut off, split, torn or joined at a thread; "missing": something asked for that is not there;
Something asked for is only missing when none of the pictures shows it: words on the front cannot be seen from the side, the back or below, and that is right.
"floating": a piece that touches nothing; "deformed": a face, limb or edge that is melted, doubled or bent out of shape;
"color": a color patch in the wrong place; "text": a wrong, misspelt, cut-off or mirrored word (writing seen from behind or below is not mirrored).
Pictures named "upper" and "lower" are enlargements: what is cut off at the edge of such a picture is no fault.
Plain surfaces, facets, shadows, the plain look of a print and views that hide a part are not faults. Report only what you can see.
Answer with JSON only: {"views": [{"view": "the picture's name", "seen": "one short sentence", "problems": [{"kind": "...", "what": "one plain sentence with where it is"}]}]}
with one entry for each of the pictures, and "problems": [] where there is nothing wrong."""
SURE_SYSTEM = """You see one picture of a 3D print, and what an inspector reported in it. Look at that place. Is it really there, and is it a fault of the thing
rather than a shadow, an edge, a part of its design or something cut off only by the edge of the picture? Answer with JSON only: {"real": true|false, "why": "one short sentence"}"""


MISSING_SYSTEM = """You see a 3D print from 16 sides in one picture. An inspector who saw only some of the sides reported that something is missing. Look for it on all of
them. Words count when they can be read from one side; a thing counts when one side shows it, however simply it is made. Answer with JSON only:
{"real": true when no side shows it, else false, "why": "one short sentence"}"""


# ================================================================== holes nobody asked for
def grid_of(m, h: float, pad: int) -> tuple:
    """(voxels of a solid, its lower corner). Each layer is drawn three times finer, so that a thin sheet is not lost."""
    from PIL import Image, ImageDraw
    lo, hi = P._bounds(m)
    n = np.ceil((hi - lo) / h).astype(int) + 2 * pad
    grid = np.zeros(n, bool)
    k = 3
    for i in range(pad, n[2] - pad):
        cs = m.slice(lo[2] + (i - pad + 0.5) * h)
        if cs.is_empty():
            continue
        im = Image.new("1", (int(n[0]) * k, int(n[1]) * k))
        d = ImageDraw.Draw(im)
        for q in sorted((np.asarray(x) for x in cs.to_polygons()), key=lambda x: -abs(area(x))):
            d.polygon([tuple(p) for p in ((q - lo[:2]) / h + pad) * k], fill=1 if area(q) > 0 else 0)
        grid[:, :, i] = np.asarray(im).T.reshape(n[0], k, n[1], k).mean((1, 3)) > 0.3
    return grid, lo


def area(q: np.ndarray) -> float:
    return 0.5 * float((q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum())


def skin_of(mask: np.ndarray, h: float, lo: np.ndarray, pad: int):
    """A smooth solid round the voxels of a mask, in the place grid_of took them from; None when it does not close."""
    from scipy import ndimage as nd
    from skimage import measure
    import printmodel as M
    sd = nd.gaussian_filter(mask.astype(np.float32), 0.8) - 0.5
    if sd.max() <= 0:
        return None
    v, f, _, _ = measure.marching_cubes(np.pad(sd, 1, constant_values=-0.5), 0.0)
    v = (v - 1 - pad + 0.5) * h + lo
    m = M._manifold(v, f) or M._manifold(v, f[:, ::-1])
    if m is not None and m.volume() < 0:
        m = M._manifold(v, f[:, ::-1]) or m
    return m


def find_holes(m, width: float = SMALL_HOLE) -> tuple:
    """([{"at", "width"}], solid that plugs them or None): narrow holes that go right through. In a slice such a hole is a small closed-in gap;
    filling it has to take a tunnel away (the Euler number says so), which leaves pits, nostrils and hollows alone."""
    from scipy import ndimage as nd
    from skimage.measure import euler_number
    lo, hi = P._bounds(m)
    if m.genus() < 1 and len(m.decompose()) == 1:     # a closed skin without a handle has no way through
        return [], None
    h, pad = max(width / 6.0, float((hi - lo).max()) / 330.0), 4
    if h > width / 2.5:
        return [], None
    grid, lo = grid_of(m, h, pad)
    most = np.pi * (width / 2 / h) ** 2 * 1.3
    marks = np.zeros_like(grid)
    for ax in range(3):
        g, out = np.moveaxis(grid, ax, 0), np.moveaxis(marks, ax, 0)
        for i in range(len(g)):
            if not g[i].any():
                continue
            lab, c = nd.label(~g[i])
            if c < 2:
                continue
            cnt = np.bincount(lab.ravel())
            small = np.where(cnt <= most)[0]
            small = small[(small > 0) & (small != lab[0, 0])]
            if len(small):
                out[i] |= np.isin(lab, small)
    lab, c = nd.label(marks, np.ones((3, 3, 3)))
    found, plug = [], np.zeros_like(grid)
    for n, box in enumerate(nd.find_objects(lab)):
        box = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in box)
        gap, sub = lab[box] == n + 1, grid[box]
        if euler_number(sub | gap, 3) <= euler_number(sub, 3):
            continue
        at = (np.argwhere(gap).mean(0) + [s.start for s in box] - pad + 0.5) * h + lo
        wide = 2 * float(nd.distance_transform_edt(np.pad(gap, 1)).max()) * h
        found.append({"at": [round(float(x), 1) for x in at], "width": round(wide, 1)})
        plug[box] |= gap | (nd.binary_dilation(gap, iterations=2) & sub)
    return found, skin_of(plug, h, lo, pad) if found else None


# ================================================================== what the vision model sees
def pictures(glb: Path, work: Path) -> dict:
    """{"groups": [(names, one picture of four large ones)], "one": {name: picture}, "sheet": all 16 small}: 16 sides, then the upper and lower half
    of front and back from close up."""
    import mesh_tools
    from PIL import Image, ImageDraw
    r = mesh_tools.review_renders(glb, work / "review", work / "review_tiles", size=1024, render_size=1280)
    one = dict(r["tiles"])
    for side in ("front", "back"):
        im = Image.open(one[side])
        for half, y in (("upper", 0), ("lower", 424)):
            f = work / "review_tiles" / f"{side}-{half}.png"
            x = 212
            im.crop((x, y, x + 600, y + 600)).resize((1024, 1024), Image.LANCZOS).save(f)
            one[f"{side}-{half}"] = f
    names, groups = list(one), []
    for i in range(0, len(names), 4):
        some = names[i:i + 4]
        sheet = Image.new("RGB", (1544, 1604), "white")
        d = ImageDraw.Draw(sheet)
        for n, name in enumerate(some):
            x, y = (n % 2) * 776, (n // 2) * 804
            d.text((x + 8, y + 6), name.replace("-", " "), fill=(20, 20, 20), font_size=20)
            sheet.paste(Image.open(one[name]).convert("RGB").resize((768, 768)), (x, y + 34))
        f = work / "review_tiles" / f"group{i // 4}.png"
        sheet.save(f)
        groups.append((some, f))
    return {"groups": groups, "one": one, "sheet": r["sheet"]}


def belongs(design: dict) -> str:
    """The openings a design has on purpose, in words: so that a key ring's hole is not taken for a fault."""
    out = []
    for q in design["parts"]:
        if q["shape"] == "hole":
            out.append(f"{q['id']}: a screw hole {q['screw']}")
        elif q["shape"] == "tube":
            out.append(f"{q['id']}: a tube, open inside")
        elif q["shape"] == "gridfinity":
            out.append(f"{q['id']}: " + ("a storage bin, open at the top, with feet" if q["kind"] == "bin" else "a storage grid of open squares"))
        elif q["op"] == "cut":
            out.append(f"{q['id']}: a cut-out ({q['shape']}" + (f", {q['d']:g} mm" if q.get("d") else "") + ")")
        elif q.get("hole"):
            out.append(f"{q['id']}: a hole in its middle")
    return "; ".join(out[:25]) or "none"


def closely(ask: Callable, img: Callable, pics: dict, wish: str, belongs_: str, say: Callable = lambda t: None, shown: Optional[list] = None) -> Optional[dict]:
    """{"views": how many were judged, "problems": [{"view", "kind", "what"}], "dropped": reported and not confirmed}, or None when the model gave no
    answer for any of the pictures. ask(system, content, tokens) -> dict; img(path, side) -> the picture as a message part."""
    seen, claims = 0, []
    own = [img(Path(x), 1024) for x in (shown or [])[:1]]
    # 5.70.2: a sheet without an answer (one of five, on the first plate) is shown once more, then its pictures one by one
    todo = [(i, names, f, 0) for i, (names, f) in enumerate(pics["groups"])]
    while todo:
        i, names, f, tries = todo.pop(0)
        say(f"the vision model inspects the print: pictures {4 * i + 1} to {4 * i + 4} of {len(pics['one'])}")
        text = f"Asked for: {wish}\nOpenings that belong to it: {belongs_}\nThe pictures: {', '.join(n.replace('-', ' ') for n in names)}." \
            + (" The last picture is the user's own, to compare with." if own else "")
        try:
            ans = ask(REVIEW_SYSTEM, [img(f, 1604), *own, {"type": "text", "text": text}], 1800)
        except Exception as exc:  # noqa: BLE001
            log.info("inspection of %s failed: %s", names, exc)
            ans = {}
        rows = [q for q in ans.get("views") or [] if isinstance(q, dict)]
        judged = {}
        for q in rows:
            name = str(q.get("view") or "").strip().lower().replace(" ", "-")
            if name in names:
                judged[name] = q
        if len(names) == 1 and not judged and len(rows) == 1:                    # one picture, one answer: its name does not matter
            judged[names[0]] = rows[0]
        miss = [n for n in names if n not in judged]
        if miss and tries == 0 and len(miss) == len(names):
            todo.append((i, names, f, 1))
        elif miss and tries < 2:
            todo += [(i, [n], pics["one"][n], 2) for n in miss]
        seen += len(judged)
        for name, q in judged.items():
            for x in (q.get("problems") or [])[:4]:
                if isinstance(x, dict) and x.get("what"):
                    kind = str(x.get("kind") or "other").lower()
                    claims.append({"view": name, "kind": kind if kind in KINDS else "other", "what": str(x["what"])[:220]})
    if not seen:
        return None
    real, dropped = [], []
    # what is missing is missing from all sides: asked once, with all sides in view (the sign of 5.70.1: "OPEN is not visible", said of its side)
    gone = [c for c in claims if c["kind"] == "missing"]
    if gone:
        rows = list(dict.fromkeys(c["what"] for c in gone))[:4]
        for what in rows[:2]:
            same = [c for c in gone if c["what"] == what][0]
            say(f"looking for it on all sides: {what[:80]}")
            try:
                a = ask(MISSING_SYSTEM, [img(Path(pics["sheet"]), 2048), {"type": "text", "text": f"The thing: {wish}\nReported missing: {what}"}], 400)
                (real if a.get("real") is not False else dropped).append(same)
            except Exception as exc:  # noqa: BLE001
                log.info("second look failed: %s", exc)
                real.append(same)
    for c in sorted((c for c in claims if c["kind"] != "missing"), key=lambda c: KINDS.index(c["kind"]))[:10]:
        say(f"looking again at the {c['view'].replace('-', ' ')}: {c['what'][:80]}")
        try:
            a = ask(SURE_SYSTEM, [img(pics["one"][c["view"]], 1024), {"type": "text", "text":
                    f"The thing: {wish}\nOpenings that belong to it: {belongs_}\nThe view: {c['view'].replace('-', ' ')}\nReported: {c['what']}"}], 400)
            (real if a.get("real") is not False else dropped).append(c)
        except Exception as exc:  # noqa: BLE001          not refuted: it stays
            log.info("second look failed: %s", exc)
            real.append(c)
    return {"views": seen, "of": len(pics["one"]), "problems": real, "dropped": dropped}


def in_words(problems: list) -> list:
    return [f"{c['what'].rstrip('.')} (seen from: {c['view'].replace('-', ' ')})" for c in problems]
