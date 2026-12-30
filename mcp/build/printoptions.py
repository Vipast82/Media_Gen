"""5.72.0: what one print costs in one, two, three and four colours, and with mixed ones: each is really sliced, because the time hangs on the layers that change
filament and not on the number of colours. Every option has its own .3mf and picture, so that the user picks one and opens it.
"""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np

import printmix as X

APART = 30.0                    # CIELAB: how much worse a colour may be met so that one more filament is used
BUDGET = 900                    # seconds: no further option is started after this long


def shares(parts: list, n: int) -> np.ndarray:
    """The surface of every colour 1..n, in mm2 (index 0 is colour 1)."""
    out = np.zeros(n + 1)
    for q in parts:
        t = q["vertices"][q["faces"]]
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        np.add.at(out, np.full(len(area), q["color"]) if q["labels"] is None else np.asarray(q["labels"]), area)
    return out[1:]


def plans(cols: list, area: np.ndarray) -> list:
    """[{"colors", "mixed", "map": what each colour becomes, 1-based, or None: as designed}], the fewest colours first. Small things count for more than their
    surface: a name on a sign goes last."""
    base = X.real(cols)
    used = [i for i in range(len(cols)) if area[i] > 0.5]
    if not used:
        return []
    lab = X._labs([c["hex"] for c in cols])
    gap = np.linalg.norm(lab[:, None] - lab[None, :len(base)], axis=2)
    every = np.linalg.norm(lab[:, None] - lab[None], axis=2)
    weight = np.sqrt(area)
    mixed = any(cols[i].get("mix") for i in used)
    out = []
    for k in range(1, len(base) + 1):
        best = None
        for s in itertools.combinations(range(len(base)), k):
            to = np.array(s)[gap[:, list(s)].argmin(1)]
            for m in s:                                  # a filament that is nearest to nothing takes the colour that suits it best, unless that looks wrong
                if m not in {int(to[i]) for i in used}:
                    many = [i for i in used if sum(to[j] == to[i] for j in used) > 1 and gap[i, m] - gap[i, to[i]] < APART]
                    if many:
                        to[min(many, key=lambda i: weight[i] * (gap[i, m] - gap[i, to[i]]))] = m
            cost = float((weight * gap[np.arange(len(cols)), to]).sum())
            # 5.72.1: a white eye and its black pupil both went black. What stood out from each other has to go on doing so, whatever its size
            for i, j in itertools.combinations(used, 2):
                cost += 1.5 * min(weight[i], weight[j]) * max(0.0, float(every[i, j]) - 15.0 - float(every[to[i], to[j]]))
            if k == 1 and lab[s[0], 0] < 30:             # in one colour only light and shadow show the shape: not on black
                cost += 40.0 * float(weight.sum())
            if len({int(to[i]) for i in used}) == k and (best is None or cost < best[0] - 1e-9):
                best = (cost, to)
        if not mixed and k >= len(used):                  # that is the design itself
            break
        if best is None:
            out.append({"colors": k, "mixed": False, "map": None, "same": True})
            continue
        out.append({"colors": k, "mixed": False, "map": [int(x) + 1 for x in best[1]]})
    out.append({"colors": len(used), "mixed": mixed, "map": None})
    return out


def compare(plates: list, cols: list, design_slices: list, slice_one, write_one, draw, say) -> tuple:
    """([option], [what was left out]). plates: the parts of each plate; design_slices: the design's own results; write_one(plate number, parts, plan, key) gives
    a file, slice_one(plate number, file) its result; draw(map, key) gives a picture or None."""
    area = sum(shares(q, len(cols)) for q in plates)
    todo, out, left, t0 = plans(cols, area), [], [], time.monotonic()
    for n, plan in enumerate(todo):
        key = f"{plan['colors']}color{'s' if plan['colors'] > 1 else ''}"
        files, picture = [], None
        if plan.get("same"):
            left.append(f"{in_count(plan)}: none of the filaments left is close to a color of this print")
            continue
        if plan["map"] is None:
            results = design_slices
        else:
            if time.monotonic() - t0 > BUDGET:
                left.append(f"{in_count(plan)}: left out, the others already took {BUDGET // 60} minutes")
                continue
            say(f"slicing it in {in_count(plan)} to compare time and filament ({n + 1} of {len(todo) - 1})")
            to = np.array([0, *plan["map"]])
            results = []
            try:
                for i, parts in enumerate(plates):
                    new = [{**q, "color": int(to[q["color"]]), "labels": None if q["labels"] is None else to[np.asarray(q["labels"])]} for q in parts]
                    f = write_one(i, new, plan, key)
                    results.append(slice_one(i, f))
                    files.append(f)
                    if not results[-1].get("ok"):
                        raise RuntimeError(str(results[-1].get("error")))
            except Exception as exc:  # noqa: BLE001         the print is there without the comparison
                for f in files:
                    Path(f).unlink(missing_ok=True)
                left.append(f"{in_count(plan)}: not sliced ({str(exc)[:160]})")
                continue
            picture = draw(to, key)
        if not results or not all(r.get("ok") for r in results):
            continue
        grams: dict = {}
        for r in results:
            for f in r.get("filaments") or []:
                grams[int(f["filament"])] = grams.get(int(f["filament"]), 0.0) + float(f["grams"])
        total = lambda k: round(sum(float(r.get(k) or 0) for r in results), 1)           # noqa: E731,B023
        out.append({"key": key if plan["map"] else "design", "colors": plan["colors"], "mixed": plan["mixed"], "design": plan["map"] is None, "seconds": int(total("seconds")),
                    "grams": total("grams"), "tower_grams": total("tower_grams"), "support_grams": total("support_grams"), "changes": int(total("changes")),
                    "filaments": [{"slot": s, "grams": round(g, 1)} for s, g in sorted(grams.items()) if g >= 0.05],
                    "files": [Path(f).name for f in files], "picture": Path(picture).name if picture else None, "_files": files, "_picture": picture})
    return out, left


def in_count(o: dict) -> str:
    if o["mixed"]:
        return f"mixed colors, {o['colors']} colors to see"
    return f"{o['colors']} color{'s' if o['colors'] != 1 else ''}"


def named(options: list, spools: list) -> list:
    """The options with their filaments' names and colours, ready for the job."""
    by = {q["slot"]: q for q in spools}
    for o in options:
        for f in o["filaments"]:
            q = by.get(f["slot"]) or {}
            f.update(name=q.get("name") or f"filament {f['slot']}", hex=q.get("hex"), support=q.get("use") == "support")
    return options


def in_words(options: list, when) -> list:
    """One plain sentence an option, for the notes and for a chat program to pass on."""
    if len(options) < 2:
        return []
    own = next((o for o in options if o["design"]), None)
    out = ["time and filament by number of colors, each really sliced; an option's .3mf is among the files:"]
    for o in options:
        t = f"{in_count(o)}{' (this print as designed)' if o['design'] else ''}: about {when(o['seconds'])}, {o['grams']:g} g: " \
            + ", ".join(f"{f['name']} {f['grams']:g} g" + (" (supports)" if f["support"] else "") for f in o["filaments"])
        if o["tower_grams"] >= 0.5:
            t += f"; {o['tower_grams']:g} g of it is waste for changing filaments {o['changes']} times"
        if own and not o["design"] and own["seconds"] > 0:
            d = own["seconds"] - o["seconds"]
            t += f"; {when(abs(d))} {'less' if d > 0 else 'more'} than as designed" if abs(d) >= 60 else ""
        out.append(t)
    return out
