"""Check of sheetviews' sheet cut on the 27 concept sheets of the pipeline audit (qp/pipeaudit/REPORT.md, B1, B2, B5,
B6, B16), with no OCR: the text lines of every sheet are in check_sheet_cut_labels.json and go in through a fake
`ocr` callable (the shape studio.ocr_lines returns).

  B1  BS-CAPO: captions at the top-left corner of each drawing. FRONT, SIDE and BACK each get their own drawing, in
      left-to-right order, and the back is the real back (the SIDE drawing used to be built as the back); the same
      with the SIDE caption unread; a side drawing put in the back's place is reported (back_doubt).
  B2  EN-ELEPHANT, EN-RSCOUT: nothing of the body is painted over. The share of non-background pixels inside each
      drawing's hull, old cut (only the outline mask kept) against new, and the places the audit's masksim_both.png
      shows erased (the elephant's upper back and forehead, the raccoon's torso). EN-RSCOUT: no floor band, no piece
      of a neighbour, the side's whole tail. EN-MOLE: no bar from the size-reference figure in the back view, no
      corners of the caption's plate under the front view.
  B5  EN-SQUIRREL, EN-BAT: a side view taller than the front is kept, with a scale suggestion; a real pose difference
      is still left out and reported as one.
  B6  reframe: the common scale comes from the views in use.
  New EL-VULTURE, EN-HAWK: the WINGS SPREAD (CONSTRUCTION VIEW) panel is found and framed; label matching.
  All 27 sheets yield a front, a side and a back view. _label_of still refuses part labels. Old call shapes work.

Skipped when the sheets are not on this machine (SHEETS27=<folder> points to them). Run:
    python mcp/tests/check_sheet_cut.py [--save DIR]
--save DIR writes, for every sheet, DIR/<ASSET>.png: the views the audited build used (its views_png) over the new
cut, and the panels found."""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "mcp" / "build"))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import sheetviews as sv  # noqa: E402

FOLDERS = [os.environ.get("SHEETS27") or "", "/home/claude/qp/data/sheets27"]
BUILT = Path("/home/claude/qp/data/png")           # <ASSET>__views_png.png: what each audited build used
LABELS = json.loads(Path(__file__).with_name("check_sheet_cut_labels.json").read_text(encoding="utf-8"))
ASSETS = sorted(k for k in LABELS if not k.startswith("_"))

# places the old cut painted over (sheet pixels x0, y0, x1, y1), from the audit's masksim_both.png
ERASED = {
    "EN-ELEPHANT": {"front": [(170, 88, 245, 110)],            # the forehead under the hat
                    "back": [(1010, 95, 1105, 135)],           # the whole upper back (the hat floated over a gap)
                    "side": [(700, 100, 790, 125)]},           # the lit top of the back
    "EN-RSCOUT": {"side": [(640, 240, 740, 300), (660, 200, 760, 260)]},      # the torso
}

FAILS: list = []


def ok(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)
    return bool(cond)


def ocr_for(asset, drop=()):
    """The sheet's text lines as studio.ocr_lines gives them. The table's scores are rapidocr 1.2.3's, about 0.2
    under the server's 1.4 on the same captions (FRONT 0.83 against 0.99, see check_sheet_bisonchief.py); with them
    as they are, sheetviews' own score filter would drop half the view captions."""
    lines = LABELS[asset] + LABELS["_hand"].get(asset, [])
    return lambda _path: [{"text": t, "score": min(0.99, s + 0.2), "x": x, "y": y, "w": w, "h": h}
                          for t, s, x, y, w, h in lines if t not in drop]


def side_of(views):
    return next((v for v in ("left", "right") if v in views), None)


def in_frame(info, mask):
    """A sheet-sized mask as it lies in a framed view (info: frame_views' record of that view)."""
    x0, y0, side = info["x0"], info["y0"], info["side"]
    im = Image.fromarray(mask.astype(np.uint8) * 255)
    im = im.crop((int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side))))
    return np.asarray(im.resize((sv.FRAME, sv.FRAME), Image.NEAREST)) > 0


def rect_mask(shape, rect):
    m = np.zeros(shape[:2], dtype=bool)
    m[rect[1]:rect[3], rect[0]:rect[2]] = True
    return m


def painted(path, where):
    """The share of `where` (a mask in the framed picture) that is the plain fill colour: painted over."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    if not where.any():
        return 1.0
    return float((np.abs(a - a[2, 2]).max(axis=2) <= 2)[where].mean())


def cut(sheet, asset, tmp, drop=()):
    sv._CACHE.clear()
    img = np.asarray(Image.open(sheet).convert("RGB"))
    views, notes, _ = sv.find_views(sheet, ocr=ocr_for(asset, drop))
    return img, views, notes


def frame(img, views, tmp, stem, old=False):
    """Framed views; old=True the way the cut worked before: only the outline mask is kept."""
    info: dict = {}
    if old:
        paths = sv.frame_views({v: (img, d["mask"], d["box"], d["mask"]) for v, d in views.items()}, tmp, stem, info=info)
    else:
        paths = sv.frame_views({v: dict(d, image=img) for v, d in views.items()}, tmp, stem, info=info)
    return paths, info


def check_capo(sheet, tmp):
    print("BS-CAPO: one drawing per label (B1)")
    img, views, notes = cut(sheet, "BS-CAPO", tmp)
    side = side_of(views)
    for v, d in views.items():
        print(f"  {v:6s} box {d['box']}")
    if not ok("front" in views and "back" in views and side, f"BS-CAPO: views read {sorted(views)}, wanted front, side, back"):
        return
    f, s, b = views["front"]["box"], views[side]["box"], views["back"]["box"]
    ok(f[2] <= s[0] + 20 and s[2] <= b[0] + 20, f"BS-CAPO: the drawings are not in left-to-right order: {f} {s} {b}")
    ok(380 <= s[0] and s[2] <= 750, f"BS-CAPO: the SIDE label did not get the side drawing (x 411-729): {s}")
    ok(b[0] >= 740 and b[2] <= 1050, f"BS-CAPO: the BACK label did not get the real back drawing (x 761-1039): {b}")
    for p, q in ((f, s), (s, b), (f, b)):
        ok(sv._overlap(p, q) < 0.1, f"BS-CAPO: two labels share a drawing: {p} {q}")
    ok(not any(n.startswith("BACK UNSURE") for n in notes), "BS-CAPO: the real back is doubted: "
       + " ".join(n for n in notes if n.startswith("BACK UNSURE")))
    why = sv.back_doubt(img, views["front"]["mask"], views[side]["mask"])
    print("  the side drawing in the back's place:", why[:110] or "(not noticed)")
    ok(bool(why), "BS-CAPO: the SIDE drawing passed as the back is not reported by back_doubt")
    # the SIDE caption unread: BACK must still take the back drawing, not the side drawing under it
    _i, views2, _n = cut(sheet, "BS-CAPO", tmp, drop=("SIDE",))
    b2 = views2.get("back", {}).get("box")
    print("  without the SIDE caption: back box", b2)
    ok(b2 is not None and b2[0] >= 740 and b2[2] <= 1050,
       f"BS-CAPO without SIDE: the BACK label took {b2}, not the back drawing (x 761-1039)")


def check_bodies(sheets, tmp):
    for asset in ("EN-ELEPHANT", "EN-RSCOUT"):
        print(f"{asset}: no erased body (B2)")
        img, views, _ = cut(sheets[asset], asset, tmp)
        side = side_of(views)
        if not ok("front" in views and "back" in views and side, f"{asset}: views read {sorted(views)}"):
            continue
        new, info = frame(img, views, tmp, asset)
        old, info_o = frame(img, views, tmp, asset + "_old", old=True)
        gain = {}
        for v, d in views.items():
            hull = sv._hull(d["mask"])
            before = 1 - painted(old[v], in_frame(info_o[v], hull))
            after = 1 - painted(new[v], in_frame(info[v], hull))
            gain[v] = after - before
            print(f"  {v:6s} non-background share of its hull: old cut {before:.1%}, new {after:.1%}")
            ok(after >= before - 0.005, f"{asset} {v}: less of the hull is kept than before ({before:.1%} -> {after:.1%})")
        want = {"EN-ELEPHANT": ("front", "back", side), "EN-RSCOUT": (side,)}[asset]
        for v in want:
            ok(gain[v] >= 0.05, f"{asset} {v}: the erased body is not back (hull share up by only {gain[v]:.1%})")
        for name, rects in ERASED[asset].items():
            v = side if name == "side" else name
            for r in rects:
                was = painted(old[v], in_frame(info_o[v], rect_mask(img.shape, r)))
                now = painted(new[v], in_frame(info[v], rect_mask(img.shape, r)))
                print(f"  {v:6s} {r}: painted over {was:.0%} before, {now:.0%} now")
                ok(was >= 0.5, f"{asset} {v} {r}: the old cut did not erase this place ({was:.0%}): wrong rectangle?")
                ok(now <= 0.15, f"{asset} {v} {r}: still painted over ({now:.0%})")
        if asset == "EN-RSCOUT":
            f, s, b = views["front"]["box"], views[side]["box"], views["back"]["box"]
            print(f"  boxes: front {f}, side {s}, back {b}")
            ok(f[0] >= 20 and f[2] <= 330 and f[3] <= 412, f"EN-RSCOUT front: the floor band is in its box {f} (was 0-425)")
            ok(s[2] >= 945, f"EN-RSCOUT side: the tail is cut off at x={s[2]} (it ends near 960; was 854)")
            ok(b[0] >= 940, f"EN-RSCOUT back: a piece of the side's tail is in its box {b} (was from 817)")
            # where the old front view showed the floor band and the side drawing's muzzle, the old back view its tail
            ok(painted(new["front"], in_frame(info["front"], rect_mask(img.shape, (335, 130, 425, 419)))) >= 0.99,
               "EN-RSCOUT front: something of the side drawing is in the view")
            ok(painted(new["back"], in_frame(info["back"], rect_mask(img.shape, (817, 134, 940, 419)))) >= 0.99,
               "EN-RSCOUT back: something of the side drawing is in the view")


def check_mole(sheet, tmp):
    print("EN-MOLE: no stray bar (B2)")
    img, views, _ = cut(sheet, "EN-MOLE", tmp)
    if not ok("front" in views and "back" in views, f"EN-MOLE: views read {sorted(views)}"):
        return
    new, info = frame(img, views, tmp, "EN-MOLE")
    b, f = views["back"]["box"], views["front"]["box"]
    print(f"  back box {b} (was 868, 88, 1258, 351), front box {f} (was 25, 109, 362, 363)")
    ok(b[1] >= 100 and b[2] <= 1245, f"EN-MOLE back: the size-reference figure's edge is in its box {b}")
    bar = painted(new["back"], in_frame(info["back"], rect_mask(img.shape, (1222, 80, 1262, 200))))
    ok(bar >= 0.99, f"EN-MOLE back: the bar is still in the view ({1 - bar:.1%} of its place is not background)")
    ok(f[3] <= 356, f"EN-MOLE front: the caption's plate is in its box {f}")
    plate = painted(new["front"], in_frame(info["front"], rect_mask(img.shape, (130, 357, 255, 395))))
    ok(plate >= 0.99, f"EN-MOLE front: corners of the caption's plate are in the view ({1 - plate:.1%})")


def drawing_box(path):
    m = sv._picture_mask(np.asarray(Image.open(path).convert("RGB")))
    ys, xs = np.nonzero(m)
    return xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()


def check_scale(sheets, tmp):
    print("EN-SQUIRREL, EN-BAT: scale, do not drop; frame after dropping (B5, B6)")
    for asset, lo, hi in (("EN-SQUIRREL", 0.85, 0.95), ("EN-BAT", 0.78, 0.9)):
        img, views, _ = cut(sheets[asset], asset, tmp)
        side = side_of(views)
        if not ok(side, f"{asset}: no side view read"):
            continue
        framed, _info = frame(img, views, tmp, asset + "_s")
        rep: dict = {}
        drop, notes = sv.check_views(framed, report=rep)
        print(f"  {asset}: side {rep['height'].get(side)} x the front's height; left out {drop}; "
              f"scale {dict((v, s) for v, s in rep['scale'].items() if s != 1.0)}")
        ok(len(drop) == len(notes), f"{asset}: check_views gave {len(drop)} views and {len(notes)} notes")
        ok(side not in drop, f"{asset}: the side view is left out ({notes})")
        ok(rep["height"].get(side, 1) > 1.1, f"{asset}: the side is not taller than the front here ({rep['height']})")
        ok(lo <= rep["scale"].get(side, 1.0) <= hi, f"{asset}: no scale suggestion for the side ({rep['scale']})")
        ok(any("SIDE" in n for n in rep["notes"]), f"{asset}: the scaling is not explained ({rep['notes']})")
        used = {v: p for v, p in framed.items() if v not in drop}
        again = sv.reframe(used, rep["scale"], dest=tmp, stem=asset + "_rf")
        rep2: dict = {}
        sv.check_views(again, report=rep2)
        ok(all(abs(h - 1) <= 0.02 for h in rep2["height"].values()),
           f"{asset}: after reframing the views are not one height ({rep2['height']})")
        ok(max(max(drawing_box(p)) for p in again.values()) >= sv.FRAME / sv.PAD - 12,
           f"{asset}: after reframing the widest view does not fill the frame")
        if asset == "EN-SQUIRREL":
            # B6: without the side (the longest view) the front and back used to stay at 70 % of the frame
            two = {v: p for v, p in framed.items() if v != side}
            was = max(max(drawing_box(p)) for p in two.values()) / sv.FRAME
            got = sv.reframe(two, dest=tmp, stem=asset + "_two")
            now = max(max(drawing_box(p)) for p in got.values()) / sv.FRAME
            print(f"  EN-SQUIRREL without its side: the biggest view spans {was:.0%} of the frame as framed, "
                  f"{now:.0%} after reframe")
            ok(abs(now - 1 / sv.PAD) <= 0.015, f"EN-SQUIRREL: reframed without the side, the view spans {now:.0%}")
            ok(set(got) == set(two) and all(Path(p).is_file() for p in got.values()), "reframe: views lost")
            # a rigid object keeps the old rule: more than 12 % off is left out
            drop4, _n = sv.check_views(sv.frame_views({v: dict(d, image=img) for v, d in views.items()}, tmp,
                                                      asset + "_rigid", {side: 1.1}), rigid=True)
            ok(side in drop4, f"rigid=True: a side 20 % taller is kept ({drop4})")
    # a real pose difference (the elephant's side made 45 % taller: no raised tail explains that) is still left
    # out, and named as one
    img, views, _ = cut(sheets["EN-ELEPHANT"], "EN-ELEPHANT", tmp)
    side = side_of(views)
    tall = sv.frame_views({v: dict(d, image=img) for v, d in views.items()}, tmp, "pose", {side: 1.45})
    rep3: dict = {}
    drop3, notes3 = sv.check_views(tall, report=rep3)
    print(f"  EN-ELEPHANT with its side 45 % taller: left out {drop3}, pose {rep3.get('pose')}")
    ok(side in drop3 and rep3["pose"] == [side] and "pose" in " ".join(notes3),
       f"a side 45 % taller is not reported as another pose: {drop3} {rep3.get('pose')}")


def check_panels(sheets, tmp, save=None):
    print("EL-VULTURE, EN-HAWK: the wings-spread panel (new)")
    fits = {"wings spread": [("WINGS SPREAD (CONSTRUCTION VIEW)", 0.9, 1.0), ("WINGSSPREAD'(CONSTRUCTIONVIEW)", 0.9, 1.0),
                             ("WINGSSPREAD(CONSTRUCTIONVIEW)", 0.9, 1.0), ("WINGS(FULLSPREAD-CONSTRUCTION)", 0.6, 0.8),
                             ("WING UNDERSIDE VIEW", 0, 0.3), ("WINGUP", 0, 0.3), ("Stays clearof wings and", 0, 0.3)],
            "idle": [("IDLE (NEUTRAL)", 0.9, 1.0), ("IDLE(NEUTRAL)", 0.9, 1.0), ("IDLE/PERCH", 0.8, 1.0),
                     ("PERCH(IDLE)", 0.6, 0.9), ("SIDE", 0, 0.3), ("BRIDLE", 0, 0.3), ("Front Leg (L)", 0, 0.3)]}
    for pat, cases in fits.items():
        for text, lo, hi in cases:
            got = sv._label_match(text, pat)
            ok(lo <= got <= hi, f"_label_match({text!r}, {pat!r}) = {got:.2f}, wanted {lo}-{hi}")
    boxes = {"EL-VULTURE": (360, 440, 880, 640), "EN-HAWK": (440, 505, 915, 750)}
    out = {}
    for asset, lim in boxes.items():
        sv._CACHE.clear()
        pans = sv.find_panels(sheets[asset], {"wings": ["wings spread", "wings full spread"], "idle": "idle"},
                              ocr_for(asset))
        p = pans.get("wings")
        if not ok(p is not None, f"{asset}: no WINGS SPREAD panel found ({sorted(pans)})"):
            continue
        b = p["box"]
        print(f"  {asset}: {p['text']!r} (match {p['match']}) -> the drawing {p['side']} it, box {b}")
        ok(lim[0] <= b[0] and lim[1] <= b[1] and b[2] <= lim[2] and b[3] <= lim[3], f"{asset}: the panel's box {b} is not inside {lim}")
        ok((b[2] - b[0]) >= 420 and (b[2] - b[0]) > 1.8 * (b[3] - b[1]), f"{asset}: {b} is not a bird with its wings open")
        info: dict = {}
        path = sv.frame_one(p, tmp, f"{asset}_wings", info)
        im = Image.open(path)
        w, h = drawing_box(path)
        ok(im.size == (sv.FRAME, sv.FRAME) and abs(w - sv.FRAME / sv.PAD) <= 14,
           f"{asset}: the framed panel is {im.size}, its drawing {w} px wide (wanted {sv.FRAME / sv.PAD:.0f})")
        out[asset] = {"wings": path}
        if asset == "EN-HAWK":      # the small back view under the right wing is another drawing
            small = painted(path, in_frame(info, rect_mask(p["image"].shape, (790, 675, 885, 740))))
            ok(small >= 0.9, f"EN-HAWK: the small back view is in the panel's picture ({1 - small:.0%} of its place)")
        if "idle" in pans:
            out[asset]["idle"] = sv.frame_one(pans["idle"], tmp, f"{asset}_idle")
    # a picture of one drawing frames the same way
    if "EL-VULTURE" in out:
        again = sv.frame_one(out["EL-VULTURE"]["wings"], tmp, "one_again")
        ok(abs(drawing_box(again)[0] - sv.FRAME / sv.PAD) <= 14, "frame_one(picture): not framed to 1/1.1 of the frame")
    return out


def check_all(sheets, tmp, save=None, panels=None):
    print("all 27 sheets: a front, a side and a back view")
    n3 = 0
    for asset in ASSETS:
        try:
            img, views, notes = cut(sheets[asset], asset, tmp)
        except Exception as exc:  # noqa: BLE001
            ok(False, f"{asset}: {type(exc).__name__}: {exc}")
            continue
        side = side_of(views)
        got = [v for v in sv.ORDER if v in views]
        n3 += len(got) == 3
        doubt = [n for n in notes if n.startswith("BACK UNSURE")]
        print(f"  {asset:14s} {', '.join(got):18s} front {views['front']['box'] if 'front' in views else None}"
              + ("  " + doubt[0][:60] if doubt else ""))
        ok("front" in views, f"{asset}: no front view")
        ok(side and "back" in views, f"{asset}: views read {got}, wanted front, side, back")
        ok(not doubt, f"{asset}: its real back is doubted: {doubt}")
        for v, d in views.items():
            b = d["box"]
            ok(b[2] - b[0] >= 60 and b[3] - b[1] >= 60, f"{asset} {v}: box {b} is no drawing")
            ok(d["keep"][d["mask"]].all(), f"{asset} {v}: part of the outline is not kept")
        if save:
            paths, _ = frame(img, views, tmp, asset + "_all")
            new = Image.open(sv.strip(paths, tmp / f"{asset}_strip.png"))
            extra = [Image.open(p).resize((384, 384), Image.LANCZOS) for p in ((panels or {}).get(asset) or {}).values()]
            old = BUILT / f"{asset}__views_png.png"
            oldim = Image.open(old).convert("RGB") if old.is_file() else Image.new("RGB", (384, 384), (40, 40, 40))
            wd = max(oldim.width, new.width + 384 * len(extra))
            c = Image.new("RGB", (wd, oldim.height + new.height + 36), (20, 20, 20))
            dr = ImageDraw.Draw(c)
            dr.text((6, 3), f"{asset}: the views the audited build used (views_png)" + ("" if old.is_file() else ": none kept"),
                    fill=(255, 255, 255))
            c.paste(oldim, (0, 18))
            dr.text((6, oldim.height + 21), "new cut: " + ", ".join(got)
                    + ("   + panels: " + ", ".join(panels[asset]) if (panels or {}).get(asset) else ""), fill=(255, 255, 255))
            c.paste(new, (0, oldim.height + 36))
            for i, e in enumerate(extra):
                c.paste(e, (new.width + 384 * i, oldim.height + 36))
            c.save(Path(save) / f"{asset}.png")
    print(f"  {n3} of {len(ASSETS)} sheets give three views")


def check_small(sheets, tmp):
    print("_label_of, old call shapes")
    for text, want in (("FRONT", ("front", "")), ("SIDE VIEW", ("side", "")), ("SIDEVIEW", ("side", "")),
                       ("BACK (SOUTH) - CLOSED", ("back", "")), ("WALL PANEL (FRONT)", ("front", "wall panel")),
                       ("Front Leg (R)", None), ("Front Legs (shoulders / knees/hooves)", None),
                       ("(STOWED SIDE-LOOP)", None), ("Back Leg (3 joints)", None), ("FRONT LIMB (L)", None),
                       ("HELMETFRONT", None), ("WINGS SPREAD (CONSTRUCTION VIEW)", None)):
        ok(sv._label_of(text) == want, f"_label_of({text!r}) = {sv._label_of(text)}, wanted {want}")
    asset = "EN-SKUNK"
    sv._CACHE.clear()
    sh = sv.read_sheet(sheets[asset], ocr_for(asset))
    ok(sh["objects"] and "title" in sh["objects"][0] and "views" in sh["objects"][0], "read_sheet: objects lost their keys")
    framed, notes = sv.from_sheet(sheets[asset], tmp, "compat", ocr=ocr_for(asset))
    ok(isinstance(framed, dict) and "front" in framed and isinstance(notes, list) and notes[0].startswith("views read"),
       "from_sheet: not ({view: path}, notes)")
    res = sv.find_views(sheets[asset], "auto", ocr_for(asset), None, (), None)
    ok(len(res) == 3 and {"mask", "box"} <= set(res[0]["front"]), "find_views: not (views, notes, listing)")
    img = np.asarray(Image.open(sheets[asset]).convert("RGB"))
    three = sv.frame_views({v: (img, d["mask"], d["box"]) for v, d in res[0].items()}, tmp, "compat3")      # 3-tuples
    ok(set(three) == set(res[0]) and all(Image.open(p).size == (sv.FRAME, sv.FRAME) for p in three.values()),
       "frame_views: (image, mask, box) tuples no longer work")
    pics, pnotes = sv.from_pictures(dict(framed), tmp, "compatp")
    ok(set(pics) == set(framed) and pnotes and pnotes[0].startswith("views given"), "from_pictures: result changed")
    hs = [drawing_box(p)[1] for p in pics.values()]
    ok(max(hs) - min(hs) <= 0.02 * max(hs), f"from_pictures: views not scaled to one height ({hs})")
    out = sv.check_views(framed, rigid=False, same_scale=True)
    ok(isinstance(out, tuple) and len(out) == 2 and len(out[0]) == len(out[1]), "check_views: not (views, notes)")
    ok(Path(sv.strip(framed, tmp / "compat_strip.png")).is_file(), "strip: no picture")


def main():
    save = None
    if "--save" in sys.argv:
        save = Path(sys.argv[sys.argv.index("--save") + 1])
        save.mkdir(parents=True, exist_ok=True)
    folder = next((Path(f) for f in FOLDERS if f and (Path(f) / "BS-CAPO__sheet.jpg").is_file()), None)
    if folder is None:
        print("SKIP: the 27 audited sheets are not on this machine (SHEETS27=<folder with <ASSET>__sheet.jpg>)")
        return 0
    sheets = {a: str(folder / f"{a}__sheet.jpg") for a in ASSETS}
    missing = [a for a, p in sheets.items() if not Path(p).is_file()]
    if missing:
        print("SKIP: sheets missing in", folder, ":", ", ".join(missing))
        return 0
    with tempfile.TemporaryDirectory(prefix="sheetcut_") as td:
        tmp = Path(td)
        check_capo(sheets["BS-CAPO"], tmp)
        check_bodies(sheets, tmp)
        check_mole(sheets["EN-MOLE"], tmp)
        check_scale(sheets, tmp)
        panels = check_panels(sheets, tmp, save)
        check_all(sheets, tmp, save, panels)
        check_small(sheets, tmp)
    print("OK" if not FAILS else f"{len(FAILS)} failure(s):")
    for msg in FAILS:
        print("  -", msg)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
