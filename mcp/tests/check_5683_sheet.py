"""5.68.3, without a GPU: character sheets read wrongly. BS-MATRIARCH, asked for by the name printed on her sheet, was built from
the front drawing alone; BS-BARONESS from the attack poses right under her FRONT / SIDE / BACK labels."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import sheetviews as SV  # noqa: E402

n = 0
tmp = Path(tempfile.mkdtemp())


def check(ok, msg=""):
    global n
    assert ok, msg
    n += 1


def sheet(name, drawings, words):
    """A light sheet with plain figures (ellipse boxes) and text; words: (text, x, y, w, h). -> (path, stand-in OCR)."""
    im = Image.new("RGB", (1600, 1000), (236, 232, 222))
    d = ImageDraw.Draw(im)
    paint = np.random.default_rng(1).integers(-50, 50, (1000, 1600, 1))      # one flat colour counts as a bar or a panel
    for box, colour in drawings:
        m = Image.new("L", im.size)
        ImageDraw.Draw(m).ellipse(box, fill=255)
        im.paste(Image.fromarray(np.clip(np.array(colour) + paint, 0, 255).astype(np.uint8)), (0, 0), m)
    for _t, x, y, w, h in words:
        d.rectangle((x, y, x + w, y + h), fill=(60, 60, 60))
    im.save(tmp / name)
    return str(tmp / name), lambda _p: [{"text": t, "score": 0.99, "x": x, "y": y, "w": w, "h": h} for t, x, y, w, h in words]


def boxes(path, ocr, obj=None):
    SV._CACHE.clear()
    views, notes, listing = SV.find_views(path, ocr=ocr, obj=obj)
    return {v: d["box"] for v, d in views.items()}, notes, listing


FUR = (120, 90, 70)
# ------------------------------------------------------------------ the title over the front, the side drawing taller than it
turn = [((60, 80, 380, 480), FUR), ((520, 40, 900, 480), FUR), ((1050, 60, 1360, 480), FUR)]
labels = [("FRONT", 190, 500, 60, 18), ("SIDE", 690, 500, 45, 18), ("BACK", 1180, 500, 50, 18)]
path, ocr = sheet("nana.png", turn + [((100, 640, 300, 840), FUR)],
                  [("NANA COTTONTAIL", 60, 50, 280, 24), *labels, ("DIG", 180, 860, 40, 18)])
plain, _n, listing = boxes(path, ocr)
check(set(plain) == {"front", "left", "back"} or set(plain) == {"front", "right", "back"}, plain)
check("NANA COTTONTAIL" in listing[0], f"the title beside a taller drawing: {listing}")
for name in ("NANA COTTONTAIL", "Nana", "nanacottontail"):
    got, notes, _l = boxes(path, ocr, name)
    check(got == plain and not any("one drawing used" in x for x in notes), (name, got, notes))
got, notes, _l = boxes(path, ocr, "DIG")
check(set(got) == {"front"} and got["front"][1] > 600, f"a drawing's own label still picks that drawing: {got}")

# the name and the subtitle both name her; words of a pose's caption do not
path, ocr = sheet("two.png", turn + [((100, 640, 300, 840), FUR)],
                  [("NANA COTTONTAIL", 60, 10, 280, 24), ("WARREN MATRIARCH", 60, 42, 200, 18), *labels, ("DIGBY RUN", 160, 860, 90, 18)])
for name in ("matriarch", "NANA"):
    got, _notes, _l = boxes(path, ocr, name)
    check(set(got) == set(plain), (name, got))
got, _notes, _l = boxes(path, ocr, "digby run")
check(set(got) == {"front"} and got["front"][1] > 600, got)

# a heading that is no title still names the object whose drawing it stands over
path, ocr = sheet("low.png", turn, [("Warren Matriarch", 100, 52, 200, 18), *labels])
got, _notes, _l = boxes(path, ocr, "warren matriarch")
check(set(got) == set(plain), (got, plain))

# ------------------------------------------------------------------ a row of other poses right under the labels
poses = [((120, 520, 340, 700), (150, 60, 60)), ((560, 520, 860, 940), (150, 60, 60)), ((1100, 545, 1300, 800), (150, 60, 60))]
path, ocr = sheet("poses.png", [((60, 60, 380, 484), FUR), ((520, 60, 900, 484), FUR), ((1050, 60, 1360, 496), FUR)] + poses, labels)
got, _notes, _l = boxes(path, ocr)
check(len(got) == 3 and all(b[1] < 400 for b in got.values()), f"the turnaround, not the poses: {got}")
# captions over their drawings stay so
path, ocr = sheet("over.png", [((60, 530, 380, 900), FUR), ((520, 530, 900, 900), FUR), ((1050, 530, 1360, 900), FUR)], labels)
got, _notes, _l = boxes(path, ocr)
check(len(got) == 3 and all(b[1] > 500 for b in got.values()), got)
# 5.68.4: a label in the corner beside its drawing, whose top is higher than the label's lower edge (BS-BISONCHIEF's chair)
corner = [("FRONT", 60, 100, 60, 18), ("SIDE", 560, 100, 45, 18), ("BACK", 1060, 100, 50, 18)]
path, ocr = sheet("corner.png", [((130, 90, 450, 480), FUR), ((630, 85, 950, 480), FUR), ((1130, 90, 1450, 480), FUR)], corner)
got, _notes, _l = boxes(path, ocr)
check(len(got) == 3 and max(b[1] for b in got.values()) <= 94, f"their tops are whole: {got}")
shutil.rmtree(tmp)
print(f"check_5683_sheet: {n} checks passed")
