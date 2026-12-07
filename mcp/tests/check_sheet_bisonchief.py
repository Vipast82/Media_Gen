"""Check of sheetviews on the BS-BISONCHIEF concept sheet: FRONT | SIDE | BACK captions at the drawings' top-left
corners, the turnaround's hooves standing just over the next row of panels. The BACK drawing used to come with half
of the SIDE drawing (the drawings joined to the panels below, the search looked further, took its background from
those panels and saw the whole top row as one drawing), so check_views dropped it as far wider than the front.

Asserts: the back's width / height is within 25 % of the front's, the SIDE label gets the side drawing, and the back
box holds none of it. Skipped when the sheet is not on this machine. The OCR lines are the ones rapidocr 1.4 reads on
the sheet, so the check needs no OCR. Run:  python mcp/tests/check_sheet_bisonchief.py"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "mcp" / "build"))
import sheetviews as sv  # noqa: E402

SHEETS = ["/mnt/user-data/uploads/docs/_r18_tmp/rb537/sheets/BS-BISONCHIEF_ref_v1.png",
          "/mnt/user-data/uploads/source/bosses/BS-BISONCHIEF/ref/BS-BISONCHIEF_ref_v1.png"]

LINES = [
    ("FRONT", 0.99, 7, 6, 78, 30), ("SIDE", 0.988, 474, 7, 54, 29), ("BACK", 0.985, 1116, 7, 62, 29),
    ("HEAD EXPRESSIONS", 0.99, 8, 402, 170, 23), ("LOCOMOTION (NATURAL FOUR-LEGGED)", 0.976, 375, 404, 305, 21),
    ("COMBAT MOVES", 0.949, 915, 405, 131, 20), ("RUN", 0.994, 749, 575, 31, 19), ("RIG GUIDE", 0.99, 847, 643, 84, 21),
    ("REAR-UP CLEARANCE (CHAIR STABILITY)", 0.969, 1193, 643, 303, 21), ("WALK", 0.991, 480, 576, 39, 18),
    ("VISUAL STATES", 0.953, 12, 644, 131, 20), ("PARTS/ ACCESSORIES", 0.97, 516, 643, 178, 20),
    ("(SPECIES-SPECIFIC QUADRUPED)", 0.981, 849, 664, 231, 20), ("CUTE (SMUG SNORT)", 0.96, 36, 600, 121, 17),
    ("MEAN (ANGRY GLINT)", 0.977, 210, 600, 128, 17), ("STOMP-SNORT CHARGE", 0.984, 928, 597, 138, 17),
    ("REAR-UP/ GROUND SLAM", 0.971, 1131, 597, 156, 17), ("HORN-TOSS (HEAD-LOWER)", 0.972, 1355, 597, 162, 17),
    ("BASE", 0.992, 101, 962, 45, 22), ("Tail（root/mid /tip)", 0.914, 889, 981, 116, 22),
    ("BLANKET CAPE", 0.971, 675, 769, 81, 17), ("Spine (hump)", 0.975, 890, 905, 76, 20),
    ("ENRAGED", 0.993, 315, 963, 75, 21), ("(Simple Cloth Texture)", 0.94, 656, 783, 119, 17),
    ("Front Legs (shoulders / knees/hooves)", 0.945, 890, 944, 219, 20), ("COWBELL/COLLAR", 0.991, 525, 771, 101, 16),
    ("Hind Legs (hips / knees / hooves)", 0.967, 890, 963, 184, 20), ("LAWN CHAIR THRONE", 0.962, 538, 957, 114, 18),
    ("CHAIR STRAP MOUNT", 0.96, 699, 957, 112, 18), ("Head/Neck", 0.992, 891, 925, 70, 17),
    ("(Back / Hump Harness)", 0.955, 695, 973, 118, 17), ("(Aluminum Frame + Webbing)", 0.955, 521, 973, 148, 16),
]


def ocr(_path):
    return [{"text": t, "score": s, "x": x, "y": y, "w": w, "h": h} for t, s, x, y, w, h in LINES]


def main():
    path = next((p for p in SHEETS if Path(p).exists()), None)
    if path is None:
        print("SKIP: BS-BISONCHIEF_ref_v1.png is not on this machine")
        return 0
    views, notes, _ = sv.find_views(path, ocr=ocr)
    boxes = {v: d["box"] for v, d in views.items()}
    print(path)
    for v, b in boxes.items():
        print(f"  {v:6s} box {b}  {b[2] - b[0]} x {b[3] - b[1]}")
    fails = []
    for v in ("front", "back"):
        if v not in boxes:
            fails.append(f"no {v} view read")
    side = [v for v in ("left", "right") if v in boxes]
    if not side:
        fails.append("the SIDE label got no drawing")
    if not fails:
        ratio = lambda b: (b[2] - b[0]) / max(1, b[3] - b[1])  # noqa: E731
        f, bk = ratio(boxes["front"]), ratio(boxes["back"])
        print(f"  width/height: front {f:.3f}, back {bk:.3f} ({bk / f:.2f} of the front)")
        if abs(bk / f - 1) > 0.25:
            fails.append(f"the back is {bk / f:.2f} x the front's width/height (more than 25 % off)")
        sb, b = boxes[side[0]], boxes["back"]
        if b[0] < sb[2] and sb[0] < b[2]:
            fails.append(f"the back box {b} reaches into the side drawing {sb}")
    for msg in fails:
        print("FAIL:", msg)
    print("OK" if not fails else f"{len(fails)} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
