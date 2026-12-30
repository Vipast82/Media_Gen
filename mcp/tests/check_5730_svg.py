"""5.73.0: pictures to SVG with vtracer 1.1. The logo preset keeps small colours and thin text (median cut gave a small sun
the colour of the mountains), the soft edge between two shapes gets no third colour, the SVG has the picture's size,
see-through parts stay see-through, a line drawing can come out as single strokes. No GPU, no network."""
import os
import re
import sys
import tempfile
from pathlib import Path

d = Path(tempfile.mkdtemp())
os.environ.setdefault("STATE_DIR", str(d / "st"))
os.environ.setdefault("OUTPUT_ROOT", str(d / "out"))
os.makedirs(os.environ["STATE_DIR"] + "/jobs", exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import server as S  # noqa: E402
import reuse as R  # noqa: E402

n = 0


def check(ok, what):
    global n
    n += 1
    if not ok:
        print("FAILED:", what)
        sys.exit(1)


def smooth(draw, size=(400, 400), bg=(255, 255, 255, 255), k=4):
    """drawn large and made smaller, so edges are soft as in a real picture"""
    im = Image.new("RGBA", (size[0] * k, size[1] * k), bg)
    draw(ImageDraw.Draw(im), k)
    return im.resize(size, Image.LANCZOS)


def trace(im, preset, colors=None, name="p.png", **kw):
    src, out = d / name, d / "o.svg"
    im.save(src, **kw)
    st = R.vectorize(src, out, preset, colors, d)
    text = out.read_text()
    fills = {tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in re.findall(r"#[0-9a-fA-F]{6}\b", text)}
    return st, text, fills


def has(fills, rgb, tol=14):
    return any(max(abs(a - b) for a, b in zip(f, rgb)) <= tol for f in fills)


NAVY, SUN, SAND, GREEN, RED = (31, 78, 121), (242, 177, 51), (232, 226, 208), (46, 158, 126), (192, 57, 43)


def logo(g, k):
    s = lambda *v: [x * k for x in v]                                           # noqa: E731
    g.ellipse(s(80, 20, 320, 260), fill=NAVY)
    g.polygon(s(110, 180, 170, 80, 215, 150, 240, 110, 290, 180), fill=SAND)
    g.ellipse(s(235, 50, 265, 80), fill=SUN)
    g.rectangle(s(90, 185, 310, 215), fill=GREEN)
    for x in range(100, 300, 12):                 # thin strokes stand for small text: no even patch of red anywhere
        g.line(s(x, 330, x + 6, 344), fill=RED, width=round(1.6 * k))


im = smooth(logo)
st, text, fills = trace(im, "logo", 8)
for rgb, what in ((NAVY, "disc"), (SUN, "small sun"), (SAND, "mountains"), (GREEN, "bar"), ((255, 255, 255), "paper")):
    check(has(fills, rgb), f"the {what} keeps its colour: {fills}")
check(any(r > 150 and g < 90 and b < 90 for r, g, b in fills), f"the thin strokes are red: {fills}")
check(len(fills) == 6 and st["colors"] == 6, f"no colour for the soft edges: {fills}")
check(st["paths"] <= 30, f"one shape per thing: {st}")
red = [m for m in re.findall(r'<path d="([^"]*)"[^>]*fill="(#[0-9a-fA-F]{6})"', text) if int(m[1][1:3], 16) > 150 and int(m[1][3:5], 16) < 90]
check(sum(len(re.findall("[Mm]", p)) for p, _ in red) == 17, f"all 17 strokes, whole: {[(p[:40], c) for p, c in red]}")
check('width="400" height="400" viewBox="0 0 1600 1600"' in text and st["width"] == 400, text[:300])
check(not st["shaded"], "a logo is flat")
_, _, fills = trace(im.convert("RGB"), "logo", 8, "p.jpg", quality=80)
check(has(fills, SUN, 20) and has(fills, NAVY, 20) and len(fills) <= 7, f"JPEG noise gets no colour: {fills}")
_, _, fills = trace(im, "logo", 3)
check(len(fills) <= 3, f"at most the number asked for: {fills}")

# see-through: black under the see-through part doesn't get into the picture, and nothing is drawn there
cut = smooth(logo, bg=(0, 0, 0, 0))
_, text, fills = trace(cut, "logo", 8)
check(not has(fills, (0, 0, 0), 25) and not has(fills, (255, 255, 255), 5), f"no black fringe, no paper: {fills}")
try:
    trace(Image.new("RGBA", (50, 50), (9, 9, 9, 0)), "logo", 8)
    check(False, "an empty picture is refused")
except RuntimeError as exc:
    check("empty" in str(exc), exc)

# shaded: still in the number of colours asked for, and the job can say so
yy, xx = np.mgrid[0:300, 0:300]
ramp = np.dstack([xx * 0.8, yy * 0.8, 120 + 60 * np.sin(xx / 9) * np.cos(yy / 7)]).clip(0, 255).astype(np.uint8)
st, _, fills = trace(Image.fromarray(ramp), "logo", 8)
check(st["shaded"] and len(fills) <= 8, (st, fills))
st, text, _ = trace(Image.fromarray(ramp), "illustration")
check(not st["shaded"] and st["paths"] > 8, st)

# a large picture is traced smaller, the SVG has its size
st, text, _ = trace(Image.new("RGB", (3000, 1500), NAVY), "logo", 8)
check('width="3000" height="1500" viewBox="0 0 2048 1024"' in text, text[:300])

# pixel art: every colour exactly as it is, also two that are nearly the same
sprite = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
tones = [(230, 60, 60), (60, 60, 230), (61, 60, 230), (250, 220, 60)]
for y in range(2, 14):
    for x in range(3, 13):
        sprite.putpixel((x, y), tones[(x * 7 + y * 3) % 4] + (255,))
_, text, fills = trace(sprite, "pixel_art")
check(all(has(fills, t, 1) for t in tones) and "C" not in text.split("<path", 1)[1].split('"')[1].upper(), fills)


def house(g, k):
    g.line([60 * k, 340 * k, 60 * k, 160 * k, 200 * k, 60 * k, 340 * k, 160 * k, 340 * k, 340 * k, 60 * k, 340 * k], fill="black", width=6 * k)
    g.ellipse([170 * k, 160 * k, 230 * k, 220 * k], outline="black", width=6 * k)


for bg in ((255, 255, 255, 255), (0, 0, 0, 0)):
    st, text, _ = trace(smooth(house, bg=bg), "strokes")
    widths = [float(v) for v in re.findall(r'stroke-width="([\d.]+)"', text)]
    check('fill="none"' in text and widths and all(18 < v < 30 for v in widths), f"6 px lines, 4 times enlarged: {widths}")
    st, text, fills = trace(smooth(house, bg=bg), "line_art")
    check(1 <= st["paths"] <= 6 and "stroke-width" not in text, f"paper is not ink ({bg}): {st}")

# the tool and the job
up = S.UPLOAD_DIR
up.mkdir(parents=True, exist_ok=True)
smooth(logo).resize((200, 200), Image.LANCZOS).save(up / "logo.png")
R.svg_preview = lambda svg, dest, size=1024: None          # drawn by Chromium, which a test machine may not have


def run(**kw):
    cap = S.capture_job("image_to_svg", library=S.library_names("personal")[0], image="upload:logo.png", **kw)
    jid = S.create_child("none", cap)
    with S._lock:
        S._jobs[jid]["parent"] = None
    S.LOCAL_RUNNERS[cap["workflow"]](None, jid)
    j = S._get(jid)
    check((j["status"] == "done" or j.get("phase") == "finish") and "svg" in j["files"], f"ended {j['status']}: {j.get('error')}")
    return cap, " ".join(j.get("notes") or [])


cap, said = run()
check(cap["params"]["preset"] == "logo" and cap["params"]["colors"] == 8 and cap["workflow"] == "svg", cap)
check("6 colours" in said and "small" in said and "shaded" not in said, said)
cap, said = run(preset="strokes")
check(cap["params"]["colors"] is None and "None" not in said and "colours" not in said, said)
print(f"check_5730_svg: {n} checks passed")
