"""5.70.0: ready-made parts for 3D prints that a language model cannot draw from boxes: QR codes, reliefs and lithophanes
from a photo, screw threads, gears, Gridfinity bins and plates, and a test piece for how parts fit on this printer.

printshape.py calls them for its shapes "qr", "relief", "thread", "gear" and "gridfinity". Where the numbers are from:
Gridfinity: gridfinity-rebuilt-openscad (MIT), standard.scad; threads: ISO 68-1 depths for "metric", flanks of 45 degrees for "print" so
that they need no support; QR: ISO/IEC 18004 asks for 4 free modules around the code.
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import numpy as np

log = logging.getLogger("media-mcp.printparts")
PRINT_GAP = float(os.environ.get("PRINT_GAP", "0.3"))      # room per side between parts that slide into each other (mm)
COARSE = {2: 0.4, 2.5: 0.45, 3: 0.5, 4: 0.7, 5: 0.8, 6: 1.0, 8: 1.25, 10: 1.5, 12: 1.75, 16: 2.0, 20: 2.5, 24: 3.0, 30: 3.5}
G_PITCH, G_HIGH, G_BASE, G_WALL = 42.0, 7.0, 4.75, 1.2


def _bad(text: str):
    from printshape import DesignError
    return DesignError(text)


# ================================================================== QR codes
def qr_modules(text: str) -> np.ndarray:
    """The code as a square of booleans (True = dark), without its free border. Level M: 15% may be hidden or worn."""
    import cv2
    p = cv2.QRCodeEncoder_Params()
    p.correction_level = cv2.QRCODE_ENCODER_CORRECT_LEVEL_M if hasattr(cv2, "QRCODE_ENCODER_CORRECT_LEVEL_M") else cv2.QRCodeEncoder_CORRECT_LEVEL_M
    try:
        dark = cv2.QRCodeEncoder_create(p).encode(text) == 0
    except cv2.error as exc:
        raise _bad(f"the QR code could not be made from {len(text)} characters; use a shorter text") from exc
    r, c = np.where(dark)
    return dark[r.min():r.max() + 1, c.min():c.max() + 1]


def qr_read(dark: np.ndarray) -> str:
    """What a camera reads from it: the check that the code says what it should."""
    import cv2
    im = np.pad(np.where(dark, 0, 255).astype(np.uint8), 4, constant_values=255)
    im = cv2.resize(im, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST)
    return cv2.QRCodeDetector().detectAndDecode(im)[0]


def qr_shape(text: str, size: float, nozzle: float) -> tuple:
    """(outline of the dark modules round the origin, width of one module). size: the code without its free border."""
    from shapely.geometry import box
    from shapely.ops import unary_union
    dark = qr_modules(text)
    n = len(dark)
    m = size / n
    least = 2 * nozzle
    if m < least - 1e-6:
        raise _bad(f"the QR code has {n} x {n} squares, {m:.2f} mm each at {size:g} mm; a {nozzle:g} mm nozzle needs {least:g} mm: make it at least "
                   f"{math.ceil(n * least)} mm wide or the text shorter")
    if qr_read(dark) != text:
        raise _bad("the QR code could not be read back; use a shorter or simpler text")
    rows = []
    for r in range(n):                                # runs along a row in one piece; a hair wider, so that corners join
        c = 0
        while c < n:
            if dark[r, c]:
                e = c
                while e < n and dark[r, e]:
                    e += 1
                rows.append(box(c * m - size / 2 - 0.01, size / 2 - (r + 1) * m - 0.01, e * m - size / 2 + 0.01, size / 2 - r * m + 0.01))
                c = e
            else:
                c += 1
    return unary_union(rows), m


# ================================================================== a photo as a relief
def relief(picture: Path, w: float, h: float, low: float, high: float, dark_high: bool, border: float = 0.0):
    """A plate as thick as the photo is bright (a relief) or dark (a lithophane, seen with light behind it), lying on z = 0
    with the picture on top. It keeps the photo's proportions inside w x h."""
    import cv2
    import manifold3d as mf
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(picture))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white" if dark_high else "black"), im)
    im = im.convert("L")
    k = min(w / im.width, h / im.height)
    w, h = im.width * k, im.height * k
    px = max(0.3, math.sqrt(w * h / 90_000))          # finer than the nozzle's line shows nothing; 90 000 points are quick to slice
    nx, ny = max(8, round(w / px) + 1), max(8, round(h / px) + 1)
    a = np.asarray(im.resize((nx, ny), Image.LANCZOS), np.float32)
    lo, hi = np.percentile(a, [1, 99])
    if hi - lo < 12:
        raise _bad("the picture has hardly any light and dark in it, so a relief of it would be flat")
    a = cv2.GaussianBlur(np.clip((a - lo) / (hi - lo), 0, 1), (0, 0), 0.6)
    z = low + (high - low) * ((1 - a) if dark_high else a)
    if border > 0:
        b = max(1, round(border / (w / (nx - 1))))
        z[:b], z[-b:], z[:, :b], z[:, -b:] = high, high, high, high
    X, Y = np.meshgrid(np.linspace(-w / 2, w / 2, nx), np.linspace(h / 2, -h / 2, ny))
    top = np.c_[X.ravel(), Y.ravel(), z.ravel()]
    i = np.arange(nx * ny).reshape(ny, nx)
    A, B, C, D = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    f = [np.c_[A, D, C], np.c_[A, C, B]]
    rim = np.concatenate([i[0, :-1], i[:-1, -1], i[-1, :0:-1], i[:0:-1, 0]])          # clockwise seen from above
    n0, r = nx * ny, len(rim)
    v = np.concatenate([top, np.c_[top[rim, :2], np.zeros(r)], [[0, 0, 0]]])
    p, q = np.arange(r), (np.arange(r) + 1) % r
    f += [np.c_[rim[p], rim[q], n0 + q], np.c_[rim[p], n0 + q, n0 + p], np.c_[n0 + p, n0 + q, np.full(r, n0 + r)]]
    m = mf.Manifold(mf.Mesh(np.ascontiguousarray(v, np.float32), np.ascontiguousarray(np.concatenate(f), np.uint32)))
    if m.volume() <= 0:
        raise _bad("the relief could not be closed into a solid")
    return m.simplify(0.01)


# ================================================================== threads and gears
def thread_pitch(d: float, metric: bool) -> float:
    if metric:
        return COARSE[min(COARSE, key=lambda k: abs(k - d))]
    return max(1.5, min(5.0, round(d / 8 * 2) / 2))


def thread(q: dict, inner: bool):
    """A right-handed screw thread standing on z = 0. inner: the thread to cut out of a nut or a lid, wider by the room
    between parts, with a mouth that lets the screw in."""
    import manifold3d as mf
    d, p, h = q["d"], q["pitch"], q["h"]
    metric = q["profile"] == "metric"
    deep = 0.6134 * p if metric else 0.35 * p
    crest = p / 8 if metric else 0.15 * p
    slope = 0.5 * (p - crest - (p / 4 if metric else 0.15 * p))
    r1 = d / 2 + (q["gap"] if inner else 0.0)
    r0 = r1 - deep
    if r0 < 0.8:
        raise _bad(f"a pitch of {p:g} mm is too coarse for a thread of {d:g} mm")
    n = 96
    nz = max(4, math.ceil(h / p * 24))                # points stand above each other, so that no facet hangs over more than the flank does
    a, z = np.arange(n) / n, np.linspace(0, h, nz + 1)
    x = np.abs((z[:, None] / p - a[None] + 0.5) % 1.0 - 0.5) * p          # distance from the middle of the crest, along the axis
    r = np.where(x <= crest / 2, r1, np.where(x >= crest / 2 + slope, r0, r1 - deep * (x - crest / 2) / slope))
    ang = 2 * np.pi * a
    v = np.concatenate([np.c_[(r * np.cos(ang)).ravel(), (r * np.sin(ang)).ravel(), np.repeat(z, n)], [[0, 0, 0], [0, 0, h]]])
    i = np.arange((nz + 1) * n).reshape(nz + 1, n)
    A, B, C, D = i[:-1].ravel(), np.roll(i[:-1], -1, 1).ravel(), np.roll(i[1:], -1, 1).ravel(), i[1:].ravel()
    low, top, k = i[0], i[-1], len(v)
    f = np.concatenate([np.c_[A, B, C], np.c_[A, C, D], np.c_[np.roll(low, -1), low, np.full(n, k - 2)], np.c_[top, np.roll(top, -1), np.full(n, k - 1)]])
    m = mf.Manifold(mf.Mesh(np.ascontiguousarray(v, np.float32), np.ascontiguousarray(f, np.uint32)))
    if inner:
        c = min(deep + 0.3, h / 2)
        for z, up in ((0.0, False), (h, True)):       # both ends: which one is open depends on where it is put
            cone = mf.Manifold.cylinder(c + 0.01, (r0 if up else r0 + c), (r0 + c if up else r0), n)
            m += cone.translate((0, 0, z - c if up else z - 0.01))
        return m
    c = min(deep + 0.2, h / 3)
    body = mf.Manifold.cylinder(h - 2 * c, r1 + 0.1, -1, n).translate((0, 0, c))
    ends = [mf.Manifold.cylinder(c, r1 + 0.1 - c, r1 + 0.1, n), mf.Manifold.cylinder(c, r1 + 0.1, r1 + 0.1 - c, n).translate((0, 0, h - c))]
    return m ^ mf.Manifold.batch_boolean([body, *ends], mf.OpType.Add)


def gear_outline(module: float, teeth: int, slack: float):
    """A spur gear with involute teeth of 20 degrees; two gears mesh at module x (teeth + teeth) / 2."""
    from shapely import affinity
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    rp = module * teeth / 2
    rb, ra, rf = rp * math.cos(math.radians(20)), rp + module, rp - 1.25 * module
    inv = lambda r: math.sqrt(max((r / rb) ** 2 - 1, 0)) - math.acos(min(rb / r, 1)) if r > rb else 0.0        # noqa: E731
    half = math.pi / (2 * teeth) - slack / (2 * rp) + inv(rp)
    rs = np.linspace(max(rb, rf), ra, 14)
    side = [(r, max(half - inv(r), 0.02 * module / ra)) for r in rs]
    side.insert(0, (rf - 0.05 * module, side[0][1]))
    tooth = Polygon([(r * math.cos(a), r * math.sin(a)) for r, a in side] + [(r * math.cos(a), -r * math.sin(a)) for r, a in side[::-1]])
    return unary_union([Point(0, 0).buffer(rf, quad_segs=48)] + [affinity.rotate(tooth, 360 * i / teeth, origin=(0, 0)) for i in range(teeth)])


def gear_picture(module: float, teeth: int):
    """A gear to look at, of the same size: blunt teeth with gaps as wide as themselves, as on a drawing."""
    from shapely import affinity
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    ra = module * (teeth + 2) / 2
    n = min(teeth, 16)                                                         # more teeth than that blur into a rough edge
    rf, step = ra * (0.76 if n <= 12 else 0.82), 2 * math.pi / n
    pts = [(rf * 0.95, -0.29 * step), (ra, -0.19 * step), (ra, 0.19 * step), (rf * 0.95, 0.29 * step)]
    tooth = Polygon([(r * math.cos(a), r * math.sin(a)) for r, a in pts])
    return unary_union([Point(0, 0).buffer(rf, quad_segs=48)] + [affinity.rotate(tooth, 360 * i / n, origin=(0, 0)) for i in range(n)])


# ================================================================== Gridfinity
def _sq(w: float, d: float, r: float):
    from printshape import outline
    return outline("rect", w, d, max(r, 0.05))


def _steps(w: float, d: float, r: float, rows: list):
    """A body whose outline changes with the height: rows of (height, how far inside the full outline)."""
    import manifold3d as mf
    from printshape import _extrude
    out = []
    for (z0, i0), (z1, i1) in zip(rows, rows[1:]):
        a = _extrude(_sq(w - 2 * i0, d - 2 * i0, r - i0), 0.002).translate((0, 0, z0))
        b = _extrude(_sq(w - 2 * i1, d - 2 * i1, r - i1), 0.002).translate((0, 0, z1 - 0.002))
        out.append(mf.Manifold.batch_hull([a, b]))
    return mf.Manifold.batch_boolean(out, mf.OpType.Add)


def gridfinity(q: dict):
    """A bin that drops into a Gridfinity plate and stacks, or the plate itself; centred, standing on z = 0."""
    import manifold3d as mf
    from printshape import _extrude
    nx, ny = q["units"]
    cells = [((i - (nx - 1) / 2) * G_PITCH, (j - (ny - 1) / 2) * G_PITCH) for i in range(nx) for j in range(ny)]
    magnets = [(x + a, y + b) for x, y in cells for a in (-13, 13) for b in (-13, 13)] if q["magnets"] else []
    add = lambda ms: mf.Manifold.batch_boolean(ms, mf.OpType.Add)                              # noqa: E731
    if q["kind"] == "plate":
        low = 3.2 if magnets else 0.0
        body = _extrude(_sq(nx * G_PITCH, ny * G_PITCH, 4.0), 4.65 + low)
        seat = _steps(G_PITCH, G_PITCH, 4.0, [(0, 2.85), (0.7, 2.15), (2.5, 2.15), (4.65, 0.0)]) + _extrude(_sq(G_PITCH - 5.7, G_PITCH - 5.7, 1.15), 0.02).translate((0, 0, -0.01))
        body -= add([seat.translate((x, y, low + 0.002)) for x, y in cells])
        if magnets:
            body -= add([mf.Manifold.cylinder(2.5, 3.25, -1, 48).translate((x, y, low - 2.4)) for x, y in magnets])
        return body
    w, d, top = nx * G_PITCH - 0.5, ny * G_PITCH - 0.5, q["high"] * G_HIGH
    foot = _steps(41.5, 41.5, 3.75, [(0, 2.95), (0.8, 2.15), (2.6, 2.15), (G_BASE, 0.0)])
    body = add([foot.translate((x, y, 0)) for x, y in cells] + [_extrude(_sq(w, d, 3.75), top - G_BASE + 0.01).translate((0, 0, G_BASE - 0.01))])
    floor = G_HIGH - 0.8
    if q["lip"]:                                      # the rim that carries the next bin: its inside is the plate's profile
        lip = _extrude(_sq(w, d, 3.75), 3.8).translate((0, 0, top - 0.001))
        lip -= _steps(w, d, 3.75, [(-0.01, 2.6), (0.7, 1.9), (2.5, 1.9), (4.4, 0.0)]).translate((0, 0, top))
        body += lip
        cave = _steps(w, d, 3.75, [(floor, G_WALL), (top - 1.4, G_WALL), (top + 0.01, 2.6)])          # 45 degrees under the rim
    else:
        cave = _extrude(_sq(w - 2 * G_WALL, d - 2 * G_WALL, 3.75 - G_WALL), top - floor + 1).translate((0, 0, floor))
    cx, cy = q["divide"]
    walls = [mf.Manifold.cube((G_WALL, d, top - floor + 0.01), True).translate(((i / cx - 0.5) * (w - G_WALL), 0, (top + floor) / 2)) for i in range(1, cx)] \
        + [mf.Manifold.cube((w, G_WALL, top - floor + 0.01), True).translate((0, (i / cy - 0.5) * (d - G_WALL), (top + floor) / 2)) for i in range(1, cy)]
    if walls:
        cave -= add(walls)
    body -= cave
    if magnets:
        body -= add([mf.Manifold.cylinder(2.41, 3.25, -1, 48).translate((x, y, -0.01)) for x, y in magnets])
    return body


# ================================================================== how parts fit on this printer
def fit_test() -> dict:
    """Five holes with 0.1 to 0.5 mm of room on each side and a pin of 10 mm to try them with."""
    parts = [{"id": "plate", "shape": "box", "size": [92, 26, 8], "round": 3, "chamfer": 0.5}]
    for i in range(5):
        g = round(0.1 * (i + 1), 1)
        x = (i - 2) * 17
        parts.append({"id": f"hole{i + 1}", "shape": "cylinder", "op": "cut", "d": 10 + 2 * g, "h": 12, "at": [x, 4, -2], "from": ["plate"]})
    for i in range(5):
        parts.append({"id": f"label{i + 1}", "shape": "text", "text": f"{0.1 * (i + 1):.1f}", "on": "plate", "face": "top", "height": 5, "style": "raised", "depth": 0.8,
                      "offset": [(i - 2) * 17, -8]})
    parts += [{"id": "pin", "shape": "cylinder", "d": 10, "h": 20, "chamfer": 0.6, "at": [0, 28, 0]},
              {"id": "grip", "shape": "cylinder", "d": 15, "h": 5, "chamfer": 0.6, "at": [0, 28, 0]}]
    return {"title": "fit test", "colors": [{"name": "grey", "hex": "#8A8F94"}], "parts": parts,
            "notes": "Try the pin in each hole. Enter the number of the first hole it slides through freely in Settings, 3D printing, Room between fitting parts."}
