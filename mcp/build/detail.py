"""5.59: the face and hand detail pass for finished pictures (best level).

There is no open face restorer worth using on generated pictures, so faces and hands are found, cut out with a
margin, repainted lightly by FLUX 3 Klein at twice their size (low denoise: the same face, sharper eyes, cleaner
fingers) and blended back. Faces come from OpenCV's YuNet detector (MIT, bundled); hands from the vision judge, which
gives boxes (no small open hand detector fits this container without replacing its OpenCV). The whole result is kept
only when the vision judge prefers it to the picture before.
"""
import logging
from pathlib import Path
from typing import Callable, Optional, Sequence

log = logging.getLogger("media-mcp.detail")

YUNET = Path(__file__).with_name("vendor") / "yunet" / "face_detection_yunet_2023mar.onnx"
FACE_SCORE = 0.75
MIN_SIDE = 40          # px: smaller faces or hands are left alone (too small to gain, too small to see)
MAX_SHARE = 0.55       # a face filling more than this share of the picture's short side is already detailed
MAX_REGIONS = 4
CROP_SIDE = 1024       # the crop is repainted at this size
DENOISE = {"face": 0.32, "hand": 0.42}
PROMPTS = {"face": ("The same face, same person, same expression, same lighting and style, with natural detailed "
                    "eyes, irises and eyelids, clean teeth, natural skin texture, crisp eyebrows and hairline."),
           "hand": ("The same hand in the same pose, lighting and style: a natural, anatomically correct human hand "
                    "with exactly five well-formed fingers, clear knuckles and fingernails.")}

HANDS_SYSTEM = """You locate human hands in a picture. For every clearly visible hand (not gloves on a table, not
paws), give its box in coordinates from 0 to 1000 (x across from the left edge, y down from the top edge).
Answer only with JSON: {"hands": [[x1, y1, x2, y2], ...]} ([] when there are none). At most 4."""


def detect_faces(path) -> list:
    """[(x, y, w, h)] in pixels, largest first."""
    try:
        import cv2
        img = cv2.imread(str(path))
        if img is None or not YUNET.is_file():
            return []
        h, w = img.shape[:2]
        k = min(1.0, 1280 / max(h, w))
        small = cv2.resize(img, (int(w * k), int(h * k))) if k < 1 else img
        det = cv2.FaceDetectorYN.create(str(YUNET), "", (small.shape[1], small.shape[0]), FACE_SCORE, 0.3, 50)
        _, faces = det.detect(small)
        out = []
        for f in (faces if faces is not None else []):
            x, y, fw, fh = (float(v) / k for v in f[:4])
            if min(fw, fh) >= MIN_SIDE and max(fw, fh) <= MAX_SHARE * min(w, h):
                out.append((int(x), int(y), int(fw), int(fh)))
        return sorted(out, key=lambda b: -b[2] * b[3])
    except Exception as exc:  # noqa: BLE001
        log.warning("face detection failed: %s", exc)
        return []


def ask_hands(path, ask: Optional[Callable]) -> list:
    if ask is None:
        return []
    try:
        from PIL import Image
        import quality as _q
        im = Image.open(path).convert("RGB")
        W, H = im.size
        view = im.copy()
        view.thumbnail((1024, 1024))
        ans = ask(HANDS_SYSTEM, [{"type": "image_url", "image_url": {"url": _q._jpeg_url(view)}},
                                 {"type": "text", "text": "Where are the hands?"}], 300) or {}
        out = []
        for b in (ans.get("hands") or [])[:4]:
            if not (isinstance(b, (list, tuple)) and len(b) == 4):
                continue
            x1, y1, x2, y2 = (float(v) for v in b)
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            bw, bh = (x2 - x1) * W / 1000, (y2 - y1) * H / 1000
            if min(bw, bh) >= MIN_SIDE and max(bw, bh) <= 0.6 * min(W, H):
                out.append((int(x1 * W / 1000), int(y1 * H / 1000), int(bw), int(bh)))
        return out
    except Exception as exc:  # noqa: BLE001
        log.warning("hand boxes failed: %s", exc)
        return []


def crop_box(box: Sequence[int], W: int, H: int, margin: float) -> tuple:
    """A square around box, margin times its longer side, inside the picture."""
    x, y, w, h = box
    side = int(min(max(w, h) * margin, min(W, H)))
    cx, cy = x + w / 2, y + h / 2
    l = int(min(max(0, cx - side / 2), W - side))
    t = int(min(max(0, cy - side / 2), H - side))
    return l, t, l + side, t + side


def regions(path, ask: Optional[Callable]) -> list:
    from PIL import Image
    W, H = Image.open(path).size
    out = [("face", crop_box(b, W, H, 1.8)) for b in detect_faces(path)]
    out += [("hand", crop_box(b, W, H, 1.6)) for b in ask_hands(path, ask)]
    return out[:MAX_REGIONS]


def soft_ellipse(side: int, feather: float = 0.18):
    """A mask that is white in the middle and fades out toward the crop's edges."""
    import numpy as np
    yy, xx = np.mgrid[0:side, 0:side].astype(np.float32)
    r = np.sqrt(((xx - side / 2) / (side / 2)) ** 2 + ((yy - side / 2) / (side / 2)) ** 2)
    return np.clip((1.0 - r) / feather, 0.0, 1.0)


def refine(path, out_path, regs: Sequence, repaint: Callable) -> int:
    """Repaint each region with repaint(kind, crop_png, mask_png, key) -> repainted png, blend back. Returns the number
    of regions changed. repaint does the ComfyUI step."""
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert("RGB")
    base = np.asarray(im, np.float32).copy()
    done = 0
    work = Path(out_path).parent
    for i, (kind, (l, t, r, b)) in enumerate(regs):
        side = r - l
        crop = im.crop((l, t, r, b)).resize((CROP_SIDE, CROP_SIDE), Image.LANCZOS)
        mask = soft_ellipse(CROP_SIDE)
        cp, mp = work / f"detail{i}_in.png", work / f"detail{i}_mask.png"
        crop.save(cp)
        Image.fromarray((mask * 255).astype(np.uint8)).save(mp)
        try:
            got = repaint(kind, cp, mp, f"detail{i}")
        except Exception as exc:  # noqa: BLE001
            log.warning("detail region %d failed: %s", i, exc)
            continue
        new = np.asarray(Image.open(got).convert("RGB").resize((side, side), Image.LANCZOS), np.float32)
        m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((side, side), Image.BILINEAR),
                       np.float32)[..., None] / 255.0
        base[t:b, l:r] = new * m + base[t:b, l:r] * (1 - m)
        done += 1
        for pth in (cp, mp):
            pth.unlink(missing_ok=True)
    Image.fromarray(np.clip(base + 0.5, 0, 255).astype(np.uint8)).save(out_path)
    return done


PREFER_SYSTEM = """You compare close-ups from two versions of one AI-made picture. Each row is one face or hand, shown
from the LEFT version and the RIGHT version. Look at eyes, teeth, symmetry and likeness on faces, finger count and
shape on hands, and at any seam or change of colour. Say which column is better overall; "same" when you cannot tell.
Answer only with JSON: {"better": "left" | "right" | "same", "why": "<one short sentence>"}"""


def compare_view(before, after, regs: Sequence, tile: int = 384):
    from PIL import Image, ImageDraw
    a, b = Image.open(before).convert("RGB"), Image.open(after).convert("RGB")
    rows = len(regs)
    out = Image.new("RGB", (2 * tile + 36, rows * (tile + 12) + 40), (128, 128, 128))
    d = ImageDraw.Draw(out)
    d.text((12, 10), "LEFT", fill=(255, 255, 0))         # 5.61.2: no before/after words (they lead the judge)
    d.text((tile + 24, 10), "RIGHT", fill=(255, 255, 0))
    for i, (_, box) in enumerate(regs):
        y = 40 + i * (tile + 12)
        out.paste(a.crop(box).resize((tile, tile)), (12, y))
        out.paste(b.crop(box).resize((tile, tile)), (tile + 24, y))
    return out


def prefer_after(before, after, regs: Sequence, ask: Optional[Callable]) -> Optional[bool]:
    """True when the judge prefers the touched-up regions, False when it prefers the original, None when it cannot
    be asked or calls it a tie."""
    if ask is None or not regs:
        return None
    try:
        import quality as _q
        def once(swapped: bool) -> dict:
            l, r = (after, before) if swapped else (before, after)
            return ask(PREFER_SYSTEM, [{"type": "image_url", "image_url": {"url": _q._jpeg_url(compare_view(l, r, regs))}},
                                       {"type": "text", "text": "Which column is better?"}], 300) or {}
        win, _why = _q.both_orders(once, "face/hand touch-up")   # 5.61.2: the touch-up has to win both ways round
        return True if win == "b" else False if win == "a" else None
    except Exception:  # noqa: BLE001
        return None
