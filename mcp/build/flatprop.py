"""Flat props built from their drawings, not generated: gates, walls, doors, fences, signs, posts.

Generative 3D models crumple thin flat parts (a slab 1/20 of the object's size is about 1.5 voxels of the 32^3
structure grid) and invent their sides. A flat prop is mostly its front outline with a thickness, so:
  * the FRONT drawing's outline (with its holes) becomes a polygon, extruded to the thickness the SIDE drawing shows
    (all views share one scale after framing), so the model's outline matches the drawing by construction;
  * the front faces show the FRONT drawing; the back faces show the BACK drawing, straightened first when it is drawn
    in perspective (its four corners are mapped onto the front's rectangle), or the front's colours mirrored when there
    is no usable back; the sides take the drawing's edge colours (the drawing is grown outward before sampling).
Output: one textured GLB (glTF Y-up, front +Z, height 1 unit), a few thousand triangles."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

log = logging.getLogger("media-mcp.flatprop")
TEX = 1024


def _load(path) -> tuple:
    from texproject import _drawing_mask
    a = np.asarray(Image.open(path).convert("RGB").resize((TEX, TEX), Image.LANCZOS))
    return a, _drawing_mask(a)


def _bbox(m):
    ys, xs = np.nonzero(m)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _grow(img: np.ndarray, mask: np.ndarray, px: int = 24) -> np.ndarray:
    """The drawing's colours carried outward past its outline, so edge samples never hit the background."""
    import cv2
    out = img.copy()
    m = mask.astype(np.uint8)
    for _ in range(px // 3):
        grown = cv2.dilate(out, np.ones((3, 3), np.uint8))
        ring = (cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0) & (m == 0)
        # average of the known neighbours only
        acc = cv2.blur((out * m[..., None]).astype(np.float32), (3, 3))
        cnt = cv2.blur(m.astype(np.float32), (3, 3))[..., None]
        fill = np.where(cnt > 0, acc / np.maximum(cnt, 1e-6), grown).astype(np.uint8)
        out[ring] = fill[ring]
        m = (m | ring).astype(np.uint8)
    return out


def _polygons(mask: np.ndarray, eps_frac: float = 0.003):
    """Shapely polygons (outer outlines with their holes) from a mask, in pixel coordinates."""
    import cv2
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    cs, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    diag = float(np.hypot(*mask.shape))
    polys = []
    hier = hier[0]
    for i, c in enumerate(cs):
        if hier[i][3] != -1:                    # a hole: added to its parent below
            continue
        outer = cv2.approxPolyDP(c, eps_frac * diag, True).reshape(-1, 2)
        if len(outer) < 3:
            continue
        holes = []
        j = hier[i][2]
        while j != -1:
            h = cv2.approxPolyDP(cs[j], eps_frac * diag, True).reshape(-1, 2)
            if len(h) >= 3 and cv2.contourArea(h.astype(np.float32)) > mask.size * 0.0004:
                holes.append(h)
            j = hier[j][0]
        p = Polygon(outer, holes).buffer(0)
        if p.area > mask.size * 0.002:
            polys.append(p)
    u = unary_union(polys) if polys else None
    if u is None:
        return []
    return [g for g in getattr(u, "geoms", [u]) if g.area > 0]


def _straighten_back(back: np.ndarray, bmask: np.ndarray, front_box, box_only: bool = False) -> tuple:
    """The back drawing warped onto the front's rectangle (mirrored, as seen from the front): its outline's four
    corners go to the front box's corners, which also straightens a perspective drawing. box_only: map the outline's
    bounding box instead (an object that isn't a slab, like a pot on its stand, has no four corners). Returns (image,
    how)."""
    import cv2
    x0, y0, x1, y1 = front_box
    quad = None
    if not box_only:
        hull = cv2.convexHull(np.argwhere(bmask)[:, ::-1].astype(np.float32))
        peri = cv2.arcLength(hull, True)
        for f in (0.02, 0.03, 0.05, 0.08):
            q = cv2.approxPolyDP(hull, f * peri, True)
            if len(q) == 4:
                quad = q.reshape(4, 2).astype(np.float32)
                break
    if quad is None:
        bx0, by0, bx1, by1 = _bbox(bmask)
        quad = np.float32([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]])
        how = "scaled"
    else:
        how = "straightened"
    s = quad.sum(1)
    d = np.diff(quad, axis=1).reshape(-1)
    tl, br, tr, bl = quad[np.argmin(s)], quad[np.argmax(s)], quad[np.argmin(d)], quad[np.argmax(d)]
    # seen from the front, the back drawing's left edge is the front's right edge: mirror while mapping
    dst = np.float32([[x1, y0], [x0, y0], [x0, y1], [x1, y1]])
    H = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), dst)
    warped = cv2.warpPerspective(back, H, (TEX, TEX), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return warped, how


def _runs(flags: np.ndarray) -> list:
    """[(start, end)] of the True runs in a 1-D array (end exclusive)."""
    d = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def _cut_ground_bridges(m: np.ndarray, box) -> tuple:
    """Cuts the thin strips along the ground that join separate things (round 4: the mirror's two planters were
    joined to its frame by a drawn shadow, so the whole picture became one slab). A bridge is a run of columns whose
    drawing lies only in the bottom 8 % of the height, with drawing above it on both sides. Returns (mask, cuts)."""
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    band_top = y1 - max(2, int(0.08 * h))
    has = m[y0:y1, x0:x1].any(0)
    above = m[y0:band_top, x0:x1].any(0)
    bridge = has & ~above
    out, cuts = m.copy(), 0
    for a, b in _runs(bridge):
        if b - a >= max(3, int(0.012 * w)) and above[:a].any() and above[b:].any():
            out[:, x0 + a:x0 + b] = False
            cuts += 1
    return out, cuts


def _parts(mask: np.ndarray, box) -> tuple:
    """The separate things in the front drawing: [(part mask, box)], largest first, and how many drawn ground
    strips (a shadow line under the object) were left out."""
    import cv2
    cut, _n = _cut_ground_bridges(mask, box)
    k, lab, st, _ = cv2.connectedComponentsWithStats(cut.astype(np.uint8), 8)
    h = box[3] - box[1]
    out, strips = [], 0
    for i in range(1, k):
        x, y, bw, bh, area = (int(v) for v in st[i])
        if area < mask.size * 0.002:
            continue
        if bh < 0.04 * h and y + bh >= box[3] - 0.1 * h:     # a thin strip along the ground: a drawn shadow
            strips += 1
            continue
        out.append((lab == i, (x, y, x + bw, y + bh)))
    out.sort(key=lambda pb: -int(pb[0].sum()))
    return out, strips


def _side_band(sm: np.ndarray, sbox, behind_right: bool) -> dict:
    """What the side drawing says about the main part's thickness. Per row, the longest run of drawing; in the upper
    70 % of the height (above any stand or base) the runs' median edges give the band the part itself occupies.
    Drawing behind that band in the lower rows is a stand (the mirror's A-frame strut). -> {band, depth_px, p85,
    stand mask or None}"""
    x0, y0, x1, y1 = sbox
    h = y1 - y0
    rows = []
    for y in range(y0, y0 + int(0.7 * h)):
        rs = _runs(sm[y, x0:x1])
        if rs:
            a, b = max(rs, key=lambda r: r[1] - r[0])
            rows.append((x0 + a, x0 + b))
    widths = sm.sum(axis=1)
    widths = widths[widths > 0]
    p85 = float(np.percentile(widths, 85)) if len(widths) else 0.0
    if not rows:
        return {"band": (x0, x1), "depth_px": p85, "p85": p85, "stand": None}
    ba = int(np.median([r[0] for r in rows]))
    bb = int(np.median([r[1] for r in rows]))
    gap = max(2, int(0.01 * sm.shape[1]))
    behind = np.zeros_like(sm)
    if behind_right:
        behind[:, bb + gap:] = sm[:, bb + gap:]
    else:
        behind[:, :max(0, ba - gap)] = sm[:, :max(0, ba - gap)]
    # a real stand reaches well behind the part (more than its own thickness) and has some size; a post whose base
    # is a little wider than its shaft isn't one
    reach = 0
    if behind.any():
        xs = np.nonzero(behind.any(0))[0]
        reach = (xs.max() - bb) if behind_right else (ba - xs.min())
    stand = behind if behind.sum() > 0.06 * sm.sum() and reach > 1.2 * max(1, bb - ba) else None
    return {"band": (ba, bb), "depth_px": float(bb - ba), "p85": p85, "stand": stand}


POST_DEPTH_SHARE = 0.45      # the part between two posts (gate doors, a wall panel) is this share of the posts' depth


def _posts(img: np.ndarray, pm: np.ndarray, pb) -> list:
    """Posts at the ends of a flat prop (a gate's stone posts, a fence's end posts): [(x0, x1)] column ranges. A post
    is bounded on its inner side by a long straight vertical edge (over 55 % of the part's height) within the outer
    30 % of the width, and stands at least as tall as the part between the posts (a mirror's frame, lower at its
    sides than its arch, has none)."""
    import cv2
    x0, y0, x1, y1 = pb
    w, h = x1 - x0, y1 - y0
    if w < 40 or h < 40 or w < 0.6 * h:
        return []
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    inside = pm[y0:y1, x0:x1]
    thr = float(np.percentile(gx[pm], 85)) if pm.any() else 0.0
    edge = (gx[y0:y1, x0:x1] > thr) & inside
    # a column's straightness: the share of the part's rows with an edge on it or a pixel beside it
    near = edge | np.roll(edge, 1, axis=1) | np.roll(edge, -1, axis=1)
    straight = near.sum(0) / float(h)
    tops = np.array([np.argmax(inside[:, j]) if inside[:, j].any() else h for j in range(w)])
    mid_top = float(np.median(tops[int(0.4 * w):int(0.6 * w)]))
    out = []
    for side in ("left", "right"):
        lo, hi = (int(0.04 * w), int(0.3 * w)) if side == "left" else (int(0.7 * w), int(0.96 * w))
        if hi <= lo:
            continue
        j = lo + int(np.argmax(straight[lo:hi]))
        if straight[j] < 0.55:
            continue
        outer = tops[:j] if side == "left" else tops[j:]
        if not len(outer) or float(np.min(outer)) > mid_top + 0.01 * h:     # lower than the middle: not a post
            continue
        out.append((x0, x0 + j) if side == "left" else (x0 + j, x1))
    return out


def _fold(px: np.ndarray, f: np.ndarray, start: float, band: float, sign) -> np.ndarray:
    """A face that runs back from the drawing's outline (a top, a hidden side) shows the drawing's own detail just
    inside that edge, folded over: `start` pixels in, then up to `band` more across the face's depth (f 0-1) - not one
    pixel row stretched into stripes (round 5: the gate's top and bottom)."""
    return px + sign * (start + f * band)


def build_flat(front: Path, side: Optional[Path], back: Optional[Path], out_glb: Path,
               depth_frac: Optional[float] = None, back_mode: str = "auto", side_view: Optional[str] = None,
               stand: bool = True) -> dict:
    """Write the extruded, textured prop to out_glb. back_mode: auto (straightened BACK drawing when there is one,
    else the front mirrored), front (front colours mirrored), none (plain colour from the front's edge).

    Separate things in the front drawing (a mirror and the planters beside it) are built as separate parts: the
    largest gets the thickness the side drawing shows, each smaller compact part becomes a box as deep as it is wide,
    its sides and back showing its own front colours. A stand the side drawing shows behind the main part (an
    A-frame strut) is built as a narrow strut. side_view: "left" or "right" (read from the side file's name, e.g.
    x_right.png, when not given): which way the side drawing faces."""
    import trimesh
    from shapely.geometry import Polygon
    notes = []
    fa, fm = _load(front)
    if fm.sum() < fm.size * 0.002:
        raise ValueError("the front drawing has nothing on a plain background to extrude")
    fb = _bbox(fm)
    fh = fb[3] - fb[1]
    parts, strips = _parts(fm, fb)
    if not parts:
        raise ValueError("the front drawing's outline couldn't be traced")
    fb = (min(b[0] for _, b in parts), min(b[1] for _, b in parts), max(b[2] for _, b in parts),
          max(b[3] for _, b in parts))                # without the strips left out
    fh = fb[3] - fb[1]
    if strips:
        notes.append(f"{strips} thin strip(s) along the ground (a drawn shadow) left out")
    main_m, mb = parts[0]
    mw, mh = mb[2] - mb[0], mb[3] - mb[1]
    scale = 1.0 / fh
    cx, cy = (fb[0] + fb[2]) / 2.0, fb[3]           # centred on x, standing on y = 0
    if side_view is None and side:
        side_view = "right" if Path(side).stem.lower().endswith("right") else "left"
    behind_right = (side_view or "left") != "right"   # a left view has the front on its left, the back to its right
    # thickness of the main part from the side drawing (same scale as the front after framing)
    side_img = side_box = band = stand_m = None
    depth_px = None
    if side and Path(side).is_file():
        _sa, _sm = _load(side)
        if _sm.sum() > _sm.size * 0.002:
            side_img, side_box = _grow(_sa, _sm), _bbox(_sm)
            sb = _side_band(_sm, side_box, behind_right)
            if depth_frac:
                if sb["stand"] is not None:
                    band, stand_m = sb["band"], sb["stand"]
            elif sb["stand"] is not None:
                # a stand behind it: the thickness is the band above it, not the widest rows (round 4: the mirror's
                # strut made it a 0.21-thick slab)
                depth_px, band, stand_m = sb["depth_px"], sb["band"], sb["stand"]
                notes.append(f"thickness from the side drawing (the part above its stand): {depth_px / fh:.2f} of the "
                             "height")
            elif sb["p85"]:
                depth_px = sb["p85"]
                notes.append(f"thickness from the side drawing: {depth_px / fh:.2f} of the height")
    if depth_frac:
        depth_px = float(depth_frac) * mw
        notes.append(f"thickness {depth_frac:.2f} of the width, as asked")
    if not depth_px:
        depth_px = 0.12 * mw
        notes.append("no side drawing: thickness guessed as 0.12 of the width")
    depth = depth_px * scale
    # posts at the main part's ends get the full thickness the side drawing shows; what is between them (doors, a
    # panel) less (round 5: the gate was one 0.31-deep slab, posts and doors sharing one face)
    posts = _posts(fa, main_m, mb) if len(parts) and not depth_frac else []
    from shapely.geometry import box as _sbox
    meshes, part_of, spans = [], [], []
    built = []
    for k, (pm, pb) in enumerate(parts):
        pw, ph = pb[2] - pb[0], pb[3] - pb[1]
        compact = k > 0 and ph < 0.8 * mh and 0.4 <= pw / max(1, ph) <= 2.5
        d = (pw * scale) if compact else depth
        polys = _polygons(pm)
        for p in polys:
            pieces = [(p, d)]
            if k == 0 and posts:
                inner_d = max(0.04, POST_DEPTH_SHARE * d)
                pieces = [(p.intersection(_sbox(a, -1e5, b, 1e5)), d) for a, b in posts]
                cut = p
                for a, b in posts:
                    cut = cut.difference(_sbox(a, -1e5, b, 1e5))
                pieces.append((cut, inner_d))
            for g, dd in pieces:
                for q in getattr(g, "geoms", [g]):
                    if q.is_empty or q.geom_type != "Polygon" or q.area < 4:
                        continue
                    ext = [((x - cx) * scale, (cy - y) * scale) for x, y in np.asarray(q.exterior.coords)]
                    holes = [[((x - cx) * scale, (cy - y) * scale) for x, y in np.asarray(h.coords)]
                             for h in q.interiors]
                    try:
                        m = trimesh.creation.extrude_polygon(Polygon(ext, holes).buffer(0), height=dd)
                    except Exception:  # noqa: BLE001
                        continue
                    m.apply_translation([0, 0, -dd / 2])
                    meshes.append(m)
                    part_of.append(np.full(len(m.faces), k))
                    spans.append(np.full((len(m.faces), 2), (-dd / 2, dd / 2)))
        built.append(("box" if compact else "slab", d))
    if posts:
        notes.append(f"{len(posts)} post(s) at the ends get the full thickness ({depth:.2f} of the height); the part "
                     f"between them is {max(0.04, POST_DEPTH_SHARE * depth):.2f} deep")
    n_parts = len(meshes)
    # the stand: its side outline extruded as a narrow strut, centred
    strut_w = 0.0
    if stand and stand_m is not None and side_img is not None:
        strut_w = max(0.03, 0.08 * mw * scale)
        ba, bb = band
        for p in _polygons(stand_m, 0.004):
            def zy(x, y):
                z = (depth / 2 - (x - ba) * scale) if behind_right else (depth / 2 - (bb - x) * scale)
                return (-z, (side_box[3] - y) * scale)
            ext = [zy(x, y) for x, y in np.asarray(p.exterior.coords)]
            try:
                m = trimesh.creation.extrude_polygon(Polygon(ext).buffer(0), height=strut_w)
            except Exception:  # noqa: BLE001
                continue
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            m.apply_translation([-strut_w / 2, 0, 0])
            meshes.append(m)
            part_of.append(np.full(len(m.faces), -1))
            spans.append(np.full((len(m.faces), 2), (-depth / 2, depth / 2)))
    mesh = trimesh.util.concatenate(meshes)
    face_part = np.concatenate(part_of)
    face_span = np.concatenate(spans)
    solid = mesh.copy()
    solid.merge_vertices()
    watertight = bool(solid.is_watertight)
    mesh.unmerge_vertices()                         # each face gets its own vertices, so its own UVs
    # texture atlas: front | back (as seen from the front) | side
    front_tex = _grow(fa, fm)
    back_how = "front"
    back_img = front_tex
    if back_mode == "auto" and back and Path(back).is_file():
        ba_, bm_ = _load(back)
        if bm_.sum() > bm_.size * 0.002:
            back_img, how = _straighten_back(_grow(ba_, bm_), bm_, mb if len(parts) > 1 else fb)
            back_how = f"back drawing ({how} onto the front's outline)"
    elif back_mode == "none":
        edge = front_tex[fm].reshape(-1, 3).mean(axis=0)
        back_img = np.full_like(front_tex, edge.astype(np.uint8))
        back_how = "plain"
    if back_how == "front":
        notes.append("the back shows the front's colours (no usable back drawing)")
    elif back_how != "plain":
        notes.append(f"the back faces show the {back_how}" + (" (the main part; the smaller parts show their own "
                                                             "front colours all round)" if len(parts) > 1 else ""))
    panels = [front_tex, back_img] + ([side_img] if side_img is not None else [])
    k = len(panels)
    atlas = np.concatenate(panels, axis=1)
    v = mesh.vertices
    fn = mesh.face_normals
    fov = np.repeat(np.arange(len(mesh.faces)), 3)
    part_v = face_part[fov]
    nx, ny, nz = fn[fov, 0], fn[fov, 1], fn[fov, 2]
    px = v[:, 0] / scale + cx
    py = cy - v[:, 1] / scale
    # tops and bottoms take the drawing's detail just inside the outline, folded back over their depth (not the dark
    # outline itself, round 4; not one row stretched into stripes, round 5)
    z0v, z1v = face_span[fov, 0], face_span[fov, 1]
    f_depth = np.clip((z1v - v[:, 2]) / np.maximum(z1v - z0v, 1e-6), 0, 1)       # 0 at the front, 1 at the back
    fold_band = np.clip((z1v - z0v) / scale, 0.02 * fh, 0.12 * fh)
    py_cap = np.where(ny > 0.5, _fold(py, f_depth, 0.02 * fh, fold_band, 1.0),
                      np.where(ny < -0.5, _fold(py, f_depth, 0.02 * fh, fold_band, -1.0), py))
    uv = np.stack([px / TEX / k, 1.0 - py_cap / TEX], axis=1)
    # sides that the side drawing doesn't cover (the doors' ends inside the posts, the parts' own sides): folded too
    side_f = (np.abs(nx) > 0.5)
    uv[side_f, 0] = _fold(px, f_depth, 0.01 * fh, fold_band, np.where(nx > 0, -1.0, 1.0))[side_f] / TEX / k
    back_faces = (nz < -0.5) & (part_v == 0)
    uv[back_faces, 0] = (1 + px[back_faces] / TEX) / k          # the back image is already mirrored into place
    # the smaller parts' sides: their own front colours carried round (a planter's side looks like its front)
    for j, (pm, pb) in enumerate(parts):
        if j == 0 or built[j][0] != "box":
            continue
        sel = (part_v == j) & (np.abs(nx) > 0.5)
        d = built[j][1]
        f = np.clip((d / 2 - v[:, 2]) / max(d, 1e-6), 0, 1)
        spx = np.where(nx > 0, pb[2] - f * (pb[2] - pb[0]), pb[0] + f * (pb[2] - pb[0]))
        uv[sel, 0] = spx[sel] / TEX / k
    if side_img is not None:
        sx0, sy0, sx1, sy1 = side_box
        lo, hi = band if band else (sx0, sx1)
        sel = (part_v == 0) & (np.abs(nx) > 0.5)
        # depth runs across the side drawing: a left view has the front on its left, a right view on its right
        # (a part thinner than the whole, the doors between posts, takes the middle of the band)
        f = np.clip((depth / 2 - v[:, 2]) / depth, 0, 1)
        if posts:                                          # only the full-thickness pieces (the posts)
            sel = sel & (np.abs(face_span[fov, 1] - depth / 2) < 1e-6)
        spx = (lo + f * (hi - lo)) if behind_right else (hi - f * (hi - lo))
        spy = sy1 - v[:, 1] / scale                       # same scale as the front, standing on the same ground
        uv[sel, 0] = (2 + spx[sel] / TEX) / k
        uv[sel, 1] = 1.0 - spy[sel] / TEX
        notes.append("the side faces show the side drawing")
        st = part_v == -1
        if st.any():                                       # the strut: the side drawing all over
            z = v[:, 2]
            sx = (lo + (depth / 2 - z) / scale) if behind_right else (hi - (depth / 2 - z) / scale)
            uv[st, 0] = (2 + sx[st] / TEX) / k
            uv[st, 1] = 1.0 - spy[st] / TEX
    uv = np.clip(uv, 0.0005, 0.9995)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(atlas), metallicFactor=0.0,
                                              roughnessFactor=0.85)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    out_glb = Path(out_glb)
    mesh.export(out_glb)
    tris = len(mesh.faces)
    boxes = sum(1 for b in built if b[0] == "box")
    head = (f"built from the drawing, not generated: the front outline extruded to {depth:.2f} of its height"
            if len(parts) == 1 else
            f"built from the drawing, not generated: {len(parts)} separate parts, the main one extruded to "
            f"{depth:.2f} of its height" + (f" and {boxes} smaller part(s) made boxes as deep as they are wide"
                                             if boxes else ""))
    notes.insert(0, head + (", plus the stand from the side drawing as a strut" if n_parts < len(meshes) else "")
                 + f", {tris:,} triangles")
    return {"notes": notes, "triangles": tris, "depth": depth, "parts": len(parts), "watertight": watertight,
            "strut": len(meshes) - n_parts}
