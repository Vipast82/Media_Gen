"""Parts route assembly (v5.40): attachment points on a clean body mesh, and the body plus its props in one GLB.

The parts route builds a character's body as one clean mesh (no props) and every rigid prop (hat, crown, sack,
briefcase, canteen, bedroll, bombs, pouch ...) as its own small GLB from its own picture (front of the prop facing +Z,
upright, +Y up). This module puts them together:

  attach_points(body_glb, plan)  named points on the body, found geometrically: height slices of a voxel solid of the
                                 body, extremes, and ray casts from outside toward the body's axis. Each point is
                                 {"pos", "normal" (outward), "size" (the body's local width there, across the normal),
                                 "up" (world up laid into the surface; for a point facing up, the character's front)}.
                                 Points that could not be found are listed under "_failed"; "_info" holds the
                                 measurements they came from (ground, height, axis, neck/waist/crotch heights ...).
  assemble(body_glb, parts, out_glb, plan)
                                 one GLB: the body (node "Body") and every prop as its own named node and mesh, each
                                 keeping its own materials and textures. The prop's placement is the node transform
                                 (uniform scale, a turn, a move), the prop's buffers are copied unchanged. Each prop
                                 is measured against the body after placing (gap = how far it floats, overlap = how
                                 deep it goes in, swallowed = share of its volume inside the body) and moved until it
                                 touches without sinking in.

Conventions (as the rest of the build code): glTF Y-up, the character's front faces +Z, its left is +X, the ground is
the model's lowest point. A quadruped's head is its +Z end.

Placement by kind:
  hat     (head_top): scaled so its bottom opening (the crown's base above a brim, or its bottom) is HAT_FIT x the
          head's width at the seat height (rel_height wins when the two scales differ by less than REL_AGREE), seated
          HAT_SINK of the head's height below the head's top; never lower than the eyes (face_front height) allow,
          never floating, never more than SWALLOW_MAX inside.
  held    (hand_left / hand_right): scaled to rel_height (default HELD_REL) of the body's height; the prop's top
          centre (its handle) at the hand point, hanging down; shrunk (then lifted) when it would reach below the
          ground; moved outward when it cuts deep into a leg or the body.
  worn_side (waist_* / flank_*): scaled to rel_height (default WORN_REL); turned so its front faces out along the
          point's normal; pushed against the surface along the normal until it overlaps OVERLAP_SHARE of its depth.
  back    (back_upper / back_top): on a biped's back its front faces backward; on a quadruped's back a long prop
          (much wider than tall, a bedroll) stays upright across the body (long axis along X), any other lies down
          with its front up and its top toward the head; pushed onto the surface like worn_side.
  other   as worn_side.

numpy + scipy + trimesh only."""
from __future__ import annotations

import base64
import copy
import json
import math
import re
import struct
from pathlib import Path
from typing import Optional

import numpy as np

PLANS = ("biped", "quadruped", "bird")
POINTS = ("head_top", "face_front", "neck_front", "chest_front", "back_upper", "back_top", "waist_front",
          "waist_back", "waist_left", "waist_right", "hand_left", "hand_right", "flank_left", "flank_right")
# a long prop lying across a round back (the Turtle's bedroll on its domed shell) touched only the top of the dome and
# looked like it floated from the front: it sinks this share of its thickness into the back, as if strapped down
BACK_SINK = 0.3
KINDS = ("hat", "held", "worn_side", "back", "face", "other")
FACE_WIDTH = 1.1    # eyewear built as a prop spans this share of the face width at the eyes (Capo's 5.40.2 sunglasses
                    # were scaled from their drawn box and came out chest-wide)

GRID_N = 150            # voxels along the body's longest side (the solid that slices and inside tests use)
OPEN_SHARE = 0.02       # thin sheets (a cape, feathers) thinner than about twice this share of the height are opened
                        # away before the torso and the arms are measured (birds keep them: their wings are the arms)
SURF_SAMPLES = 250000   # body surface samples for the signed distance (closest point + its face's normal)
NECK_RISE = 1.15        # the neck: the cross-section grows again by this factor below it ...
NECK_DIP = 0.9          # ... after shrinking to this share of the head's largest cross-section,
NECK_JUMP = 1.5         # ... or grows this much within 3 % of the height (no dip)
EYE_AT = 0.45           # bipeds: the eyes are this share of the head's height (neck to top) above the neck
WAIST_AT = 0.3          # bipeds: the waist (belt) is this share of the crotch-to-neck height above the crotch
CHEST_AT = 0.3          # the chest point is this share of the neck-to-waist height below the neck
BACK_AT = 0.25          # ... the upper back point this share
HAND_LEN = 0.07         # a hand is the arm's last this-share-of-the-height (its grip point is that blob's centre)
FLANK_AT = 0.6          # quadrupeds: the flank points are at this share of the torso's height
HAT_FIT = 1.05          # a hat's opening is this many times the head's width where it sits
HAT_SINK = 0.25         # ... and it sits this share of the head's height below the head's top
EYE_CLEAR = 0.12        # ... its front edge at least this share of the head's height above the eye line
REL_AGREE = 0.3         # rel_height wins over the head fit when they disagree by less than this
HELD_REL = 0.3          # default heights (share of the body's height) by kind
WORN_REL = 0.15
BACK_REL = 0.3
LONG_WIDTH = 0.75        # a long prop on the back without rel_height spans this share of the body's width there
LONG_RATIO = 1.6        # a prop this many times wider than tall (and deep) is long (a bedroll)
OVERLAP_SHARE = 0.02    # a worn or back prop goes this share of its depth into the surface (touching, not floating)
SWALLOW_MAX = 0.4       # at most this share of a prop's volume inside the body
SWALLOW_GOAL = 0.3      # ... a prop over the limit is moved out until it is at this share
HELD_CUT = 0.2          # a held prop with more than this share inside the body (a leg, the hip) is moved outward
GROUND_SHRINK = 0.6     # a held prop is shrunk at most to this share of its size to clear the ground, then lifted
GAP_OK = 0.004          # a gap up to this share of the body's height counts as touching
WIDTH_SLACK = 1.25      # 5.45.8: a prop sized by its drawn height is at most this times as wide as its drawn box
WORN_MAX = 0.35         # ... and a worn prop (hip, flank, chest) spans at most this share of the body's height
FACE_DEPTH = 0.9        # eyewear / masks reach back at most this share of the head's depth (Capo's side arms)

BONES = {
    "biped": {"head_top": "Head", "face_front": "Head", "neck_front": "UpperTorso", "chest_front": "UpperTorso",
              "back_upper": "UpperTorso", "back_top": "UpperTorso", "waist_front": "LowerTorso",
              "waist_back": "LowerTorso", "waist_left": "LowerTorso", "waist_right": "LowerTorso",
              "hand_left": "LeftHand", "hand_right": "RightHand", "flank_left": "LowerTorso",
              "flank_right": "LowerTorso"},
    "quadruped": {"head_top": "Head", "face_front": "Head", "neck_front": "Head", "chest_front": "Spine",
                  "back_upper": "Spine", "back_top": "Spine", "waist_front": "Hips", "waist_back": "Hips",
                  "waist_left": "Hips", "waist_right": "Hips", "flank_left": "Spine", "flank_right": "Spine"},
}
BONES["bird"] = dict(BONES["biped"])


# ================================================================== small helpers

def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _affine(R: np.ndarray, s: float, t) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = R * s
    M[:3, 3] = t
    return M


def _apply(M: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ M[:3, :3].T + M[:3, 3]


def _r(v, n: int = 4):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [round(float(x), n) for x in v]
    return round(float(v), n)


def _load_mesh(path):
    """All triangles of a GLB in its world frame (node transforms applied), as one trimesh."""
    import trimesh
    sc = trimesh.load(str(path), force="scene", process=False)
    geoms = []
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        g = sc.geometry[gname]
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        g = trimesh.Trimesh(vertices=np.asarray(g.vertices), faces=np.asarray(g.faces), process=False)
        g.apply_transform(T)
        geoms.append(g)
    if not geoms:
        raise ValueError(f"{Path(path).name}: no triangles")
    m = trimesh.util.concatenate(geoms) if len(geoms) > 1 else geoms[0]
    m.merge_vertices()
    return m


def _voxel_solid(mesh, pitch: float, pad: int = 3):
    """Filled occupancy grid of a closed-ish surface: (grid, origin of voxel 0's corner)."""
    import trimesh
    from scipy import ndimage
    lo = mesh.bounds[0] - pad * pitch
    shape = np.ceil((mesh.bounds[1] - lo) / pitch).astype(int) + pad + 1
    n = int(np.clip(mesh.area / pitch ** 2 * 10, 2e4, 3e6))
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=1)
    pts = np.vstack([pts, mesh.vertices])
    idx = np.clip(np.floor((pts - lo) / pitch).astype(int), 0, shape - 1)
    g = np.zeros(tuple(shape), bool)
    g[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    g = ndimage.binary_closing(g, structure=np.ones((3, 3, 3), bool), iterations=1) | g
    g = ndimage.binary_fill_holes(g)
    return g, lo


# ================================================================== the body

class _NumpyCaster:
    """Ray casting without rtree or embree: Moller-Trumbore against every triangle at once (a few hundred rays on a
    20k-triangle body: well under a second)."""

    def __init__(self, m):
        tri = np.asarray(m.triangles, float)
        self.v0 = tri[:, 0]
        self.e1 = tri[:, 1] - tri[:, 0]
        self.e2 = tri[:, 2] - tri[:, 0]

    def intersects_location(self, origins, directions, multiple_hits=True):
        locs, rays, tris = [], [], []
        for r, (o, d) in enumerate(zip(np.asarray(origins, float), np.asarray(directions, float))):
            p = np.cross(d, self.e2)
            det = np.einsum("ij,ij->i", self.e1, p)
            ok = np.abs(det) > 1e-12
            inv = np.zeros_like(det)
            inv[ok] = 1.0 / det[ok]
            t0 = o - self.v0
            u = np.einsum("ij,ij->i", t0, p) * inv
            q = np.cross(t0, self.e1)
            v = (q @ d) * inv
            t = np.einsum("ij,ij->i", self.e2, q) * inv
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
            idx = np.nonzero(hit)[0]
            if not multiple_hits and len(idx):
                idx = idx[[int(np.argmin(t[idx]))]]
            for i in idx:
                locs.append(o + t[i] * d)
                rays.append(r)
                tris.append(i)
        return (np.array(locs).reshape(-1, 3), np.array(rays, int), np.array(tris, int))


class Body:
    """The body mesh with its voxel solid, surface samples (signed distance) and ray caster."""

    def __init__(self, glb, plan: str):
        from scipy.spatial import cKDTree
        import trimesh
        from scipy import ndimage
        if plan not in PLANS:
            raise ValueError(f"plan must be one of {PLANS}")
        self.plan = plan
        self.mesh = _load_mesh(glb)
        m = self.mesh
        self.lo, self.hi = m.bounds[0].copy(), m.bounds[1].copy()
        self.ext = self.hi - self.lo
        self.y0 = float(self.lo[1])
        self.H = float(self.ext[1])
        self.size = float(self.ext.max())
        self.pitch = self.size / GRID_N
        self.S, self.glo = _voxel_solid(m, self.pitch)
        r = max(2, int(round(OPEN_SHARE * self.H / self.pitch)))
        if True:
            g = np.arange(-r, r + 1)
            ball = (g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2) <= r * r + 0.5
            self.So = ndimage.binary_opening(self.S, structure=ball)
            if self.So.sum() < 0.5 * self.S.sum():
                self.So = self.S
        self.shape = np.array(self.S.shape)
        # signed distance: closest surface sample, sign by its face's normal near the surface, by the solid further out
        pts, fi = trimesh.sample.sample_surface(m, SURF_SAMPLES, seed=2)
        fn = m.face_normals[fi]
        c = m.vertices.mean(axis=0)
        outward = float(np.sum(np.einsum("ij,ij->i", m.triangles_center - c, m.face_normals) * m.area_faces))
        self.flip = -1.0 if outward < 0 else 1.0
        self.sp, self.sn = pts, fn * self.flip
        self.kd = cKDTree(pts)
        self._edt = None
        self.fkd = cKDTree(m.triangles_center)
        try:
            self.caster = trimesh.ray.ray_pyembree.RayMeshIntersector(m)
        except Exception:  # noqa: BLE001
            self.caster = _NumpyCaster(m)       # trimesh's own needs rtree (not in the server image) or embree

    # --- grid coordinates
    def idx(self, p) -> np.ndarray:
        return np.floor((np.asarray(p, float) - self.glo) / self.pitch).astype(int)

    def ctr(self, i, axis: int) -> np.ndarray:
        return self.glo[axis] + (np.asarray(i, float) + 0.5) * self.pitch

    def jy(self, y: float) -> int:
        return int(np.clip(np.floor((y - self.glo[1]) / self.pitch), 0, self.shape[1] - 1))

    def inside(self, P: np.ndarray) -> np.ndarray:
        ii = self.idx(P)
        ok = np.all((ii >= 0) & (ii < self.shape), axis=1)
        out = np.zeros(len(P), bool)
        out[ok] = self.S[ii[ok, 0], ii[ok, 1], ii[ok, 2]]
        return out

    def sdf(self, P: np.ndarray) -> np.ndarray:
        """Signed distance to the body's surface (negative inside): exact to the surface samples near the surface
        (sign by the closest sample's face normal), from the solid's distance transform further away."""
        from scipy import ndimage
        P = np.asarray(P, float).reshape(-1, 3)
        if self._edt is None:
            self._edt = (ndimage.distance_transform_edt(~self.S) - ndimage.distance_transform_edt(self.S)) * self.pitch
        lim = 3.0 * self.pitch
        d, k = self.kd.query(P, distance_upper_bound=lim, workers=-1)
        near = np.isfinite(d)
        out = np.empty(len(P))
        if near.any():
            kk = k[near]
            dots = np.einsum("ij,ij->i", P[near] - self.sp[kk], self.sn[kk])
            out[near] = np.where(dots < 0, -1.0, 1.0) * d[near]
        far = ~near
        if far.any():
            ii = self.idx(P[far])
            cl = np.clip(ii, 0, self.shape - 1)
            v = self._edt[cl[:, 0], cl[:, 1], cl[:, 2]]
            beyond = np.linalg.norm((ii - cl) * self.pitch, axis=1)
            out[far] = np.where(v < 0, np.minimum(v, -lim), np.maximum(v, lim)) + beyond
        return out

    # --- rays
    def hits(self, origin, direction):
        o = np.asarray(origin, float)[None]
        d = _unit(direction)[None]
        try:
            loc, ri, tri = self.caster.intersects_location(o, d, multiple_hits=True)
        except Exception:  # noqa: BLE001
            return []
        if len(loc) == 0:
            return []
        t = (loc - o) @ d[0]
        order = np.argsort(t)
        return [(loc[i], self.mesh.face_normals[tri[i]] * self.flip, float(t[i])) for i in order if t[i] > 0]

    def ray(self, origin, direction, accept=None, max_t=None, entering: bool = False):
        d = _unit(direction)
        for p, n, t in self.hits(origin, d):
            if max_t is not None and t > max_t:
                break
            if entering and float(n @ d) >= 0:
                continue
            if accept is None or accept(p):
                return p
        return None

    def normal_at(self, p, expect, radius: Optional[float] = None) -> np.ndarray:
        """Area-weighted mean face normal round p (oriented with `expect`)."""
        r = radius or 3 * self.pitch
        ids = self.fkd.query_ball_point(p, r)
        if not ids:
            ids = [int(self.fkd.query(p)[1])]
        ids = np.asarray(ids)
        n = (self.mesh.face_normals[ids] * self.flip * self.mesh.area_faces[ids, None]).sum(axis=0)
        n = _unit(n)
        e = _unit(expect)
        if float(n @ e) < 0:
            n = -n
        if float(n @ e) < 0.3:                       # a crease or noise: lean on the expected direction
            n = _unit(n + e)
        return n

    # --- slices of the solid
    def row(self, y: float, opened: bool = True, zmin: Optional[float] = None) -> np.ndarray:
        G = self.So if opened else self.S
        sl = G[:, self.jy(y), :]
        if zmin is not None:                         # a quadruped's head: the slice ahead of the neck only
            sl = sl.copy()
            sl[:, : int(np.clip(np.ceil((zmin - self.glo[2]) / self.pitch), 0, sl.shape[1]))] = False
        return sl

    def central(self, sl: np.ndarray, xc: float, zc: Optional[float] = None):
        """The 2D component of a slice (x, z) that holds the body's axis column (the largest one crossing it); None."""
        from scipy import ndimage
        lab, n = ndimage.label(sl, structure=np.ones((3, 3), bool))
        if n == 0:
            return None
        ic = int(np.clip(np.floor((xc - self.glo[0]) / self.pitch), 0, sl.shape[0] - 1))
        band = lab[max(0, ic - 1): ic + 2, :]
        ids = np.unique(band[band > 0])
        if len(ids) == 0:
            return None
        sizes = ndimage.sum(np.ones_like(lab), lab, ids)
        if zc is not None and len(ids) > 1:
            kz = int(np.clip(np.floor((zc - self.glo[2]) / self.pitch), 0, sl.shape[1] - 1))
            at = lab[ic, max(0, kz - 2): kz + 3]
            if (at > 0).any():
                return lab == int(at[at > 0][0])
        return lab == int(ids[int(np.argmax(sizes))])

    def comp_box(self, comp: np.ndarray):
        ii, kk = np.nonzero(comp)
        x = self.ctr(ii, 0)
        z = self.ctr(kk, 2)
        return dict(x0=float(x.min() - self.pitch / 2), x1=float(x.max() + self.pitch / 2),
                    z0=float(z.min() - self.pitch / 2), z1=float(z.max() + self.pitch / 2),
                    xm=float(np.median(x)), zm=float(np.median(z)), n=int(len(ii)))

    def width_at(self, y: float, xc: float, zc: Optional[float] = None, opened: bool = False,
                 zmin: Optional[float] = None):
        comp = self.central(self.row(y, opened, zmin), xc, zc)
        if comp is None:
            return None
        return self.comp_box(comp)


# ================================================================== attachment points

def _pt(B: Body, pos, normal, size, up=None) -> dict:
    n = _unit(normal)
    u = np.array([0.0, 1.0, 0.0]) if up is None else _unit(up)
    u = u - (u @ n) * n
    if np.linalg.norm(u) < 0.2:
        u = np.array([0.0, 0.0, 1.0]) - n[2] * n
    return {"pos": _r(pos), "normal": _r(n), "size": _r(size), "up": _r(_unit(u))}


def _snap(B: Body, start, inward, reach: float, fallback):
    """The surface hit of a short ray from just outside a voxel extreme inward; the voxel point when it misses."""
    p = B.ray(start, inward, max_t=reach)
    return (np.asarray(p, float), True) if p is not None else (np.asarray(fallback, float), False)


def _run(line: np.ndarray, i: int) -> Optional[tuple]:
    """(first, last) index of the run of True in a 1D array that holds index i (or the nearest run)."""
    on = np.nonzero(line)[0]
    if len(on) == 0:
        return None
    if not line[i]:
        i = int(on[np.argmin(np.abs(on - i))])
    lo = i
    while lo > 0 and line[lo - 1]:
        lo -= 1
    hi = i
    while hi < len(line) - 1 and line[hi + 1]:
        hi += 1
    return lo, hi


def _torso_box(B: Body, y: float, xc: float, opened: bool = True) -> Optional[dict]:
    """The torso's extent at height y, walked out from the axis: front/back along the axis column (the run holding
    the cross-section's middle), then left/right along the row through the middle of that run. A tail, a held sack
    or a hand touching the body elsewhere in the slice does not widen it."""
    sl = B.row(y, opened)
    comp = B.central(sl, xc)
    if comp is None and opened:
        sl = B.row(y, False)
        comp = B.central(sl, xc)
    if comp is None:
        return None
    p = B.pitch
    ic = int(np.clip(np.floor((xc - B.glo[0]) / p), 0, sl.shape[0] - 1))
    kk = np.nonzero(comp[ic])[0]
    if len(kk) == 0:
        return None
    rz = _run(comp[ic], int(np.median(kk)))
    km = (rz[0] + rz[1]) // 2
    rx = _run(comp[:, km], ic)
    return dict(x0=float(B.ctr(rx[0], 0) - p / 2), x1=float(B.ctr(rx[1], 0) + p / 2),
                z0=float(B.ctr(rz[0], 2) - p / 2), z1=float(B.ctr(rz[1], 2) + p / 2), zm=float(B.ctr(km, 2)))


def _side_points(B: Body, y: float, xc: float, pts: dict, fail: dict, names: dict, opened: bool = True):
    """Front/back/left/right surface points of the torso at height y (keys of `names`); returns the torso box."""
    box = _torso_box(B, y, xc, opened)
    if box is None:
        for k in names.values():
            fail[k] = "no cross-section at that height"
        return None
    w, d = box["x1"] - box["x0"], box["z1"] - box["z0"]
    reach = 10 * B.pitch
    for key, sgn, axis in (("front", 1, 2), ("back", -1, 2), ("left", 1, 0), ("right", -1, 0)):
        name = names.get(key)
        if not name:
            continue
        if axis == 2:
            base = np.array([xc, y, box["z1"] if sgn > 0 else box["z0"]])
        else:
            base = np.array([box["x1"] if sgn > 0 else box["x0"], y, box["zm"]])
        out = np.zeros(3)
        out[axis] = sgn
        p, _ok = _snap(B, base + out * 4 * B.pitch, -out, reach, base)
        n = B.normal_at(p, out)
        n[1] *= 0.5                                       # side points: mostly horizontal normals
        pts[name] = _pt(B, p, _unit(n), w if axis == 2 else d)
    return box


def _biped_points(B: Body, pts: dict, fail: dict, info: dict):
    from scipy import ndimage
    S, So, p = B.S, B.So, B.pitch
    H, y0 = B.H, B.y0
    ny = B.shape[1]
    ys = B.ctr(np.arange(ny), 1)
    # the axis: median x of the upper half (head and chest; tails and held things hang low)
    ii, jj, kk = np.nonzero(S)
    up = B.ctr(jj, 1) > y0 + 0.5 * H
    xc = float(np.median(B.ctr(ii[up], 0))) if up.any() else float((B.lo[0] + B.hi[0]) / 2)
    # the top of the head: highest central row, then a ray down at the head's centre
    rows = [j for j in range(ny) if S[:, j, :].any()]
    j_top = max(rows)
    top_y = float(ys[j_top] + p / 2)
    hb = B.width_at(top_y - 0.06 * H, xc, opened=False) or B.width_at(top_y - 0.02 * H, xc, opened=False)
    zh = 0.5 * (hb["z0"] + hb["z1"]) if hb else float((B.lo[2] + B.hi[2]) / 2)
    ht = B.ray([xc, B.hi[1] + 0.1 * H, zh], [0, -1, 0])
    if ht is None:
        ht = np.array([xc, top_y, zh])
        fail["head_top"] = "no hit straight down at the head's centre: the voxel top used"
    ht = np.asarray(ht, float)
    # widths of the central cross-section (opened solid: no cape) down the body
    W = np.zeros(ny)
    A = np.zeros(ny)
    Zc = np.full(ny, np.nan)
    for j in range(ny):
        comp = B.central(So[:, j, :], xc)
        if comp is not None:
            b = B.comp_box(comp)
            W[j] = b["x1"] - b["x0"]
            A[j] = b["n"] * p * p
            Zc[j] = 0.5 * (b["z0"] + b["z1"])
    # the neck, from the cross-section areas scanning down from the head's top: the smallest area after the head's
    # largest, once the area grows again by NECK_RISE (shoulders, a collar) and the dip was real (NECK_DIP); or, with
    # no dip, the row above a sudden jump (wings or shoulders starting straight under a round head)
    j_min, a_min, a_max, neck_y = None, np.inf, -1.0, None
    kj = max(1, int(round(0.03 * H / p)))
    for j in range(B.jy(ht[1] - 0.12 * H), -1, -1):
        if ys[j] < ht[1] - 0.6 * H or A[j] <= 0:
            break
        a = A[j]
        if j + kj < ny and A[j + kj] > 0 and a > NECK_JUMP * A[j + kj]:
            neck_y = float(ys[j + kj])
            break
        if a > a_max:
            a_max, a_min, j_min = a, np.inf, None
            continue
        if a < a_min:
            a_min, j_min = a, j
        elif a > NECK_RISE * a_min and a_min < NECK_DIP * a_max:
            neck_y = float(ys[j_min])
            break
    if neck_y is None:
        neck_y = float(ht[1] - 0.33 * H)
        fail["_neck"] = "no narrowing under the head: neck put at a third of the height below the top"
    head_h = ht[1] - neck_y
    # the body's front-back axis (torso band)
    band = (B.ctr(jj, 1) > y0 + 0.3 * H) & (B.ctr(jj, 1) < neck_y) & (np.abs(B.ctr(ii, 0) - xc) < 0.15 * B.ext[0])
    z_axis = float(np.median(B.ctr(kk[band], 2))) if band.any() else float(np.nanmedian(Zc))
    # the crotch: top of the run of rows (from the feet up) where the front half shows two legs either side of the axis
    crotch_y = None
    run = False
    for j in range(ny):
        y = ys[j]
        if y < y0 + 0.02 * H:
            continue
        if y > neck_y:
            break
        sl = So[:, j, :].copy()
        kz = int(np.clip(np.floor((z_axis - 0.1 * B.ext[2] - B.glo[2]) / p), 0, sl.shape[1]))
        sl[:, :kz] = False
        xs = B.ctr(np.arange(sl.shape[0]), 0)
        sl[np.abs(xs - xc) > 0.3 * B.ext[0], :] = False
        lab, n = ndimage.label(sl, structure=np.ones((3, 3), bool))
        pair = False
        if n >= 2:
            sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
            big = [i + 1 for i in np.argsort(-sizes)[:2] if sizes[i] >= 4]
            if len(big) == 2:
                cx = [float(np.mean(B.ctr(np.nonzero(lab == b)[0], 0))) for b in big]
                pair = (cx[0] - xc) * (cx[1] - xc) < 0
        if pair:
            run = True
            crotch_y = float(y)
        elif run:
            break
    if crotch_y is None or crotch_y > neck_y - 0.2 * H:
        crotch_y = float(y0 + 0.3 * (neck_y - y0))
        fail["_crotch"] = "legs not split in the slices: crotch put at 30 % of the neck height"
    waist_y = crotch_y + WAIST_AT * (neck_y - crotch_y)
    eye_y = neck_y + EYE_AT * head_h
    info.update(axis_x=_r(xc), axis_z=_r(z_axis), neck_y=_r(neck_y), crotch_y=_r(crotch_y), waist_y=_r(waist_y),
                eye_y=_r(eye_y), head_h=_r(head_h))
    hw = B.width_at(ht[1] - HAT_SINK * head_h, xc, opened=False)
    pts["head_top"] = _pt(B, ht, [0, 1, 0],
                          (hw["x1"] - hw["x0"]) if hw else head_h, up=[0, 0, 1])
    # front points by rays from the front at the axis
    def front(y, name, z_from=None):
        o = np.array([xc, y, B.hi[2] + 0.2 * B.size])
        hp = B.ray(o, [0, 0, -1])
        if hp is None:
            fail[name] = "no hit from the front"
            return
        wb = B.width_at(y, xc)
        pts[name] = _pt(B, hp, B.normal_at(hp, [0, 0, 1]), (wb["x1"] - wb["x0"]) if wb else 0.0)
    front(eye_y, "face_front")
    front(neck_y, "neck_front")
    front(neck_y - CHEST_AT * (neck_y - waist_y), "chest_front")
    yb = neck_y - BACK_AT * (neck_y - waist_y)
    hp = B.ray([xc, yb, B.lo[2] - 0.2 * B.size], [0, 0, 1])
    if hp is None:
        fail["back_upper"] = "no hit from the back"
    else:
        wb = B.width_at(yb, xc)
        pts["back_upper"] = _pt(B, hp, B.normal_at(hp, [0, 0, -1]), (wb["x1"] - wb["x0"]) if wb else 0.0)
        pts["back_top"] = dict(pts["back_upper"])
    box = _side_points(B, waist_y, xc, pts, fail, {"front": "waist_front", "back": "waist_back",
                                                         "left": "waist_left", "right": "waist_right"})
    for s in ("left", "right"):
        if f"waist_{s}" in pts:
            pts[f"flank_{s}"] = dict(pts[f"waist_{s}"])
    # hands: per side, the pieces of the horizontal slices (shoulder down to below the crotch) that stand apart from
    # the torso (and below the crotch from the two legs), outside the torso's half width and not behind the back;
    # stacked, the largest connected run on each side is the arm (A-pose: the whole arm; arms hanging against the body:
    # the fist below where it touches). The hand is the run's end furthest from the shoulder (HAND_LEN blob centre).
    torso_hw = 0.5 * (box["x1"] - box["x0"]) if box else 0.2 * B.ext[0]
    chest = _torso_box(B, neck_y - CHEST_AT * (neck_y - waist_y), xc)
    if chest:
        torso_hw = min(torso_hw, 0.5 * (chest["x1"] - chest["x0"]))
    info["torso_half_width"] = _r(torso_hw)
    depth = (box["z1"] - box["z0"]) if box else 0.3 * B.ext[2]
    shoulder_y = neck_y - 0.1 * (neck_y - waist_y)
    G = S if B.plan == "bird" else So            # a bird's wings are its arms: thin feathers count
    back_cut = 1.0 if B.plan == "bird" else 0.3  # arm pieces further behind the torso's middle are a tail or a cape
    xs_g = B.ctr(np.arange(B.shape[0]), 0)
    zs_g = B.ctr(np.arange(B.shape[2]), 2)
    arm = np.zeros_like(G)
    j_lo = B.jy(max(y0 + 0.08 * H, crotch_y - 0.15 * H))
    j_hi = B.jy(neck_y)
    for j in range(j_lo, j_hi + 1):
        lab, n = ndimage.label(G[:, j, :], structure=np.ones((3, 3), bool))
        if n == 0:
            continue
        cen = B.central(G[:, j, :], xc)
        cid = int(lab[cen][0]) if cen is not None else -1
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        legs = set()
        if ys[j] < crotch_y + p:
            near = [c for c in range(1, n + 1)
                    if abs(float(xs_g[np.nonzero(lab == c)[0]].mean()) - xc) < torso_hw]
            legs = set(sorted(near, key=lambda c: -sizes[c - 1])[:2])
        for c in range(1, n + 1):
            if c == cid or c in legs or sizes[c - 1] < 3:
                continue
            ci, ck = np.nonzero(lab == c)
            cx, cz = float(xs_g[ci].mean()), float(zs_g[ck].mean())
            if abs(cx - xc) < 0.5 * torso_hw or cz < z_axis - back_cut * depth:
                continue
            arm[ci, j, ck] = True
    edt = ndimage.distance_transform_edt(G)
    lab3, n3 = ndimage.label(arm, structure=np.ones((3, 3, 3), bool))
    for side, sgn in (("left", 1), ("right", -1)):
        name = f"hand_{side}"
        best, best_n = None, 0
        for c in range(1, n3 + 1):
            ci, cj, ck = np.nonzero(lab3 == c)
            if sgn * (float(xs_g[ci].mean()) - xc) <= 0:
                continue
            if len(ci) > best_n:
                best, best_n = (ci, cj, ck), len(ci)
        if best is None or best_n < 10:
            fail[name] = "no arm standing apart from the torso"
            continue
        ci, cj, ck = best
        P = np.stack([B.ctr(ci, 0), B.ctr(cj, 1), B.ctr(ck, 2)], axis=1)
        anchor = np.array([xc + sgn * torso_hw, shoulder_y, z_axis])
        d = np.linalg.norm(P - anchor, axis=1)
        tip = P[int(np.argmax(d))]
        blob = d > d.max() - HAND_LEN * H
        hand = P[blob].mean(axis=0)
        thick = 2 * float(edt[ci[blob], cj[blob], ck[blob]].max()) * p
        pts[name] = _pt(B, hand, _unit(tip - anchor), thick)
        pts[name]["tip"] = _r(tip)
    info["eye_y"] = _r(eye_y)


def _quad_points(B: Body, pts: dict, fail: dict, info: dict):
    from scipy import ndimage
    S, p, H, y0 = B.S, B.pitch, B.H, B.y0
    ii, jj, kk = np.nonzero(S)
    xc = float(np.median(B.ctr(ii, 0)))
    L = float(B.ext[2])
    zlo, zhi = float(B.lo[2]), float(B.hi[2])
    # legs: pieces of the bottom slab away from the axis (a trunk or tail hangs on the axis)
    slab = S[:, : max(1, B.jy(y0 + 0.1 * H)) + 1, :].any(axis=1)
    lab, n = ndimage.label(slab, structure=np.ones((3, 3), bool))
    legs = []
    for c in range(1, n + 1):
        ci, ck = np.nonzero(lab == c)
        if len(ci) < 4:
            continue
        cx, cz = float(B.ctr(ci, 0).mean()), float(B.ctr(ck, 2).mean())
        if abs(cx - xc) < 0.12 * B.ext[0] and n > 2:
            continue
        legs.append((cx, cz, len(ci)))
    zmid_box = 0.5 * (zlo + zhi)
    fr = [l for l in legs if l[1] > zmid_box]
    hd = [l for l in legs if l[1] <= zmid_box]
    if fr and hd:
        z_front = float(np.average([l[1] for l in fr], weights=[l[2] for l in fr]))
        z_hind = float(np.average([l[1] for l in hd], weights=[l[2] for l in hd]))
    else:
        z_front, z_hind = zlo + 0.7 * L, zlo + 0.3 * L
        fail["_legs"] = "front and hind legs not both found: put at 30 % and 70 % of the length"
    z_mid = 0.5 * (z_front + z_hind)
    # the top profile along the axis: highest solid voxel in the central band per z
    ic0 = int(np.floor((xc - 0.12 * B.ext[0] - B.glo[0]) / p))
    ic1 = int(np.ceil((xc + 0.12 * B.ext[0] - B.glo[0]) / p))
    cb = S[max(0, ic0): ic1 + 1].any(axis=0)              # (y, z)
    nz = B.shape[2]
    zs = B.ctr(np.arange(nz), 2)
    ytop = np.full(nz, np.nan)
    ybot = np.full(nz, np.nan)
    for k in range(nz):
        col = np.nonzero(cb[:, k])[0]
        if len(col):
            ytop[k] = B.ctr(col.max(), 1) + p / 2
            ybot[k] = B.ctr(col.min(), 1) - p / 2
    # the head's crown: the first clear top-profile maximum coming back from the front, ahead of the body's middle
    sm = ndimage.uniform_filter1d(np.nan_to_num(ytop, nan=y0), size=max(3, int(0.03 * L / p)))
    zone = [k for k in range(nz) if zs[k] > z_front - 0.1 * L and not np.isnan(ytop[k])]
    k_crown = None
    for k in sorted(zone, reverse=True):
        lo_k, hi_k = max(0, k - int(0.06 * L / p)), min(nz, k + int(0.06 * L / p) + 1)
        if sm[k] >= sm[lo_k:hi_k].max() - 1e-9 and sm[k] > y0 + 0.4 * H:
            k_crown = k
            break
    if k_crown is None:
        k_crown = int(np.argmin(np.abs(zs - (zhi - 0.15 * L))))
        fail["_crown"] = "no top-profile maximum over the head"
    z_crown = float(zs[k_crown])
    # the neck: the lowest point of the top profile going back from the crown, before the back rises
    k_neck, k = k_crown, k_crown - 1
    while k >= 0 and zs[k] > z_hind:
        if sm[k] < sm[k_neck]:
            k_neck = k
        elif sm[k] > sm[k_neck] + 0.03 * H:
            break
        k -= 1
    head_z0 = float(zs[k_neck]) if k_neck != k_crown and k >= 0 and zs[k] > z_hind else \
        float(z_crown - 0.5 * (zhi - z_crown))
    ht = B.ray([xc, B.hi[1] + 0.1 * H, z_crown], [0, -1, 0])
    if ht is None:
        ht = np.array([xc, ytop[k_crown], z_crown])
    ht = np.asarray(ht, float)
    head_h = float(ht[1] - ybot[k_crown]) if not np.isnan(ybot[k_crown]) else 0.3 * H
    head_h = float(np.clip(head_h, 0.15 * H, 0.7 * H))
    eye_y = ht[1] - 0.4 * head_h
    hw = B.width_at(ht[1] - HAT_SINK * head_h, xc, z_crown, opened=False, zmin=head_z0)
    pts["head_top"] = _pt(B, ht, [0, 1, 0], (hw["x1"] - hw["x0"]) if hw else 0.3 * B.ext[0], up=[0, 0, 1])
    o = np.array([xc, eye_y, zhi + 0.2 * B.size])
    hp = B.ray(o, [0, 0, -1])
    if hp is not None:
        wb = B.width_at(eye_y, xc, z_crown)
        pts["face_front"] = _pt(B, hp, B.normal_at(hp, [0, 0, 1]), (wb["x1"] - wb["x0"]) if wb else 0.0)
    else:
        fail["face_front"] = "no hit from the front"
    # throat: up from below under the head
    hp = B.ray([xc, y0 - 0.1 * H, z_crown], [0, 1, 0], accept=lambda q: q[1] > y0 + 0.15 * H)
    if hp is not None:
        pts["neck_front"] = _pt(B, hp, B.normal_at(hp, [0, -0.6, 0.8]), 0.5 * head_h)
    else:
        fail["neck_front"] = "no hit under the head"
    # backs: down from above over the front legs and the middle
    for name, z in (("back_upper", z_front), ("back_top", z_mid)):
        hp = B.ray([xc, B.hi[1] + 0.1 * H, z], [0, -1, 0])
        if hp is None:
            fail[name] = "no hit from above"
            continue
        sl = S[:, :, int(np.clip(np.floor((z - B.glo[2]) / p), 0, nz - 1))]
        xs = np.nonzero(sl.any(axis=1))[0]
        w = float((xs.max() - xs.min() + 1) * p) if len(xs) else 0.0
        pts[name] = _pt(B, hp, B.normal_at(hp, [0, 1, 0]), w, up=[0, 0, 1])
    torso_top = pts["back_top"]["pos"][1] if "back_top" in pts else y0 + 0.8 * H
    info.update(axis_x=_r(xc), z_front_legs=_r(z_front), z_hind_legs=_r(z_hind), z_mid=_r(z_mid),
                z_crown=_r(z_crown), head_z0=_r(head_z0), eye_y=_r(eye_y), head_h=_r(head_h), torso_top=_r(torso_top))
    # chest: the first surface entered from the front between the belly and the throat, behind the head's crown
    belly = B.ray([xc, y0 - 0.1 * H, z_mid], [0, 1, 0])
    yb_ = float(belly[1]) if belly is not None else y0 + 0.35 * H
    yt_ = pts["neck_front"]["pos"][1] if "neck_front" in pts else y0 + 0.6 * H
    yc = 0.5 * (yb_ + yt_) if yt_ > yb_ else y0 + 0.55 * (torso_top - y0)
    hp = B.ray([xc, yc, zhi + 0.2 * B.size], [0, 0, -1], accept=lambda q: q[2] < z_crown, entering=True)
    if hp is not None:
        pts["chest_front"] = _pt(B, hp, B.normal_at(hp, [0, 0, 1]), 0.0)
        wb = B.width_at(yc, xc, z_front)
        pts["chest_front"]["size"] = _r((wb["x1"] - wb["x0"]) if wb else 0.0)
    else:
        fail["chest_front"] = "no hit from the front"
    # middle cross-section (x, y) at z_mid
    kz = int(np.clip(np.floor((z_mid - B.glo[2]) / p), 0, nz - 1))
    sec = B.So[:, :, kz] if B.So[:, :, kz].any() else S[:, :, kz]
    lab, n = ndimage.label(sec, structure=np.ones((3, 3), bool))
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        ci, cj = np.nonzero(lab == int(np.argmax(sizes)) + 1)
        X, Y = B.ctr(ci, 0), B.ctr(cj, 1)
        body_bot, body_top = float(Y.min()), float(Y.max())
        yc_mid = 0.5 * (body_bot + body_top)
        depth = float(X.max() - X.min() + p)
        # belly: up from below at the middle
        hp = B.ray([xc, y0 - 0.1 * H, z_mid], [0, 1, 0])
        if hp is not None:
            pts["waist_front"] = _pt(B, hp, B.normal_at(hp, [0, -1, 0]), depth, up=[0, 0, 1])
        if "back_top" in pts:
            pts["waist_back"] = dict(pts["back_top"])
        for side, sgn in (("left", 1), ("right", -1)):
            for name, yy in ((f"waist_{side}", yc_mid), (f"flank_{side}", y0 + FLANK_AT * (torso_top - y0))):
                rowsel = np.abs(Y - yy) <= p * 1.01
                xx = X[rowsel] if rowsel.any() else X
                e = (xx.max() + p / 2) if sgn > 0 else (xx.min() - p / 2)
                base = np.array([e, yy, z_mid])
                q, _ = _snap(B, base + [sgn * 4 * p, 0, 0], [-sgn, 0, 0], 10 * p, base)
                nn = B.normal_at(q, [sgn, 0, 0])
                nn[1] *= 0.5
                pts[name] = _pt(B, q, _unit(nn), 0.5 * (zhi - zlo))
        info["mid_section"] = {"bottom": _r(body_bot), "top": _r(body_top), "width": _r(depth)}
    else:
        for nm in ("waist_front", "waist_back", "waist_left", "waist_right", "flank_left", "flank_right"):
            fail[nm] = "no middle cross-section"


def _analyse(body_glb, plan: str) -> tuple:
    B = Body(body_glb, plan)
    pts: dict = {}
    fail: dict = {}
    info = {"ground_y": _r(B.y0), "height": _r(B.H), "bounds": [_r(B.lo), _r(B.hi)], "pitch": _r(B.pitch, 5),
            "plan": plan}
    if plan == "quadruped":
        _quad_points(B, pts, fail, info)
    else:
        _biped_points(B, pts, fail, info)
    missing = [n for n in POINTS if n not in pts and not (plan == "quadruped" and n.startswith("hand_"))]
    for n in missing:
        fail.setdefault(n, "not found")
    return B, pts, fail, info


def attach_points(body_glb, plan: str = "biped") -> dict:
    """Named attachment points on a clean body mesh: name -> {"pos", "normal", "size", "up"} (see the module text).
    Extra keys: "_failed" {name: why} for points not found (and notes on fallbacks, keys starting with "_"), "_info"
    the measurements (ground, height, neck/waist/eye heights, axis). Quadrupeds have no hand points."""
    _B, pts, fail, info = _analyse(body_glb, plan)
    out = dict(pts)
    out["_failed"] = fail
    out["_info"] = info
    return out


# ================================================================== props

class Prop:
    """A prop GLB as one trimesh in its own frame, with surface and volume samples for the placement checks."""

    def __init__(self, glb):
        import trimesh
        self.path = Path(glb)
        self.mesh = _load_mesh(glb)
        m = self.mesh
        self.lo, self.hi = m.bounds[0].copy(), m.bounds[1].copy()
        self.ext = self.hi - self.lo
        self.ctr = 0.5 * (self.lo + self.hi)
        self.surf, fi = trimesh.sample.sample_surface(m, 3000, seed=3)
        self.surf = np.vstack([self.surf, m.vertices[:: max(1, len(m.vertices) // 1500)]])
        pitch = float(self.ext.max()) / 28
        g, glo = _voxel_solid(m, pitch, pad=1)
        vi = np.argwhere(g)
        self.vol = glo + (vi + 0.5) * pitch
        if len(self.vol) < 60:
            self.vol = self.surf
        top = m.vertices[:, 1] > self.hi[1] - 0.06 * self.ext[1]
        self.top_centre = np.array([self.ctr[0], self.hi[1], self.ctr[2]])
        if top.any():
            tc = m.vertices[top].mean(axis=0)
            self.top_centre = np.array([tc[0], self.hi[1], tc[2]])

    def opening_width(self) -> tuple:
        """(width of the hat's bottom opening, has a brim): the crown's base just above a brim, else the bottom."""
        P = self.surf
        y0, h = self.lo[1], self.ext[1]
        nb = 20
        w = np.zeros(nb)
        for b in range(nb):
            sel = (P[:, 1] >= y0 + b * h / nb) & (P[:, 1] < y0 + (b + 1) * h / nb)
            if sel.sum() >= 3:
                q = P[sel]
                w[b] = 0.5 * (np.ptp(q[:, 0]) + np.ptp(q[:, 2]))
        w_b = max(w[0], w[1])
        upper = w[3:10][w[3:10] > 0]
        if len(upper) and w_b > 1.3 * float(np.median(upper)):
            start = next((b for b in range(1, nb) if 0 < w[b] < 0.8 * w_b), 3)
            seg = w[start: max(start + 1, int(0.6 * nb))]
            seg = seg[seg > 0]
            ow = float(np.median(seg)) if len(seg) else float(np.median(upper))
            return ow, True
        return float(w_b), False


def _metrics(B: Body, P: Prop, M: np.ndarray) -> dict:
    s = B.sdf(_apply(M, P.surf))
    v = B.sdf(_apply(M, P.vol))
    return {"gap": max(0.0, float(s.min())), "overlap": max(0.0, -float(min(s.min(), v.min()))),
            "swallowed": float((v < 0).mean()), "min_sdf": float(s.min())}


def _move(M: np.ndarray, d) -> np.ndarray:
    M2 = M.copy()
    M2[:3, 3] += d
    return M2


def _seat_along(B: Body, P: Prop, M: np.ndarray, d, target: float, span: float) -> np.ndarray:
    """Move the prop along direction d (outward) until its closest surface point is at signed distance `target`
    (negative: that far into the body). f(t) = min sdf rises as t grows."""
    d = _unit(d)

    def f(t):
        return float(B.sdf(_apply(_move(M, d * t), P.surf)).min())
    a, b = -span, span
    fa, fb = f(a), f(b)
    k = 0
    while fa > target and k < 6:
        a -= span
        fa = f(a)
        k += 1
    k = 0
    while fb < target and k < 6:
        b += span
        fb = f(b)
        k += 1
    if not (fa <= target <= fb):
        return M
    for _ in range(30):
        m = 0.5 * (a + b)
        if f(m) < target:
            a = m
        else:
            b = m
    return _move(M, d * b)


def _unswallow(B: Body, P: Prop, M: np.ndarray, d, goal: float, span: float) -> np.ndarray:
    d = _unit(d)

    def g(t):
        return float((B.sdf(_apply(_move(M, d * t), P.vol)) < 0).mean())
    if g(0) <= goal:
        return M
    a, b = 0.0, span
    k = 0
    while g(b) > goal and k < 6:
        b += span
        k += 1
    for _ in range(25):
        m = 0.5 * (a + b)
        if g(m) > goal:
            a = m
        else:
            b = m
    return _move(M, d * b)


def _yaw_to(n) -> float:
    """Degrees about +Y that turn +Z to the horizontal part of n."""
    return math.degrees(math.atan2(float(n[0]), float(n[2])))


def _cap_scale(B: Body, P: Prop, part: dict, kind: str, s: float, name: str, notes: list) -> float:
    """5.45.8: a prop's scale capped by its drawn box's width (rel_width, a share of the body's drawn width) and, for
    worn props, by WORN_MAX of the body's height. 5.45.4 run: Capo's smoke bomb, sized from a tall box, came out
    torso-sized."""
    rw = part.get("rel_width")
    if rw and float(P.ext[0]) > 1e-6:
        s_w = WIDTH_SLACK * float(rw) * float(B.ext[0]) / float(P.ext[0])
        if s > s_w:
            notes.append(f"{name}: scale {s:.3f} capped at {s_w:.3f} by its drawn width")
            s = s_w
    if kind == "worn_side":
        biggest = float(np.max(P.ext)) * s
        if biggest > WORN_MAX * B.H:
            f = WORN_MAX * B.H / biggest
            notes.append(f"{name}: shrunk to {f:.2f}: a worn item spans at most {WORN_MAX:.0%} of the body's height")
            s *= f
    return s


def _trim_depth(B: Body, P: Prop, M: np.ndarray, R: np.ndarray, s: float, pos, name: str, notes: list) -> np.ndarray:
    """5.45.8: eyewear or a mask deeper than the head (glasses' side arms past the back of the head) is squashed
    front to back in its own frame, its front kept in place. Its width and height stay as fitted."""
    hb = B.width_at(float(pos[1]), float(pos[0]), float(pos[2]), opened=False)
    if not hb:
        return M
    head_d = float(hb["z1"] - hb["z0"])
    depth = float(P.ext[2]) * s
    if head_d <= 0 or depth <= FACE_DEPTH * head_d:
        return M
    fz = FACE_DEPTH * head_d / depth
    front = np.array([P.ctr[0], P.ctr[1], P.hi[2]])
    A = (R * s) @ np.diag([1.0, 1.0, fz])
    keep = _apply(M, front[None])[0]
    N = np.eye(4)
    N[:3, :3] = A
    N[:3, 3] = keep - A @ front
    notes.append(f"{name}: side arms trimmed to {FACE_DEPTH:.0%} of the head's depth (depth x{fz:.2f})")
    return N


def _place(B: Body, P: Prop, part: dict, pts: dict, info: dict, notes: list) -> dict:
    name = part["name"]
    att = part["attach"]
    kind = part.get("kind") or _default_kind(att)
    pt = pts[att]
    pos, nrm = np.array(pt["pos"]), np.array(pt["normal"])
    H = B.H
    rel = part.get("rel_height")
    extra = float(part.get("rotate_y") or 0.0)
    h_p = float(P.ext[1]) or 1e-6
    out = {"name": name, "attach": att, "kind": kind, "rotate_y": extra}
    long_ = P.ext[0] >= LONG_RATIO * max(P.ext[1], P.ext[2])

    if kind == "hat":
        head_h = float(info.get("head_h") or 0.25 * H)
        eye_y = float(info.get("eye_y") or pos[1] - 0.5 * head_h)
        R = _rot_y(extra)
        ow, brim = P.opening_width()
        seat_y = pos[1] - HAT_SINK * head_h
        floor_y = eye_y + EYE_CLEAR * head_h
        seat_y = max(seat_y, floor_y)
        zmin = info.get("head_z0") if B.plan == "quadruped" else None
        hb = B.width_at(seat_y, pos[0], pos[2], opened=True, zmin=zmin) or \
            B.width_at(seat_y, pos[0], pos[2], opened=False, zmin=zmin)
        head_w = min(hb["x1"] - hb["x0"], 1.2 * (hb["z1"] - hb["z0"])) if hb else float(pt["size"])
        s_fit = HAT_FIT * head_w / max(ow, 1e-6)
        s = s_fit
        why = f"opening {ow:.3f} ({'above the brim' if brim else 'bottom'}) to {HAT_FIT} x head width {head_w:.3f}"
        if rel:
            s_rel = float(rel) * H / h_p
            if abs(s_rel / s_fit - 1) < REL_AGREE:
                s, why = s_rel, f"rel_height {rel} (head fit {s_fit:.3f} agrees within {REL_AGREE:.0%})"
            else:
                notes.append(f"{name}: rel_height {rel} gives scale {s_rel:.3f}, the head fit {s_fit:.3f}: "
                             f"they disagree by {abs(s_rel / s_fit - 1):.0%}, the head fit used")
        # hat's bottom centre (in its frame) to (head x, seat_y, head z)
        bc = np.array([P.ctr[0], P.lo[1], P.ctr[2]])
        t = np.array([pos[0], seat_y, pos[2]]) - s * (R @ bc)
        M = _affine(R, s, t)
        m0 = _metrics(B, P, M)
        if m0["gap"] > GAP_OK * H:                       # the head does not reach the hat: lower until it touches
            M = _seat_along(B, P, M, [0, 1, 0], -0.01 * s * h_p, 0.2 * H)
        if _metrics(B, P, M)["swallowed"] > SWALLOW_MAX:
            M = _unswallow(B, P, M, [0, 1, 0], SWALLOW_GOAL, 0.05 * H)
            notes.append(f"{name}: lifted, it was more than {SWALLOW_MAX:.0%} inside the head")
        # the eye line: the hat's lowest point in front of the head's centre stays above it
        W = _apply(M, P.surf)
        front = W[W[:, 2] > pos[2]]
        low = float(front[:, 1].min()) if len(front) else float(W[:, 1].min())
        if low < floor_y:
            M = _move(M, [0, floor_y - low, 0])
            notes.append(f"{name}: lifted {floor_y - low:.4f} to keep its front edge above the eyes")
        out["scale_reason"] = why
        out["rel_used"] = why.startswith("rel_height")     # placefit: sized from the picture's box, or not
        out["head_width"] = _r(head_w)
        out["opening_world"] = _r(ow * float(np.cbrt(abs(np.linalg.det(M[:3, :3])))))
        out["eye_y"] = _r(eye_y)
        W = _apply(M, P.surf)
        front = W[W[:, 2] > pos[2]]
        out["front_low_y"] = _r(float(front[:, 1].min()) if len(front) else float(W[:, 1].min()))
    elif kind == "held":
        s = float(rel or HELD_REL) * H / h_p
        R = _rot_y(extra)
        t = pos - s * (R @ P.top_centre)
        M = _affine(R, s, t)
        bottom = float(_apply(M, P.surf)[:, 1].min())
        clear = B.y0 + 0.005 * H
        if bottom < clear:
            reach = pos[1] - clear                        # room under the hand
            need = pos[1] - bottom
            f = max(GROUND_SHRINK, reach / need)
            if f < 1:
                s *= f
                M = _affine(R, s, pos - s * (R @ P.top_centre))
                notes.append(f"{name}: shrunk to {f:.2f} of its size to clear the ground")
            bottom = float(_apply(M, P.surf)[:, 1].min())
            if bottom < clear - 1e-4:
                M = _move(M, [0, clear - bottom, 0])
                notes.append(f"{name}: lifted {clear - bottom:.4f} to clear the ground (its handle above the hand)")
        m = _metrics(B, P, M)
        if m["swallowed"] > HELD_CUT:                     # cuts into a leg or the hip: out to the side
            side = np.array([np.sign(pos[0] - float(info.get("axis_x", 0.0))) or 1.0, 0, 0])
            M = _unswallow(B, P, M, side, HELD_CUT * 0.5, 0.05 * H)
            notes.append(f"{name}: moved outward, it cut into the body ({m['swallowed']:.0%} inside)")
        out["handle_world"] = _r(_apply(M, P.top_centre[None])[0])
    else:
        quad_back = kind == "back" and B.plan == "quadruped" and nrm[1] > 0.6
        if kind == "back" and quad_back:
            R = np.eye(3) if long_ else _rot_y(180) @ _rot_x(-90)
            R = _rot_y(extra) @ R
        else:
            R = _rot_y(_yaw_to(nrm) + extra)
        if kind == "face":
            s = FACE_WIDTH * float(pt["size"] or 0.25 * H) / max(float(P.ext[0]), 1e-6)
        elif rel:
            s = float(rel) * H / h_p
        elif kind == "back" and long_:
            s = LONG_WIDTH * float(pt["size"] or 0.3 * H) / float(P.ext[0])
        else:
            s = (BACK_REL if kind == "back" else WORN_REL) * H / h_p
        if kind != "face":
            s = _cap_scale(B, P, part, kind, s, name, notes)
        t = pos - s * (R @ P.ctr)
        M = _affine(R, s, t)
        depth = float(np.ptp(_apply(M, P.surf) @ _unit(nrm)))
        # seated straight out along the normal; when something else stands out there (an arm over the hip, a held
        # sack) the prop rests on it, far out: also tried slid down and to the front/back along the surface, and the
        # candidate resting closest to the body (out-distance plus half the slide) kept
        n_ = _unit(nrm)
        dn = np.array([0.0, -1.0, 0.0]) - n_[1] * n_
        dn = _unit(dn) if np.linalg.norm(dn) > 0.3 else np.zeros(3)
        side = _unit(np.cross([0.0, 1.0, 0.0], n_)) if abs(n_[1]) < 0.9 else np.array([1.0, 0, 0])
        ph = float(np.ptp(_apply(M, P.surf) @ (dn if dn.any() else np.array([0, 1.0, 0]))))
        pw = float(np.ptp(_apply(M, P.surf) @ side))
        offs = [np.zeros(3), 0.5 * ph * dn, 1.0 * ph * dn, 0.6 * pw * side, -0.6 * pw * side,
                0.5 * ph * dn + 0.6 * pw * side, 0.5 * ph * dn - 0.6 * pw * side]
        best = None
        for o in offs:
            if not o.any() and best is not None:
                continue
            sink = BACK_SINK if quad_back else OVERLAP_SHARE
            Mo = _seat_along(B, P, _move(M, o), n_, -sink * depth, 0.3 * H)
            out_d = float((Mo[:3, 3] - M[:3, 3] - o) @ n_)
            score = out_d + 0.5 * float(np.linalg.norm(o))
            if best is None or score < best[0] - 1e-9:
                best = (score, Mo, o, out_d)
        _, M, o, out_d = best
        if np.linalg.norm(o) > 0:
            notes.append(f"{name}: slid {float(np.linalg.norm(o)):.4f} along the surface (straight out it rested "
                         f"on another part of the body)")
        if _metrics(B, P, M)["swallowed"] > SWALLOW_MAX:
            M = _unswallow(B, P, M, nrm, SWALLOW_GOAL, 0.05 * H)
            notes.append(f"{name}: moved out, it was more than {SWALLOW_MAX:.0%} inside the body")
        out["depth"] = _r(depth)
        if kind == "face":                # after seating: the lenses stay where they sit, the arms get shorter
            M = _trim_depth(B, P, M, R, s, pos, name, notes)
    met = _metrics(B, P, M)
    if met["gap"] > GAP_OK * H:
        notes.append(f"{name}: floats {met['gap']:.4f} off the body")
    if met["swallowed"] > SWALLOW_MAX:
        notes.append(f"{name}: {met['swallowed']:.0%} inside the body")
    W = _apply(M, P.surf)
    sc = float(np.cbrt(abs(np.linalg.det(M[:3, :3]))))
    out.update({"matrix": M, "scale": _r(sc, 5), "position": _r(M[:3, 3]),
                "centre": _r(0.5 * (W.min(axis=0) + W.max(axis=0))), "bounds": [_r(W.min(axis=0)), _r(W.max(axis=0))],
                "gap": _r(met["gap"], 5), "overlap": _r(met["overlap"], 5), "swallowed": _r(met["swallowed"], 3),
                "touching": bool(met["gap"] <= GAP_OK * H), "above_ground": bool(W[:, 1].min() >= B.y0 - 1e-6),
                "bone": BONES[B.plan].get(att, "UpperTorso" if B.plan != "quadruped" else "Spine")})
    return out


def _default_kind(att: str) -> str:
    if att == "head_top":
        return "hat"
    if att == "face_front":
        return "face"
    if att.startswith("hand_"):
        return "held"
    if att.startswith("back_"):
        return "back"
    if att.startswith(("waist_", "flank_")):
        return "worn_side"
    return "other"


# ================================================================== GLB merge

def _read_glb(path) -> tuple:
    data = Path(path).read_bytes()
    if data[:4] != b"glTF":
        raise ValueError(f"{Path(path).name}: not a GLB file")
    off, gltf, binary = 12, None, b""
    while off < len(data):
        length, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + length]
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk)
        elif ctype == 0x004E4942:
            binary = chunk
        off += 8 + length
    if gltf is None:
        raise ValueError(f"{Path(path).name}: GLB without JSON")
    return gltf, binary


def _local(nd: dict) -> np.ndarray:
    if "matrix" in nd:
        return np.array(nd["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    if "scale" in nd:
        m = np.diag(list(nd["scale"]) + [1.0]) @ m
    if "rotation" in nd:
        x, y, z, w = nd["rotation"]
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        rm = np.eye(4)
        rm[:3, :3] = r
        m = rm @ m
    if "translation" in nd:
        t = np.eye(4)
        t[:3, 3] = nd["translation"]
        m = t @ m
    return m


def _mesh_nodes(gltf: dict) -> list:
    """[(node index, world matrix)] of the default scene's nodes that carry a mesh."""
    nodes = gltf.get("nodes", [])
    if gltf.get("scenes"):
        roots = gltf["scenes"][gltf.get("scene", 0)].get("nodes", [])
    else:
        kids = {c for nd in nodes for c in nd.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in kids]
    out = []

    def walk(i, parent):
        m = parent @ _local(nodes[i])
        if "mesh" in nodes[i]:
            out.append((i, m))
        for c in nodes[i].get("children", []):
            walk(c, m)
    for i in roots:
        walk(i, np.eye(4))
    return out


def _quat(R: np.ndarray) -> list:
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return [float(v) for v in q / np.linalg.norm(q)]


def _node_transform(M: np.ndarray) -> dict:
    """TRS for a uniform-scale rigid transform, else a matrix."""
    A = M[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    R = A / s if abs(s) > 1e-12 else A
    if s > 0 and np.allclose(R @ R.T, np.eye(3), atol=1e-5):
        return {"translation": [float(v) for v in M[:3, 3]], "rotation": _quat(R), "scale": [s, s, s]}
    return {"matrix": [float(v) for v in M.T.flatten()]}


def _shift_tex(obj, off: int):
    """Add `off` to every texture index under a material (keys ending in 'Texture' holding {'index': ..})."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict) and k.endswith("Texture") and "index" in v:
                v["index"] += off
            _shift_tex(v, off)
    elif isinstance(obj, list):
        for v in obj:
            _shift_tex(v, off)


def _merge(body_glb, props: list, out_glb) -> dict:
    """Write one GLB: the body unchanged (its mesh node named "Body") plus each prop [(name, glb, M)] as a node named
    after it (its meshes, materials, textures and images copied, the placement as the node transform)."""
    g, binary = _read_glb(body_glb)
    g = copy.deepcopy(g)
    views = []
    for bv in g.get("bufferViews", []):
        s = bv.get("byteOffset", 0)
        views.append(binary[s: s + bv["byteLength"]])
    for k in ("bufferViews", "accessors", "images", "samplers", "textures", "materials", "meshes", "nodes"):
        g.setdefault(k, [])
    if not g.get("scenes"):
        kids = {c for nd in g["nodes"] for c in nd.get("children", [])}
        g["scenes"] = [{"nodes": [i for i in range(len(g["nodes"])) if i not in kids]}]
        g["scene"] = 0
    scene = g["scenes"][g.get("scene", 0)]
    used = set()
    body_nodes = _mesh_nodes(g)
    for i, (ni, _m) in enumerate(body_nodes):
        nm = "Body" if len(body_nodes) == 1 else f"Body_{i}"
        g["nodes"][ni]["name"] = nm
        mi = g["nodes"][ni]["mesh"]
        g["meshes"][mi].setdefault("name", nm)
        if len(body_nodes) == 1:
            g["meshes"][mi]["name"] = "Body"
        used.add(nm)
    ext_used = set(g.get("extensionsUsed", []))
    ext_req = set(g.get("extensionsRequired", []))
    report = {}
    for name, glb, M in props:
        pg, pb = _read_glb(glb)
        base = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "Prop"
        nm, k = base, 2
        while nm in used:
            nm, k = f"{base}_{k}", k + 1
        used.add(nm)
        off = {k: len(g[k]) for k in ("bufferViews", "accessors", "images", "samplers", "textures", "materials",
                                      "meshes")}
        for bv in pg.get("bufferViews", []):
            if bv.get("buffer", 0) != 0 or (pg.get("buffers") and "uri" in pg["buffers"][bv.get("buffer", 0)]):
                raise ValueError(f"{Path(glb).name}: external buffers are not supported")
            s = bv.get("byteOffset", 0)
            nb = {kk: vv for kk, vv in bv.items() if kk not in ("byteOffset", "buffer")}
            nb["buffer"] = 0
            g["bufferViews"].append(nb)
            views.append(pb[s: s + bv["byteLength"]])
        for acc in pg.get("accessors", []):
            a = copy.deepcopy(acc)
            if "bufferView" in a:
                a["bufferView"] += off["bufferViews"]
            if "sparse" in a:
                a["sparse"]["indices"]["bufferView"] += off["bufferViews"]
                a["sparse"]["values"]["bufferView"] += off["bufferViews"]
            g["accessors"].append(a)
        for im in pg.get("images", []):
            im = copy.deepcopy(im)
            if "bufferView" in im:
                im["bufferView"] += off["bufferViews"]
            elif "uri" in im:
                uri = im.pop("uri")
                if uri.startswith("data:"):
                    head, b64 = uri.split(",", 1)
                    blob = base64.b64decode(b64)
                    im.setdefault("mimeType", head[5:].split(";")[0])
                else:
                    blob = (Path(glb).parent / uri).read_bytes()
                    im.setdefault("mimeType", "image/jpeg" if uri.lower().endswith((".jpg", ".jpeg")) else "image/png")
                g["bufferViews"].append({"buffer": 0, "byteLength": len(blob)})
                views.append(blob)
                im["bufferView"] = len(g["bufferViews"]) - 1
            g["images"].append(im)
        for sm in pg.get("samplers", []):
            g["samplers"].append(copy.deepcopy(sm))
        for tx in pg.get("textures", []):
            tx = copy.deepcopy(tx)
            if "source" in tx:
                tx["source"] += off["images"]
            if "sampler" in tx:
                tx["sampler"] += off["samplers"]
            for e in (tx.get("extensions") or {}).values():
                if isinstance(e, dict) and "source" in e:
                    e["source"] += off["images"]
            g["textures"].append(tx)
        for mat in pg.get("materials", []):
            mat = copy.deepcopy(mat)
            _shift_tex(mat, off["textures"])
            mat["name"] = f"{nm}_{mat.get('name', 'material')}"
            g["materials"].append(mat)
        pmeshes = pg.get("meshes", [])
        for mi, mesh in enumerate(pmeshes):
            mesh = copy.deepcopy(mesh)
            for prim in mesh.get("primitives", []):
                prim["attributes"] = {kk: vv + off["accessors"] for kk, vv in prim.get("attributes", {}).items()}
                if "indices" in prim:
                    prim["indices"] += off["accessors"]
                if "material" in prim:
                    prim["material"] += off["materials"]
                if "targets" in prim:
                    prim["targets"] = [{kk: vv + off["accessors"] for kk, vv in t.items()} for t in prim["targets"]]
                dr = (prim.get("extensions") or {}).get("KHR_draco_mesh_compression")
                if dr:
                    dr["bufferView"] += off["bufferViews"]
            mesh["name"] = nm if len(pmeshes) == 1 else f"{nm}_{mi}"
            g["meshes"].append(mesh)
        mnodes = _mesh_nodes(pg)
        if len(mnodes) == 1:
            ni, Wn = mnodes[0]
            nd = {"name": nm, "mesh": pg["nodes"][ni]["mesh"] + off["meshes"]}
            nd.update(_node_transform(M @ Wn))
            g["nodes"].append(nd)
            scene["nodes"].append(len(g["nodes"]) - 1)
        else:
            parent = {"name": nm, "children": []}
            parent.update(_node_transform(M))
            g["nodes"].append(parent)
            pi = len(g["nodes"]) - 1
            for j, (ni, Wn) in enumerate(mnodes):
                ch = {"name": f"{nm}_{j}", "mesh": pg["nodes"][ni]["mesh"] + off["meshes"]}
                ch.update(_node_transform(Wn))
                g["nodes"].append(ch)
                g["nodes"][pi]["children"].append(len(g["nodes"]) - 1)
            scene["nodes"].append(pi)
        ext_used |= set(pg.get("extensionsUsed", []))
        ext_req |= set(pg.get("extensionsRequired", []))
        report[name] = nm
    if ext_used:
        g["extensionsUsed"] = sorted(ext_used)
    if ext_req:
        g["extensionsRequired"] = sorted(ext_req)
    # write: every bufferView into one 4-byte-aligned buffer
    out = bytearray()
    for bv, chunk in zip(g["bufferViews"], views):
        while len(out) % 4:
            out.append(0)
        bv["byteOffset"] = len(out)
        bv["byteLength"] = len(chunk)
        bv["buffer"] = 0
        out += chunk
    while len(out) % 4:
        out.append(0)
    g["buffers"] = [{"byteLength": len(out)}]
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(out)
    out_glb = Path(out_glb)
    tmp = Path(str(out_glb) + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A))
        fh.write(js)
        fh.write(struct.pack("<II", len(out), 0x004E4942))
        fh.write(bytes(out))
    tmp.replace(out_glb)
    return report


# ================================================================== assembly

def assemble(body_glb, parts: list, out_glb, plan: str = "biped") -> dict:
    """Body plus props in one GLB (see the module text). parts: [{"glb", "name", "attach", "rel_height"?, "kind"?,
    "rotate_y"?}]. Returns {"placed": [per prop: name, attach, kind, scale, position (node translation), centre,
    bounds, gap, overlap, swallowed, touching, above_ground, bone ...], "notes": [...], "skipped": [{name, why}],
    "parts": [parts.json rows: name, attach, kind, bone, position, scale, rotate_y], "points": {...}, "out": path}."""
    B, pts, fail, info = _analyse(body_glb, plan)
    notes = [f"point {k}: {v}" for k, v in fail.items()]
    placed, skipped, merge = [], [], []
    names = set()
    for part in parts:
        name = str(part.get("name") or Path(part.get("glb", "prop")).stem)
        base, k = name, 2
        while name in names:
            name, k = f"{base}_{k}", k + 1
        names.add(name)
        part = dict(part, name=name)
        att = part.get("attach")
        if att not in pts:
            skipped.append({"name": name, "why": f"attach point {att!r} not found on this body"
                            + (f" ({fail[att]})" if att in fail else "")})
            continue
        if part.get("kind") and part["kind"] not in KINDS:
            notes.append(f"{name}: unknown kind {part['kind']!r}, placed as 'other'")
            part["kind"] = "other"
        try:
            P = Prop(part["glb"])
        except Exception as exc:  # noqa: BLE001
            skipped.append({"name": name, "why": f"prop GLB unreadable: {exc}"})
            continue
        res = _place(B, P, part, pts, info, notes)
        merge.append((name, part["glb"], res.pop("matrix")))
        res["glb"] = str(part["glb"])
        placed.append(res)
    node_names = _merge(body_glb, merge, out_glb)
    rows = []
    for r in placed:
        r["node"] = node_names.get(r["name"], r["name"])
        rows.append({"name": r["name"], "node": r["node"], "attach": r["attach"], "kind": r["kind"],
                     "bone": r["bone"], "position": r["position"], "centre": r["centre"], "scale": r["scale"],
                     "rotate_y": r["rotate_y"]})
    pts_out = {k: v for k, v in pts.items()}
    return {"placed": placed, "notes": notes, "skipped": skipped, "parts": rows, "points": pts_out,
            "info": info, "out": str(out_glb)}
