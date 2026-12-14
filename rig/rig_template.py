"""Template rigging and a procedural clip library for generated low-poly animals (Blender 4.2 / bpy).

    blender -b -P rig_template.py -- <in.glb> <out_dir> [--type auto|quadruped|biped|bird|bat] [--clips all|a,b,c]
                                     [--base name] [--formats glb,fbx] [--clip-mesh textured|plain|none] [--res 144]
    python rig_template.py <in.glb> <out_dir> ...            (bpy as a Python module: the rig service's way)

One fixed-name skeleton per body type is fitted to the mesh from geometric landmarks, skinned with voxel-geodesic
weights, checked by a validation gate, and animated with clips that are generated per model and baked to FK keys at
30 fps. Prints one JSON line (RESULT {...}) with body_type, bones, clips, problems, files (and more), and writes
the same to <out_dir>/<base>_template.json. Needs bpy, numpy and scipy (all in rig/requirements.lock).

Axes. The input GLB is Y up, faces +Z, its left side is +X. Inside Blender that is: Z up, FORWARD = -Y, LEFT = +X.
All geometry below is in Blender's axes.

Bones are "world aligned": every bone has the same rest orientation (straight up in Blender, which exports as
rotation 0 on every joint: Roblox's frozen-bone rule); only the joint positions differ. A joint is a bone's head;
what the bone drives is the segment to its child joint. Because of that a clip's rotations mean the same thing on
every model of a body type ("rotate the upper wing about the forward axis"), so a clip exported from one model
plays on another model with the same bone names.

Steps (each is an importable function):
    prepare_mesh      load, drop any old rig, join, apply transforms, ground at z=0
    analyse           symmetry plane to x=0, solid voxel model, the "lobes" that stick out (legs, arms, ears)
    detect_body_type  quadruped / biped / bird / bat from the lobes (a hint overrides it)
    fit_template      joint positions for the body type's template, all pulled inside the mesh
    build_armature    the Blender armature
    skin              voxel-geodesic weights, limb gates and part masks, smoothing, 4 influences, none on Root
    validate          the gate: a list of plain-language problems
    make_clips        the clip library, baked to one action per clip
    export_all        <base>_rigged.glb/.fbx with every clip, and <base>__<clip>.glb/.fbx with one clip each
    rig_model         all of the above for one file
"""
from __future__ import annotations

import json
import re
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rig_blender as rb  # noqa: E402  (reset, load, strip_rig, finish_rig, report and the small scene helpers)

FPS = 30
MAX_INFLUENCES = rb.MAX_INFLUENCES
BODY_TYPES = ("quadruped", "biped", "bird", "bat")
# every bone's rest orientation in Blender: local X = model left, local Y = up, local Z = model forward (+Z of the
# GLB). After export (Z up -> Y up) that is the identity, so every exported joint has rotation 0.
UPRIGHT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
FWD = np.array([0.0, -1.0, 0.0])        # the model's forward direction in Blender's axes
UP = np.array([0.0, 0.0, 1.0])


# ------------------------------------------------------------------ templates
def _limb(prefix: str, names: tuple, parent: str) -> list:
    out, p = [], parent
    for n in names:
        out.append((prefix + n, p))
        p = prefix + n
    return out


LEG = ("UpperLeg", "LowerLeg", "Foot")
ARM = ("UpperArm", "LowerArm", "Hand")
WING = ("WingUpper", "WingLower", "WingTip")
SPINE = [("Root", None), ("Hips", "Root"), ("Spine", "Hips"), ("Chest", "Spine"), ("Neck", "Chest"), ("Head", "Neck")]
OPTIONAL = [("Jaw", "Head"), ("LeftEar", "Head"), ("RightEar", "Head"),
            ("Tail1", "Hips"), ("Tail2", "Tail1"), ("Tail3", "Tail2"), ("Tail4", "Tail3")]
TEMPLATES = {
    "quadruped": SPINE + OPTIONAL + _limb("FrontLeft", LEG, "Chest") + _limb("FrontRight", LEG, "Chest")
    + _limb("HindLeft", LEG, "Hips") + _limb("HindRight", LEG, "Hips"),
    "biped": SPINE + OPTIONAL + _limb("Left", ARM, "Chest") + _limb("Right", ARM, "Chest")
    + _limb("Left", LEG, "Hips") + _limb("Right", LEG, "Hips"),
    "bird": SPINE + OPTIONAL + _limb("Left", WING, "Chest") + _limb("Right", WING, "Chest")
    + _limb("Left", LEG, "Hips") + _limb("Right", LEG, "Hips"),
}
TEMPLATES["bat"] = TEMPLATES["bird"]
OPTIONAL_BONES = {n for n, _ in OPTIONAL}
CLIPS = {
    "quadruped": ("idle", "walk", "run", "attack", "hit", "death"),
    "biped": ("idle", "walk", "run", "attack", "hit", "death"),
    "bird": ("idle", "walk", "flap", "glide", "takeoff", "attack", "death"),
    "bat": ("idle", "walk", "flap", "glide", "takeoff", "attack", "death"),
}
LOOPS = {"idle", "walk", "run", "flap", "glide"}          # the first key is repeated at the end


def template_bones(body_type: str, have: set = None) -> list:
    """(name, parent) for the body type; optional bones only when listed in `have`."""
    return [(n, p) for n, p in TEMPLATES[body_type] if n not in OPTIONAL_BONES or (have and n in have)]


def leg_prefixes(body_type: str) -> list:
    return ["FrontLeft", "FrontRight", "HindLeft", "HindRight"] if body_type == "quadruped" else ["Left", "Right"]


# ------------------------------------------------------------------ mesh
def prepare_mesh(path: str):
    """Load a model as one mesh object in world space: old rig removed, meshes joined, transforms applied, the
    lowest point on the ground (z = 0). The symmetry plane is moved to x = 0 by analyse()."""
    rb.reset()
    rb.load(str(path))
    notes = rb.strip_rig()
    rb._clear_parents()
    ms = rb.meshes()
    if not ms:
        raise SystemExit("the file has no mesh")
    rb.select_only(ms)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(ms) > 1:
        bpy.ops.object.join()
        notes.append(f"{len(ms)} meshes were joined into one")
    o = bpy.context.view_layer.objects.active
    zmin = min(v.co.z for v in o.data.vertices)
    o.data.transform(Matrix.Translation((0.0, 0.0, -zmin)))
    o.data.update()
    return o, notes


def mesh_arrays(o):
    me = o.data
    V = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    me.calc_loop_triangles()
    F = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", F)
    return V.reshape(-1, 3), F.reshape(-1, 3)


# ------------------------------------------------------------------ voxel model
class Grid:
    """A solid voxel model of the mesh. Generated meshes have holes, inner faces and loose slivers, so "inside" is:
    a surface voxel, or enclosed in 3D, or enclosed in the 2D slices of at least two of the three axes."""

    def __init__(self, V: np.ndarray, F: np.ndarray, res: int = 144):
        lo, hi = V.min(0), V.max(0)
        self.h = h = float((hi - lo).max()) / res
        self.lo = lo - 2.5 * h
        self.shape = tuple(int(x) for x in np.ceil((hi - lo) / h).astype(int) + 5)
        S = np.zeros(self.shape, bool)
        tri = V[F]
        edge = np.max([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
        n = np.maximum(1, np.ceil(edge / (0.6 * h)).astype(int))
        for k in np.unique(n):                          # sample every triangle finer than a voxel
            a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
            m = a + b <= k
            w = np.stack([a[m], b[m], k - a[m] - b[m]], 1) / k
            i = self.index(np.einsum("pk,tkd->tpd", w, tri[n == k]).reshape(-1, 3))
            S[i[:, 0], i[:, 1], i[:, 2]] = True
        vote = np.zeros(self.shape, np.uint8)
        for ax in range(3):
            Sm = np.moveaxis(S, ax, 0)
            out = np.zeros_like(Sm)
            for i in range(Sm.shape[0]):
                if Sm[i].any():
                    out[i] = ndimage.binary_fill_holes(Sm[i])
            vote += np.moveaxis(out, 0, ax)
        self.S = S | ndimage.binary_fill_holes(S) | (vote >= 2)
        self.edt = ndimage.distance_transform_edt(self.S).astype(np.float32)      # depth inside, in voxels
        self.ijk = np.argwhere(self.S)
        self.node = np.full(self.shape, -1, np.int32)
        self.node[self.S] = np.arange(len(self.ijk))
        self.depth = self.edt[self.S]
        self._graphs: dict = {}
        self._near = None

    def index(self, P) -> np.ndarray:
        return np.clip(np.floor((np.asarray(P, float) - self.lo) / self.h).astype(int), 0, np.array(self.shape) - 1)

    def point(self, ijk) -> np.ndarray:
        return self.lo + (np.asarray(ijk, float) + 0.5) * self.h

    def node_at(self, P) -> np.ndarray:
        """The solid voxel (graph node) at each point; for a point outside, the nearest solid voxel."""
        if self._near is None:
            self._near = ndimage.distance_transform_edt(~self.S, return_distances=False, return_indices=True)
        i = self.index(np.atleast_2d(P))
        j = self._near[:, i[:, 0], i[:, 1], i[:, 2]]
        return self.node[j[0], j[1], j[2]]

    def node_point(self, nodes) -> np.ndarray:
        return self.point(self.ijk[np.asarray(nodes)])

    def graph(self, medial: bool = False) -> csr_matrix:
        """26-neighbour graph of the solid voxels. medial=True makes deep voxels cheap, so shortest paths run
        along the middle of limbs and body."""
        if medial not in self._graphs:
            n, (sx, sy, sz) = self.node, self.shape
            rows, cols, wts = [], [], []
            cost = 1.0 / (self.depth + 0.5) ** 2 if medial else None
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if (dx, dy, dz) <= (0, 0, 0):
                            continue
                        a = n[max(0, -dx):sx - max(0, dx), max(0, -dy):sy - max(0, dy), max(0, -dz):sz - max(0, dz)]
                        b = n[max(0, dx):sx - max(0, -dx), max(0, dy):sy - max(0, -dy), max(0, dz):sz - max(0, -dz)]
                        m = (a >= 0) & (b >= 0)
                        a, b = a[m], b[m]
                        w = np.full(len(a), math.sqrt(dx * dx + dy * dy + dz * dz), np.float64)
                        if medial:
                            w = w * (cost[a] + cost[b])
                        rows.append(a), cols.append(b), wts.append(w)
            r, c, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)
            N = len(self.ijk)
            self._graphs[medial] = csr_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(N, N))
        return self._graphs[medial]

    def geodesic(self, sources) -> np.ndarray:
        """Distance through the solid (in voxels) from the nearest source node to every node."""
        return dijkstra(self.graph(), directed=False, indices=np.unique(sources), min_only=True)

    def medial_path(self, a: int, b: int) -> np.ndarray:
        """Nodes of the path from node a to node b that keeps to the middle of the solid."""
        _, pred = dijkstra(self.graph(True), directed=False, indices=int(a), return_predecessors=True)
        path = [int(b)]
        while path[-1] != a and pred[path[-1]] >= 0:
            path.append(int(pred[path[-1]]))
        return np.array(path[::-1])

    def deepest_near(self, P, radius: float, box=None) -> np.ndarray:
        """The deepest solid voxel within `radius` (model units) of point P: the middle of the body or limb there.
        box = per-axis half sizes (model units) instead of one radius."""
        half = np.array(box if box is not None else [radius] * 3) / self.h
        c = (np.asarray(P, float) - self.lo) / self.h - 0.5
        lo = np.maximum(0, np.floor(c - half).astype(int))
        hi = np.minimum(self.shape, np.ceil(c + half).astype(int) + 1)
        sub = self.edt[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        if sub.size == 0 or sub.max() <= 0:
            return self.node_point(self.node_at(P))[0]
        return self.point(np.array(np.unravel_index(int(sub.argmax()), sub.shape)) + lo)


class Lobe:
    """A part that sticks out along one sweep direction (a leg seen from below, a wing seen from the side, an ear
    seen from above), from its tip until it joins something else of its own size."""

    def __init__(self, ident: int, start: int):
        self.id, self.start, self.end = ident, start, None
        self.slices: list = []                 # (slice index, area in voxels, centre (2 voxel coords), depth)
        self.closed = False                    # joined another part (else it ran to the end of the model)

    def __len__(self):
        return len(self.slices)


def find_lobes(g: Grid, axis: int, reverse: bool, minor: int):
    """Sweep slice by slice along `axis` and keep track of which pieces are connected so far (the merge tree of
    the height function). A piece born on its own is a lobe; it ends where it joins another piece that is at least
    `minor` slices tall. Shorter pieces (toes, claws, feather tips) are absorbed without ending anything.
    Returns (lobes, region): region[voxel] = index into lobes of the lobe that voxel belongs to, or -1."""
    S = np.moveaxis(g.S, axis, 0)
    E = np.moveaxis(g.edt, axis, 0)
    order = range(S.shape[0] - 1, -1, -1) if reverse else range(S.shape[0])
    parent: list = []                          # union-find
    sets: list = []                            # per set: Lobe, or None for a merged (body) piece
    label = np.zeros(S.shape, np.int32)
    absorbed: dict = {}                        # small piece -> the piece it was absorbed into
    eight = np.ones((3, 3), bool)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def new(lobe) -> int:
        parent.append(len(parent))
        sets.append(lobe)
        return len(parent) - 1

    prev = None
    for k in order:
        if not S[k].any():
            prev = None
            continue
        lab, n = ndimage.label(S[k], structure=eight)
        cur = np.zeros(lab.shape, np.int32)
        boxes = ndimage.find_objects(lab)
        for c in range(1, n + 1):
            box = boxes[c - 1]
            m = lab[box] == c
            below = np.unique(prev[box][m]) if prev is not None else np.zeros(0, np.int32)
            roots = sorted({find(int(i) - 1) for i in below if i > 0})
            if not roots:
                r = new(Lobe(len(sets), k))
            elif len(roots) == 1:
                r = roots[0]
            else:
                big = [x for x in roots if sets[x] is None or len(sets[x]) >= minor]
                if len(big) >= 2:              # two real parts meet: both end here, a merged piece goes on
                    for x in big:
                        if sets[x] is not None:
                            sets[x].closed, sets[x].end = True, k
                    r = new(None)
                else:                          # only small bits join: the main part carries on
                    r = big[0] if big else max(roots, key=lambda x: len(sets[x]))
                    for x in roots:
                        if x != r:
                            absorbed[x] = r
                for x in roots:
                    if x != r:
                        parent[x] = r
            cur[box][m] = r + 1
        for r in np.unique(cur):
            if r > 0 and sets[r - 1] is not None and not sets[r - 1].closed:
                m = cur == r
                ij = np.argwhere(m)
                sets[r - 1].slices.append((k, len(ij), ij.mean(0), float(E[k][m].max())))
        label[k] = cur
        prev = cur
    # voxel -> lobe: bits absorbed into a lobe count as that lobe, merged pieces as body (-1)
    owner = np.full(len(sets) + 1, -1, np.int32)
    lobes = []
    for i in range(len(sets)):
        j = i
        while j in absorbed:
            j = absorbed[j]
        lb = sets[j]
        if lb is not None and len(lb) >= 2:
            if not hasattr(lb, "index"):
                lb.index = len(lobes)
                lobes.append(lb)
            owner[i + 1] = lb.index
    region = np.moveaxis(owner[label], 0, axis)
    for lb in lobes:
        _trim_flare(lb)
        lb.axis, lb.reverse = axis, reverse
        other = [a for a in range(3) if a != axis]
        ks = np.array([s[0] for s in lb.slices], float)
        cen = np.array([s[2] for s in lb.slices])
        ijk = np.zeros((len(ks), 3))
        ijk[:, axis], ijk[:, other[0]], ijk[:, other[1]] = ks, cen[:, 0], cen[:, 1]
        lb.centres = g.point(ijk)                               # centre of every slice, tip first
        lb.area = np.array([s[1] for s in lb.slices], float)
        lb.depth = np.array([s[3] for s in lb.slices], float)
        lb.length = len(lb) * g.h
        lb.tip, lb.base = lb.centres[0], lb.centres[-1]
        lb.volume = float(lb.area.sum()) * g.h ** 3
    return lobes, region


def _trim_flare(lb: Lobe) -> None:
    """Cut a lobe where its cross-section suddenly grows (it ran into the body without a second part joining)."""
    a = [s[1] for s in lb.slices]
    for i in range(4, len(a)):
        if a[i] > 3.0 * float(np.median(a[:i])) and a[i] > 1.5 * a[i - 1]:
            del lb.slices[i:]
            lb.closed = True
            break


def _clip_region(lobes: list, region: np.ndarray, axis: int) -> None:
    """After a lobe was trimmed, give the voxels past its last slice back to the body."""
    k = np.arange(region.shape[axis]).reshape([-1 if a == axis else 1 for a in range(3)])
    for lb in lobes:
        ks = [s[0] for s in lb.slices]
        region[(region == lb.index) & ((k < min(ks)) | (k > max(ks)))] = -1


# ------------------------------------------------------------------ shape analysis
class Shape:
    """What analyse() learnt about a mesh: the voxel model, its size, the legs it stands on."""


def symmetry_offset(V: np.ndarray, F: np.ndarray) -> float:
    """x of the left/right mirror plane: the offset at which the solid (deep parts count most, so a prop or a
    tail on one side matters little) best matches its own mirror image."""
    g = Grid(V, F, res=72)
    prof = (g.edt ** 2).sum(axis=(1, 2))
    xs = np.arange(len(prof), dtype=float)
    best, best_c = -1.0, 0.0
    for c in np.arange(0.3 * len(prof), 0.7 * len(prof), 0.25):
        score = float(np.minimum(prof, np.interp(2 * c - xs, xs, prof, left=0, right=0)).sum())
        if score > best:
            best, best_c = score, c
    return float(g.lo[0] + (best_c + 0.5) * g.h)


def analyse(o, res: int = 144) -> Shape:
    """Canonicalise the mesh (symmetry plane to x = 0; the ground is already z = 0), voxelise it and find the
    legs: lobes that hang down to the ground under the body, matched into left/right pairs."""
    s = Shape()
    V, F = mesh_arrays(o)
    x0 = symmetry_offset(V, F)
    o.data.transform(Matrix.Translation((-x0, 0.0, 0.0)))
    o.data.update()
    s.o, s.x_shift = o, x0
    s.V, s.F = mesh_arrays(o)
    s.g = g = Grid(s.V, s.F, res)
    s.H = float(s.V[:, 2].max())
    s.W, s.D = float(np.ptp(s.V[:, 0])), float(np.ptp(s.V[:, 1]))
    s.size = max(s.H, s.W, s.D)
    s.minor = max(3, int(round(0.05 * s.H / g.h)))
    s.up, s.up_region = find_lobes(g, 2, False, s.minor)
    _clip_region(s.up, s.up_region, 2)
    s.down, s.down_region = find_lobes(g, 2, True, s.minor)
    _clip_region(s.down, s.down_region, 2)
    s.rmax = float(g.edt.max())
    total = float(g.S.sum()) * g.h ** 3
    # leg-like lobes: reach (nearly) to the ground, long enough, not a sliver, with thick body right above
    cands = []
    for lb in s.up:
        near = _depth_near(g, lb.base, 0.25 * s.H)
        lb.leg_like = (lb.closed and lb.tip[2] <= 0.12 * s.H and lb.length >= 0.06 * s.H
                       and lb.volume >= 0.0015 * total and near >= 0.4 * s.rmax)
        if lb.leg_like:
            cands.append(lb)
    floor = min((lb.tip[2] for lb in cands), default=0.0)
    cands = [lb for lb in cands if lb.tip[2] <= floor + 0.07 * s.H]
    # pair left and right legs by mirror position
    left = sorted([lb for lb in cands if lb.base[0] > 0], key=lambda lb: lb.base[1])
    right = [lb for lb in cands if lb.base[0] <= 0]
    s.pairs, used = [], set()
    for loose in (False, True):                      # second pass: staggered legs (a model caught mid-stride)
        for a in left:
            if a.id in used:
                continue
            best, cost = None, (0.3 if loose else 0.14) * s.size
            for b in right:
                if b.id in used:
                    continue
                c = abs(a.base[0] + b.base[0]) + abs(a.base[1] - b.base[1]) + 0.5 * abs(a.base[2] - b.base[2])
                if c < cost:
                    best, cost = b, c
            if best is not None:
                used.update((a.id, best.id))
                s.pairs.append((a, best))
    s.pairs.sort(key=lambda p: (p[0].base[1] + p[1].base[1]) / 2)          # front pair first
    # a leg with no partner still counts as a foot unless it sits on the midline (a trunk, a tail on the ground)
    s.odd_legs = [lb for lb in cands if lb.id not in used and abs(lb.base[0]) > 0.06 * s.size
                  and _depth_above(g, lb.base, 0.3 * s.H) >= 0.4 * s.rmax]
    s.feet = 2 * len(s.pairs) + len(s.odd_legs)
    return s


def _depth_above(g: Grid, P, height: float) -> float:
    """The largest depth-inside (voxels) in the column straight above point P, up to `height`."""
    i = g.index(P)
    top = min(g.shape[2], i[2] + int(height / g.h) + 1)
    sub = g.edt[max(0, i[0] - 3):i[0] + 4, max(0, i[1] - 3):i[1] + 4, i[2]:top]
    return float(sub.max()) if sub.size else 0.0


def _depth_near(g: Grid, P, radius: float) -> float:
    """The largest depth-inside (in voxels) within `radius` of point P."""
    r = radius / g.h
    c = (np.asarray(P, float) - g.lo) / g.h - 0.5
    lo = np.maximum(0, np.floor(c - r).astype(int))
    hi = np.minimum(g.shape, np.ceil(c + r).astype(int) + 1)
    sub = g.edt[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    return float(sub.max()) if sub.size else 0.0


def detect_body_type(s, hint: str = None) -> str:
    """quadruped: four feet on the ground. Two feet: a bat has big paired ears and thin legs, a bird has thin legs
    (leg thickness under a quarter of the body's), anything else is an upright biped. A hint overrides all of it.
    s is the Shape from analyse(), or a mesh object (it is analysed first)."""
    if not isinstance(s, Shape):
        s = analyse(s)
    if hint and hint != "auto":
        if hint not in BODY_TYPES:
            raise SystemExit(f"unknown body type {hint!r}; use one of {', '.join(BODY_TYPES)} or auto")
        return hint
    if len(s.pairs) >= 2:
        return "quadruped"
    if len(s.pairs) == 0:
        raise SystemExit("could not tell the body type: found no pair of legs standing on the ground "
                         f"({s.feet} leg-like parts); pass --type")
    L, R = s.pairs[0]
    base = (L.base + R.base) / 2
    body = _depth_near(s.g, (0.0, base[1], base[2] + 0.1 * s.H), 0.15 * s.H)
    thin = float(np.median(np.r_[L.depth, R.depth])) / max(body, 1.0)
    s.leg_thinness = thin
    if thin < 0.3 and _ear_pair(s, base[2] + 0.25 * (s.H - base[2]), 0.15 * s.H) is not None:
        return "bat"
    return "bird" if thin < 0.26 else "biped"


def _ear_pair(s: Shape, min_z: float, min_len: float):
    """The best left/right pair of lobes that stick up (ears), or None."""
    cands = [lb for lb in s.down if lb.closed and lb.length >= min_len and lb.base[2] >= min_z
             and abs(lb.base[0]) > 0.02 * s.size]
    best, best_v = None, 0.0
    for a in cands:
        for b in cands:
            if a.base[0] > 0 >= b.base[0]:
                c = abs(a.base[0] + b.base[0]) + abs(a.base[1] - b.base[1]) + abs(a.base[2] - b.base[2])
                v = min(a.volume, b.volume)
                if c < 0.12 * s.size and 0.4 < a.length / b.length < 2.5 and v > best_v:
                    best, best_v = (a, b), v
    return best


# ------------------------------------------------------------------ medial paths
class MedialPath:
    """A path through the solid: its voxels, their positions (lightly smoothed), arc length along it in model
    units and depth inside the mesh in voxels."""

    def __init__(self, g: Grid, nodes):
        self.nodes = np.asarray(nodes)
        pts = g.node_point(self.nodes)
        if len(pts) >= 7:
            pad = np.pad(pts, ((2, 2), (0, 0)), mode="edge")
            pts = np.stack([np.convolve(pad[:, i], np.ones(5) / 5, "valid") for i in range(3)], 1)
        self.pts = pts
        self.depth = g.depth[self.nodes].astype(float)
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        self.length = float(self.s[-1])

    def index(self, arc: float) -> int:
        return int(min(len(self.s) - 1, np.searchsorted(self.s, arc)))

    def reversed(self) -> "MedialPath":
        p = MedialPath.__new__(MedialPath)
        p.nodes, p.pts, p.depth = self.nodes[::-1], self.pts[::-1], self.depth[::-1]
        p.s, p.length = self.length - self.s[::-1], self.length
        return p


class Routes:
    """Medial paths from one voxel to anywhere (one Dijkstra, many paths)."""

    def __init__(self, g: Grid, P):
        self.g = g
        self.src = int(g.node_at(P)[0])
        self.dist, self.pred = dijkstra(g.graph(True), directed=False, indices=self.src, return_predecessors=True)

    def to(self, P) -> MedialPath:
        b = int(self.g.node_at(P)[0])
        nodes = [b]
        while nodes[-1] != self.src and self.pred[nodes[-1]] >= 0:
            nodes.append(int(self.pred[nodes[-1]]))
        return MedialPath(self.g, nodes[::-1])


# ------------------------------------------------------------------ template fitting
# where joints sit along a limb, as fractions of its length
LEG_KNEE, LEG_ANKLE = 0.47, 0.82          # from the hip joint towards the ground
WING_ELBOW, WING_WRIST = 0.40, 0.72       # from the shoulder towards the wing tip
ARM_ELBOW, ARM_WRIST = 0.48, 0.84
HIP_RISE = {"quadruped": 0.35, "biped": 0.5, "bird": 0.35, "bat": 0.35}   # hip joint height above the leg's top


class FitError(Exception):
    """The mesh cannot take this template at all (the reason is plain language for the owner)."""


class Fit:
    """A fitted template: joint positions, where each chain ends, the voxels each bone runs through (for
    skinning) and the measurements the validation gate reads."""

    def __init__(self, body_type: str):
        self.type = body_type
        self.joints: dict = {"Root": np.zeros(3)}
        self.ends: dict = {}                  # last bone of a chain -> where the chain ends (toe, tip, snout)
        self.sources: dict = {}               # bone -> voxel nodes of the segment it drives
        self.parts: list = []                 # limbs as (bones, voxel mask, gate voxel): see skin()
        self.measure: dict = {}
        self.notes: list = []
        self.problems: list = []
        self.warnings: list = []

    def add(self, name: str, point, nodes=None) -> None:
        self.joints[name] = np.asarray(point, float)
        if nodes is not None and len(nodes):
            self.sources[name] = np.concatenate([self.sources.get(name, np.zeros(0, int)), np.asarray(nodes, int)])

    def more(self, name: str, nodes) -> None:
        if len(nodes):
            self.sources[name] = np.concatenate([self.sources.get(name, np.zeros(0, int)), np.asarray(nodes, int)])


def fit_template(s: Shape, body_type: str) -> Fit:
    """Place the template's joints in the mesh. Landmarks: feet = ground lobes, hips / chest = the middle of the
    body above the legs, head = the forward-most (biped: top-most) mass, wing tips = the far end of the thin part
    lateral of the shoulder, tail = the far end of the thin part behind the hips, ears = paired lobes on top of
    the head. Joints in between sit on the medial path (the centre of every cross-section) at template fractions."""
    g = s.g
    f = Fit(body_type)
    legs = _choose_legs(s, body_type, f)
    quad = body_type == "quadruped"
    hind = [legs[p] for p in legs if p.startswith("Hind") or not quad]
    yh, zh = float(np.mean([lb.base[1] for lb in hind])), float(np.mean([lb.base[2] for lb in hind]))
    rise = {"quadruped": 1.0, "biped": 0.3, "bird": 0.5, "bat": 0.5}[body_type]
    hips = _body_centre(s, yh, zh, zh + rise * (s.H - zh), first_bulge=not quad)
    r_hips = Routes(g, hips)
    if quad:
        front = [legs[p] for p in legs if p.startswith("Front")]
        yf, zf = float(np.mean([lb.base[1] for lb in front])), float(np.mean([lb.base[2] for lb in front]))
        chest = _body_centre(s, yf, zf, s.H)
        if chest[1] > hips[1] - 0.08 * s.size:
            raise FitError("the front and hind legs are too close together to place a spine between them")
        spine = r_hips.to(chest)
        i = spine.index(0.5 * spine.length)
        f.add("Hips", spine.pts[0], spine.nodes[:i + 1])
        f.add("Spine", spine.pts[i], spine.nodes[i:])
        zmin = 0.6 * chest[2]
        cand = (np.abs(g.point(g.ijk)[:, 0]) < 0.12 * s.W) & (g.point(g.ijk)[:, 2] >= zmin)
        tip = _extreme(g, cand, FWD)
        r_chest = Routes(g, chest)
        head = r_chest.to(tip)
        i_neck, i_head, i_end = _neck_and_head(head, 0.3, 0.55)
        f.add("Chest", head.pts[0], head.nodes[:i_neck + 1])
    else:
        P = g.point(g.ijk)
        if body_type == "biped":
            top = hips[2] + 0.55 * (s.H - hips[2])
            centre = g.deepest_near((0.0, hips[1], (top + s.H) / 2), 0, box=(0.08 * s.W, 0.35 * s.D, (s.H - top) / 2))
            col = (np.abs(P[:, 0] - centre[0]) < 2 * g.h) & (np.abs(P[:, 1] - centre[1]) < 2 * g.h)
            tip = _extreme(g, col, UP)
        else:
            cand = (np.abs(P[:, 0]) < 0.12 * s.W) & (P[:, 2] >= hips[2])
            tip = _extreme(g, cand, FWD)
        body = r_hips.to(tip)
        i_n, i_head, i_end = _neck_and_head(body, 0.85 * 0.7, 0.7, first=0.3)
        arc = body.s[i_head]
        i_spine, i_chest, i_neck = body.index(0.3 * arc), body.index(0.6 * arc), body.index(0.85 * arc)
        f.add("Hips", body.pts[0], body.nodes[:i_spine + 1])
        f.add("Spine", body.pts[i_spine], body.nodes[i_spine:i_chest + 1])
        chest = body.pts[i_chest]
        f.add("Chest", chest, body.nodes[i_chest:i_neck + 1])
        r_chest = Routes(g, chest)
        head = body
    f.add("Neck", head.pts[i_neck], head.nodes[i_neck:i_head + 1])
    f.add("Head", head.pts[i_head], head.nodes[i_head:i_end + 1])
    f.ends["Head"] = head.pts[i_end]
    f.measure["body_radius"] = float(g.depth[r_hips.src]) * g.h
    head_centre = head.pts[i_head + int(np.argmax(head.depth[i_head:i_end + 1]))]

    for prefix, lb in legs.items():
        attach, routes = ("Chest", r_chest) if prefix.startswith("Front") else ("Hips", r_hips)
        _fit_leg(s, f, prefix, lb, attach, routes)
    d_hips, d_chest = g.geodesic([r_hips.src]), g.geodesic([r_chest.src])
    d_head = g.geodesic(g.node_at(head_centre))
    in_legs = np.isin(s.up_region[g.ijk[:, 0], g.ijk[:, 1], g.ijk[:, 2]], [lb.index for lb in legs.values()])
    if body_type in ("bird", "bat"):
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            _fit_wing(s, f, side, sign, r_chest, (d_chest < d_head) & ~in_legs)
    if body_type == "biped":
        _fit_arms(s, f, legs, r_chest, (d_chest < d_head) & (d_chest < d_hips) & ~in_legs)
    try:
        _fit_tail(s, f, r_hips, (d_hips <= d_chest) & ~in_legs)
    except Exception as exc:  # noqa: BLE001  (a tail is optional)
        f.notes.append(f"tail search failed ({type(exc).__name__}: {exc}); no tail bones")
    try:
        _fit_ears(s, f, head_centre)
    except Exception as exc:  # noqa: BLE001
        f.notes.append(f"ear search failed ({type(exc).__name__}: {exc}); no ear bones")
    _symmetrise(s, f)
    return f


def _choose_legs(s: Shape, body_type: str, f: Fit) -> dict:
    """prefix -> leg lobe. A quadruped takes the front-most and the rear-most pair, the others the pair nearest
    to the middle of the body."""
    f.measure["feet"] = s.feet
    if body_type == "quadruped":
        if len(s.pairs) < 2:
            raise FitError(f"a quadruped needs four separate legs on the ground; found {s.feet} "
                           "(legs fused together or to the belly, or the model is not standing)")
        (fl, fr), (hl, hr) = s.pairs[0], s.pairs[-1]
        return {"FrontLeft": fl, "FrontRight": fr, "HindLeft": hl, "HindRight": hr}
    if not s.pairs:
        raise FitError(f"a {body_type} needs two separate legs on the ground; found {s.feet}")
    ycom = float(s.g.point(s.g.ijk)[:, 1].mean())
    L, R = min(s.pairs, key=lambda p: abs((p[0].base[1] + p[1].base[1]) / 2 - ycom))
    return {"Left": L, "Right": R}


def _body_centre(s: Shape, y: float, zlo: float, zhi: float, first_bulge: bool = False) -> np.ndarray:
    """The deepest point of the body on the mirror plane, in the slab around y between two heights. With
    first_bulge the search stops at the first narrowing above the legs, so a big head on a small body (chibi
    proportions) is not taken for the body."""
    g = s.g
    if first_bulge:
        lo, hi = g.index((-2.5 * g.h, y - 0.04 * s.D, zlo)), g.index((2.5 * g.h, y + 0.04 * s.D, zhi))
        prof = g.edt[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1].max(axis=(0, 1))
        peak = 0
        for k in range(1, len(prof)):
            if prof[k] > prof[peak]:
                peak = k
            elif prof[k] < 0.8 * prof[peak] and k - peak >= 2:
                zhi = float(g.point((0, 0, lo[2] + k))[2])
                break
    return g.deepest_near((0.0, y, (zlo + zhi) / 2), 0, box=(2.5 * g.h, 0.04 * s.D, max(zhi - zlo, g.h) / 2))


def _extreme(g: Grid, mask: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """The middle of the solid voxels (among mask) that reach furthest in a direction."""
    idx = np.nonzero(mask)[0]
    if not len(idx):
        raise FitError("found no part of the model where the head should be")
    P = g.point(g.ijk[idx])
    reach = P @ direction
    far = P[reach >= reach.max() - 2.0 * g.h]
    return g.node_point(g.node_at(far.mean(0)))[0]


def _neck_and_head(path: MedialPath, neck_at: float, head_at: float, first: float = 0.1):
    """Indices of the neck joint, the head joint and the end of the head along a path that runs from the body to
    the tip of the head. The head joint goes to the narrowest place between body and head when there is one (a real
    neck), else to a fixed fraction; a thin tip beyond the head (a horn, a beak, a hat) is cut off the end."""
    n = len(path.s)
    d = np.convolve(np.pad(path.depth, 2, mode="edge"), np.ones(5) / 5, "valid")
    i0 = path.index(0.45 * path.length)
    i_h = i0 + int(np.argmax(d[i0:]))                     # the middle of the head
    i_end = n - 1
    for i in range(i_h, n):                               # cut the thin tip
        if d[i] < 0.4 * d[i_h]:
            i_end = i
            break
    a = path.index(first * path.length)
    i_n = a + int(np.argmin(d[a:i_h + 1])) if i_h > a else a
    if d[i_n] < 0.85 * d[i_h] and d[i_n] < 0.9 * d[a] and i_n > a:
        i_head = i_n
        i_neck = path.index(path.s[a] * 0.5 + path.s[i_n] * 0.5) if first > 0.2 else path.index(0.5 * path.s[i_n])
    else:
        length = path.s[i_end]
        i_neck, i_head = path.index(neck_at * length), path.index(head_at * length)
    i_head = min(max(i_head, 2), n - 2)
    return min(max(i_neck, 1), i_head - 1), i_head, max(i_end, i_head + 1)


def _fit_leg(s: Shape, f: Fit, prefix: str, lb: Lobe, attach: str, routes: Routes) -> None:
    """Hip, knee and ankle on the medial path from the foot up into the body. The hip joint sits inside the body
    above the leg's top, the foot bone ends at the front of the foot on the ground."""
    g = s.g
    low = lb.centres[min(len(lb) - 1, max(1, int(0.02 * s.H / g.h)))]
    ground = g.deepest_near(low, 0.03 * s.H)
    path = routes.to(ground).reversed()                   # foot -> attach joint
    top, joint = float(lb.base[2]), f.joints[attach]
    z_hip = top + HIP_RISE[f.type] * max(joint[2] - top, 0.0)
    above = np.nonzero(path.pts[:, 2] >= z_hip)[0]
    i_hip = int(above[0]) if len(above) else len(path.s) - 1
    i_hip = max(i_hip, 3)
    arc = path.s[i_hip]
    i_knee = min(path.index((1 - LEG_KNEE) * arc), i_hip - 1)
    i_ankle = max(1, min(path.index((1 - LEG_ANKLE) * arc), i_knee - 1))
    f.add(prefix + "UpperLeg", path.pts[i_hip], path.nodes[i_knee:i_hip + 1])
    f.add(prefix + "LowerLeg", path.pts[i_knee], path.nodes[i_ankle:i_knee + 1])
    ankle = path.pts[i_ankle]
    # the toe: the forward-most voxel of this leg below the ankle
    ijk = np.argwhere((s.up_region == lb.index))
    P = g.point(ijk)
    P = P[P[:, 2] <= max(ankle[2], 2 * g.h)]
    toe = np.array([ankle[0], ankle[1] - 0.05 * s.H, g.h])
    if len(P):
        front = P[P[:, 1] <= P[:, 1].min() + 1.5 * g.h]
        toe = np.array([front[:, 0].mean(), P[:, 1].min(), max(g.h, front[:, 2].min())])
    n = max(2, int(np.linalg.norm(toe - ankle) / g.h))
    line = g.node_at(ankle + (toe - ankle) * np.linspace(0, 1, n)[:, None])
    f.add(prefix + "Foot", ankle, np.r_[path.nodes[:i_ankle + 1], line])
    f.ends[prefix + "Foot"] = toe
    f.more(attach, path.nodes[i_hip:])                   # the stretch inside the body moves with the body
    at_top = np.nonzero(path.pts[:, 2] >= top)[0]
    gate = int(path.nodes[min(int(at_top[0]) if len(at_top) else i_hip, i_hip)])
    f.parts.append({"bones": [prefix + n for n in LEG], "mask": s.up_region == lb.index, "gate": gate})
    f.measure[prefix + "Leg"] = {"free": lb.length, "length": float(arc), "ground": float(lb.tip[2]),
                                 "thickness": float(np.median(lb.depth)) * g.h}


def _limb_from_tip(s: Shape, f: Fit, names: tuple, routes: Routes, tip, elbow: float, wrist: float, attach: str):
    """A three-bone side limb (wing or arm) on the medial path from the chest to its tip. The shoulder is where
    the path leaves the thick body for the thin limb. Returns (the path, the shoulder's index on it, the limb's
    thickness in voxels)."""
    path = routes.to(tip)
    n = len(path.s)
    thin = float(np.median(path.depth[n // 2:]))                          # the outer half is limb for sure
    limit = max(2.0 * thin, thin + 2.0)
    run = max(3, n // 12)
    i_sh = 0
    for i in range(n - run):                                              # the first stretch that stays thin
        if (path.depth[i:i + run] < limit).all():
            i_sh = max(i - 1, 0)
            break
    i_sh = min(i_sh, n - 4)
    arc = path.length - path.s[i_sh]
    i_el = max(i_sh + 1, path.index(path.s[i_sh] + elbow * arc))
    i_wr = max(i_el + 1, path.index(path.s[i_sh] + wrist * arc))
    f.add(names[0], path.pts[i_sh], path.nodes[i_sh:i_el + 1])
    f.add(names[1], path.pts[i_el], path.nodes[i_el:i_wr + 1])
    f.add(names[2], path.pts[i_wr], path.nodes[i_wr:])
    f.ends[names[2]] = path.pts[-1]
    f.more(attach, path.nodes[:i_sh + 1])
    return path, i_sh, thin


def _contact(g: Grid, part: np.ndarray, gate_point: np.ndarray, tip: np.ndarray) -> float:
    """The share of a limb's skin that lies against something that is not the limb (body, clothes, a tail),
    not counting the third nearest its own joint. Skin in contact is dragged along when the limb moves."""
    if not part.any():
        return 0.0
    skin_ = part & ~ndimage.binary_erosion(part)
    touch = skin_ & ndimage.binary_dilation(g.S & ~part, iterations=2)
    Q = g.point(np.argwhere(touch))
    away = np.linalg.norm(Q - gate_point, axis=1) > 0.3 * np.linalg.norm(tip - gate_point)
    return float(away.sum()) / max(int(skin_.sum()), 1)


def _straight_from(g: Grid, part: np.ndarray, origin: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Drop what hangs onto a thin part only by touching it (coat tails under a wing): inside the part, a real
    piece of it lies about as far from its joint in a straight line as along the part; something reached by a
    detour through a touching spot does not. Returns the piece that still holds voxel `keep`."""
    if not part.any():
        return part
    nodes = g.node[part]
    P = g.node_point(nodes)
    start = int(np.argmin(np.linalg.norm(P - origin, axis=1)))
    along = dijkstra(g.graph()[nodes][:, nodes], directed=False, indices=start) * g.h
    straight = np.linalg.norm(P - P[start], axis=1)
    ok = np.isfinite(along) & (straight >= 0.6 * along - 3 * g.h)
    out = np.zeros(g.shape, bool)
    ijk = g.ijk[nodes[ok]]
    out[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    lab, _ = ndimage.label(out, structure=np.ones((3, 3, 3), bool))
    k = lab[keep[0], keep[1], keep[2]]
    return lab == k if k else part


def _fit_wing(s: Shape, f: Fit, side: str, sign: float, r_chest: Routes, allowed: np.ndarray) -> None:
    """Wing tip = the lateral extreme on that side (not behind the body: that is the tail). The wing is the thin
    part connected to that point; when it hangs down or sweeps back, its far end from the shoulder is the tip
    instead. Three bones from the shoulder to the tip."""
    g = s.g
    P = g.point(g.ijk)
    hips = f.joints["Hips"]
    cand = allowed & (sign * P[:, 0] > 0.02 * s.size) & (P[:, 1] < hips[1] + 1.2 * f.measure["body_radius"])
    if not cand.any():
        raise FitError(f"found nothing on the {side.lower()} side that could be a wing")
    idx = np.nonzero(cand)[0]
    tip0 = P[idx[np.argmax(sign * P[idx, 0])]]
    names = tuple(side + n for n in WING)
    path, i_sh, thin = _limb_from_tip(s, f, names, r_chest, tip0, WING_ELBOW, WING_WRIST, "Chest")
    shoulder = path.pts[i_sh]
    limit = 2.0 * thin + 2.0
    r = int(math.ceil(limit))
    part = g.S & (ndimage.maximum_filter(g.edt, size=2 * r + 1) <= limit)       # no thick body within reach
    xs = g.point(np.stack([np.arange(g.shape[0])] * 3, 1))[:, 0]
    part[sign * xs < sign * shoulder[0] - 2 * g.h] = False                      # only what lies out from the shoulder
    lab, _ = ndimage.label(part, structure=np.ones((3, 3, 3), bool))
    t = g.index(tip0)
    wing = lab == lab[t[0], t[1], t[2]] if lab[t[0], t[1], t[2]] else np.zeros(g.shape, bool)
    wing = _straight_from(g, wing, shoulder, t)
    if wing.any():
        Q = g.point(np.argwhere(wing))
        tip = Q[np.argmax(np.linalg.norm(Q - shoulder, axis=1))]
        if np.linalg.norm(tip0 - shoulder) < 0.7 * np.linalg.norm(tip - shoulder):
            for n in names:
                f.sources.pop(n, None)
            path, i_sh, thin = _limb_from_tip(s, f, names, r_chest, tip, WING_ELBOW, WING_WRIST, "Chest")
    if wing.any():
        f.parts.append({"bones": list(names), "mask": wing, "gate": int(g.node_at(shoulder)[0]),
                        "blend": 3.0 * thin + 2.0})
    contact = _contact(g, wing, shoulder, path.pts[-1])
    shoulder, tip = path.pts[i_sh], path.pts[-1]
    reach = tip - shoulder
    f.measure[side + "Wing"] = {
        "length": float(path.length - path.s[i_sh]),                      # along the wing
        "reach": float(np.linalg.norm(reach)),                            # straight from shoulder to tip
        "lateral": float(sign * reach[0]),                                # how far the tip is out to the side
        "thickness": thin * g.h,
        "contact": contact}


def _fit_arms(s: Shape, f: Fit, legs: dict, r_chest: Routes, allowed: np.ndarray) -> None:
    """Arms: on each side the biggest lobe that hangs down beside the body and ends well above the ground (a
    hand). An arm found on one side only is mirrored; with none the arms are placed by proportion."""
    g = s.g
    leg_ids = {lb.id for lb in legs.values()}
    chest = f.joints["Chest"]
    hands, masks = {}, {}
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        cands = [lb for lb in s.up if lb.id not in leg_ids and lb.closed and sign * lb.base[0] > 0.04 * s.size
                 and 0.12 * s.H <= lb.tip[2] <= chest[2] and lb.length >= 0.06 * s.H
                 and lb.base[2] <= chest[2] + 0.15 * s.H and abs(lb.base[1] - chest[1]) < 0.3 * s.size]
        if cands:
            best = max(cands, key=lambda lb: lb.volume)
            hands[side], masks[side] = best.tip, s.up_region == best.index
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        other = "Right" if side == "Left" else "Left"
        names = tuple(side + n for n in ARM)
        if side not in hands and other in hands:
            mirrored = hands[other] * np.array([-1.0, 1.0, 1.0])
            snap = g.node_point(g.node_at(mirrored))[0]
            if np.linalg.norm(snap - mirrored) < 0.06 * s.size:
                hands[side] = snap
                ijk = g.index(g.point(np.argwhere(masks[other])) * np.array([-1.0, 1.0, 1.0]))
                masks[side] = np.zeros(g.shape, bool)
                masks[side][ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
                masks[side] &= g.S
                f.notes.append(f"the {side.lower()} arm is not separate from the body; its bones mirror the other arm")
        if side in hands:
            path, i_sh, thin = _limb_from_tip(s, f, names, r_chest, hands[side], ARM_ELBOW, ARM_WRIST, "Chest")
            f.measure[side + "Arm"] = {"length": float(path.length - path.s[i_sh]), "found": True,
                                       "contact": _contact(g, masks[side], path.pts[i_sh], path.pts[-1])}
            f.parts.append({"bones": list(names), "mask": masks[side], "gate": int(path.nodes[i_sh]),
                            "blend": 3.0 * thin + 2.0})
            continue
        # by proportion: shoulder at the side of the chest, the arm hanging down along the body
        row = g.index(chest)
        xs = np.nonzero(g.S[:, row[1], row[2]])[0]
        half = abs(float(g.point((xs.max() if sign > 0 else xs.min(), 0, 0))[0])) if len(xs) else 0.15 * s.W
        sh = g.deepest_near(chest + np.array([sign * 0.8 * half, 0.0, 0.0]), 3 * g.h)
        drop = 0.5 * (chest[2] - f.joints["Hips"][2]) + 0.05 * s.H
        el = g.deepest_near(sh + np.array([sign * 0.1 * half, 0.0, -drop]), 4 * g.h)
        wr = g.deepest_near(el + np.array([0.0, -0.3 * drop, -0.8 * drop]), 4 * g.h)
        for n, a, b in ((names[0], sh, el), (names[1], el, wr), (names[2], wr, wr + (wr - el) * 0.4)):
            k = max(2, int(np.linalg.norm(b - a) / g.h))
            f.add(n, a, g.node_at(a + (b - a) * np.linspace(0, 1, k)[:, None]))
        f.ends[names[2]] = g.node_point(g.node_at(wr + (wr - el) * 0.4))[0]
        f.measure[side + "Arm"] = {"length": float(np.linalg.norm(el - sh) + np.linalg.norm(wr - el)), "found": False}


def _fit_tail(s: Shape, f: Fit, r_hips: Routes, allowed: np.ndarray) -> None:
    """Tail tip = the point furthest (through the solid) from the hips among what lies behind them and is not a
    leg. The tail runs from where that path leaves the hip region and gets thin; 2-4 bones by its length."""
    g = s.g
    P = g.point(g.ijk)
    hips = f.joints["Hips"]
    ball = 1.15 * float(g.depth[r_hips.src]) * g.h
    behind = hips[1] + (0.5 * ball if f.type == "biped" else 0.0)
    d = g.geodesic([r_hips.src])
    cand = allowed & (P[:, 1] > behind) & np.isfinite(d) & (np.linalg.norm(P - hips, axis=1) > ball)
    if "LeftWingUpper" in f.joints:                       # a wing's trailing edge is not a tail: stay between the wings
        width = max(abs(f.joints["LeftWingUpper"][0]), abs(f.joints["RightWingUpper"][0]))
        cand &= np.abs(P[:, 0]) < 0.8 * width + 0.02 * s.size
    if not cand.any():
        return
    idx = np.nonzero(cand)[0]
    tip = P[idx[np.argmax(d[idx])]]
    path = r_hips.to(tip)
    out = np.nonzero(np.linalg.norm(path.pts - hips, axis=1) > ball)[0]
    if not len(out):
        return
    i0 = int(out[0])
    body = float(g.depth[r_hips.src])
    thin = np.nonzero((path.depth[i0:] <= 0.55 * body) | (np.linalg.norm(path.pts[i0:] - hips, axis=1) > 1.6 * ball))[0]
    if not len(thin):
        return
    i0 += int(thin[0])
    away = path.pts[i0] - hips
    if away[1] < 0.25 * np.linalg.norm(away):             # a tail leaves the hips backwards (not a pack on the back)
        return
    length = path.length - path.s[i0]
    f.measure["tail"] = {"length": float(length), "thickness": float(np.median(path.depth[i0:])) * g.h}
    if length < 0.14 * s.H or np.median(path.depth[i0:]) > 0.8 * body:
        return
    count = 2 if length < 0.3 * s.H else 3 if length < 0.6 * s.H else 4
    cuts = [path.index(path.s[i0] + length * k / count) for k in range(count + 1)]
    for k in range(count):
        f.add(f"Tail{k + 1}", path.pts[cuts[k]], path.nodes[cuts[k]:cuts[k + 1] + 1])
    f.ends[f"Tail{count}"] = path.pts[-1]
    f.more("Hips", path.nodes[:i0 + 1])


def _fit_ears(s: Shape, f: Fit, head_centre: np.ndarray) -> None:
    """Ears: the biggest left/right pair of lobes that stick up from the head. One bone each."""
    g = s.g
    pair = _ear_pair(s, f.joints["Head"][2] - 0.05 * s.H, 0.07 * s.H)
    if pair is None:
        return
    reach = 2.5 * float(g.depth[g.node_at(head_centre)[0]]) * g.h + 0.05 * s.size
    if any(np.linalg.norm((lb.base - head_centre)[:2]) > reach for lb in pair):
        return                                                # not on the head (wing tips, a raised tail)
    for name, lb in zip(("LeftEar", "RightEar"), pair):
        base = g.deepest_near(lb.base, 2.5 * g.h)
        tip = g.node_point(g.node_at(lb.tip))[0]
        k = max(2, int(np.linalg.norm(tip - base) / g.h))
        f.add(name, base, g.node_at(base + (tip - base) * np.linspace(0, 1, k)[:, None]))
        f.ends[name] = tip
        f.more("Head", g.node_at(base + (head_centre - base) * np.linspace(0, 1, 12)[:, None]))


def _inside_point(g: Grid, p: np.ndarray) -> np.ndarray:
    """p if it is at least a voxel and a half inside the mesh, else the deepest point right next to it."""
    i = g.index(p)
    return p if g.edt[i[0], i[1], i[2]] >= 1.5 else g.deepest_near(p, 2.5 * g.h)


def _symmetrise(s: Shape, f: Fit) -> None:
    """Make left and right joints mirror images where the mesh allows it (they are averaged when they already
    agree within 6% of the model size), put the spine on the mirror plane, and keep every joint inside."""
    g, mirror = s.g, np.array([-1.0, 1.0, 1.0])
    f.asymmetry = {}
    for store in (f.joints, f.ends):
        for name in list(store):
            if "Left" not in name:
                continue
            other = name.replace("Left", "Right")
            if other not in store:
                continue
            a, b = store[name], store[other] * mirror
            gap = float(np.linalg.norm(a - b))
            if store is f.joints:
                f.asymmetry[name] = gap
            if gap < 0.06 * s.size:
                mid = (a + b) / 2
                store[name], store[other] = mid, mid * mirror
    for name in ("Hips", "Spine", "Chest", "Neck", "Head"):
        if abs(f.joints[name][0]) < 0.04 * s.size:
            f.joints[name] = f.joints[name] * np.array([0.0, 1.0, 1.0])
    for name in f.joints:
        if name != "Root":
            f.joints[name] = _inside_point(g, f.joints[name])


# ------------------------------------------------------------------ armature
def build_armature(s: Shape, f: Fit, name: str = "Armature"):
    """The Blender armature for a fit. Every bone has the same rest orientation (see UPRIGHT): it points straight
    up with roll 0, only the joint positions differ. Root sits at the origin and deforms nothing."""
    data = bpy.data.armatures.new(name)
    rig = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(rig)
    rb.select_only([rig])
    bpy.ops.object.mode_set(mode="EDIT")
    length = 0.04 * s.size
    made = {}
    for bone, parent in template_bones(f.type, set(f.joints)):
        if bone not in f.joints or (parent is not None and parent not in made):
            continue
        b = data.edit_bones.new(bone)
        b.head = Vector(f.joints[bone])
        b.tail = b.head + Vector((0.0, 0.0, length))
        b.roll = 0.0
        if parent:
            b.parent = made[parent]
            b.use_connect = False
        made[bone] = b
    bpy.ops.object.mode_set(mode="OBJECT")
    data.bones["Root"].use_deform = False
    for b in data.bones:                                   # the same-orientation promise, checked
        if np.abs(np.array(b.matrix_local.to_3x3()) - UPRIGHT).max() > 1e-4:
            raise RuntimeError(f"bone {b.name} does not have the template's rest orientation")
    return rig


# ------------------------------------------------------------------ skinning
def bone_part(name: str) -> str:
    """The body part a bone belongs to: torso, head, tail, or one limb / ear (e.g. FrontLeftLeg, LeftWing)."""
    if name in ("Hips", "Spine", "Chest", "Neck"):
        return "torso"
    if name in ("Head", "Jaw"):
        return "head"
    if name.startswith("Tail"):
        return "tail"
    for key, part in (("Leg", "Leg"), ("Foot", "Leg"), ("Arm", "Arm"), ("Hand", "Arm"), ("Wing", "Wing"), ("Ear", "Ear")):
        if key in name:
            return name[:name.index(key)].replace("Upper", "").replace("Lower", "") + part
    return "torso"


def _allowed(bones: list) -> np.ndarray:
    """allowed[i, j]: may bone j move a vertex whose nearest bone is i? A limb's vertices follow that limb and the
    torso only (never the other legs, the tail or the head); torso and head vertices follow the torso, the head,
    the first tail bone, the ears and the first bone of each limb; a tail follows the tail and the hips."""
    part = [bone_part(b) for b in bones]
    first = {"UpperLeg", "UpperArm", "WingUpper"}
    ok = np.zeros((len(bones), len(bones)), bool)
    for i, pi in enumerate(part):
        for j, (bj, pj) in enumerate(zip(bones, part)):
            if pi == pj:
                ok[i, j] = True
            elif pi in ("torso", "head"):
                ok[i, j] = pj in ("torso", "head") or bj == "Tail1" or pj.endswith("Ear") or any(bj.endswith(x) for x in first)
            elif pi == "tail":
                ok[i, j] = bj in ("Hips", "Spine")
            elif pi.endswith("Ear"):
                ok[i, j] = bj == "Head"
            else:
                ok[i, j] = pj == "torso"
    return ok


def skin(s: Shape, f: Fit, rig, falloff: float = 0.25, smooth: int = 3) -> dict:
    """Voxel-geodesic skin weights. Every bone's distance to every vertex is measured through the solid voxel
    model (so a leg next to another leg, or a wing lying near the body, is far away), which does not care about
    holes, inner faces or loose slivers in the mesh. A vertex takes the bones that are about as near as its
    nearest one (weights fall off with the distance ratio), limited by the part masks of _allowed and by side
    (left bones do not reach across the mirror plane), smoothed over the surface, cut to 4 influences and
    normalised. Root gets nothing. Pieces not connected to the body copy the nearest connected vertex."""
    g, o = s.g, s.o
    V = s.V
    bones = [b.name for b in rig.data.bones if b.use_deform]
    D = np.empty((len(bones), len(V)), np.float32)
    vnode = g.node_at(V)
    vox = g.index(V)
    parts = [dict(p, inside=p["mask"][vox[:, 0], vox[:, 1], vox[:, 2]], reach=g.geodesic([p["gate"]])[vnode])
             for p in f.parts]
    for i, b in enumerate(bones):
        src = f.sources.get(b)
        if src is None or not len(src):
            src = g.node_at(f.joints[b])
        dist = g.geodesic(src)
        D[i] = dist[vnode]
        # A limb that touches the body or another limb must not pass motion through the contact: between a limb
        # and the rest, distance is measured through the limb's gate (hip, shoulder), never across the touching skin.
        for p in parts:
            via_gate = dist[p["gate"]] + p["reach"]
            if b in p["bones"]:
                out = ~p["inside"]
                ijk = g.ijk[src]
                beyond = src[~p["mask"][ijk[:, 0], ijk[:, 1], ijk[:, 2]]]         # the bone's stretch inside the body
                direct = g.geodesic(beyond)[vnode][out] if len(beyond) else np.inf
                D[i, out] = np.maximum(D[i, out], np.minimum(direct, via_gate[out]))
            else:
                D[i, p["inside"]] = np.maximum(D[i, p["inside"]], via_gate[p["inside"]])
    lost = ~np.isfinite(D).all(axis=0)
    if lost.all():
        raise RuntimeError("no vertex is connected to the skeleton")
    if lost.any():                                         # loose slivers: the nearest connected vertex
        from scipy.spatial import cKDTree
        good = np.nonzero(~lost)[0]
        _, k = cKDTree(V[good]).query(V[lost])
        D[:, lost] = D[:, good[k]]
    dmin = np.maximum(D.min(axis=0), 1.5)
    W = np.exp(-(D / dmin - 1.0) / falloff).astype(np.float64)
    allowed = _allowed(bones)
    nearest = D.argmin(axis=0)
    mask = allowed[nearest].T.astype(np.float64)                         # bones x vertices
    margin = 0.015 * s.size
    for j, b in enumerate(bones):                                        # side masks, with a short ramp
        if "Left" in b:
            mask[j] *= np.clip((V[:, 0] + margin) / (2 * margin), 0.0, 1.0)
        elif "Right" in b:
            mask[j] *= np.clip((-V[:, 0] + margin) / (2 * margin), 0.0, 1.0)
    # thin sheets that hug the body (a cape, coat tails, a vest's edge) follow the torso and head only, or every
    # arm or leg swinging past would drag them along; limbs, ears and tails themselves are exempt
    limb = np.zeros(len(V), bool)
    for p in parts:
        limb |= p["inside"]
    part = np.array([bone_part(b) for b in bones])
    core = np.isin(part, ("torso", "head"))
    exempt = limb | np.isin(part[nearest], [x for x in set(part) if x == "tail" or x.endswith("Ear")])
    thick = [np.median(g.depth[f.sources[b]]) for b in bones if not core[bones.index(b)] and b in f.sources
             and part[bones.index(b)].endswith(("Leg", "Arm"))]
    r = float(np.clip(0.6 * min(thick, default=3.0), 1.5, 4.0))
    k = int(math.ceil(r))
    sheet = (ndimage.maximum_filter(g.edt, size=2 * k + 1) <= r)[vox[:, 0], vox[:, 1], vox[:, 2]] & ~exempt
    mask[np.ix_(~core, sheet)] = 0.0
    # a wing or an arm is a thin thing on a big body: outside the limb its bones reach only a few limb
    # thicknesses from the shoulder, or half the chest would follow every wing beat
    for p in parts:
        if p.get("blend"):
            fade = np.clip(1.0 - p["reach"] / p["blend"], 0.0, 1.0)
            fade[p["inside"]] = 1.0
            for b in p["bones"]:
                mask[bones.index(b)] *= fade
    W *= mask
    # smooth over the welded surface (UV seams and duplicate vertices must stay together)
    key = np.round(V / (1e-5 * s.size)).astype(np.int64)
    _, weld = np.unique(key, axis=0, return_inverse=True)
    weld = weld.ravel()
    n = int(weld.max()) + 1
    e = np.concatenate([s.F[:, [0, 1]], s.F[:, [1, 2]], s.F[:, [2, 0]]])
    a, b_ = weld[e[:, 0]], weld[e[:, 1]]
    A = csr_matrix((np.ones(2 * len(a)), (np.r_[a, b_], np.r_[b_, a])), shape=(n, n))
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    count = np.bincount(weld, minlength=n)
    Ww = np.stack([np.bincount(weld, w, minlength=n) / count for w in W])          # per welded vertex
    Mw = np.stack([np.bincount(weld, m, minlength=n) / count for m in mask])
    for _ in range(smooth):
        Ww = 0.5 * Ww + 0.5 * (A @ Ww.T).T / deg
        Ww *= Mw
    Ww /= np.maximum(Ww.sum(axis=0), 1e-12)
    # at most 4 influences, normalised
    order = np.argsort(-Ww, axis=0)[:MAX_INFLUENCES]
    top = np.take_along_axis(Ww, order, axis=0)
    top[top < 0.02 * top[0]] = 0.0
    top /= top.sum(axis=0)
    o.vertex_groups.clear()
    groups = [o.vertex_groups.new(name=b) for b in bones]
    for vi in range(len(V)):
        k = weld[vi]
        for r in range(MAX_INFLUENCES):
            w = float(top[r, k])
            if w > 0.0:
                groups[int(order[r, k])].add([vi], w, "REPLACE")
    for mod in [m for m in o.modifiers if m.type == "ARMATURE"]:
        o.modifiers.remove(mod)
    mod = o.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    o.parent = rig
    s.skin_bones, s.skin_index, s.skin_weight = bones, order[:, weld].T, top[:, weld].T      # per vertex, 4 each
    return {"loose_vertices": int(lost.sum()), "bones": bones, "sheet_vertices": int(sheet.sum()),
            "vertices_per_bone": {b: int((order[0] == i).sum()) for i, b in enumerate(bones)}}


# ------------------------------------------------------------------ poses (forward kinematics in model axes)
def _rot(axis, deg: float) -> np.ndarray:
    return np.array(Matrix.Rotation(math.radians(deg), 3, Vector(axis)))


def pitch(deg: float) -> np.ndarray:
    """Nose down (a leg or arm hanging down swings BACK) for positive angles."""
    return _rot((1, 0, 0), deg)


def yaw(deg: float) -> np.ndarray:
    """Turn to the model's left for positive angles."""
    return _rot((0, 0, 1), deg)


def roll(deg: float) -> np.ndarray:
    """Left side down for positive angles."""
    return _rot((0, 1, 0), deg)


def _aim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation that turns direction a into direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    n = float(np.linalg.norm(axis))
    if n < 1e-9:
        return np.eye(3)
    return np.array(Matrix.Rotation(math.atan2(n, float(a @ b)), 3, Vector(axis / n)))


def key(t: float, points: list) -> float:
    """A value that eases through (time, value) points; t in 0..1."""
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t <= t1:
            u = min(max((t - t0) / max(t1 - t0, 1e-9), 0.0), 1.0)
            return v0 + (v1 - v0) * u * u * (3 - 2 * u)
    return points[-1][1]


def wave(t: float, shift: float = 0.0) -> float:
    return math.sin(2 * math.pi * (t - shift))


class Skeleton:
    """The fitted skeleton as numbers: rest joints, parents, limb sizes, and the skin for moving the mesh in
    numpy (ground contact in the death clips, wing-tip travel)."""

    def __init__(self, s: Shape, f: Fit, rig):
        self.type, self.H, self.size = f.type, s.H, s.size
        self.names = [b.name for b in rig.data.bones]                     # parents come first
        self.parent = {b.name: (b.parent.name if b.parent else None) for b in rig.data.bones}
        self.rest = {n: np.array(rig.data.bones[n].head_local) for n in self.names}
        self.ends = {k: np.asarray(v, float) for k, v in f.ends.items()}
        self.legs = {}
        for prefix in leg_prefixes(f.type):
            h, k, a = (self.rest[prefix + n] for n in LEG)
            self.legs[prefix] = {"hip": h, "knee": k, "ankle": a, "l1": float(np.linalg.norm(k - h)),
                                 "l2": float(np.linalg.norm(a - k)), "drop": float(h[2] - a[2]),
                                 "front": prefix.startswith("Front")}
        self.leg_length = min(v["drop"] for v in self.legs.values())
        self.wings = {}
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            if side + "WingUpper" in self.rest:
                d = self.ends[side + "WingTip"] - self.rest[side + "WingUpper"]
                self.wings[side] = {"sign": sign, "rest_lift": math.degrees(math.atan2(d[2], abs(d[0]) + 1e-9)),
                                    "span": float(np.linalg.norm(d)),
                                    "spread": abs(float(d[0])) / max(float(np.linalg.norm(d)), 1e-9)}
        self.tail = [n for n in self.names if n.startswith("Tail")]
        self.V = s.V
        idx = {b: i for i, b in enumerate(self.names)}
        self.skin_bone = np.array([idx[b] for b in s.skin_bones])[s.skin_index]       # vertices x 4
        self.skin_weight = s.skin_weight
        self.wing_up, self.wing_down = 46.0, -34.0         # the flap's extremes, degrees above the horizontal
        if self.wings:
            self._wing_limits(s, f)

    def _wing_limits(self, s: Shape, f: Fit) -> None:
        """Pull the flap's extremes in until the wings no longer pass through the body, head or ears there."""
        g = s.g
        blocked = g.S & (g.edt >= 2.0)
        for part in f.parts:
            if "Wing" in part["bones"][0]:
                blocked &= ~ndimage.binary_dilation(part["mask"], iterations=2)
        wing = np.array(["Wing" in self.names[b] for b in self.skin_bone[:, 0]])
        if not wing.any():
            return

        def through(lift: float, bend: float) -> float:
            pose = Pose(self)
            _wings(self, pose, upper=lift, lower=bend, tip=0.3 * bend)
            i = g.index(self.deform(pose)[wing])
            return float(blocked[i[:, 0], i[:, 1], i[:, 2]].mean())

        # the highest / lowest stroke that is not clearly worse than a small one (some wings cut into a coat or
        # an ear whatever they do: pulling the stroke in would cost the flap and gain nothing)
        ups = [(lift, through(lift, 15.0)) for lift in (46.0, 42.0, 38.0, 34.0, 30.0, 26.0, 22.0, 18.0)]
        self.wing_up = next(lift for lift, x in ups if x <= ups[-1][1] + 0.02)
        downs = [(lift, through(lift, -15.0)) for lift in (-34.0, -30.0, -26.0, -22.0, -18.0, -14.0, -10.0)]
        self.wing_down = next(lift for lift, x in downs if x <= downs[-1][1] + 0.02)

    def has(self, bone: str) -> bool:
        return bone in self.rest

    def deform(self, pose: "Pose") -> np.ndarray:
        """The mesh's vertices in a pose (linear blend skinning, the same as Blender's armature modifier)."""
        A, P = pose.solve()
        R = np.stack([A[n] for n in self.names])
        T = np.stack([P[n] - A[n] @ self.rest[n] for n in self.names])
        out = np.zeros_like(self.V)
        for k in range(self.skin_bone.shape[1]):
            b = self.skin_bone[:, k]
            out += self.skin_weight[:, k:k + 1] * (np.einsum("vij,vj->vi", R[b], self.V) + T[b])
        return out


class Pose:
    """One pose: per bone a rotation in model axes relative to its parent's posed frame, plus offsets."""

    def __init__(self, sk: Skeleton):
        self.sk, self.R, self.T = sk, {}, {}
        self.slide = 0.0                                   # how far planted feet missed their targets

    def rot(self, bone: str, R: np.ndarray) -> None:
        if self.sk.has(bone):
            self.R[bone] = self.R.get(bone, np.eye(3)) @ R

    def move(self, bone: str, offset) -> None:
        if self.sk.has(bone):
            self.T[bone] = self.T.get(bone, np.zeros(3)) + np.asarray(offset, float)

    def frame(self, bone: str):
        """(world rotation, world joint position) of a bone in this pose."""
        chain = []
        while bone is not None:
            chain.append(bone)
            bone = self.sk.parent[bone]
        A, P, prev = np.eye(3), np.zeros(3), None
        for b in reversed(chain):
            step = self.sk.rest[b] - (self.sk.rest[prev] if prev else 0.0) + self.T.get(b, 0.0)
            P = P + A @ step
            A = A @ self.R.get(b, np.eye(3))
            prev = b
        return A, P

    def solve(self):
        A, P = {}, {}
        for b in self.sk.names:
            p = self.sk.parent[b]
            Ap, Pp = (A[p], P[p]) if p else (np.eye(3), np.zeros(3))
            P[b] = Pp + Ap @ (self.sk.rest[b] - (self.sk.rest[p] if p else 0.0) + self.T.get(b, 0.0))
            A[b] = Ap @ self.R.get(b, np.eye(3))
        return A, P

    def plant(self, prefix: str, ankle, knee_forward: bool, foot_pitch: float = 0.0, on_ground: bool = True) -> None:
        """Two-bone IK: put this leg's ankle at a point (model space). The knee bends forward or backward; the
        foot keeps level apart from foot_pitch (toe down for positive)."""
        leg = self.sk.legs[prefix]
        up, low, foot = (prefix + n for n in LEG)
        for b in (up, low, foot):
            self.R.pop(b, None)
        Ap, hip = self.frame(up)
        d = np.asarray(ankle, float) - hip
        dist = float(np.linalg.norm(d))
        reach = min(max(dist, abs(leg["l1"] - leg["l2"]) + 1e-5), (leg["l1"] + leg["l2"]) * 0.999)
        if on_ground:
            self.slide = max(self.slide, abs(dist - reach))
        d = d / max(dist, 1e-9)
        pole = np.array([0.0, -1.0, 0.0]) if knee_forward else np.array([0.0, 1.0, 0.0])
        pole = pole - d * float(pole @ d)
        pole /= max(float(np.linalg.norm(pole)), 1e-9)
        cos_a = (leg["l1"] ** 2 + reach ** 2 - leg["l2"] ** 2) / (2 * leg["l1"] * reach)
        ang = math.acos(min(max(cos_a, -1.0), 1.0))
        knee = hip + leg["l1"] * (math.cos(ang) * d + math.sin(ang) * pole)
        A_up = _aim(Ap @ (leg["knee"] - leg["hip"]), knee - hip) @ Ap
        A_low = _aim(A_up @ (leg["ankle"] - leg["knee"]), hip + d * reach - knee) @ A_up
        self.R[up] = Ap.T @ A_up
        self.R[low] = A_up.T @ A_low
        self.R[foot] = A_low.T @ pitch(foot_pitch)


# ------------------------------------------------------------------ clip library
def _gait(sk: Skeleton, pose: Pose, t: float, phases: dict, duty: float, stride: float, lift: float) -> None:
    """Plant every leg on its foot target. A foot on the ground moves straight back at constant speed (the
    in-place version of standing still on the ground while the body travels), then swings forward in an arc."""
    for prefix, leg in sk.legs.items():
        ph = (t + phases[prefix]) % 1.0
        target = leg["ankle"].copy()
        toe = 0.0
        if ph < duty:
            target[1] += stride * (ph / duty - 0.5)
        else:
            u = (ph - duty) / (1 - duty)
            v = stride * (1 - duty) / duty                 # the ground's speed, per unit of swing time
            # cubic that leaves and lands with the ground's speed, so the foot never jerks
            h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
            target[1] += h00 * stride * 0.5 + h10 * v + h01 * -stride * 0.5 + h11 * v
            target[2] += lift * math.sin(math.pi * u) ** 1.5
            toe = 25.0 * math.sin(math.pi * u) * (1 - u)
        knee_forward = leg["front"] if sk.type == "quadruped" else sk.type == "biped"
        pose.plant(prefix, target, knee_forward, toe, on_ground=ph < duty)


def _stand(sk: Skeleton, pose: Pose) -> None:
    """Keep every foot where it stands at rest while the body moves."""
    for prefix, leg in sk.legs.items():
        knee_forward = leg["front"] if sk.type == "quadruped" else sk.type == "biped"
        pose.plant(prefix, leg["ankle"], knee_forward)


def _tail(pose: Pose, t: float, swing: float, lag: float = 0.12, lift: float = 0.0) -> None:
    """A wave running down the tail (each bone lags the one before). swing and lift are for the whole tail:
    they are shared out over its bones, so a four-bone tail does not whip twice as far as a two-bone one."""
    n = max(len(pose.sk.tail), 1)
    for k, bone in enumerate(pose.sk.tail):
        pose.rot(bone, yaw(swing / n * wave(t, lag * (k + 1))) @ pitch(-lift / n))


def _ears(pose: Pose, t: float, at: float = 0.35, amount: float = 14.0) -> None:
    flick = math.exp(-((t - at) / 0.05) ** 2) - 0.6 * math.exp(-((t - at - 0.09) / 0.05) ** 2)
    pose.rot("LeftEar", roll(amount * flick))
    pose.rot("RightEar", roll(-amount * flick))


def _breathe(pose: Pose, t: float, amount: float = 1.0) -> None:
    b = wave(t)
    pose.move("Hips", (0, 0, -0.004 * pose.sk.H * amount * (1 + b)))
    pose.rot("Spine", pitch(0.8 * amount * b))
    pose.rot("Chest", pitch(-1.6 * amount * b))
    pose.rot("Neck", pitch(1.2 * amount * wave(t, 0.1)))


def _stride(sk: Skeleton, wanted: float):
    """(stride, hip drop): the longest stride up to `wanted` that every leg can reach with the hips lowered by at
    most a quarter of the leg, and how far the hips must come down for it."""
    stride, legs = wanted, []
    for leg in sk.legs.values():
        full = (leg["l1"] + leg["l2"]) * 0.985
        dx, dy, dz = leg["hip"] - leg["ankle"]
        legs.append((full, dx, abs(dy), dz))
        room = full ** 2 - dx ** 2 - (0.75 * dz) ** 2
        stride = min(stride, 2 * (math.sqrt(max(room, 0.0)) - abs(dy)))
    stride = max(stride, 0.1 * wanted)
    drop = 0.0
    for full, dx, dy, dz in legs:
        drop = max(drop, dz - math.sqrt(max(full ** 2 - dx ** 2 - (dy + stride / 2) ** 2, 1e-12)))
    return stride, drop + 0.03 * sk.leg_length


# ---- quadruped
def quad_idle(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    _breathe(p, t)
    p.rot("Neck", yaw(4 * wave(t, 0.05)))
    p.rot("Head", yaw(7 * wave(t)) @ pitch(2.0 * wave(2 * t)))
    _tail(p, t, 22.0)
    _ears(p, t)
    _stand(sk, p)
    return p


def quad_walk(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    stride, drop = _stride(sk, 0.5 * sk.leg_length)
    p.move("Hips", (0.006 * sk.H * wave(t, 0.1), 0, -drop + 0.03 * sk.leg_length * math.cos(4 * math.pi * t)))
    p.rot("Hips", roll(2.0 * wave(t)) @ yaw(2.5 * wave(t, 0.25)))
    p.rot("Spine", yaw(-2.5 * wave(t, 0.25)))
    p.rot("Chest", yaw(-2.5 * wave(t, 0.25)) @ roll(-3.0 * wave(t)))
    p.rot("Neck", pitch(2.5 * math.cos(4 * math.pi * t)) @ yaw(1.5 * wave(t, 0.25)))
    p.rot("Head", pitch(-2.0 * math.cos(4 * math.pi * t)) @ yaw(1.5 * wave(t, 0.25)))
    _tail(p, t, 28.0, lift=-4.0)
    _ears(p, t, 0.6, 6.0)
    phases = {"HindLeft": 0.0, "FrontLeft": 0.75, "HindRight": 0.5, "FrontRight": 0.25}
    _gait(sk, p, t, phases, duty=0.64, stride=stride, lift=0.2 * sk.leg_length)
    return p


def quad_run(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    stride, drop = _stride(sk, 0.85 * sk.leg_length)
    bounce = math.cos(4 * math.pi * (t - 0.06))
    p.move("Hips", (0, 0, -drop - 0.07 * sk.leg_length * (1 - bounce)))
    p.rot("Hips", pitch(2.0 + 2.0 * wave(2 * t)) @ roll(1.5 * wave(t)))
    p.rot("Spine", pitch(-1.5 * wave(2 * t)))
    p.rot("Chest", pitch(-2.0 * wave(2 * t)) @ roll(-2.0 * wave(t)))
    p.rot("Neck", pitch(4.0 + 3.0 * bounce))
    p.rot("Head", pitch(-3.0 * bounce))
    _tail(p, 2 * t, 12.0, lag=0.15, lift=16.0)
    p.rot("LeftEar", pitch(-8.0 + 5 * bounce))
    p.rot("RightEar", pitch(-8.0 + 5 * bounce))
    phases = {"FrontLeft": 0.0, "HindRight": 0.05, "FrontRight": 0.5, "HindLeft": 0.55}
    _gait(sk, p, t, phases, duty=0.42, stride=stride, lift=0.32 * sk.leg_length)
    return p


def quad_attack(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    w = key(t, [(0, 0), (0.3, -1), (0.48, 1), (0.66, 0.7), (1, 0)])       # -1 wound up, +1 at full lunge
    back, go = max(-w, 0.0), max(w, 0.0)
    p.move("Hips", (0, (0.05 * back - 0.13 * go) * sk.H, -(0.03 * back + 0.04 * go) * sk.H))
    p.rot("Hips", pitch(-3 * back + 5 * go))
    p.rot("Spine", pitch(-3 * back + 4 * go))
    p.rot("Chest", pitch(-4 * back + 6 * go))
    p.rot("Neck", pitch(-12 * back + 4 * go))
    p.rot("Head", pitch(-10 * back + 9 * go * key(t, [(0, 1), (0.48, 1), (0.56, -0.6), (0.7, 1), (1, 1)])))
    p.rot("Jaw", pitch(18 * key(t, [(0, 0), (0.3, 1), (0.5, 1), (0.56, 0), (1, 0)])))
    _tail(p, t, 10.0, lift=24 * go - 10 * back)
    p.rot("LeftEar", pitch(-14 * abs(w)))
    p.rot("RightEar", pitch(-14 * abs(w)))
    _stand(sk, p)
    return p


def quad_hit(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    w = key(t, [(0, 0), (0.22, 1), (0.55, 0.35), (1, 0)])
    p.move("Hips", (-0.02 * sk.H * w, 0.07 * sk.H * w, -0.03 * sk.H * w))
    p.rot("Hips", roll(-4 * w))
    p.rot("Spine", pitch(-4 * w))
    p.rot("Chest", pitch(-6 * w) @ yaw(6 * w))
    p.rot("Neck", pitch(-10 * w) @ yaw(10 * w))
    p.rot("Head", yaw(14 * w) @ roll(-10 * w))
    _tail(p, t, 0.0, lift=-20 * w)
    p.rot("LeftEar", pitch(16 * w))
    p.rot("RightEar", pitch(16 * w))
    _stand(sk, p)
    return p


def _on_ground(sk: Skeleton, p: Pose) -> Pose:
    """Lift or lower the whole pose so its lowest point rests on the ground."""
    p.move("Hips", (0, 0, -float(sk.deform(p)[:, 2].min())))
    return p


def quad_death(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    stagger = key(t, [(0, 0), (0.15, 1), (0.35, 0.4), (1, 0)])
    fall = key(t, [(0, 0), (0.2, 0), (0.62, 1.06), (0.76, 0.97), (1, 1)])        # with a small bounce
    limp = key(t, [(0, 0), (0.3, 0), (0.8, 1), (1, 1)])
    p.move("Hips", (0.05 * sk.H * fall, 0.04 * sk.H * stagger, 0))
    p.rot("Hips", roll(84 * fall) @ pitch(-4 * stagger))
    p.rot("Spine", yaw(-4 * limp) @ pitch(-3 * stagger))
    p.rot("Chest", yaw(-5 * limp) @ pitch(-5 * stagger))
    p.rot("Neck", pitch(-8 * stagger) @ roll(8 * limp) @ yaw(-6 * limp))
    p.rot("Head", roll(10 * limp) @ pitch(6 * limp))
    p.rot("Jaw", pitch(12 * limp))
    for k, bone in enumerate(sk.tail):
        p.rot(bone, roll(6 * limp) @ pitch(-5 * limp))
    for prefix, leg in sk.legs.items():
        side = 1.0 if "Left" in prefix else -1.0
        swing = (-14 if leg["front"] else 12) * limp + 10 * stagger * side
        p.rot(prefix + "UpperLeg", pitch(swing) @ roll(-side * 6 * limp))
        p.rot(prefix + "LowerLeg", pitch((16 if leg["front"] else -18) * limp))
        p.rot(prefix + "Foot", pitch(14 * limp))
    return _on_ground(sk, p)


# ---- biped
def _arms(p: Pose, left_swing: float, right_swing: float, bend: float, out: float = 0.0) -> None:
    """Swing the arms forward (positive) or back, with the elbows bent."""
    for side, swing, sign in (("Left", left_swing, 1.0), ("Right", right_swing, -1.0)):
        p.rot(side + "UpperArm", pitch(-swing) @ roll(-sign * out))
        p.rot(side + "LowerArm", pitch(-bend - 0.3 * max(swing, 0.0)))


def biped_idle(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    _breathe(p, t)
    p.move("Hips", (0.008 * sk.H * wave(t), 0, 0))
    p.rot("Hips", roll(-1.0 * wave(t)))
    p.rot("Chest", roll(1.5 * wave(t)))
    p.rot("Head", yaw(8 * wave(t, 0.1)) @ pitch(2 * wave(2 * t)))
    _arms(p, 3 * wave(t, 0.2), 3 * wave(t, 0.3), 4 + 2 * wave(t))
    _tail(p, t, 22.0)
    _ears(p, t)
    _stand(sk, p)
    return p


def biped_walk(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    stride, drop = _stride(sk, 0.55 * sk.leg_length)
    bob = 1 - math.cos(4 * math.pi * (t - 0.05))
    p.move("Hips", (0.012 * sk.H * wave(t, 0.25), 0, -drop - 0.05 * sk.leg_length * bob))
    p.rot("Hips", yaw(5 * wave(t, 0.25)) @ roll(2.5 * wave(t, 0.25)))
    p.rot("Spine", yaw(-4 * wave(t, 0.25)) @ pitch(2))
    p.rot("Chest", yaw(-6 * wave(t, 0.25)) @ roll(-3 * wave(t, 0.25)))
    p.rot("Head", yaw(5 * wave(t, 0.25)) @ pitch(-2 + 1.5 * math.cos(4 * math.pi * t)))
    swing = 16 * wave(t, 0.25)
    _arms(p, swing, -swing, 12)
    _tail(p, t, 26.0)
    _ears(p, t, 0.6, 6.0)
    _gait(sk, p, t, {"Left": 0.0, "Right": 0.5}, duty=0.6, stride=stride, lift=0.2 * sk.leg_length)
    return p


def biped_run(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    stride, drop = _stride(sk, 0.95 * sk.leg_length)
    bounce = math.cos(4 * math.pi * (t - 0.08))
    p.move("Hips", (0, 0, -drop - 0.13 * sk.leg_length * (1 - bounce)))
    p.rot("Hips", pitch(7) @ yaw(7 * wave(t, 0.25)))
    p.rot("Spine", pitch(4) @ yaw(-6 * wave(t, 0.25)))
    p.rot("Chest", pitch(3) @ yaw(-8 * wave(t, 0.25)))
    p.rot("Neck", pitch(-6))
    p.rot("Head", pitch(-6 - 2 * bounce) @ yaw(7 * wave(t, 0.25)))
    swing = 30 * wave(t, 0.25)
    _arms(p, swing, -swing, 45)
    _tail(p, 2 * t, 12.0, lift=16.0)
    p.rot("LeftEar", pitch(-10 + 5 * bounce))
    p.rot("RightEar", pitch(-10 + 5 * bounce))
    _gait(sk, p, t, {"Left": 0.0, "Right": 0.5}, duty=0.38, stride=stride, lift=0.36 * sk.leg_length)
    return p


def biped_attack(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    w = key(t, [(0, 0), (0.3, -1), (0.5, 1), (0.68, 0.8), (1, 0)])
    back, go = max(-w, 0.0), max(w, 0.0)
    p.move("Hips", (0, (0.03 * back - 0.06 * go) * sk.H, -0.03 * sk.H * abs(w)))
    p.rot("Hips", yaw(-8 * back + 10 * go))
    p.rot("Spine", yaw(-10 * back + 12 * go) @ pitch(6 * go))
    p.rot("Chest", yaw(-14 * back + 16 * go) @ pitch(6 * go))
    p.rot("Head", yaw(18 * back - 22 * go))
    p.rot("RightUpperArm", pitch(40 * back - 80 * go) @ roll(-25 * back))
    p.rot("RightLowerArm", pitch(-50 * back - 10 * go))
    p.rot("RightHand", pitch(-20 * go))
    p.rot("LeftUpperArm", pitch(-10 * back + 25 * go))
    p.rot("LeftLowerArm", pitch(-25 * abs(w)))
    _tail(p, t, 12.0, lift=14 * go)
    _stand(sk, p)
    return p


def biped_hit(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    w = key(t, [(0, 0), (0.22, 1), (0.55, 0.35), (1, 0)])
    p.move("Hips", (0, 0.05 * sk.H * w, -0.02 * sk.H * w))
    p.rot("Spine", pitch(-8 * w) @ yaw(5 * w))
    p.rot("Chest", pitch(-8 * w) @ yaw(8 * w))
    p.rot("Neck", pitch(-6 * w))
    p.rot("Head", pitch(-10 * w) @ yaw(12 * w))
    _arms(p, 18 * w, 26 * w, 25 * w, out=12 * w)
    _tail(p, t, 0.0, lift=-18 * w)
    p.rot("LeftEar", pitch(14 * w))
    p.rot("RightEar", pitch(14 * w))
    _stand(sk, p)
    return p


def biped_death(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    stagger = key(t, [(0, 0), (0.15, 1), (0.35, 0.4), (1, 0)])
    fall = key(t, [(0, 0), (0.2, 0), (0.62, 1.05), (0.76, 0.97), (1, 1)])
    limp = key(t, [(0, 0), (0.3, 0), (0.8, 1), (1, 1)])
    p.move("Hips", (0.08 * sk.H * fall, 0.04 * sk.H * stagger, 0))
    p.rot("Hips", roll(86 * fall))
    p.rot("Spine", pitch(-6 * stagger) @ yaw(-5 * limp))
    p.rot("Chest", pitch(-6 * stagger) @ yaw(-6 * limp))
    p.rot("Neck", roll(8 * limp))
    p.rot("Head", roll(10 * limp) @ pitch(8 * limp))
    _arms(p, 20 * stagger + 25 * limp, 25 * stagger - 15 * limp, 20 * limp + 20 * stagger, out=10 * stagger)
    p.rot("LeftUpperLeg", pitch(-12 * limp))
    p.rot("LeftLowerLeg", pitch(20 * limp))
    p.rot("RightUpperLeg", pitch(10 * limp))
    p.rot("RightLowerLeg", pitch(28 * limp))
    for bone in sk.tail:
        p.rot(bone, roll(5 * limp))
    return _on_ground(sk, p)


# ---- bird and bat
FLIGHT_PITCH = {"bird": 14.0, "bat": 0.0}       # how far the body tips forward in the air


def _wings(sk: Skeleton, p: Pose, upper: float, lower: float = 0.0, tip: float = 0.0, sweep: float = 0.0,
           twist: float = 0.0, absolute: bool = True) -> None:
    """Raise (positive) or lower the wings. `upper` is the upper wing's angle above the horizontal when
    absolute (so a wing that droops at rest is first lifted level, as far as 75 degrees from rest allows), else
    relative to the rest pose. lower / tip bend the outer wing further; sweep swings the wing forward."""
    for side, wing in sk.wings.items():
        s = wing["sign"]
        lift = upper - 0.75 * wing["rest_lift"] if absolute else upper
        lift = min(max(lift, -60.0), 75.0)
        p.rot(side + "WingUpper", roll(-s * lift) @ yaw(-s * sweep) @ pitch(twist))
        p.rot(side + "WingLower", roll(-s * lower))
        p.rot(side + "WingTip", roll(-s * tip))


def _tuck_legs(sk: Skeleton, p: Pose, amount: float = 1.0) -> None:
    for prefix in sk.legs:
        p.rot(prefix + "UpperLeg", pitch(38 * amount))
        p.rot(prefix + "LowerLeg", pitch(-50 * amount))
        p.rot(prefix + "Foot", pitch(30 * amount))


def _flap_pose(sk: Skeleton, p: Pose, t: float, power: float = 1.0) -> None:
    """One wing beat: the upper wing leads, the lower wing and the tip follow later (so the wing folds on the
    way up and whips on the way down), and the body rides opposite to the wings."""
    middle, swing = (sk.wing_up + sk.wing_down) / 2, (sk.wing_up - sk.wing_down) / 2
    upper = min(max(middle + swing * power * wave(t), sk.wing_down - 6), sk.wing_up)
    _wings(sk, p, upper=upper, lower=24 * power * wave(t, 0.14), tip=22 * power * wave(t, 0.27),
           sweep=6 * power * wave(t, 0.25), twist=-7 * power * wave(t, 0.25))
    p.move("Hips", (0, 0.01 * sk.H * power * wave(t, 0.25), -0.045 * sk.H * power * wave(t, 0.04)))
    p.rot("Hips", pitch(2.5 * power * wave(t, 0.3)))
    p.rot("Neck", pitch(-2.0 * power * wave(t, 0.3)))
    p.rot("Head", pitch(-1.5 * power * wave(t, 0.3)))
    _tail(p, t, 0.0, lift=8 * power * wave(t, 0.4))


def bird_idle(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    _breathe(p, t)
    look = key(t, [(0, 0), (0.12, 0), (0.2, 1), (0.45, 1), (0.53, -0.7), (0.8, -0.7), (0.9, 0), (1, 0)])   # quick turns
    p.rot("Neck", yaw(9 * look))
    p.rot("Head", yaw(16 * look) @ roll(6 * look) @ pitch(2 * wave(2 * t)))
    shuffle = math.exp(-((t - 0.66) / 0.07) ** 2)
    _wings(sk, p, upper=9 * shuffle + 1.0 * wave(t), lower=-5 * shuffle, absolute=False)
    _tail(p, t, 6.0, lift=10 * wave(2 * t, 0.1))
    _ears(p, t)
    _stand(sk, p)
    return p


def bird_walk(sk: Skeleton, t: float) -> Pose:
    """A two-footed hop: both feet leave together, the body rides up over them and lands in a crouch."""
    p = Pose(sk)
    duty = 0.5
    stride, drop = _stride(sk, 0.5 * sk.leg_length)
    ph = t % 1.0
    air = math.sin(math.pi * (ph - duty) / (1 - duty)) if ph >= duty else 0.0
    squat = math.sin(math.pi * ph / duty) if ph < duty else 0.0
    p.move("Hips", (0, 0, -drop + 0.1 * sk.H * air - 0.035 * sk.H * squat))
    p.rot("Hips", pitch(6 * air - 5 * squat))
    p.rot("Neck", pitch(-4 * air + 4 * squat))
    p.rot("Head", pitch(-3 * air + 3 * squat))
    _wings(sk, p, upper=12 * air - 3 * squat, lower=-6 * air, absolute=False)
    _tail(p, t, 0.0, lift=-14 * air + 14 * squat)
    _gait(sk, p, t, {"Left": 0.0, "Right": 0.03}, duty=duty, stride=stride, lift=0.5 * sk.leg_length)
    return p


def bird_flap(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    p.rot("Hips", pitch(FLIGHT_PITCH[sk.type]))
    p.rot("Neck", pitch(-0.6 * FLIGHT_PITCH[sk.type]))
    _flap_pose(sk, p, t)
    _tuck_legs(sk, p)
    return p


def bird_glide(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    p.rot("Hips", pitch(FLIGHT_PITCH[sk.type] + 1.5 * wave(t)) @ roll(3 * wave(t, 0.2)))
    p.rot("Neck", pitch(-0.6 * FLIGHT_PITCH[sk.type]))
    p.rot("Head", roll(-3 * wave(t, 0.2)) @ yaw(4 * wave(t, 0.4)))
    p.move("Hips", (0, 0, 0.012 * sk.H * wave(t, 0.1)))
    _wings(sk, p, upper=12 + 2.0 * wave(t), lower=3 + 2.0 * wave(2 * t, 0.1), tip=4 + 3.0 * wave(3 * t, 0.2), sweep=-4)
    _tail(p, t, 6.0, lift=-6 + 4 * wave(t, 0.3))
    _tuck_legs(sk, p)
    return p


def bird_takeoff(sk: Skeleton, t: float) -> Pose:
    """Crouch with the wings lifting, jump, then two strong beats that settle into the flap clip's first pose."""
    p = Pose(sk)
    crouch = key(t, [(0, 0), (0.22, 1), (0.34, 0), (1, 0)])
    air = key(t, [(0, 0), (0.24, 0), (0.42, 1), (1, 1)])
    p.rot("Hips", pitch(8 * crouch + FLIGHT_PITCH[sk.type] * air))
    p.rot("Neck", pitch(-6 * crouch - 0.6 * FLIGHT_PITCH[sk.type] * air))
    beat = (t - 0.34) / 0.33                                             # two beats between 0.34 and 1
    if t < 0.34:
        _wings(sk, p, upper=6 + (sk.wing_up - 6) * key(t, [(0, 0), (0.24, 1), (0.34, 0.15)]), lower=-10 * crouch,
               tip=-8 * crouch)
    else:
        _flap_pose(sk, p, beat, power=1.25 - 0.25 * air)
    rise = key(t, [(0, 0), (0.24, 0), (0.5, 1), (1, 0)])                 # a jump the flap loop can take over from
    p.move("Hips", (0, 0, -0.5 * sk.leg_length * crouch + 0.16 * sk.H * rise))
    if air < 1.0:
        hips_pose = Pose(sk)
        hips_pose.R, hips_pose.T = dict(p.R), dict(p.T)
        _tuck_legs(sk, hips_pose)
        for prefix, leg in sk.legs.items():
            tucked = hips_pose.frame(prefix + "Foot")[1]
            p.plant(prefix, leg["ankle"] + (tucked - leg["ankle"]) * air, False, 30 * air, on_ground=False)
    else:
        _tuck_legs(sk, p)
    return p


def bird_attack(sk: Skeleton, t: float) -> Pose:
    p = Pose(sk)
    w = key(t, [(0, 0), (0.3, -1), (0.47, 1), (0.6, 0.75), (1, 0)])
    back, go = max(-w, 0.0), max(w, 0.0)
    p.move("Hips", (0, (0.04 * back - 0.08 * go) * sk.H, -0.04 * sk.H * go))
    p.rot("Hips", pitch(-6 * back + 16 * go))
    p.rot("Spine", pitch(-3 * back + 6 * go))
    p.rot("Chest", pitch(-3 * back + 6 * go))
    p.rot("Neck", pitch(-12 * back + 16 * go))
    p.rot("Head", pitch(-8 * back + 14 * go))
    _wings(sk, p, upper=22 * back + 10 * go, lower=-8 * back + 8 * go, sweep=-10 * back + 12 * go, absolute=False)
    _tail(p, t, 0.0, lift=18 * go - 10 * back)
    _ears(p, t, 0.3, 18.0)
    _stand(sk, p)
    return p


def bird_death(sk: Skeleton, t: float) -> Pose:
    """Stagger, tip forward onto the chest, wings falling open."""
    p = Pose(sk)
    stagger = key(t, [(0, 0), (0.15, 1), (0.35, 0.4), (1, 0)])
    fall = key(t, [(0, 0), (0.22, 0), (0.62, 1.05), (0.76, 0.97), (1, 1)])
    limp = key(t, [(0, 0), (0.3, 0), (0.8, 1), (1, 1)])
    lean = 62 if sk.type == "bird" else 75
    p.move("Hips", (0, 0.04 * sk.H * stagger - 0.06 * sk.H * fall, 0))
    p.rot("Hips", pitch(-6 * stagger + lean * fall) @ roll(5 * limp))
    p.rot("Neck", pitch(-10 * stagger - 22 * limp) @ yaw(10 * limp))
    p.rot("Head", pitch(-14 * limp) @ roll(12 * limp))
    # the wings turn back as the body tips over, so they end up lying open on the ground, not standing on edge
    spread = min(w["spread"] for w in sk.wings.values()) if sk.wings else 0.0
    _wings(sk, p, upper=24 * stagger + 6 * limp, lower=-10 * limp, tip=-12 * limp, sweep=10 * limp,
           twist=-0.9 * lean * min(fall, 1.0) * spread ** 2, absolute=False)
    for bone in sk.tail:
        p.rot(bone, pitch(-6 * limp))
    for prefix in sk.legs:
        p.rot(prefix + "UpperLeg", pitch(30 * limp + (8 if "Left" in prefix else -8) * stagger))
        p.rot(prefix + "LowerLeg", pitch(-20 * limp))
        p.rot(prefix + "Foot", pitch(25 * limp))
    return _on_ground(sk, p)


# clip -> (frames, function); a loop's last key repeats its first
_QUAD = {"idle": (60, quad_idle), "walk": (30, quad_walk), "run": (16, quad_run), "attack": (24, quad_attack),
         "hit": (12, quad_hit), "death": (36, quad_death)}
_BIPED = {"idle": (60, biped_idle), "walk": (26, biped_walk), "run": (16, biped_run), "attack": (22, biped_attack),
          "hit": (12, biped_hit), "death": (36, biped_death)}
_BIRD = {"idle": (60, bird_idle), "walk": (18, bird_walk), "flap": (14, bird_flap), "glide": (60, bird_glide),
         "takeoff": (30, bird_takeoff), "attack": (20, bird_attack), "death": (36, bird_death)}
CLIP_TABLE = {"quadruped": _QUAD, "biped": _BIPED, "bird": _BIRD, "bat": _BIRD}


# ---- described clips (5.47.0): keyframes written from a plain description by media-gen's prompt LLM
CUSTOM_MAX_SECONDS = 10.0
SLIDE_WARN = 0.05          # a planted foot that misses its spot by more than this share of the leg: feet slide
CHANNELS = ("pitch", "yaw", "roll")


def _clip_name(name: str) -> str:
    n = re.sub(r"[^a-z0-9_]+", "_", str(name or "").lower()).strip("_")[:32]
    return n or "custom"


def _channel_keys(keys: list, bone: str, ch: str) -> list:
    pts = [(float(k["t"]), float(((k.get("bones") or {}).get(bone) or {}).get(ch, 0.0))) for k in keys]
    return pts


def custom_poses(sk: Skeleton, spec: dict) -> tuple:
    """Poses for one described clip. spec: {name, seconds, loop, base: none|idle|walk|run (a library clip the keys
    are added on top of), feet: planted|free, keys: [{t: 0..1, bones: {Bone: {pitch, yaw, roll}} (degrees, the
    library's conventions: pitch + swings a hanging limb back / tips the body nose-down, yaw + turns to the model's
    left, roll + drops the left side), hips: {up, forward, side} (shares of the model's height)}]}.
    Returns (poses, facts, warnings)."""
    table = CLIP_TABLE[sk.type]
    warn = []
    secs = min(max(float(spec.get("seconds") or 1.0), 0.2), CUSTOM_MAX_SECONDS)
    frames = max(6, int(round(secs * FPS)))
    loop = bool(spec.get("loop"))
    base = spec.get("base") if spec.get("base") in table else None
    keys = sorted([k for k in spec.get("keys") or [] if isinstance(k, dict) and "t" in k], key=lambda k: float(k["t"]))
    for k in keys:
        k["t"] = min(max(float(k["t"]), 0.0), 1.0)
    if not keys:
        keys = [{"t": 0.0}, {"t": 1.0}]
    if keys[0]["t"] > 0:
        keys.insert(0, {"t": 0.0})
    if keys[-1]["t"] < 1:
        keys.append(dict(keys[0], t=1.0) if loop else dict(keys[-1], t=1.0))
    bones = sorted({b for k in keys for b in (k.get("bones") or {}) if sk.has(b)})
    unknown = sorted({b for k in keys for b in (k.get("bones") or {}) if not sk.has(b)})
    if unknown:
        warn.append(f"{spec.get('name')}: this skeleton has no {', '.join(unknown[:6])}; those keys were left out")
    gait = base in ("walk", "run")
    hip_keys = [(k["t"], k.get("hips") or {}) for k in keys]
    if gait and any(any(float(v or 0) for v in h.values()) for _, h in hip_keys):
        warn.append(f"{spec.get('name')}: hips keys are ignored on top of a {base} (they would make the feet slide)")
    keyed_legs = {pre for pre in sk.legs for b in bones if b.startswith(pre) and any(b == pre + n for n in LEG)}
    curves = {(b, ch): _channel_keys(keys, b, ch) for b in bones for ch in CHANNELS}
    hip_curves = {c: [(t, float(h.get(c, 0.0) or 0.0)) for t, h in hip_keys] for c in ("up", "forward", "side")}
    poses = []
    for i in range(frames + 1):
        t = (i % frames if loop else i) / frames
        p = table[base][1](sk, t) if base else Pose(sk)
        if not gait:
            up, fwd, side = (key(t, hip_curves[c]) for c in ("up", "forward", "side"))
            if up or fwd or side:
                p.move("Hips", (side * sk.H, -fwd * sk.H, up * sk.H))   # forward is -Y in Blender's axes
        for b in bones:
            y, pi, r = (key(t, curves[(b, ch)]) for ch in ("yaw", "pitch", "roll"))
            if y or pi or r:
                p.rot(b, yaw(y) @ pitch(pi) @ roll(r))
        if not gait and (spec.get("feet") or "planted") == "planted":
            for prefix, leg in sk.legs.items():
                if prefix in keyed_legs:
                    continue
                knee_forward = leg["front"] if sk.type == "quadruped" else sk.type == "biped"
                p.plant(prefix, leg["ankle"], knee_forward)
        poses.append(p)
    slide = round(max(p.slide for p in poses) / max(sk.leg_length, 1e-9), 4) if sk.legs else 0.0
    facts = {"frames": frames, "seconds": round(frames / FPS, 3), "loop": loop, "custom": True,
             "base": base or "none", "bones_keyed": bones, "foot_slide": slide}
    if slide > SLIDE_WARN:
        warn.append(f"{spec.get('name')}: the planted feet miss their spot by {slide * 100:.0f}% of the leg (the "
                    "hips move further than the legs reach); describe a smaller movement")
    return poses, facts, warn


def clip_frames(body_type: str, clip: str) -> int:
    """The last frame of a clip (it starts at frame 0)."""
    return CLIP_TABLE[body_type][clip][0]


def make_custom_clips(s: Shape, f: Fit, rig, specs: list) -> tuple:
    """Bake every described clip; -> (clip -> facts, warnings)."""
    sk = Skeleton(s, f, rig)
    if rig.animation_data is None:
        rig.animation_data_create()
    out, warns = {}, []
    for spec in specs or []:
        name = _clip_name(spec.get("name"))
        while name in out or name in CLIP_TABLE[f.type]:
            name += "_x"
        spec = dict(spec, name=name)
        poses, facts, w = custom_poses(sk, spec)
        action = _bake(rig, sk, name, poses)
        facts["action"] = action.name
        out[name] = facts
        warns += w
    rig.animation_data.action = None
    for pb in rig.pose.bones:
        pb.rotation_quaternion, pb.location = (1, 0, 0, 0), (0, 0, 0)
    return out, warns


def make_clips(s: Shape, f: Fit, rig, clips=None) -> dict:
    """Generate the body type's clips for this skeleton and bake each to its own action: a key on every frame at
    30 fps, plain rotations per bone (quaternions) and a location track for Hips only. Returns clip -> facts."""
    sk = Skeleton(s, f, rig)
    table = CLIP_TABLE[f.type]
    names = [c for c in CLIPS[f.type] if clips in (None, "all") or c in clips]
    unknown = [c for c in (clips or []) if clips != "all" and c not in table]
    if unknown:
        raise SystemExit(f"unknown clip(s) {', '.join(unknown)} for a {f.type}; it has {', '.join(table)}")
    bpy.context.scene.render.fps = FPS
    if rig.animation_data is None:
        rig.animation_data_create()
    out = {}
    for name in names:
        frames, fn = table[name]
        loop = name in LOOPS
        poses = [fn(sk, (k % frames if loop else k) / frames) for k in range(frames + 1)]
        action = _bake(rig, sk, name, poses)
        info = {"frames": frames, "seconds": round(frames / FPS, 3), "loop": loop, "action": action.name}
        if name in ("walk", "run"):
            info["foot_slide"] = round(max(p.slide for p in poses) / max(sk.leg_length, 1e-9), 4)
        if name == "flap" and sk.wings:
            tips = np.array([[pose.frame(side + "WingTip")[1] + pose.frame(side + "WingTip")[0]
                              @ (sk.ends[side + "WingTip"] - sk.rest[side + "WingTip"]) for side in sk.wings]
                             for pose in poses])
            travel = float(np.ptp(tips[:, :, 2], axis=0).mean())
            span = float(abs(sk.ends["LeftWingTip"][0] - sk.ends["RightWingTip"][0]))
            info["wing_tip_travel"] = round(travel, 4)
            info["wing_tip_travel_of_span"] = round(travel / max(span, 1e-9), 3)
            info["wing_lift_range"] = [sk.wing_down, sk.wing_up]
        out[name] = info
    rig.animation_data.action = None
    for pb in rig.pose.bones:
        pb.rotation_quaternion, pb.location = (1, 0, 0, 0), (0, 0, 0)
    return out


def _bake(rig, sk: Skeleton, name: str, poses: list):
    """Write poses as an action. All bones share one rest orientation, so a pose's model-space rotation and
    offset only need turning into that frame to be the bone's quaternion and location."""
    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    n = len(poses)
    frames = np.arange(n, dtype=float)
    for bone in sk.names:
        if bone == "Root":
            continue
        rig.pose.bones[bone].rotation_mode = "QUATERNION"
        q = np.array([Matrix((UPRIGHT.T @ p.R.get(bone, np.eye(3)) @ UPRIGHT).tolist()).to_quaternion()
                      for p in poses])
        for k in range(1, n):                              # keep neighbouring keys on the same side
            if float(q[k] @ q[k - 1]) < 0:
                q[k] = -q[k]
        tracks = [(f'pose.bones["{bone}"].rotation_quaternion', i, q[:, i]) for i in range(4)]
        if any(bone in p.T for p in poses):
            loc = np.array([UPRIGHT.T @ p.T.get(bone, np.zeros(3)) for p in poses])
            tracks += [(f'pose.bones["{bone}"].location', i, loc[:, i]) for i in range(3)]
        for path, index, values in tracks:
            fc = action.fcurves.new(path, index=index, action_group=bone)
            fc.keyframe_points.add(n)
            fc.keyframe_points.foreach_set("co", np.stack([frames, values], 1).ravel())
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            fc.update()
    return action


# ------------------------------------------------------------------ validation gate
def _inside(bvh: BVHTree, g: Grid, p) -> bool:
    """Is a point inside the mesh? It must lie in the solid voxel model AND either sit well inside it or have an
    odd number of surface crossings along most of the six axis directions (ray casts on the real mesh)."""
    i = g.index(p)
    depth = float(g.edt[i[0], i[1], i[2]])
    if depth <= 0:
        return False
    if depth >= 2.0:
        return True
    odd = 0
    for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        origin, hits = Vector(p), 0
        for _ in range(64):
            loc, _, _, _ = bvh.ray_cast(origin, Vector(d))
            if loc is None:
                break
            hits += 1
            origin = loc + Vector(d) * 1e-5
        odd += hits % 2
    return odd >= 3


def validate(s: Shape, f: Fit) -> list:
    """The gate. Returns plain-language problems (reasons to regenerate the model or fix it by hand); an empty
    list means the rig can ship. Smaller findings that do not stop a rig go to f.warnings."""
    g, out = s.g, list(f.problems)
    pct = lambda x: f"{100 * x / s.size:.0f}%"  # noqa: E731
    expected = 4 if f.type == "quadruped" else 2
    if s.feet != expected:
        out.append(f"found {s.feet} legs standing on the ground, a {f.type} has {expected}: extra or missing "
                   "legs, or legs fused together")
    bvh = BVHTree.FromPolygons([tuple(v) for v in s.V], [tuple(int(i) for i in t) for t in s.F])
    outside = [n for n, p in f.joints.items() if n != "Root" and not _inside(bvh, g, p)]
    if outside:
        out.append("joints outside the mesh: " + ", ".join(outside))
    # left / right mirror error, worst joint per limb
    worst: dict = {}
    for name, gap in f.asymmetry.items():
        part = bone_part(name).replace("Left", "")
        if gap > worst.get(part, (0.0, ""))[0]:
            worst[part] = (gap, name)
    for part, (gap, name) in worst.items():
        if gap > 0.08 * s.size:
            out.append(f"left and right {part.lower()} do not mirror each other ({name} is {pct(gap)} of the model "
                       "size off): the mesh or its pose is lopsided there")
    # legs: length, proportions, ground contact, separation
    J = f.joints
    lengths = {}
    for prefix in leg_prefixes(f.type):
        up, low, foot = (J[prefix + n] for n in LEG)
        a, b = float(np.linalg.norm(low - up)), float(np.linalg.norm(foot - low))
        m = f.measure[prefix + "Leg"]
        lengths[prefix] = m["length"]                      # along the leg, hip joint to the ground
        if not 0.4 <= a / max(b, 1e-9) <= 2.5:
            out.append(f"{prefix} leg: upper / lower leg length ratio {a / max(b, 1e-9):.2f} is out of range (0.4-2.5)")
        if m["free"] < 0.07 * s.H:
            out.append(f"{prefix} leg separates from the body for only {100 * m['free'] / s.H:.0f}% of the height: "
                       "it is fused to the belly or too short to step")
        if m["ground"] > 0.05 * s.H and f.type in ("quadruped", "biped"):
            out.append(f"{prefix} foot ends {100 * m['ground'] / s.H:.0f}% of the height above the ground")
    for a, b in (("FrontLeft", "FrontRight"), ("HindLeft", "HindRight"), ("Left", "Right")):
        if a in lengths and not 0.7 <= lengths[a] / max(lengths[b], 1e-9) <= 1.43:
            out.append(f"{a} and {b} legs differ in length ({lengths[a] / max(lengths[b], 1e-9):.2f} : 1)")
    if "FrontLeft" in lengths and not 0.45 <= lengths["FrontLeft"] / max(lengths["HindLeft"], 1e-9) <= 2.2:
        out.append(f"front and hind legs differ too much in length ({lengths['FrontLeft'] / lengths['HindLeft']:.2f} : 1)")
    for pair in s.pairs:
        gap = _lobe_gap(s, *pair)
        if gap < 1.5 * g.h:
            out.append("a left and a right leg touch each other (no gap between them): they are fused and will "
                       "drag each other when they move")
    # wings: spread and free of the body, or they cannot flap
    for side in ("Left", "Right"):
        m = f.measure.get(side + "Wing")
        if m is None:
            continue
        spread = max(m["lateral"], 0.0) / max(m["reach"], 1e-9)
        body = f.measure["body_radius"]
        if spread < 0.4:
            out.append(f"{side.lower()} wing is folded: it points down or back along the body (only {100 * spread:.0f}% "
                       "of its length goes out to the side), so it cannot flap; regenerate with the wings spread")
        elif m["lateral"] < 1.2 * body:
            out.append(f"{side.lower()} wing is tucked against the body: its tip is only {m['lateral'] / body:.1f} body "
                       "radii out from the shoulder, so a flap will not read; regenerate with the wings spread")
        if m["length"] < 0.25 * s.H:
            out.append(f"{side.lower()} wing is fused to the body: only {100 * m['length'] / s.H:.0f}% of the height is "
                       "free of it")
        if m["contact"] > 0.25:
            out.append(f"{side.lower()} wing lies against the body over {100 * m['contact']:.0f}% of its surface: it "
                       "is fused there and the body will be dragged along when it flaps")
        elif m["contact"] > 0.05:
            f.warnings.append(f"{side.lower()} wing touches the body or clothes over {100 * m['contact']:.0f}% of its "
                              "surface; what it touches is dragged along when it flaps")
    for side in ("Left", "Right"):
        m = f.measure.get(side + "Arm")
        if m is None:
            continue
        if not m["found"]:
            out.append(f"{side.lower()} arm is not separate from the body: its bones were placed by proportion")
        elif m["contact"] > 0.08:
            f.warnings.append(f"{side.lower()} arm touches the body or clothes over {100 * m['contact']:.0f}% of its "
                              "surface; what it touches (a cape, a coat) is dragged along when it swings")
    return out


def _lobe_gap(s: Shape, a: Lobe, b: Lobe) -> float:
    """The narrowest gap (model units) between two lobes."""
    A, B = s.up_region == a.index, s.up_region == b.index
    if not A.any() or not B.any():
        return float("inf")
    return float(ndimage.distance_transform_edt(~A)[B].min()) * s.g.h


# ------------------------------------------------------------------ export
def _stash(rig, actions: dict) -> None:
    """Every clip on its own NLA track, so exporters write them as separate animations."""
    ad = rig.animation_data or rig.animation_data_create()
    ad.action = None
    for track in list(ad.nla_tracks):
        ad.nla_tracks.remove(track)
    for name, action in actions.items():
        track = ad.nla_tracks.new()
        track.name = name
        track.strips.new(name, 0, action)


def _only(rig, name: str, action) -> None:
    """Just this clip on the rig (as its one NLA track and as the active action), the scene set to its range."""
    _stash(rig, {name: action})
    rig.animation_data.action = action
    sc = bpy.context.scene
    sc.name = name                                         # the FBX exporter names a single take after the scene
    sc.frame_start, sc.frame_end = 0, int(action.frame_range[1])
    sc.frame_set(0)


def _write(path: Path, objs: list, animated: bool, all_actions: bool) -> None:
    rb.select_only(objs)
    if path.suffix == ".glb":
        bpy.ops.export_scene.gltf(
            filepath=str(path), export_format="GLB", use_selection=True, export_yup=True, export_skins=True,
            export_animations=animated, export_animation_mode="NLA_TRACKS", export_force_sampling=True,
            export_optimize_animation_size=False, export_anim_slide_to_zero=True, export_reset_pose_bones=True,
            export_def_bones=False, export_apply=False)
    else:
        bpy.ops.export_scene.fbx(
            filepath=str(path), use_selection=True, object_types={"ARMATURE", "MESH"}, apply_unit_scale=True,
            apply_scale_options="FBX_SCALE_ALL", bake_space_transform=False, add_leaf_bones=False,
            primary_bone_axis="Y", secondary_bone_axis="X", armature_nodetype="NULL",
            use_armature_deform_only=False, bake_anim=animated, bake_anim_use_all_bones=True,
            bake_anim_use_nla_strips=False, bake_anim_use_all_actions=all_actions,
            bake_anim_force_startend_keying=True, bake_anim_step=1.0, bake_anim_simplify_factor=0.0,
            path_mode="COPY", embed_textures=True, mesh_smooth_type="FACE", use_mesh_modifiers=False)


def export_all(o, rig, out_dir: Path, base: str, clips: dict, formats=("glb", "fbx"), clip_mesh: str = "textured") -> dict:
    """<base>_rigged.<fmt>: the skinned, textured mesh with every clip as its own animation. <base>__<clip>.<fmt>:
    the same rig with that one clip (Roblox reads one animation per file); clip_mesh = "textured" keeps the mesh
    and its material in those files, "plain" drops the material (small files), "none" writes the skeleton only."""
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = [x for x in formats if x != "fbx" or hasattr(bpy.ops.export_scene, "fbx")]
    actions = {name: bpy.data.actions[info["action"]] for name, info in clips.items()}
    files = {}
    for fmt in formats:
        _stash(rig, actions)
        path = out_dir / f"{base}_rigged.{fmt}"
        _write(path, [rig, o], bool(actions), True)
        files[f"rigged_{fmt}"] = path.name
    materials = list(o.data.materials)
    if clip_mesh == "plain":
        o.data.materials.clear()
    try:
        for name, action in actions.items():
            _only(rig, name, action)
            for fmt in formats:
                path = out_dir / f"{base}__{name}.{fmt}"
                _write(path, [rig] if clip_mesh == "none" else [rig, o], True, False)
                files[f"{name}_{fmt}"] = path.name
    finally:
        if clip_mesh == "plain":
            for m in materials:
                o.data.materials.append(m)
        _stash(rig, actions)
    return files


# ------------------------------------------------------------------ the whole job
def rig_model(src: str, out_dir: str, base: str = None, body_type: str = "auto", clips="all",
              formats=("glb", "fbx"), clip_mesh: str = "textured", res: int = 144, custom: list = None) -> dict:
    """Rig one model with its body type's template and write the files. Returns the result that main() prints:
    {ok, body_type, bones, clips, problems, warnings, notes, files, feet, skin, measure, report}. ok is False only
    when no rig could be made at all; a rig with problems is still written, so the caller decides."""
    out = Path(out_dir)
    base = base or Path(src).stem
    o, notes = prepare_mesh(src)
    s = analyse(o, res)
    result = {"ok": False, "body_type": None, "bones": [], "clips": {}, "problems": [], "warnings": [],
              "notes": notes, "files": {}}
    try:
        result["body_type"] = bt = detect_body_type(s, body_type)
        f = fit_template(s, bt)
    except FitError as exc:
        result["problems"] = [str(exc)]
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{base}_template.json").write_text(json.dumps(result, indent=1))
        return result
    o.name = o.data.name = f"{base}_Geo"                   # no object may share a name with a bone (Roblox)
    rig = build_armature(s, f, f"{base}_Armature")
    info = skin(s, f, rig)
    notes += rb.finish_rig()
    result["problems"] = validate(s, f)
    result["clips"] = make_clips(s, f, rig, clips) if clips not in ([], "none") else {}
    if custom:
        more, warns = make_custom_clips(s, f, rig, custom)
        result["clips"].update(more)
        f.warnings = list(f.warnings) + warns
    result["files"] = export_all(o, rig, out, base, result["clips"], formats, clip_mesh)
    result["bones"] = [b.name for b in rig.data.bones]
    result["notes"] = notes + f.notes
    result["warnings"] = f.warnings
    result["feet"] = s.feet
    result["skin"] = {"loose_vertices": info["loose_vertices"], "max_influences": rb.max_influences(o)}
    result["measure"] = json.loads(json.dumps(f.measure, default=float))
    result["report"] = rb.report()
    result["ok"] = True
    (out / f"{base}_template.json").write_text(json.dumps(result, indent=1))
    result["files"]["report"] = f"{base}_template.json"
    return result


def main(argv: list) -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="rig_template.py", description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("out_dir")
    ap.add_argument("--type", default="auto", choices=("auto",) + BODY_TYPES)
    ap.add_argument("--clips", default="all", help="all, none, or a comma list such as idle,walk,flap")
    ap.add_argument("--base", default=None, help="output file name stem (default: the input's)")
    ap.add_argument("--formats", default="glb,fbx")
    ap.add_argument("--clip-mesh", default="textured", choices=("textured", "plain", "none"))
    ap.add_argument("--res", type=int, default=144, help="voxels along the model's longest side")
    ap.add_argument("--custom", default=None, help="a JSON file of described clips (keyframes), 5.47.0")
    a = ap.parse_args(argv)
    clips = "all" if a.clips == "all" else [c for c in a.clips.split(",") if c and c != "none"]
    custom = json.loads(Path(a.custom).read_text()) if a.custom else None
    result = rig_model(a.src, a.out_dir, a.base, a.type, clips, tuple(x for x in a.formats.split(",") if x),
                       a.clip_mesh, a.res, custom)
    print("RESULT " + json.dumps(result), flush=True)
    if not result["ok"]:
        raise SystemExit("; ".join(result["problems"]) or "the template could not be fitted")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    try:
        main(args)
    except SystemExit as exc:
        if exc.code not in (0, None):
            print(f"ERROR {exc}", flush=True)
            if os.environ.get("RIG_ERROR_FILE"):
                Path(os.environ["RIG_ERROR_FILE"]).write_text(str(exc))
            sys.stdout.flush()
            os._exit(2)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"ERROR {type(exc).__name__}: {exc}", flush=True)
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)            # bpy sometimes crashes while tearing down; the results are already written
