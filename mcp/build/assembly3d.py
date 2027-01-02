"""create_3d_assembly (5.48.0): a picture plus a description -> a 3D model broken into named parts, with working joints
and motions: a car whose hood, doors, pop-up headlights and targa roof open and whose wheels turn; a locomotive with
its rods and doors; an aircraft with its control surfaces and gear; an engine whose parts explode apart; an anatomical
figure in layers (skin, muscle, skeleton, vessels) to peel back. Agnostic: the part list, the hierarchy and every
joint come from a plan, not from code per kind of object.

Pipeline (each step a child job or a cached file, so a retry carries on where it stopped):
  1. plan: the prompt LLM looks at the picture and the request and writes the part tree: every part with its parent,
     its place in the object's box (shares of left-right, bottom-top, back-front), how to get it ("whole": cut from
     the model built from the picture; "build": a part the picture doesn't show, made from its own generated
     picture), its look, its layer, and its joint (fixed, hinge, slide, spin, detach) in words: the hinge's axis and
     edge ("the hood: axis left-right, at its back top edge, opens up 60 degrees"). The plan is saved; pass it back
     (plan=) edited to change anything.
  2. whole model: generate_3d_model from the picture (single build, textured, a dense game mesh to cut from).
  3. orient: up is +Y; for vehicles the long axis is turned to front-back and a vision check on a side view puts
     the front at +Z.
  4. parts:
     - segment (when the Hunyuan3D-Part nodes are installed): P3-SAM cuts the model into its natural parts; with
       X-Part each part is regenerated closed (a door is a whole door, the body under it is closed), else the
       labelled faces are split off the textured model. Segments are matched to the plan's parts by their place in
       the box; what matches nothing stays with the parent.
     - region: without the segmentation nodes (or for a part no segment matched), the faces inside the part's box
       on the outside of the model are cut off.
     - build: a picture of the part alone (FLUX Klein, the original as the style reference), generate_3d_model,
       scaled into its box; repeated parts (wheels) are built once and placed per instance, mirrored on the right.
  5. joints: each pivot from the part's own box and the plan's words; the rotation's sign is the one that moves the
     part the way the plan says it opens; detach lifts the part and moves it to its stow place; spin turns 360
     degrees in a loop; "explode" moves every part out from the centre (machines, engines, anatomy).
  6. assemble (rig service, Blender): one GLB with a pivot node per part, the hierarchy, one glTF animation per
     motion, layers as extras; optionally an FBX.
  7. previews (closed, everything open, exploded), a viewer page (three.js: buttons per motion, layer toggles, an
     explode slider) and a joints JSON.
"""
from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Literal, Optional

import numpy as np

log = logging.getLogger("media-mcp")
S = None

AXES = {"left_right": 0, "bottom_top": 1, "back_front": 2}      # glTF: +X = the object's left, +Y up, +Z front
JOINTS = ("fixed", "hinge", "slide", "spin", "detach")
CATEGORIES = ("vehicle", "train", "aircraft", "boat", "machine", "engine", "anatomy", "furniture", "building",
              "creature", "character", "other")
ELONGATED = ("vehicle", "train", "aircraft", "boat")
EXPLODE_CATEGORIES = ("machine", "engine", "anatomy")
MAX_PARTS = 40
WHOLE_FACES = 100_000               # the whole model's game mesh: dense, it is cut into parts
PART_FACES_MAX = 20_000             # Roblox: 20k triangles per mesh
PART_FACES_MIN = 600
SEG_NODES = ["GeomPackLoadMeshPath", "GeomPackSaveMesh", "LoadSonataEncoder", "ComputeMeshFeatures", "LoadP3SAMSegmentor",
             "P3SAMSegmentMesh"]
XPART_NODES = ["LoadXPartModels", "XPartGenerateParts"]
MATCH_MIN = 0.45                    # a segment goes to a plan part when its match score (_match_score) reaches this
MATCH_GROW = 0.25                   # the plan's box, grown by this share each way, for the forgiving half of the score
# 5.63.0: the wooden cart (P3-SAM 20 parts, 0 of 5 matched). A thin part's box grown by a share of itself barely grows
# (a 12 cm wheel: 3 cm), so the grown box also reaches at least this share of the object's largest side
MATCH_PAD_MIN = 0.04
MATCH_SURE = 0.6                    # under this a match is by place only: the part's name, when it is found, decides
MERGE_INSIDE = 0.8                  # a left-over segment joins a part when this share of its area lies in its box
MERGE_RIM = 0.6                     # ...and this share of its border runs along that part (a hub in its tyre)
SEG_KEEP = 0.15                     # a segment's loose pieces under this share of its largest piece are not scored
SEG_OWN = 0.005                     # ...unless they are this share of the whole model's surface
NAME_SEG_SHARE = 0.5                # a free segment goes whole to the name-found part that marked this share of it
CARVE_HOLD = 0.6                    # an unfound part's box is carved out of a found part that holds this share of it
CARVE_MAX = 0.5                     # ...and never more than this share of the found part
SHELL_OPEN = 0.25                   # a turning part whose missing side is this share of its area: an open shell
YAW_SPAN = 45.0                     # the model is straightened by at most this many degrees either way
YAW_MIN = 1.5                       # a turn smaller than this is left
EASE_SAMPLES = 13

PLAN_SYSTEM = """You plan a 3D model that is broken into separate parts that move like the real thing. You see a
picture of the object and read what the user wants. Answer with JSON only:
{"object": "what it is, precisely (make, model, era when known)",
 "category": "vehicle|train|aircraft|boat|machine|engine|anatomy|furniture|building|creature|character|other",
 "length_m": the object's largest size in metres (a real-world estimate),
 "front": "what marks its front (for a car: the headlights end)",
 "parts": [{"id": "snake_case", "name": "PascalCase_Name", "parent": "id of the part it is attached to, or null for
            the one root part (the main body)",
            "source": "whole" (visible in the picture: cut from the model built from it) or "build" (hidden or not
            in the picture, e.g. an engine under a closed hood, a chassis, seats, an inner anatomical layer: made
            from its own picture),
            "look": "how it looks: shape, material, colour, details (for build parts, enough to draw it alone)",
            "region": {"left_right": [from, to], "bottom_top": [from, to], "back_front": [from, to]},
            "instances": [{"suffix": "FL", "region": {...}}, ...]   (only for repeated parts such as wheels,
            pop-up headlights or doors: one entry per copy, each with its own region),
            "layer": "exterior|interior|engine|chassis|wheels|skin|muscle|skeleton|organs|vessels|nerves|...",
            "joint": {"type": "fixed|hinge|slide|spin|detach",
                      "axis": "left_right|bottom_top|back_front|auto",
                      "edge": "where the hinge line or turning centre is on the part's own box, words from: front,
                               back, top, bottom, left, right, outer (the side away from the middle), inner,
                               center; e.g. 'back top' for a rear-hinged hood, 'front outer' for a car door",
                      "opens": "up|down|out|in|forward|back|left|right",
                      "degrees": how far a hinge opens,
                      "distance": how far a slide moves, as a share of the part's own size,
                      "stow": {region where a detached part is put away, e.g. a targa roof in the cargo area}}}],
 "motions": [{"name": "PascalCase_Name", "label": "what it does, in plain words", "parts": ["part ids"],
              "seconds": 1.0-4.0}]}
Rules:
- Regions are shares (0 to 1) of the whole object's box SEEN FROM THE OBJECT ITSELF: left_right 0 = its own left
  side, 1 = its own right side; bottom_top 0 = the ground, 1 = the top; back_front 0 = its back, 1 = its front.
- One root part (the main body or chassis). Every other part has a parent; a part that moves with another part is
  its child (a wheel's hubcap is a child of the wheel, a headlight lens a child of the pop-up pod).
- Break the object down to what the user asks for (moving parts first, then what they want to see inside), at most
  40 parts counting instances. Small details that never move stay part of their parent.
- Every moving part gets a joint and is named in a motion. Wheels "spin" (axis auto or left_right); doors, hoods,
  hatches, lids and pop-up lights are "hinge"; drawers, windows and sliding roofs "slide"; removable panels
  (a targa roof) "detach" with a stow region; fixed parts "fixed".
- Anatomy and other layered subjects: one part per layer (skin, muscle, skeleton, organs, vessels), all with the
  whole body's region and source "build" except the outer layer (source "whole"), joint fixed; no nudity: a neutral
  anatomical mannequin, nothing sexual.
- Never a real person's likeness or a public figure. No weapons that fire.
"""


def init(server) -> None:
    global S
    S = server


# ------------------------------------------------------------------ plan
def _clip01(v, default=(0.0, 1.0)) -> list:
    try:
        a, b = float(v[0]), float(v[1])
    except (TypeError, ValueError, IndexError):
        a, b = default
    a, b = max(0.0, min(1.0, a)), max(0.0, min(1.0, b))
    if b < a:
        a, b = b, a
    if b - a < 0.01:
        b = min(1.0, a + 0.01)
    return [round(a, 4), round(b, 4)]


def _region(r) -> dict:
    r = r if isinstance(r, dict) else {}
    return {k: _clip01(r.get(k)) for k in AXES}


def _slug(s: str, default: str = "part") -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", str(s or "").lower()).strip("_")
    return s[:40] or default


def _pascal(s: str) -> str:
    return "_".join(w[:1].upper() + w[1:] for w in re.split(r"[^A-Za-z0-9]+", str(s or "")) if w)[:48] or "Part"


def normalise_plan(plan: dict) -> dict:
    """Validate and complete a plan (the LLM's, or one the user edited): ids unique, one root, parents real, regions
    in range, joints known, instances expanded into parts, a motion for every moving part, explode where it fits."""
    if not isinstance(plan, dict) or not isinstance(plan.get("parts"), list) or not plan["parts"]:
        raise ValueError("the plan has no parts")
    cat = str(plan.get("category") or "other").lower()
    plan["category"] = cat if cat in CATEGORIES else "other"
    try:
        plan["length_m"] = float(plan.get("length_m") or 0) or None
    except (TypeError, ValueError):
        plan["length_m"] = None
    raw, seen = [], set()
    for p in plan["parts"]:
        # the backing panels are made, not planned: up to 5.49.5 plan_json listed them, and a plan passed back with
        # them turned each panel into a part cut out of the model by its box
        if not isinstance(p, dict) or str(p.get("source")).lower() == "backing":
            continue
        pid = _slug(p.get("id") or p.get("name"))
        while pid in seen:
            pid += "_2"
        seen.add(pid)
        q = dict(p, id=pid, name=_pascal(p.get("name") or pid))
        q["source"] = "build" if str(p.get("source")).lower() == "build" else "whole"
        q["region"] = _region(p.get("region"))
        j = p.get("joint") if isinstance(p.get("joint"), dict) else {}
        jt = str(j.get("type") or "fixed").lower()
        q["joint"] = {"type": jt if jt in JOINTS else "fixed",
                      "axis": str(j.get("axis") or "auto").lower(), "edge": str(j.get("edge") or "center").lower(),
                      "opens": str(j.get("opens") or "up").lower(),
                      "degrees": float(j.get("degrees") or (360 if jt == "spin" else 70)),
                      "distance": float(j.get("distance") or 0.8),
                      **({"stow": _region(j["stow"])} if isinstance(j.get("stow"), dict) else {})}
        q["layer"] = _slug(p.get("layer") or "exterior", "exterior")
        q["look"] = str(p.get("look") or q["name"])[:400]
        raw.append(q)
    ids = {p["id"] for p in raw}
    roots = [p for p in raw if not p.get("parent") or _slug(p.get("parent")) not in ids or _slug(p["parent"]) == p["id"]]
    root = next((p for p in roots if p["source"] == "whole"), roots[0] if roots else raw[0])
    for p in raw:
        par = _slug(p.get("parent")) if p.get("parent") else None
        p["parent"] = None if p is root else (par if par in ids and par != p["id"] else root["id"])
    root["joint"] = {**root["joint"], "type": "fixed"}
    root["source"] = "whole"
    # instances -> separate parts (children of the same parent); children of an instanced part follow the first copy
    parts, groups = [], {}
    for p in raw:
        inst = [i for i in (p.get("instances") or []) if isinstance(i, dict)]
        if len(inst) < 2:
            parts.append({k: v for k, v in p.items() if k != "instances"})
            groups[p["id"]] = [p["id"]]
            continue
        groups[p["id"]] = []
        for k, i in enumerate(inst):
            suf = _pascal(i.get("suffix") or str(k + 1))
            q = {kk: vv for kk, vv in p.items() if kk != "instances"}
            q.update(id=f"{p['id']}_{_slug(suf)}", name=f"{p['name']}_{suf}", region=_region(i.get("region") or p["region"]),
                     group=p["id"])
            parts.append(q)
            groups[p["id"]].append(q["id"])
    for q in parts:                                   # a parent that was instanced: the nearest copy
        if q.get("parent") in groups and len(groups[q["parent"]]) > 1:
            c = _centre(q["region"])
            q["parent"] = min(groups[q["parent"]], key=lambda gid: np.linalg.norm(
                _centre(next(x for x in parts if x["id"] == gid)["region"]) - c))
    # repeats written out one by one (WheelFL, WheelFR, ...) form a group too, so the best cut can be shared: a plan
    # without "instances" left the Corvette's four wheels ungrouped
    by_base: dict = {}
    for q in parts:
        if not q.get("group") and q["parent"]:
            base = _SIDE.sub("", q["id"]).strip("_")
            if base and base != q["id"]:
                by_base.setdefault((base, q["joint"]["type"], q["source"]), []).append(q)
    for (base, _jt, _src), qs in by_base.items():
        if len(qs) >= 2:
            for q in qs:
                q["group"] = base
    if len(parts) > MAX_PARTS:
        moving = [q for q in parts if q["joint"]["type"] != "fixed" or q["parent"] is None]
        rest = [q for q in parts if q not in moving]
        parts = (moving + rest)[:MAX_PARTS]
        keep = {q["id"] for q in parts}
        for q in parts:
            if q["parent"] and q["parent"] not in keep:
                q["parent"] = root["id"]
    plan["parts"] = parts
    # motions: the plan's, mapped to the expanded ids; every moving part in at least one
    pid = {q["id"] for q in parts}
    motions, named = [], set()
    for m in plan.get("motions") or []:
        if not isinstance(m, dict):
            continue
        ps = []
        for x in m.get("parts") or []:
            x = _slug(x)
            ps += [g for g in groups.get(x, [x]) if g in pid]
        ps = [x for x in dict.fromkeys(ps) if next(q for q in parts if q["id"] == x)["joint"]["type"] != "fixed"]
        if ps:
            motions.append({"name": _pascal(m.get("name") or ps[0] + "_move"), "label": str(m.get("label") or "")[:120],
                            "parts": ps, "seconds": max(0.5, min(6.0, float(m.get("seconds") or 1.5)))})
            named.update(ps)
    for g, members in groups.items():
        ms = [x for x in members if x in pid and x not in named
              and next(q for q in parts if q["id"] == x)["joint"]["type"] != "fixed"]
        if ms:
            q0 = next(q for q in parts if q["id"] == ms[0])
            verb = {"hinge": "Open", "slide": "Slide", "spin": "Spin", "detach": "Remove"}[q0["joint"]["type"]]
            motions.append({"name": f"{_pascal(g)}_{verb}", "label": f"{verb.lower()} the {g.replace('_', ' ')}",
                            "parts": ms, "seconds": 1.0 if q0["joint"]["type"] == "spin" else 1.5})
    if plan["category"] in EXPLODE_CATEGORIES or plan.get("explode"):
        motions.append({"name": "Explode", "label": "pull every part apart", "parts": [q["id"] for q in parts
                                                                                        if q["parent"]], "seconds": 2.0,
                        "explode": True})
    seen_m = set()
    for m in motions:
        while m["name"] in seen_m:
            m["name"] += "_2"
        seen_m.add(m["name"])
    plan["motions"] = motions
    plan["root"] = root["id"]
    return plan


def _centre(r: dict) -> np.ndarray:
    return np.array([sum(r[k]) / 2 for k in AXES])


def make_plan(prompt: str, image: Path, category: Optional[str]) -> dict:
    import mesh3d
    content = [mesh3d._img_part(image, 1024),
               {"type": "text", "text": f"What the user wants:\n{prompt}\n"
                                        + (f"(category: {category})\n" if category and category != "auto" else "")
                                        + "Plan the parts."}]
    plan = S._llm_json(PLAN_SYSTEM, content, max_tokens=7000, temperature=0.3)
    if not plan.get("parts"):
        raise RuntimeError("the prompt LLM wrote no parts for the plan")
    if category and category != "auto":
        plan["category"] = category
    return plan


# ------------------------------------------------------------------ geometry helpers
def _load(path) -> "trimesh.Trimesh":
    import trimesh
    m = trimesh.load(str(path), force="scene", process=False)
    meshes = [g.copy() for g in m.dump()] if isinstance(m, trimesh.Scene) else [m]
    meshes = [g for g in meshes if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if not meshes:
        raise RuntimeError(f"{Path(path).name} has no mesh")
    return meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)


SNAP = 0.2             # a region edge this close to the object's side (or top) is taken to reach it


def _snap_region(q: dict, root_id: str) -> tuple:
    """-> (region, changed). The planner places a side part's region a little inside the model's box (the 5.48.3
    Corvette's doors stopped 15% short of the car's side and the wheels' outer faces stayed in the body), so a cut
    part on one side whose outer edge is near that side is taken out to it; likewise a roof part's top edge."""
    if q["id"] == root_id or q.get("source") != "whole":
        return q["region"], False
    r = {k: list(v) for k, v in q["region"].items()}
    lr, bt = r["left_right"], r["bottom_top"]
    if 0 < lr[0] <= SNAP and lr[1] <= 0.5:
        lr[0] = 0.0
    if 1 > lr[1] >= 1 - SNAP and lr[0] >= 0.5:
        lr[1] = 1.0
    if 1 > bt[1] >= 1 - SNAP and bt[0] >= 0.5:
        bt[1] = 1.0
    return r, r != q["region"]


def _box_of(region: dict, lo: np.ndarray, hi: np.ndarray) -> tuple:
    """A plan region (the object's own left-right etc.) -> an axis-aligned box in glTF coordinates."""
    size = hi - lo
    lr, bt, bf = region["left_right"], region["bottom_top"], region["back_front"]
    # left_right 0 = the object's left = +X (max x)
    x0, x1 = hi[0] - lr[1] * size[0], hi[0] - lr[0] * size[0]
    y0, y1 = lo[1] + bt[0] * size[1], lo[1] + bt[1] * size[1]
    z0, z1 = lo[2] + bf[0] * size[2], lo[2] + bf[1] * size[2]
    return np.array([x0, y0, z0]), np.array([x1, y1, z1])


PROFILE_BINS = 10
PROFILE_MARGIN = 0.4     # difference between the two ways round in how well the height profiles agree (correlation)


def _plan_profile(parts: list) -> np.ndarray:
    """The plan's height along the length: per slice from back to front, the top of the highest part there (0-1)."""
    h = np.zeros(PROFILE_BINS)
    for q in parts:
        r = q.get("region")
        if not r:
            continue
        b0, b1 = r["back_front"]
        for i in range(PROFILE_BINS):
            if b0 < (i + 1) / PROFILE_BINS and b1 > i / PROFILE_BINS:
                h[i] = max(h[i], float(r["bottom_top"][1]))
    return h


def _model_profile(whole) -> np.ndarray:
    """The model's height along its length (+Z = front): per slice, how high its surface reaches (0-1)."""
    lo, hi = whole.bounds
    c = np.asarray(whole.triangles_center, float)
    z = np.clip(((c[:, 2] - lo[2]) / max(hi[2] - lo[2], 1e-9) * PROFILE_BINS).astype(int), 0, PROFILE_BINS - 1)
    y = (c[:, 1] - lo[1]) / max(hi[1] - lo[1], 1e-9)
    return np.array([float(np.quantile(y[z == i], 0.98)) if np.any(z == i) else 0.0 for i in range(PROFILE_BINS)])


def profile_says_turn(whole, parts: list) -> Optional[bool]:
    """5.63.1: does the model stand the way round the plan describes? Compares where the model is tall with where the
    plan's parts are tall, along the length. The vision check turned the wooden cart round, which put its handle at
    the plan's back: every part's place was then wrong (rear wheels' boxes empty, the handle's box cut the body, the
    name finder's masks rejected by place). A tall end is a plain fact of the mesh, and it does not depend on how long
    the planner guessed the handle to be. True: turn it round. False: it stands right. None: the plan is as tall at
    both ends (a car), or the two ways round agree about equally with it."""
    hp = _plan_profile(parts)
    hm = _model_profile(whole)
    if np.std(hp) < 1e-6 or np.std(hm) < 1e-6:
        return None

    def agree(a, b):
        return float(np.corrcoef(a, b)[0, 1])
    if agree(hp, hp[::-1]) > 0.9:                       # the plan itself reads the same from both ends
        return None
    stay, turn = agree(hm, hp), agree(hm[::-1], hp)
    if abs(stay - turn) < PROFILE_MARGIN:
        return None
    return turn > stay


BULK_BINS = 40
BULK_AREA = 0.2          # a slice with less surface than this share of the fullest slice is not the body (a pole, a boom)
BULK_WIDTH = 0.4         # ... and is narrower than this share of the model's width


def bulk_range(whole) -> tuple:
    """-> (b0, b1): the share of the model's length (+Z, back to front) its body takes, without a thin part that sticks
    out at an end (a cart's handle, a crane's boom, a trailer's drawbar). By surface and width per slice."""
    lo, hi = whole.bounds
    try:                                      # points spread evenly over the surface: a large face has one centre
        import trimesh
        c = np.asarray(trimesh.sample.sample_surface(whole, 80_000, seed=0)[0], float)
        a = np.ones(len(c))
    except Exception:  # noqa: BLE001
        c = np.asarray(whole.triangles_center, float)
        a = np.asarray(whole.area_faces, float)
    z = np.clip(((c[:, 2] - lo[2]) / max(hi[2] - lo[2], 1e-9) * BULK_BINS).astype(int), 0, BULK_BINS - 1)
    prof = np.bincount(z, weights=a, minlength=BULK_BINS)
    full = np.zeros(BULK_BINS, bool)
    for i in range(BULK_BINS):
        m = z == i
        if not np.any(m):
            continue
        wide = float(c[m, 0].max() - c[m, 0].min()) / max(float(hi[0] - lo[0]), 1e-9)
        full[i] = prof[i] >= BULK_AREA * prof.max() or wide >= BULK_WIDTH
    idx = np.nonzero(full)[0]
    if not len(idx):
        return 0.0, 1.0
    return float(idx[0]) / BULK_BINS, float(idx[-1] + 1) / BULK_BINS


END_PART_BEYOND = 0.5      # a part with at least this share of its length beyond the body's end is an end part
FIT_MIN_SHIFT = 0.05       # places that would move less than this are left as planned


def fit_plan_length(whole, parts: list, root_id: str) -> Optional[str]:
    """The plan's places along the length are fitted to the model that was built. The planner writes them from the
    picture, before there is a model, as shares of the whole length, and guesses how much of it a part that sticks
    out takes: for the wooden cart "body 10-90 %, handle 90-100 %", while on the model the body ends at 60 % and the
    handle is the other 40 %. The front wheels' places then lay under the handle in empty air.
    5.63.5: one rule in place of 5.63.3's and 5.63.4's two, which each fitted the plan of the run before and missed
    the next one (the planner writes a different plan every run; the last put the handle at 75-100 %, overlapping the
    body, with the wheels poking out past both ends of it, and neither rule applied):
    - an END PART is a part that lies mostly beyond the body's end, at an end where the model is thin (bulk_range).
      It gets the model's thin end, at the full width (the cart's handle stood 27 % off centre, outside its narrow
      place) and, when it is the only one there, the full height;
    - ALL THE OTHER PARTS together get the rest of the model: the stretch of the plan they take up, from the
      rearmost to the foremost of them, is laid on the model's body stretch, or on the model's end where no end part
      is. A plan that leaves an end empty is thereby stretched to the model's end (5.63.4).
    Changes the parts' regions; -> a note, or None when nothing moved by more than FIT_MIN_SHIFT."""
    root = next((q for q in parts if q["id"] == root_id and q.get("region")), None)
    if root is None:
        return None
    r0, r1 = (float(v) for v in root["region"]["back_front"])
    b0, b1 = bulk_range(whole)
    others = [q for q in parts if q["id"] != root_id and q.get("region")]

    def bf(q):
        return float(q["region"]["back_front"][0]), float(q["region"]["back_front"][1])

    def beyond(q, front: bool) -> bool:
        a, b = bf(q)
        out = (b - max(a, r1)) if front else (min(b, r0) - a)
        return out > 0.02 and out / max(b - a, 1e-9) >= END_PART_BEYOND
    e_front = [q for q in others if beyond(q, True)] if b1 < 0.88 else []
    e_back = [q for q in others if beyond(q, False) and not any(q is e for e in e_front)] if b0 > 0.12 else []
    inner = [root] + [q for q in others if not any(q is e for e in e_front + e_back)]
    o0, o1 = min(bf(q)[0] for q in inner), max(bf(q)[1] for q in inner)
    if o1 - o0 < 0.2:
        return None
    n0 = b0 if e_back else 0.0
    n1 = b1 if e_front else 1.0
    if b1 < 0.88 and not e_front:          # a thin end no part of the plan is planned for: that end stays as planned
        n1 = o1
    if b0 > 0.12 and not e_back:
        n0 = o0
    moved = 0.0
    before = {q["id"]: bf(q) for q in inner + e_front + e_back}
    for q in inner:
        a, b = bf(q)
        q["region"]["back_front"] = [round(n0 + (n1 - n0) * (a - o0) / (o1 - o0), 4),
                                     round(n0 + (n1 - n0) * (b - o0) / (o1 - o0), 4)]
    for ends, lo_, hi_ in ((e_front, n1, 1.0), (e_back, 0.0, n0)):
        if not ends:
            continue
        x0, x1 = min(bf(q)[0] for q in ends), max(bf(q)[1] for q in ends)
        for q in ends:
            a, b = bf(q)
            q["region"]["back_front"] = [round(lo_ + (hi_ - lo_) * (a - x0) / max(x1 - x0, 1e-9), 4),
                                         round(lo_ + (hi_ - lo_) * (b - x0) / max(x1 - x0, 1e-9), 4)]
            for k in (["left_right", "bottom_top"] if len(ends) == 1 else ["left_right"]):
                if [float(v) for v in q["region"].get(k) or [0, 1]] != [0.0, 1.0]:
                    q["region"][k] = [0.0, 1.0]
                    moved = 1.0
    moved = max([moved] + [abs(x - y) for q in inner + e_front + e_back for x, y in zip(before[q["id"]], bf(q))])
    if moved <= FIT_MIN_SHIFT:
        for q in inner + e_front + e_back:                     # nothing worth moving: exactly as planned
            q["region"]["back_front"] = [before[q["id"]][0], before[q["id"]][1]]
        return None
    said = []
    for ends, word, share in ((e_front, "front", 1 - b1), (e_back, "back", b0)):
        if ends:
            was = max(bf_[1] for bf_ in (before[q["id"]] for q in ends)) - min(bf_[0] for bf_ in (before[q["id"]] for q in ends))
            said.append(f"the model's {word} {share:.0%} is a thin part and goes to "
                        + ", ".join(q.get("name") or q["id"] for q in ends) + f" (the plan gave {was:.0%} of the length)")
    said.append(f"the other parts, planned from {o0:.0%} to {o1:.0%} of the length, were laid over {n0:.0%} to {n1:.0%}"
                + (" (the plan left an end empty)" if (not e_back and o0 > FIT_MIN_SHIFT and n0 == 0.0)
                   or (not e_front and o1 < 1 - FIT_MIN_SHIFT and n1 == 1.0) else ""))
    return "the plan's places were fitted to the model's length: " + "; ".join(said)


def _axis_shares(blo, bhi, rlo, rhi) -> np.ndarray:
    """Per axis: the share of box b's side that lies inside box r. 5.63.0: a flat box (the face centres of a wheel's
    outer disc, a panel) has no volume, so the volume share called it 0 inside whatever box held it; a flat side counts
    by where it lies."""
    blo, bhi, rlo, rhi = (np.asarray(a, float) for a in (blo, bhi, rlo, rhi))
    thin = np.maximum(1e-3 * (rhi - rlo) + 1e-9 - (bhi - blo), 0.0) / 2
    blo, bhi = blo - thin, bhi + thin
    inter = np.clip(np.minimum(bhi, rhi) - np.maximum(blo, rlo), 0, None)
    return inter / np.maximum(bhi - blo, 1e-12)


def _inside_share(blo, bhi, rlo, rhi) -> float:
    return float(np.prod(_axis_shares(blo, bhi, rlo, rhi)))


def _match_score(slo, shi, rlo, rhi, grow: float = MATCH_GROW, min_pad: float = 0.0) -> float:
    """How well a segment's box fits a plan part's box, 0..1. The plan's boxes are the LLM's estimate from one picture
    and sit off by a fraction of a part: on the 5.49.1 Corvette each P3-SAM wheel lay 30 cm behind and 30 cm above
    its planned box, only 35 % of it inside, so the strict inside-share test matched none of the four wheels. Half the
    score is how much of the segment lies in the part's box grown by `grow` each way (at least min_pad); the other
    half is how much of the part's own box the segment covers, so a large body panel that happens to contain a small
    part's box does not win it (the whole 151 000-face body held both door boxes). The score is the geometric mean of
    the two halves, so both must be fair; the segment's centre must lie in the grown box and at least half of it
    inside that box.
    5.63.0: the cover is the geometric mean of the three per-axis covers, not their product (the share of the box's
    volume). A thin part fills little of a generous box: a wheel in a box 4 times as thick and 1.2 times as round
    scored 0.42, a handle pole in a box 0.3 wide 0.33, a spoked wheel's hub 0.27, all under MATCH_MIN, and the cart's
    wheels and handle matched nothing."""
    slo, shi, rlo, rhi = (np.asarray(a, float) for a in (slo, shi, rlo, rhi))
    pad = np.maximum((rhi - rlo) * grow, float(min_pad))
    glo, ghi = rlo - pad, rhi + pad
    c = (slo + shi) / 2
    if np.any(c < glo) or np.any(c > ghi):
        return 0.0
    a = _inside_share(slo, shi, glo, ghi)
    if a < 0.5:
        return 0.0
    cover = float(np.prod(np.maximum(_axis_shares(rlo, rhi, slo, shi), 1e-3)) ** (1.0 / 3.0))
    return float(np.sqrt(a * cover))


def _robust_box(centres: np.ndarray, area: np.ndarray, q: float = 0.02) -> tuple:
    """5.63.0: a segment's box from the 2nd to the 98th percentile of its face centres, by area: the box of all
    centres moves with one stray face (a perfect wheel with one face labelled far away scored 0.0)."""
    c = np.asarray(centres, float)
    w = np.asarray(area, float)
    if len(c) < 8 or float(w.sum()) <= 0:
        return c.min(0), c.max(0)
    lo, hi = np.zeros(3), np.zeros(3)
    for k in range(3):
        o = np.argsort(c[:, k], kind="stable")
        cw = np.cumsum(w[o]) / float(w.sum())
        lo[k] = c[o[min(int(np.searchsorted(cw, q)), len(o) - 1)], k]
        hi[k] = c[o[min(int(np.searchsorted(cw, 1.0 - q)), len(o) - 1)], k]
    return lo, hi


def match_segments(units: list, centres: np.ndarray, area: np.ndarray, boxes: dict, order: list,
                   surface: Optional["Surface"] = None, min_pad: float = 0.0) -> tuple:
    """5.63.0: P3-SAM's segments -> the plan's parts. -> ({part id: [unit indices]}, [(part id, what was done)],
    {part id: score of its best segment, or of the segments put together}).
    units: face index arrays (one per segment); boxes: {part id: (lo, hi)}; order: the part ids, smallest box first.
    1. each segment goes to the part it fits best (_match_score on its robust box) at MATCH_MIN or more;
    2. a left-over segment joins a matched part when it lies inside that part's own box and borders mostly that part
       (the hub and spokes of a wheel whose tyre matched), in rounds, so a hub inside a disc inside a tyre follows;
    3. a part nothing matched takes the left-over segments that lie in its grown box when together they fit it (a
       wheel that P3-SAM cut into pieces too small to match one by one).
    Before, a segment was scored alone, by the share of the box's volume it filled, and all that matched nothing was
    dropped without a word."""
    got: dict = {qid: [] for qid in order}
    said: list = []
    strength: dict = {}
    if not units:
        return got, said, strength
    ubox = [_robust_box(centres[u], area[u]) for u in units]
    uarea = np.array([float(area[u].sum()) for u in units])
    free = set(range(len(units)))
    for i in range(len(units)):
        best, score = None, MATCH_MIN
        for qid in order:
            sc = _match_score(*ubox[i], *boxes[qid], min_pad=min_pad)
            if sc > score:
                best, score = qid, sc
        if best is not None:
            got[best].append(i)
            free.discard(i)
            strength[best] = max(strength.get(best, 0.0), score)

    def union_box(ids: list) -> tuple:
        f = np.concatenate([units[i] for i in ids])
        return _robust_box(centres[f], area[f])

    def share_in(i: int, lo, hi) -> float:
        c = centres[units[i]]
        inb = np.all((c >= lo) & (c <= hi), axis=1)
        return float(area[units[i]][inb].sum()) / max(float(uarea[i]), 1e-12)

    edge = 0.01 * float(np.ptp(centres, axis=0).max())
    owner = np.full(len(centres), -1)                # unit index per face
    for i, u in enumerate(units):
        owner[u] = i
    joined: dict = {}
    for _ in range(4):
        moved = False
        part_of = {i: qid for qid, ids in got.items() for i in ids}
        tight = {qid: union_box(ids) for qid, ids in got.items() if ids}
        for i in sorted(free):
            best, share = None, MERGE_INSIDE
            for qid, (lo, hi) in tight.items():
                pad = np.maximum((hi - lo) * 0.1, edge)   # (a tread's face centres stop short of its discs)
                sh = share_in(i, lo - pad, hi + pad)
                if sh >= share:
                    best, share = qid, sh
            if best is None:
                continue
            if surface is not None:                  # its border: mostly along that part, or it is a loose shell
                e = surface.adj
                oa, ob = owner[e[:, 0]], owner[e[:, 1]]
                rim = np.r_[ob[(oa == i) & (ob != i)], oa[(ob == i) & (oa != i)]]
                # 5.74.0: a border with another left-over segment that lies in the same place says nothing yet. A loose
                # disc that came in two halves bordered only its other half, so both were left out of the wheel
                lo, hi = tight[best]
                pad = np.maximum((hi - lo) * 0.1, edge)
                mates = {k for k in {int(o) for o in rim} & free if share_in(k, lo - pad, hi + pad) >= MERGE_INSIDE}
                rim = np.array([o for o in rim if int(o) not in mates], int)
                if len(rim):
                    along = sum(1 for o in rim if o >= 0 and part_of.get(int(o)) == best)
                    if along < MERGE_RIM * len(rim):
                        continue
            got[best].append(i)
            free.discard(i)
            joined[best] = joined.get(best, 0) + 1
            moved = True
        if not moved:
            break
    for qid, k in joined.items():
        said.append((qid, f"{k} more segment{'s' if k != 1 else ''} joined it (inside it, along its edge)"))
    for qid in order:
        if got[qid] or not free:
            continue
        pad = np.maximum((boxes[qid][1] - boxes[qid][0]) * MATCH_GROW, float(min_pad))
        cand = [i for i in sorted(free) if share_in(i, boxes[qid][0] - pad, boxes[qid][1] + pad) >= MERGE_INSIDE]
        if len(cand) < 2:
            continue
        sc = _match_score(*union_box(cand), *boxes[qid], min_pad=min_pad)
        if sc >= MATCH_MIN:
            got[qid] = cand
            free -= set(cand)
            strength[qid] = sc
            said.append((qid, f"put together from {len(cand)} segments that fit its place only together"))
    return got, said, strength


def _align_to_source(v: np.ndarray, src: np.ndarray, samples: int = 4000, info: Optional[dict] = None) -> np.ndarray:
    """Bring points from a segmentation model's own frame into the source model's frame. P3-SAM and X-Part work on a
    normalised copy (centred, unit size, possibly with the axes swapped), so the 5.48.3 Corvette's 15 P3-SAM parts
    matched none of the 12 planned ones: their boxes were in the wrong place. Each axis order and sign is tried with
    a box fit, and the one whose points sit closest to the source surface wins.
    5.63.0: half of the 48 fits are mirror images. On a symmetric model a mirror image ties with the turn it mirrors
    and could win by noise, leaving X-Part's parts mirrored and inside out. A turn wins unless a mirror image is
    clearly closer (a tenth); info["mirrored"] then says so, and the caller turns the faces back out."""
    from itertools import permutations, product
    from scipy.spatial import cKDTree
    v = np.asarray(v, float)
    src = np.asarray(src, float)
    rng = np.random.default_rng(0)
    vs = v[rng.choice(len(v), min(samples, len(v)), replace=False)] if len(v) else v
    tree = cKDTree(src[rng.choice(len(src), min(samples * 4, len(src)), replace=False)])
    s_lo, s_hi = src.min(0), src.max(0)
    size = float(np.max(s_hi - s_lo)) or 1.0
    best, best_err = None, np.inf
    mirror, mirror_err = None, np.inf
    for perm in permutations(range(3)):
        for signs in product((1.0, -1.0), repeat=3):
            def fit(x, perm=perm, signs=signs):
                y = x[:, perm] * np.array(signs)
                lo, hi = y.min(0), y.max(0)
                return (y - lo) * ((s_hi - s_lo) / np.maximum(hi - lo, 1e-9)) + s_lo, (lo, hi)
            if not len(vs):
                break
            y, _ = fit(vs)
            err = float(np.mean(tree.query(y, workers=-1)[0])) / size
            turn = np.linalg.det(np.eye(3)[list(perm)] * np.array(signs)[:, None]) > 0
            if turn and err < best_err:
                best, best_err = (perm, signs), err
            elif not turn and err < mirror_err:
                mirror, mirror_err = (perm, signs), err
    if mirror is not None and (best is None or mirror_err < 0.9 * best_err):
        best = mirror
    if info is not None:
        info["mirrored"] = best is not None and best is mirror
    if best is None:
        return v
    perm, signs = best
    y = v[:, perm] * np.array(signs)
    lo, hi = y.min(0), y.max(0)
    return (y - lo) * ((s_hi - s_lo) / np.maximum(hi - lo, 1e-9)) + s_lo


def _texture_of(vis):
    """The picture of a textured mesh's material, or None."""
    import trimesh
    if isinstance(vis, trimesh.visual.TextureVisuals) and vis.uv is not None and vis.material is not None:
        return getattr(vis.material, "baseColorTexture", None) or getattr(vis.material, "image", None)
    return None


def _texels(img, uv: np.ndarray) -> np.ndarray:
    a = np.asarray(img.convert("RGB"))
    h, w = a.shape[:2]
    px = np.clip((uv[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
    py = np.clip((1 - uv[:, 1] % 1.0) * (h - 1), 0, h - 1).astype(int)
    return a[py, px]


def _colour_samples(whole) -> tuple:
    """(points, colours) of the whole model at its vertices and face centres, for the transfer without rtree."""
    vis = whole.visual
    img = _texture_of(vis)
    f = np.asarray(whole.faces)
    if img is not None:
        uv = np.asarray(vis.uv, float)
        cols = np.concatenate([_texels(img, uv), _texels(img, uv[f].mean(1))])
    else:
        v2 = vis.to_color() if hasattr(vis, "to_color") else vis
        cols = np.concatenate([np.asarray(v2.vertex_colors)[:, :3], np.asarray(v2.face_colors)[:, :3]])
    return np.concatenate([np.asarray(whole.vertices, float), np.asarray(whole.triangles_center, float)]), cols


def _vertex_colours_from(part, whole) -> Optional[str]:
    """Colour a part (regenerated geometry, no texture) from the textured whole model: each vertex takes the colour of
    the nearest point on the whole model's surface. -> how it was done: "surface", "nearest" or None (no colour).
    5.63.0: trimesh's nearest surface point needs rtree, which the image did not install; the error was swallowed and
    every X-Part part (and every box-cut piece that lost its UVs) came out with no colour at all, without a word.
    Without rtree each vertex now takes the colour of the nearest vertex or face centre of the whole model (a cKDTree
    on all cores), and the caller is told which way was used."""
    import trimesh
    cols, how = None, None
    try:
        pts, _, tri = trimesh.proximity.closest_point(whole, part.vertices)
        img = _texture_of(whole.visual)
        if img is not None:
            f = whole.faces[tri]
            bary = trimesh.triangles.points_to_barycentric(whole.triangles[tri], pts)
            cols = _texels(img, (whole.visual.uv[f] * bary[:, :, None]).sum(1))
        else:
            v2 = whole.visual.to_color() if hasattr(whole.visual, "to_color") else whole.visual
            cols = np.asarray(v2.face_colors)[tri][:, :3]
        how = "surface"
    except Exception as exc:  # noqa: BLE001
        log.info("assembly: no nearest-surface colour transfer (%s); taking the nearest vertex's colour", exc)
        cols = None
    if cols is None:
        try:
            from scipy.spatial import cKDTree
            sp, sc = _colour_samples(whole)
            _, i = cKDTree(sp).query(np.asarray(part.vertices, float), workers=-1)
            cols, how = sc[i], "nearest"
        except Exception as exc:  # noqa: BLE001
            log.warning("assembly: colour transfer failed: %s", exc)
            return None
    rgba = np.concatenate([np.asarray(cols)[:, :3].astype(np.uint8), np.full((len(cols), 1), 255, np.uint8)], 1)
    part.visual = trimesh.visual.ColorVisuals(part, vertex_colors=rgba)
    return how


def _weld(m):
    """5.63.0: join the vertices a plane cut left doubled (same place, same UV): a 20k-face sphere with one box cut
    came back as 585 loose pieces, delivered that way when under its triangle budget, with a shading break along
    every cut line. UV seams stay seams."""
    try:
        if m is not None and len(m.faces):
            m.merge_vertices(merge_norm=True)
    except Exception as exc:  # noqa: BLE001
        log.info("assembly: cut piece not welded: %s", exc)
    return m


def _box_split(m, box: tuple, colour_from=None, coloured: Optional[set] = None) -> tuple:
    """Cut a mesh along the six planes of a box: -> (the part inside, the rest outside), with clean straight edges
    (no saw teeth along the cut). Either may be None. coloured: collects how pieces that lost their UVs were coloured
    (_vertex_colours_from).
    5.63.0: only the faces that reach into the box are cut (the first plane used to slice the whole model in two,
    far from the part), and both pieces are welded."""
    import trimesh
    inside, outs = m, []
    try:
        t = np.asarray(m.triangles)
        near = np.all((t.max(axis=1) >= box[0]) & (t.min(axis=1) <= box[1]), axis=1)
        if not near.any():
            return None, m
        if not near.all():
            outs.append(m.submesh([np.nonzero(~near)[0]], append=True))
            inside = m.submesh([np.nonzero(near)[0]], append=True)
    except Exception as exc:  # noqa: BLE001
        log.info("assembly: box cut on the whole mesh (%s)", exc)
        inside, outs = m, []
    for axis in range(3):
        for sign, val in ((1.0, box[0][axis]), (-1.0, box[1][axis])):
            n = np.zeros(3)
            n[axis] = sign
            o = np.zeros(3)
            o[axis] = val
            try:
                out = trimesh.intersections.slice_mesh_plane(inside, -n, o)
                inn = trimesh.intersections.slice_mesh_plane(inside, n, o)
            except Exception as exc:  # noqa: BLE001
                log.info("assembly: box cut failed (%s); cutting by face centres", exc)
                c = m.triangles_center
                fm = np.all((c >= box[0]) & (c <= box[1]), axis=1)
                if not fm.any():
                    return None, m
                return m.submesh([np.nonzero(fm)[0]], append=True), (m.submesh([np.nonzero(~fm)[0]], append=True)
                                                                      if (~fm).any() else None)
            if out is not None and len(out.faces):
                outs.append(out)
            inside = inn
            if inside is None or not len(inside.faces):
                return None, m
    rest = trimesh.util.concatenate(outs) if outs else None
    inside, rest = _weld(inside), _weld(rest)
    if colour_from is not None:
        for piece in (inside, rest):
            if piece is not None and getattr(piece.visual, "kind", None) is None:
                how = _vertex_colours_from(piece, colour_from)
                if coloured is not None:
                    coloured.add(how)
    return inside, rest


# ------------------------------------------------------------------ joints
def _dir(word: str, centre: np.ndarray) -> np.ndarray:
    w = word.strip().lower()
    side = 1.0 if centre[0] >= 0 else -1.0
    return np.array({"up": (0, 1, 0), "down": (0, -1, 0), "forward": (0, 0, 1), "front": (0, 0, 1),
                     "back": (0, 0, -1), "backward": (0, 0, -1), "left": (1, 0, 0), "right": (-1, 0, 0),
                     "out": (side, 0, 0), "outward": (side, 0, 0), "in": (-side, 0, 0),
                     "inward": (-side, 0, 0)}.get(w, (0, 1, 0)), float)


def _pivot(lo: np.ndarray, hi: np.ndarray, edge: str, centre_x: float) -> np.ndarray:
    p = (lo + hi) / 2
    side = 1 if centre_x >= 0 else -1
    for w in re.findall(r"[a-z]+", edge.lower()):
        if w in ("front",):
            p[2] = hi[2]
        elif w in ("back", "rear"):
            p[2] = lo[2]
        elif w in ("top", "upper"):
            p[1] = hi[1]
        elif w in ("bottom", "lower"):
            p[1] = lo[1]
        elif w == "left":
            p[0] = hi[0]
        elif w == "right":
            p[0] = lo[0]
        elif w in ("outer", "outside"):
            p[0] = hi[0] if side > 0 else lo[0]
        elif w in ("inner", "inside"):
            p[0] = lo[0] if side > 0 else hi[0]
    return p


def _axis(word: str, lo, hi, joint_type: str) -> np.ndarray:
    if word in AXES:
        v = np.zeros(3)
        v[AXES[word]] = 1.0
        return v
    ext = hi - lo
    i = int(np.argmin(ext)) if joint_type == "spin" else int(np.argmax(ext[[0, 2]]) * 2)
    v = np.zeros(3)
    v[i] = 1.0
    return v


def _quat(axis: np.ndarray, deg: float) -> list:
    a = axis / max(np.linalg.norm(axis), 1e-12)
    s = math.sin(math.radians(deg) / 2)
    return [float(a[0] * s), float(a[1] * s), float(a[2] * s), float(math.cos(math.radians(deg) / 2))]


def _rot(axis: np.ndarray, deg: float) -> np.ndarray:
    a = axis / max(np.linalg.norm(axis), 1e-12)
    t = math.radians(deg)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


def _ease(t: float) -> float:
    return t * t * (3 - 2 * t)


HINGE_CONTACT = 0.015     # of the object's diagonal: a part's points this near its parent touch it
HINGE_FAR = 0.25          # of the part's longest side: a hinge line farther than this from every touching point is moved


def hinge_at_contact(part_mesh, parent_mesh, pivot, axis, diag: float) -> Optional[np.ndarray]:
    """5.63.4: a hinge lies where the part meets what it hangs on. The planner names the hinge's edge on the part's own
    box from the picture ("front bottom"), and for a part that sticks out that can be its free end: the wooden cart's
    handle (live, 5.63.3) was hinged at its far tip, 20 cm from the cart, and swung away into the air when it "opened".
    A door, a lid or a bonnet touches its parent along its whole rim, so whichever edge the plan names is near a
    touching point and nothing changes. -> the pivot moved to the middle of the touching points, or None to keep it
    (the hinge line is near them already, or the part touches nothing)."""
    try:
        from scipy.spatial import cKDTree
        pv = np.asarray(part_mesh.vertices, float)
        if len(pv) > 20000:
            pv = pv[np.random.default_rng(0).choice(len(pv), 20000, replace=False)]
        d, _ = cKDTree(np.asarray(parent_mesh.vertices, float)).query(pv)
    except Exception:  # noqa: BLE001
        return None
    touch = pv[d <= max(HINGE_CONTACT * diag, float(d.min()) + 1e-9)] if len(pv) and d.min() <= 2 * HINGE_CONTACT * diag else pv[:0]
    if len(touch) < 3:
        return None
    a = np.asarray(axis, float) / max(float(np.linalg.norm(axis)), 1e-12)
    off = touch - np.asarray(pivot, float)
    off -= np.outer(off @ a, a)                                   # distance from the hinge LINE, not from the point
    ext = float(np.max(part_mesh.bounds[1] - part_mesh.bounds[0]))
    if float(np.linalg.norm(off, axis=1).min()) <= HINGE_FAR * ext:
        return None
    return touch.mean(axis=0)


def joint_track(part: dict, mesh_lo, mesh_hi, centroid, obj_lo, obj_hi, pivot_at=None) -> tuple:
    """-> (pivot, track dict for the motion with rotation/translation keys, final 4x4 pose, info) for one part.
    pivot_at: use this point as the hinge's pivot instead of the plan's edge of the part's box."""
    j = part["joint"]
    jt = j["type"]
    centre = (mesh_lo + mesh_hi) / 2
    obj_size = obj_hi - obj_lo
    info = {"type": jt}
    pivot = _pivot(mesh_lo.copy(), mesh_hi.copy(), j.get("edge") or "center", centre[0])
    if pivot_at is not None and jt == "hinge":
        pivot = np.asarray(pivot_at, float).copy()
    pose = np.eye(4)
    track = {}
    if jt in ("hinge", "spin"):
        axis = _axis(j.get("axis") or "auto", mesh_lo, mesh_hi, jt)
        if jt == "spin":
            pivot = centre.copy()
            steps = 8
            track["rotation"] = [[i / steps, _quat(axis, 360.0 * i / steps)] for i in range(steps + 1)]
            info.update(axis=axis.tolist(), degrees=360, loop=True)
        else:
            deg = abs(float(j.get("degrees") or 70))
            want = _dir(j.get("opens") or "up", centre)
            moved = [(s, float(np.dot(_rot(axis, s * deg) @ (centroid - pivot) + pivot - centroid, want)))
                     for s in (1, -1)]
            sign = max(moved, key=lambda m: m[1])[0]
            deg *= sign
            track["rotation"] = [[i / (EASE_SAMPLES - 1), _quat(axis, deg * _ease(i / (EASE_SAMPLES - 1)))]
                                 for i in range(EASE_SAMPLES)]
            r = _rot(axis, deg)
            pose[:3, :3] = r
            pose[:3, 3] = pivot - r @ pivot
            info.update(axis=axis.tolist(), degrees=round(deg, 1))
    elif jt == "slide":
        d = _dir(j.get("opens") or "up", centre)
        ext = mesh_hi - mesh_lo
        dist = float(j.get("distance") or 0.8) * float(np.abs(d) @ ext)
        track["translation"] = [[i / (EASE_SAMPLES - 1), (d * dist * _ease(i / (EASE_SAMPLES - 1))).tolist()]
                                for i in range(EASE_SAMPLES)]
        pose[:3, 3] = d * dist
        info.update(direction=d.tolist(), distance=round(dist, 4))
    elif jt == "detach":
        lift = float((mesh_hi - mesh_lo)[1] * 0.8 + obj_size[1] * 0.15)
        if j.get("stow"):
            slo, shi = _box_of(j["stow"], obj_lo, obj_hi)
            dest = (slo + shi) / 2 - centre
        else:
            side = 1.0 if centre[0] >= 0 else -1.0
            dest = np.array([side * obj_size[0] * 0.9, 0.0, 0.0])
        up = np.array([0.0, lift + max(0.0, dest[1]), 0.0])
        keys = [[0.0, [0, 0, 0]]]
        for i in range(1, 6):
            keys.append([0.4 * i / 5, (up * _ease(i / 5)).tolist()])
        for i in range(1, 8):
            t = _ease(i / 7)
            v = up + (np.array([dest[0], 0, dest[2]]) * t) + np.array([0, (dest[1] - up[1]) * t, 0]) * (i == 7)
            keys.append([0.4 + 0.6 * i / 7, v.tolist()])
        track["translation"] = keys
        pose[:3, 3] = np.array(keys[-1][1])
        info.update(lifted=round(lift, 4), stowed=bool(j.get("stow")))
    return pivot, track, pose, info


def explode_track(centre, obj_centre, obj_size, depth: int) -> tuple:
    d = centre - obj_centre
    n = np.linalg.norm(d)
    d = d / n if n > 1e-9 else np.array([0, 1.0, 0])
    dist = float(np.linalg.norm(obj_size)) * (0.25 + 0.1 * depth)
    keys = [[i / (EASE_SAMPLES - 1), (d * dist * _ease(i / (EASE_SAMPLES - 1))).tolist()] for i in range(EASE_SAMPLES)]
    pose = np.eye(4)
    pose[:3, 3] = d * dist
    return {"translation": keys}, pose


# ------------------------------------------------------------------ segmentation (Hunyuan3D-Part, optional)
# ComfyUI's output folder inside the comfyui container (entrypoint.sh: --output-directory /outputs). The isolated
# node packs (comfy-env) save into the folder they were given as a path, so the segmentation saves to an absolute path
# there and media-mcp reads it from its own mount of the same folder (OUTPUT_ROOT/COMFY_OUTPUT_SUBDIR). On the first
# 5.48.1 run a relative path landed somewhere /view could not see (HTTP 404).
COMFY_CONTAINER_OUT = os.environ.get("COMFY_CONTAINER_OUTPUT", "/outputs").rstrip("/")
# ComfyUI's own default output folder: the isolated packs save there whatever path ComfyUI was started with (X-Part
# did on the 5.48.3 test). Since 5.48.4 entrypoint.sh makes it a link to /outputs, so it maps to the same mount.
COMFY_APP_OUT = os.environ.get("COMFY_APP_OUTPUT", "/data/ComfyUI/output").rstrip("/")


def seg_graph(model_name: str, seed: int, prefix: str, xpart: bool, octree: int) -> dict:
    out_path = prefix if prefix.startswith("/") else f"{COMFY_CONTAINER_OUT}/{prefix}"
    g = {
        # the path loader: GeomPackLoadMesh's file list is fixed when ComfyUI starts (its isolated environment
        # caches the node's choices), so a file uploaded later was refused (HTTP 400 on the first GPU test)
        "1": {"class_type": "GeomPackLoadMeshPath", "inputs": {"file_path": model_name}},
        "2": {"class_type": "LoadSonataEncoder", "inputs": {"precision": "auto", "attn_backend": "auto"}},
        "3": {"class_type": "ComputeMeshFeatures", "inputs": {"mesh": ["1", 0], "sonata_config": ["2", 0],
                                                               "all_points": False, "point_num": 100000,
                                                               "seed": seed % (2 ** 32)}},
        "4": {"class_type": "LoadP3SAMSegmentor", "inputs": {"precision": "auto", "attn_backend": "auto"}},
        "5": {"class_type": "P3SAMSegmentMesh", "inputs": {"mesh_with_features": ["3", 0], "p3sam_config": ["4", 0],
                                                           "prompt_num": 400, "threshold": 0.95, "post_process": True,
                                                           "batch_size": 8}},
        "6": {"class_type": "GeomPackSaveMesh", "inputs": {"trimesh": ["5", 0], "file_path": f"{out_path}_segments",
                                                           "format": "ply"}},
        # where the file really went (the save node returns its full path)
        "10": {"class_type": "PreviewAny", "inputs": {"source": ["6", 0]}},
    }
    if xpart:
        g.update({
            "7": {"class_type": "ComputeMeshFeatures", "inputs": {"mesh": ["5", 0], "sonata_config": ["2", 0],
                                                                   "all_points": True, "point_num": 100000,
                                                                   "seed": seed % (2 ** 32)}},
            "8": {"class_type": "LoadXPartModels", "inputs": {"precision": "auto", "attn_backend": "auto"}},
            "9": {"class_type": "XPartGenerateParts", "inputs": {
                "mesh_with_features": ["7", 0], "bounding_boxes": ["5", 1], "xpart_config": ["8", 0],
                "octree_resolution": octree, "num_inference_steps": 25, "guidance_scale": -1.0, "seed": seed,
                "pc_size": 40960, "num_sdf_chunks": 30000, "output_coordinate_system": "Y-up (default)"}},
            # XPartGenerateParts is not an output node, so without something reading it ComfyUI skipped it (the
            # 5.48.1 run finished in 90 s with no parts). This also reports where it saved its GLB.
            "11": {"class_type": "PreviewAny", "inputs": {"source": ["9", 1]}},
        })
    return g


_release = {"n": 0}


def release_part_models(client, jid: str) -> bool:
    """5.51: P3-SAM, Sonata and X-Part run in the Hunyuan3D-Part pack's own worker process, which kept them on the card
    after the job (7.1 GB on 12-16; ComfyUI's own free can't reach it, so every later job ran short of VRAM). Run the
    pack's Clear All Model Caches node (patched by install.sh to unload the worker's models too). The trigger flips
    each time so ComfyUI never answers it from its cache."""
    if not S.comfy_has_node(client, "ClearAllModelCaches"):
        return False
    # the first release after media-mcp starts runs both values: ComfyUI may still hold either one from before the
    # restart, and a cached answer would release nothing
    rounds = 2 if _release["n"] == 0 else 1
    try:
        for _ in range(rounds):
            _release["n"] += 1
            flip = bool(_release["n"] % 2)
            S._comfy_exec(client, jid, f"assembly_release_{_release['n']}",
                          lambda: {"1": {"class_type": "ClearAllModelCaches", "inputs": {"trigger": flip}}})
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("job %s: the part models were not released: %s", jid, exc)
        return False


def _ui_text(entry: dict, node: str) -> str:
    try:
        t = (entry.get("outputs") or {}).get(node, {}).get("text") or []
        return str(t[0]) if t else ""
    except Exception:  # noqa: BLE001
        return ""


def _read_out(client, path: str, fallback_name: str, fallback_sub: str = "") -> bytes:
    """Read a file a ComfyUI node saved: through media-mcp's mount of ComfyUI's output folder when the path is under
    it, else through /view."""
    if path:
        p = path.strip()
        for root in (COMFY_CONTAINER_OUT, COMFY_APP_OUT):
            if not p.startswith(root + "/"):
                continue
            local = S.OUTPUT_ROOT / S.COMFY_OUTPUT_SUBDIR / p[len(root) + 1:]
            if local.is_file():
                data = local.read_bytes()
                try:
                    local.unlink()
                except OSError:
                    pass
                return data
    try:
        return _view(client, fallback_name, fallback_sub)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"{exc}; the node said it saved to {path or 'nothing'}") from None


def _view(client, name: str, subfolder: str = "") -> bytes:
    r = client.get("/view", params={"filename": name, "subfolder": subfolder, "type": "output"})
    if r.status_code != 200:
        raise RuntimeError(f"ComfyUI has no output {subfolder}/{name} (HTTP {r.status_code})")
    return r.content


def _read_labels(ply_bytes: bytes):
    """-> (mesh, face labels) from GeomPackSaveMesh's PLY (part_id as a face property)."""
    import trimesh
    m = trimesh.load(io.BytesIO(ply_bytes), file_type="ply", process=False)
    lab = None
    fa = getattr(m, "face_attributes", None) or {}
    for k in ("part_id", "face_part_id"):
        if k in fa:
            lab = np.asarray(fa[k]).astype(int).reshape(-1)
    if lab is None:
        raw = (m.metadata or {}).get("_ply_raw") or {}
        face = raw.get("face", {}).get("data")
        if face is not None and "part_id" in getattr(face, "dtype", np.dtype([])).names:
            lab = np.asarray(face["part_id"]).astype(int).reshape(-1)
    if lab is None or len(lab) != len(m.faces):
        raise RuntimeError("the segmentation saved no part labels")
    return m, lab


def segment(client, jid: str, glb: Path, work: Path, seed: int, xpart: bool, octree: int) -> dict:
    """Run P3-SAM (and X-Part) on the whole model. -> {"seg_mesh", "labels", "parts": [trimesh] or None}. Cached."""
    import trimesh
    cache = work / "segments.npz"
    parts_glb = work / "xpart_parts.glb"
    if cache.is_file():
        d = np.load(cache, allow_pickle=True)
        seg = trimesh.Trimesh(d["v"], d["f"], process=False)
        parts = None
        if xpart and parts_glb.is_file():
            parts = [g for g in trimesh.load(str(parts_glb), force="scene", process=False).dump()]
        return {"seg_mesh": seg, "labels": d["lab"], "parts": parts}
    S._update(jid, progress="cutting the model into its parts (P3-SAM" + (" + X-Part" if xpart else "") + ")")
    S._comfy_free(client)
    up = S._comfy_upload(client, glb, f"mcp_{jid}_whole.glb")
    prefix = f"mcp/{jid}/seg"
    try:
        entry = S._comfy_exec(client, jid, "assembly_segment", lambda: seg_graph(up, seed, prefix, xpart, octree)) or {}
    finally:
        release_part_models(client, jid)
    seg, lab = _read_labels(_read_out(client, _ui_text(entry, "10"), "seg_segments.ply", f"mcp/{jid}"))
    np.savez(cache, v=seg.vertices, f=seg.faces, lab=lab)
    parts = None
    if xpart:
        try:
            parts_glb.write_bytes(_read_out(client, _ui_text(entry, "11"), f"xpart_parts_{seed}.glb"))
            parts = [g for g in trimesh.load(str(parts_glb), force="scene", process=False).dump()]
        except Exception as exc:  # noqa: BLE001
            log.warning("job %s: X-Part output not read: %s", jid, exc)
    return {"seg_mesh": seg, "labels": lab, "parts": parts}


# ------------------------------------------------------------------ orientation
def orient(whole, category: str, side_png: Optional[Path], front_words: str) -> tuple:
    """-> (4x4 transform to the canonical frame, note). Up stays +Y. Elongated objects get their long axis on Z and,
    when the vision check can tell, the front at +Z."""
    T = np.eye(4)
    note = None
    if category not in ELONGATED:
        return T, note
    ext = whole.bounds[1] - whole.bounds[0]
    if ext[0] > ext[2] * 1.15:                         # long axis on X: a quarter turn about Y
        T[:3, :3] = _rot(np.array([0, 1.0, 0]), -90)
        note = "turned a quarter so its length runs front to back"
    return T, note


def straighten_yaw(whole, span: float = YAW_SPAN) -> float:
    """5.63.0: the turn about +Y (degrees, for _rot) that brings the model's own sides onto X and Z; 0.0 when no turn
    is clearly better. A model built from one picture stands as that picture shows it, so a cart drawn three-quarter
    on stands at a yaw, while every plan region becomes an axis-aligned box: at 10 degrees 2 of 4 wheels matched their
    boxes, at 35 degrees none, and the same boxes bound the name finder and the box cuts. Two measures:
    - the mirror plane (as texproject.symmetry_yaw): the turn after which the model is closest to its own mirror image
      in x or in z, taken when clearly better than no turn;
    - the footprint: the turn that makes the box around the model seen from above smallest, taken when that box is
      clearly smaller and the mirror measure does not get worse (the footprint alone would turn an aircraft, whose
      outline from above is a diamond, by 45 degrees)."""
    import trimesh
    from scipy.spatial import ConvexHull, cKDTree
    try:
        pts, _ = trimesh.sample.sample_surface(whole, 24000, seed=0)
    except Exception:  # noqa: BLE001
        pts = whole.vertices
    pts = np.asarray(pts, float)
    if len(pts) < 16:
        return 0.0
    size = float(np.ptp(pts, axis=0).max()) or 1.0
    tree = cKDTree(pts)
    probe = pts[:: max(1, len(pts) // 4000)]
    up = np.array([0.0, 1.0, 0.0])

    def cost(deg: float) -> float:
        r = _rot(up, deg)
        best = np.inf
        for ax in (0, 2):
            n = r[ax]                                    # the turned model's x (or z) axis, in the model's frame
            d = pts @ n
            mid = (d.min() + d.max()) / 2
            m = probe - 2.0 * np.outer(probe @ n - mid, n)
            best = min(best, float(np.mean(tree.query(m, workers=-1)[0])))
        return best / size

    hull = None
    try:
        xz = pts[:, [0, 2]]
        hull = xz[ConvexHull(xz).vertices]
    except Exception as exc:  # noqa: BLE001
        log.info("assembly: footprint not measured: %s", exc)

    def foot(deg: float) -> float:
        """The area of the box around the model seen from above, after the turn."""
        if hull is None:
            return 1.0
        t = math.radians(deg)
        x = hull[:, 0] * math.cos(t) + hull[:, 1] * math.sin(t)
        z = -hull[:, 0] * math.sin(t) + hull[:, 1] * math.cos(t)
        return float(np.ptp(x) * np.ptp(z))

    def refine(c0: float) -> tuple:
        fine = np.clip(np.arange(c0 - 3.0, c0 + 3.0 + 1e-6, 0.5), -span, span)
        costs = [cost(float(c)) for c in fine]
        return float(fine[int(np.argmin(costs))]), float(min(costs))

    here = cost(0.0)
    coarse = np.arange(-span, span + 1e-6, 3.0)
    best, cbest = refine(float(coarse[int(np.argmin([cost(float(c)) for c in coarse]))]))
    # a square table mirrors as well across its diagonals: of two such turns 45 degrees apart, the one with the
    # smaller box from above has the sides on the axes
    alt, calt = refine(best - 45.0 if best > 0 else best + 45.0)
    if calt <= 1.25 * cbest and foot(alt) < 0.9 * foot(best):
        best, cbest = alt, calt
    if abs(best) >= YAW_MIN and cbest < 0.6 * here:
        return best
    if hull is not None:
        e = np.diff(np.r_[hull, hull[:1]], axis=0)
        cands = (np.degrees(np.arctan2(e[:, 1], e[:, 0])) + 45.0) % 90.0 - 45.0
        rect = float(min(cands, key=foot))
        if abs(rect) >= YAW_MIN and foot(rect) < 0.9 * foot(0.0) and cost(rect) <= 1.05 * here:
            return rect
    return 0.0


def front_flip(side_png: Path, what: str, front_words: str) -> Optional[bool]:
    """Ask the vision model which end is the front in a side view rendered from the model's left (+X), where +Z (the
    assumed front) is on the picture's left. -> True when the front is on the right (turn it round)."""
    import mesh3d
    try:
        q = (f"This is a side view of a 3D model of {what}. Its front is {front_words or 'its front end'}. Is the front "
             "on the LEFT or the RIGHT of the picture? Answer JSON {\"front\": \"left\"|\"right\"|\"unsure\"}.")
        d = S._llm_json("You judge pictures of 3D models. Answer with JSON only.",
                        [mesh3d._img_part(side_png, 768), {"type": "text", "text": q}], 60, 0.1)
        a = str(d.get("front") or "").lower()
        return True if a == "right" else False if a == "left" else None
    except Exception as exc:  # noqa: BLE001
        log.info("assembly: front check skipped: %s", exc)
        return None


# ------------------------------------------------------------------ viewer
VIEWER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>%(title)s</title>
<style>
:root{--bg:#20242b;--panel:#2b3038;--ink:#e8eaed;--dim:#9aa3ad;--accent:#f0b429}
@media (prefers-color-scheme: light){:root{--bg:#e9ecef;--panel:#fff;--ink:#1d2228;--dim:#5b6570;--accent:#b7791f}}
html,body{margin:0;height:100%%;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,sans-serif}
#app{display:grid;grid-template-columns:1fr 280px;height:100%%}
#view{position:relative;min-height:320px}#view canvas{display:block;width:100%%;height:100%%}
aside{background:var(--panel);padding:14px 16px;overflow:auto}
h1{font-size:16px;margin:0 0 4px}p.small{color:var(--dim);margin:0 0 12px;font-size:12px}
h2{font-size:12px;color:var(--dim);margin:16px 0 6px;font-weight:600}
button{display:block;width:100%%;text-align:left;margin:0 0 6px;padding:8px 10px;border-radius:6px;border:1px solid
 color-mix(in srgb,var(--ink) 18%%,transparent);background:transparent;color:var(--ink);cursor:pointer;font:inherit}
button[aria-pressed=true]{border-color:var(--accent);background:color-mix(in srgb,var(--accent) 16%%,transparent)}
button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
label{display:flex;gap:8px;align-items:center;margin:0 0 6px}input[type=range]{width:100%%}
@media (max-width:700px){#app{grid-template-columns:1fr;grid-template-rows:60vh auto}}
</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
"three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
</head><body><div id="app"><div id="view"></div><aside>
<h1>%(title)s</h1><p class="small">%(sub)s</p>
<h2>Motions</h2><div id="motions"></div>
<h2>Layers</h2><div id="layers"></div>
<h2>Explode</h2><input id="explode" type="range" min="0" max="1" step="0.01" value="0" aria-label="Explode the parts">
<h2>Parts</h2><p class="small" id="parts"></p>
</aside></div>
<script type="module">
import * as THREE from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";
import {RoomEnvironment} from "three/addons/environments/RoomEnvironment.js";
const view=document.getElementById("view");
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.toneMapping=THREE.ACESFilmicToneMapping;view.appendChild(renderer.domElement);
const scene=new THREE.Scene();scene.background=new THREE.Color(getComputedStyle(document.body).getPropertyValue("--bg"));
scene.environment=new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(),0.04).texture;
const cam=new THREE.PerspectiveCamera(35,1,0.01,1000);const controls=new OrbitControls(cam,renderer.domElement);
controls.enableDamping=true;
const mixer=new THREE.AnimationMixer(scene);const clock=new THREE.Clock();
function size(){const w=view.clientWidth,h=view.clientHeight;renderer.setSize(w,h,false);cam.aspect=w/h;cam.updateProjectionMatrix();}
addEventListener("resize",size);
new GLTFLoader().load("%(glb)s",g=>{
  const root=g.scene;scene.add(root);
  const box=new THREE.Box3().setFromObject(root),c=box.getCenter(new THREE.Vector3()),r=box.getSize(new THREE.Vector3()).length();
  cam.position.copy(c).add(new THREE.Vector3(r*1.0,r*0.45,r*1.25));controls.target.copy(c);cam.near=r/500;cam.far=r*20;
  const labels=%(labels)s;
  const motions=document.getElementById("motions");
  for(const clip of g.animations){
    const act=mixer.clipAction(clip);const loop=/spin/i.test(clip.name);
    act.clampWhenFinished=true;act.setLoop(loop?THREE.LoopRepeat:THREE.LoopOnce);
    const b=document.createElement("button");b.textContent=labels[clip.name]||clip.name.replace(/_/g," ");
    b.setAttribute("aria-pressed","false");
    b.onclick=()=>{const on=b.getAttribute("aria-pressed")!=="true";b.setAttribute("aria-pressed",String(on));
      if(loop){on?act.reset().play():act.stop();return;}
      act.paused=false;act.timeScale=on?1:-1;if(!act.isRunning()){act.play();}
      if(on&&act.time>=clip.duration-1e-3)act.time=0;if(!on&&act.time<=1e-3)act.time=clip.duration;};
    motions.appendChild(b);}
  if(!g.animations.length)motions.textContent="No moving parts.";
  const layers={},parts=[];
  root.traverse(o=>{const L=o.userData&&o.userData.layer;if(L){(layers[L]=layers[L]||[]).push(o);}
    if(o.isMesh)parts.push(o);});
  const box2=document.getElementById("layers");
  for(const [L,objs] of Object.entries(layers)){const lab=document.createElement("label");
    const cb=document.createElement("input");cb.type="checkbox";cb.checked=true;
    cb.onchange=()=>objs.forEach(o=>o.visible=cb.checked);lab.append(cb,L);box2.appendChild(lab);}
  if(!Object.keys(layers).length)box2.textContent="One layer.";
  document.getElementById("parts").textContent=parts.length+" meshes";
  const base=new Map();root.updateMatrixWorld(true);
  root.traverse(o=>{if(!o.isMesh)return;const w=new THREE.Box3().setFromObject(o).getCenter(new THREE.Vector3());
    const d=w.clone().sub(c);if(d.length()<1e-6)d.set(0,1,0);d.normalize().multiplyScalar(r*0.35);
    const a=o.parent.worldToLocal(w.clone()),b=o.parent.worldToLocal(w.clone().add(d));
    base.set(o,{p:o.position.clone(),d:b.sub(a)});});
  document.getElementById("explode").oninput=e=>{const k=+e.target.value;
    for(const [o,v] of base)o.position.copy(v.p).addScaledVector(v.d,k);};
  size();});
renderer.setAnimationLoop(()=>{mixer.update(clock.getDelta());controls.update();renderer.render(scene,cam);});
size();
</script></body></html>
"""


def viewer_html(title: str, sub: str, glb_name: str, labels: dict) -> str:
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")    # noqa: E731
    return VIEWER % {"title": esc(title)[:80], "sub": esc(sub)[:300], "glb": glb_name,
                     "labels": json.dumps({k: str(v)[:80] for k, v in labels.items()})}


# ------------------------------------------------------------------ runner
BUILD_PROMPT = ("Draw only the {name} of the {obj} in this picture, on its own as a single separate part: {look}. "
                "Centred, the whole part visible, a three-quarter view from the front left, plain light grey "
                "background, soft even studio light, the same colours, materials and style as the picture. No other "
                "parts, no text, no people.{without}")


def _without(q: dict, parts: list) -> str:
    """" Leave out the wheels, doors, ..." for a built part's picture: the 5.48.3 Corvette's chassis came back as a
    rolling chassis with its own wheels, so a second set of wheels sat under the car."""
    import re
    names = []
    for o in parts:
        if o["id"] == q["id"] or (o.get("group") and o.get("group") == q.get("group")):
            continue
        n = re.sub(r"(?i)(_|\b)(fl|fr|rl|rr|left|right|front|rear|l|r)$", "", o["id"]).replace("_", " ").strip()
        n = n.replace("shell", "").strip() or o["id"].replace("_", " ")
        if n and n not in names and n != q["id"].replace("_", " "):
            names.append(n)
    return (" Leave out these other parts, they are made separately: " + ", ".join(names[:12]) + ".") if names else ""


def _child(client, jid: str, prod: dict, key: str, tool: str, label: str, params_extra: Optional[dict] = None,
           **kw) -> dict:
    job = S._get(jid) or {}
    if not prod.get(key):
        cap = S.capture_job(tool, **kw)
        if params_extra:
            cap["params"] = {**(cap.get("params") or {}), **params_extra}
        prod[key] = S.create_child(jid, cap)
        S._update(jid, prod=prod, children=list(job.get("children") or []) + [prod[key]])
    S._update(jid, progress=label)
    return S.run_child(client, prod[key], label)


def _file(cj: dict, *keys) -> Path:
    files = cj.get("files") or {}
    for k in keys:
        if files.get(k):
            return Path(S._url_to_path(files[k]))
    raise RuntimeError(f"step {cj.get('id')} saved no {'/'.join(keys)}")


def _budget(area: float, total: float, root: bool) -> int:
    if root:
        return PART_FACES_MAX
    share = area / max(total, 1e-12)
    return int(max(PART_FACES_MIN, min(PART_FACES_MAX, PART_FACES_MAX * 3.0 * share)))


STRETCH_MAX = 1.5      # how far a built part may stretch along one axis beyond its own proportions to fill its box


def _fit_into(m, box: tuple):
    """Scale a built part into its box and centre it there: uniformly to the tightest axis, then each axis may stretch
    up to STRETCH_MAX more to fill the box (a picture-built chassis came out 1.7 m long in a 4.2 m box)."""
    lo, hi = m.bounds
    size = np.maximum(hi - lo, 1e-9)
    want = np.maximum(box[1] - box[0], 1e-9)
    ratio = want / size
    s = float(np.min(ratio))
    m.apply_translation(-(lo + hi) / 2)
    m.apply_scale(np.minimum(ratio, s * STRETCH_MAX))
    m.apply_translation((box[0] + box[1]) / 2)
    return m


def _completeness(m, box: tuple) -> float:
    """How whole a cut copy of a repeated part looks: how much of its own box its geometry fills, times its share of
    the face count (a wheel cut short at the body's edge, or thinned by the cut, scores lower)."""
    try:
        ext = np.maximum(m.extents, 1e-9)
        want = np.maximum(box[1] - box[0], 1e-9)
        fill = float(np.prod(np.minimum(ext / want, 1.0)))
        return fill * float(len(m.faces))
    except Exception:  # noqa: BLE001
        return 0.0


def _wheel_fit(m, axis: Optional[int] = None) -> tuple:
    """5.63.0: (centre, radius, axle axis index) of a turning part: the axle along its thinnest side (or `axis`), and a
    circle through its rim seen along the axle. The box of a wheel that was cut short is off-centre and too small; the
    circle through what is left of its rim is not. The box's centre and half its larger side when no circle fits (a
    two-blade propeller: the rim points must lie all round and on the circle)."""
    v = np.asarray(m.vertices, float)
    lo, hi = v.min(0), v.max(0)
    ax = int(np.argmin(hi - lo)) if axis is None else int(axis)
    o = [k for k in range(3) if k != ax]
    c = (lo + hi) / 2
    r = float(np.max((hi - lo)[o])) / 2
    try:
        from scipy.spatial import ConvexHull
        pts = v[:, o]
        h = pts[ConvexHull(pts).vertices]
        n0 = len(h)
        for _ in range(3):
            sol = np.linalg.lstsq(np.c_[2 * h, np.ones(len(h))], (h ** 2).sum(1), rcond=None)[0]
            cc = sol[:2]
            rr = math.sqrt(max(float(sol[2] + cc @ cc), 0.0))
            keep = np.abs(np.linalg.norm(h - cc, axis=1) - rr) <= 0.05 * rr
            if keep.all() or keep.sum() < 8:
                break
            h = h[keep]
        ang = np.sort(np.arctan2(h[:, 1] - cc[1], h[:, 0] - cc[0]))
        gap = float(np.max(np.diff(np.r_[ang, ang[0] + 2 * math.pi])))
        if keep.all() and len(h) >= max(8, 0.7 * n0) and gap < math.radians(150) and 0.5 * r <= rr <= 1.5 * r:
            c[o] = cc
            r = rr
    except Exception as exc:  # noqa: BLE001
        log.info("assembly: no circle through the rim (%s); the box is used", exc)
    return c, r, ax


def reuse_instances(parts: list, meshes: dict, boxes: dict, root_id: str, how: Optional[dict] = None,
                    skipped: Optional[list] = None, whole=None) -> list:
    """Repeated spinning parts (the wheels of a car, the gears of a set) cut from the model come out with different
    detail. The most complete one is copied to the others, mirrored to the other side and fitted to where each one
    really is. -> [(copied part id, source part id)].
    5.63.0: a copy keeps its shape. It was fitted into the other wheel's own cut bounds with up to 1.5 times stretch
    per axis, so a wheel that was cut short got a smaller, off-centre, oval copy. Now it is scaled evenly to the
    circle through the other wheel's rim and centred on it; along the axle it sits where the other wheel does, by
    that wheel's outer side when the cut left it thin.
    5.63.1: a copy goes only where the other cut is a wheel too. Live, a wheel's place was wrong (the model stood the
    wrong way round), its box cut out a piece of something else, and the good wheel's copy was hung on that piece: a
    wheel in mid-air beside the cart. A cut whose circle is another size (outside 0.8-1.25) or, for wheels on a
    cross axle, sits at another height (more than 0.35 radius) is left as it is and named in `skipped`.
    5.63.2: with the whole model at hand the test is whether the model has a wheel where the copy would go: at least
    half of the copy's points lie on the model's surface there (within a fifth of the radius). The size-and-height
    test refused the copy for exactly the wheels that needed it: live, two rear wheels that were cut torn (so their
    circles were off) stayed torn. The size-and-height test is used only when the model is not given."""
    tree = None
    if whole is not None:
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(np.asarray(whole.vertices, float))
        except Exception:  # noqa: BLE001
            tree = None
    groups: dict = {}
    for q in parts:
        if (q["id"] in meshes and q["id"] != root_id and q.get("group") and q.get("source") == "whole"
                and q["joint"]["type"] == "spin" and "X-Part" not in (how or {}).get(q["id"], "")):
            groups.setdefault(q["group"], []).append(q)
    done = []
    for qs in groups.values():
        if len(qs) < 2:
            continue
        best = max(qs, key=lambda q: _completeness(meshes[q["id"]], boxes[q["id"]]))
        src = meshes[best["id"]]
        sc, sr, ax = _wheel_fit(src)
        for q in qs:
            if q is best:
                continue
            m = src.copy()
            mc = sc.copy()
            if np.sign(_centre(q["region"])[0] - 0.5) != np.sign(_centre(best["region"])[0] - 0.5):
                m.apply_transform(np.diag([-1.0, 1, 1, 1]))         # (trimesh keeps the faces outward when mirroring)
                mc[0] = -mc[0]
            tc, tr, _ = _wheel_fit(meshes[q["id"]], ax)
            k = tr / max(sr, 1e-9)
            odd = not 0.8 <= k <= 1.25 or (ax == 0 and abs(float(tc[1]) - float(sc[1])) > 0.35 * sr)
            if tree is None and odd:
                if skipped is not None:
                    skipped.append(q["name"])
                continue
            k = k if 0.8 <= k <= 1.25 else 1.0
            if tree is not None:
                if ax == 0 and abs(float(tc[1]) - float(sc[1])) > 0.35 * sr:
                    tc = tc.copy()
                    tc[1] = sc[1]                       # a torn cut's circle: wheels on one axle line sit at one height
                trial = (np.asarray(m.vertices, float) - mc) * k + tc
                near = float((tree.query(trial, workers=-1)[0] < 0.2 * sr * k).mean())
                if near < 0.5:
                    if skipped is not None:
                        skipped.append(q["name"])
                    continue
            lo, hi = meshes[q["id"]].bounds
            thick = float(src.extents[ax]) * k
            dest = tc.copy()
            if float((hi - lo)[ax]) < 0.8 * thick and ax == 0:        # cut thin: line up the outer sides
                dest[0] = (hi[0] - thick / 2) if tc[0] >= 0 else (lo[0] + thick / 2)
            m.apply_translation(-mc)
            m.apply_scale(k)
            m.apply_translation(dest)
            meshes[q["id"]] = m
            done.append((q["id"], best["id"]))
    return done


def _turn_back(deg: float, meshes: dict, pivots: dict, tracks: dict, finals: dict, jinfo: dict) -> np.ndarray:
    """5.63.0: turn the finished parts, their pivots and their motions about +Y by deg (the yaw taken out for the
    cutting, put back). -> the 3x3 turn."""
    r = _rot(np.array([0.0, 1.0, 0.0]), deg)
    u = np.eye(4)
    u[:3, :3] = r
    for m in meshes.values():
        m.apply_transform(u)
    for k in pivots:
        pivots[k] = r @ np.asarray(pivots[k], float)
    for tr in tracks.values():
        if "rotation" in tr:
            tr["rotation"] = [[t, [*(r @ np.asarray(q[:3], float)).tolist(), float(q[3])]] for t, q in tr["rotation"]]
        if "translation" in tr:
            tr["translation"] = [[t, (r @ np.asarray(d, float)).tolist()] for t, d in tr["translation"]]
    for k in finals:
        finals[k] = u @ finals[k] @ u.T
    for info in jinfo.values():
        for key in ("axis", "direction"):
            if key in info:
                info[key] = (r @ np.asarray(info[key], float)).tolist()
    return r


def _underside(body, cell: float = 0.05):
    """-> f(xz points) = the height of the body's lowest surface above each point (from the nearest cell of a
    cell-sized grid of its face centres)."""
    import trimesh
    from scipy.spatial import cKDTree
    try:                                      # points over the whole surface: a big underside face has one centre
        c, _ = trimesh.sample.sample_surface(body, 200_000, seed=0)
    except Exception:  # noqa: BLE001
        c = np.asarray(body.triangles_center)
    c = np.asarray(c, float)
    key = np.floor(c[:, [0, 2]] / cell).astype(np.int64)
    order = np.lexsort((c[:, 1], key[:, 1], key[:, 0]))
    k = key[order]
    first = np.r_[True, np.any(k[1:] != k[:-1], axis=1)]
    cells = k[first]
    low = c[order][first, 1]
    tree = cKDTree((cells + 0.5) * cell)

    def f(xz):
        _, i = tree.query(np.asarray(xz, float), workers=-1)
        return low[i]
    return f


def backing_part(q: dict, mesh, depth: float, root_id: str, drop: float = 0.0):
    """(part, mesh) of a dark inner panel just behind a part cut out of the model, fixed to the body, so that opening
    the part shows a panel instead of a hole into the model. The panel is pushed in along the normals of the joined
    surface (5.49 used the normals of the UV-island soup, and the panels came out in 100+ pieces). drop: how far to
    lower it besides (a hood over a built engine: the panel becomes the floor of the engine bay)."""
    import trimesh
    cols = None
    try:
        cols = mesh.visual.to_color().vertex_colors
    except Exception:  # noqa: BLE001
        pass
    base = np.asarray(cols[:, :3], float) if cols is not None and len(cols) == len(mesh.vertices) else \
        np.full((len(mesh.vertices), 3), 90.0)
    dark = np.clip(base * 0.3, 0, 255)
    b = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), process=False,
                        vertex_colors=np.column_stack([dark, np.full(len(dark), 255)]).astype(np.uint8))
    try:
        b.merge_vertices(merge_tex=True, merge_norm=True)
        b.vertices = b.vertices - b.vertex_normals * depth
        if drop > 0:
            b.vertices = b.vertices - np.array([0.0, drop, 0.0])
    except Exception:  # noqa: BLE001
        return None
    part = {"id": f"{q['id']}_backing", "name": f"{q['name']}Backing", "parent": root_id, "source": "backing",
            "look": f"the inner panel behind the {q['name']}", "region": q["region"], "layer": q.get("layer") or "exterior",
            "joint": {"type": "fixed"}}
    return part, b


JOINT_REVIEW_SYSTEM = """You check the moving parts of a 3D model of a real object. The pictures show the model with
every part opened. For each listed part, say whether it opens the way it does on the real object (a car's hood is
hinged at the windscreen end, doors at their front edge, a boot lid at its top). Answer JSON only:
{"parts": [{"id": "<part id>", "ok": "yes" | "no" | "unsure", "hinge_edge": "<where the hinge should be, from:
front, back, top, bottom, left, right, inner, outer, or two of them like 'back top'>", "why": "<a few words>"}]}"""


def review_joints(obj: str, pics: list, hinged: list) -> list:
    """Ask the vision model whether each hinged part opens from the right edge. -> [{id, ok, hinge_edge, why}]."""
    import mesh3d
    lines = "\n".join(f"- {q['id']} ({q['name']}): hinged at its {q['joint'].get('edge') or 'auto'} edge, opens "
                      f"{q['joint'].get('opens') or 'out'}" for q in hinged)
    content = [mesh3d._img_part(Path(x), 768) for x in pics] + [{"type": "text", "text":
               f"The object: {obj}.\nThe parts:\n{lines}\nCheck each one."}]
    data = S._llm_json(JOINT_REVIEW_SYSTEM, content, max_tokens=1500, temperature=0.1)
    out = []
    for r in (data or {}).get("parts") or []:
        if isinstance(r, dict) and r.get("id"):
            out.append({"id": str(r["id"]), "ok": str(r.get("ok") or "unsure").lower(),
                        "hinge_edge": str(r.get("hinge_edge") or "").lower(), "why": str(r.get("why") or "")[:120]})
    return out


EDGE_WORDS = {"front", "back", "rear", "top", "upper", "bottom", "lower", "left", "right", "outer", "outside", "inner",
              "inside"}


def _edge_ok(edge: str) -> bool:
    words = re.findall(r"[a-z]+", edge.lower())
    return bool(words) and all(w in EDGE_WORDS for w in words) and len(words) <= 3


# ------------------------------------------------------------------ 5.49: parts found by name (WeVisOne-VL)
# four three-quarter views, one from above, both sides, the front and the back (5.50: the five views of 5.49 never saw
# the doors or the roof squarely, and the T-tops came out a third of their size)
NAME_VIEWS = [[35, 22], [325, 22], [145, 22], [215, 22], [0, 70], [90, 6], [270, 6], [0, 10], [180, 10]]
NAME_SIZE = 768
NAME_MIN_SCORE = 0.5            # a face goes to a part when its (smoothed, view-weighted) mask score reaches this
NAME_BOX_GROW = 0.25            # the plan's region, grown by this share each way, bounds where a name can claim faces
NAME_MIN_FACES = 24
SMOOTH_ITERS = 6                # passes of score smoothing over neighbouring faces
CREASE_DEG = 30.0               # smoothing fades across a fold this sharp (a panel gap, the edge of a hood)
KEEP_SHARE = 0.15               # a part keeps the connected pieces of at least this share of its largest piece
HOLE_SHARE = 0.25               # holes in a part smaller than this share of it are filled
_SIDE = re.compile(r"(?i)(?:^|_)(?:left|right|front|rear|back|fl|fr|rl|rr|l|r|upper|lower)(?=_|$)")
# 5.51: the finder's words keep front, rear, upper and lower (they say what the part is: a rear hatch, a front
# bumper); only the side a copy is on goes (left, right, FL ...). "the hatch" found the Corvette's roof.
_LATERAL = re.compile(r"(?i)(?:^|_)(?:left|right|fl|fr|rl|rr|l|r|lh|rh|driver|passenger)(?=_|$)")
SKIP_COVER = 0.6                # a view whose mask covers more of the object than this is no evidence (it marked it all)
NAME_REACH = 1.0                # with a surface, a found piece may reach this share of its box past it each way


def part_query(q: dict, obj: str) -> str:
    """The words WeVisOne-VL is asked to find: the part's name without its side ("DoorLeft" -> "door"; which door is
    decided by where the plan puts it), in the object."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", q.get("name") or q["id"]).lower()
    words = _LATERAL.sub("", words.replace("-", "_")).strip("_")
    ws = [w for w in words.split("_") if w]
    out = []
    for w in ws:                                   # "t top" -> "t-top"
        if out and len(out[-1]) == 1 and out[-1].isalpha():
            out[-1] = f"{out[-1]}-{w}"
        else:
            out.append(w)
    base = " ".join(out) or q["id"].replace("_", " ")
    return f"the {base} of the {obj}" if obj else f"the {base}"


def look_query(q: dict, obj: str) -> str:
    """A second wording for a part its name did not find: its look from the plan, without the side and cut to the
    first phrase ("Front Left pop-up headlight pod, rectangular housing" -> "the front pop-up headlight pod")."""
    look = re.split(r"[,.;(]", str(q.get("look") or ""), maxsplit=1)[0]
    look = re.sub(r"(?i)(?:\b(?:for|on|at)\s+(?:the\s+)?)?\b(left|right|driver|passenger)(?:'s)?\b(?:\s+side)?", " ",
                  look)
    look = re.sub(r"\s+", " ", look).strip().lower()
    if not look or len(look.split()) > 8:
        return ""
    return f"the {look} of the {obj}" if obj else f"the {look}"


def _ids_mesh(m):
    """The model with every triangle on its own three vertices, in face order (the face-index pictures' input)."""
    import trimesh
    v = m.vertices[m.faces].reshape(-1, 3)
    return trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=False)


def decode_ids(png_bytes: bytes) -> np.ndarray:
    """A face-index picture -> face index per pixel (-1 where no face)."""
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB")).astype(np.int64)
    return a[..., 0] + a[..., 1] * 256 + a[..., 2] * 65536 - 1


def cam_dir(az: float, el: float) -> np.ndarray:
    """From the model towards a faceviews camera (glTF axes; az 0 = from the front, 90 = from the model's left)."""
    a, e = math.radians(az), math.radians(el)
    return np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])


def vote_faces(id_maps: list, masks: list, n_faces: int, normals: Optional[np.ndarray] = None,
               views: Optional[list] = None) -> np.ndarray:
    """Per face: how much of it the masks cover, over the views that see it. Each view counts the share of the face's
    own pixels inside its mask, weighted by how squarely it sees the face (with normals and views; 5.49 counted a face
    seen edge-on in one pixel as fully as one seen face-on). 0 where no view sees it."""
    num = np.zeros(n_faces)
    den = np.zeros(n_faces)
    for i, (ids, mask) in enumerate(zip(id_maps, masks)):
        if mask is None:                          # no mask, or one that is no evidence for this part: skipped
            continue
        ok = (ids >= 0) & (ids < n_faces)
        px = np.bincount(ids[ok], minlength=n_faces)[:n_faces].astype(float)
        seen = px > 0
        if normals is not None and views is not None and i < len(views):
            w = np.clip(np.asarray(normals, float) @ cam_dir(*views[i]), 0.0, 1.0)
            w = np.maximum(w, 0.05)
        else:
            w = np.ones(n_faces)
        den[seen] += w[seen]
        inm = np.bincount(ids[ok & (mask > 0.5)], minlength=n_faces)[:n_faces].astype(float)
        num[seen] += w[seen] * inm[seen] / px[seen]
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)


class Surface:
    """The model's faces joined into one surface: a GLB keeps a separate vertex for every UV island (the Corvette had
    1,293), so neighbouring faces on two islands share no vertex and every step that walks from face to face (pieces,
    holes, smoothing, normals) saw a soup. Same faces, same order as the textured mesh."""

    def __init__(self, m):
        import trimesh
        from scipy import sparse
        w = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=False)
        w.merge_vertices(merge_tex=True, merge_norm=True)
        self.mesh = w
        self.n = len(w.faces)
        self.area = np.asarray(w.area_faces, float)
        self.normals = np.asarray(w.face_normals, float)
        self.centres = np.asarray(w.triangles_center, float)
        adj = np.asarray(w.face_adjacency, int).reshape(-1, 2)
        ang = np.asarray(w.face_adjacency_angles, float) if len(adj) else np.zeros(0)
        self.adj = adj
        wt = np.exp(-(ang / math.radians(CREASE_DEG)) ** 2)
        self.W = sparse.coo_matrix((np.r_[wt, wt], (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                                   shape=(self.n, self.n)).tocsr()
        self.deg = np.asarray(self.W.sum(axis=1)).ravel()

    def smooth(self, s: np.ndarray, iters: int = SMOOTH_ITERS) -> np.ndarray:
        """Average each face's score with its neighbours', fading across creases: a mask's ragged rim settles onto
        the panel and stops at the fold of a panel gap."""
        s = np.asarray(s, float)
        for _ in range(iters):
            s = (s + self.W @ s) / (1.0 + self.deg)
        return s

    def _labels(self, sel: np.ndarray) -> np.ndarray:
        """Piece label per face of a bool face set (-1 outside it)."""
        from scipy import sparse
        from scipy.sparse.csgraph import connected_components
        e = self.adj[sel[self.adj[:, 0]] & sel[self.adj[:, 1]]]
        g = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(self.n, self.n))
        _, lab = connected_components(g, directed=False)
        return np.where(sel, lab, -1)

    def pieces(self, sel: np.ndarray) -> list:
        """Connected pieces of a set of faces (bool mask) -> [face index arrays], largest area first."""
        lab = self._labels(sel)
        idx = np.nonzero(sel)[0]
        if not len(idx):
            return []
        order = np.argsort(lab[idx], kind="stable")
        li = lab[idx][order]
        cuts = np.nonzero(np.diff(li))[0] + 1
        out = np.split(idx[order], cuts)
        return sorted(out, key=lambda f: -float(self.area[f].sum()))

    def clean(self, faces: np.ndarray, blocked: Optional[np.ndarray] = None) -> np.ndarray:
        """A part's faces made whole: the pieces of at least KEEP_SHARE of its largest piece kept (stray crumbs went
        back to the body and no longer stretch its box, which places the hinge), and the holes smaller than
        HOLE_SHARE of it filled. blocked: faces it may not take."""
        sel = np.zeros(self.n, bool)
        sel[np.asarray(faces, int)] = True
        ps = self.pieces(sel)
        if not ps:
            return np.zeros(0, int)
        big = float(self.area[ps[0]].sum())
        sel[:] = False
        for f in ps:
            if float(self.area[f].sum()) >= KEEP_SHARE * big:
                sel[f] = True
        total = float(self.area[sel].sum())
        free = ~sel if blocked is None else (~sel & ~blocked)
        lab = self._labels(free)
        a, b = self.adj[:, 0], self.adj[:, 1]
        # a free piece is a hole when every face across its rim belongs to this part
        rim_a = (lab[a] >= 0) & (lab[b] < 0)
        rim_b = (lab[b] >= 0) & (lab[a] < 0)
        lab_r = np.r_[lab[a][rim_a], lab[b][rim_b]]
        other = np.r_[b[rim_a], a[rim_b]]
        if not len(lab_r):
            return np.nonzero(sel)[0]
        bad = np.zeros(int(lab.max()) + 1, bool)
        np.logical_or.at(bad, lab_r, ~sel[other])
        has_rim = np.zeros_like(bad)
        has_rim[lab_r] = True
        area = np.bincount(lab[free], weights=self.area[free], minlength=len(bad))
        holes = np.nonzero(has_rim & ~bad & (area < HOLE_SHARE * total))[0]
        if len(holes):
            sel |= np.isin(lab, holes)
        return np.nonzero(sel)[0]

    def grow(self, faces: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        """5.63.0: the faces plus every `allowed` face (bool per face) joined to them through allowed faces."""
        sel = np.zeros(self.n, bool)
        sel[np.asarray(faces, int)] = True
        both = sel | allowed
        lab = self._labels(both)
        return np.nonzero(both & np.isin(lab, np.unique(lab[sel])))[0]

    def open_share(self, faces: np.ndarray) -> float:
        """5.63.0: how open a set of faces is, 0..1: the area of the cap that would close it over its own area (the
        sum of area x normal is zero for a closed surface). A wheel without its inner side: about 0.4 to 0.6."""
        f = np.asarray(faces, int)
        a = self.area[f]
        return float(np.linalg.norm((self.normals[f] * a[:, None]).sum(0)) / max(float(a.sum()), 1e-12))

    def report(self, faces: np.ndarray) -> dict:
        """Pieces, open edge (metres) and area of a set of faces."""
        sel = np.zeros(self.n, bool)
        sel[np.asarray(faces, int)] = True
        ps = self.pieces(sel)
        e = self.adj
        cut = e[sel[e[:, 0]] ^ sel[e[:, 1]]]
        v = self.mesh.vertices
        edges = np.asarray(self.mesh.face_adjacency_edges, int)[sel[e[:, 0]] ^ sel[e[:, 1]]] if len(cut) else \
            np.zeros((0, 2), int)
        rim = float(np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1).sum()) if len(edges) else 0.0
        return {"pieces": len(ps), "rim_m": rim, "area": float(self.area[sel].sum())}


def _grown(box: tuple, grow: float) -> tuple:
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    pad = (hi - lo) * grow
    return lo - pad, hi + pad


def claim_faces(scores_by_query: dict, queries: dict, centres: np.ndarray, boxes: dict,
                surface: Optional["Surface"] = None, taken: Optional[np.ndarray] = None,
                no_carve: Optional[set] = None) -> dict:
    """{part id: face indices}. Every part's mask score (smoothed over the surface when one is given), kept inside
    its grown box, competes for each face: the face goes to the highest score at or above NAME_MIN_SCORE, two parts of
    one name (the doors) by the nearer box centre. Then a smaller part its name did not find keeps the faces inside
    its own box for the box cut, and each part is cleaned (crumbs dropped, holes filled). no_carve: found parts that
    never give faces up to an unfound part's box (the turning parts)."""
    ids, rows, raws, seeds = [], [], [], []
    smoothed: dict = {}
    n = len(centres)
    for qtext, qids in queries.items():
        for qid in qids:
            key = qid if qid in scores_by_query else qtext       # a part's own votes (5.51), else its name's
            sc = scores_by_query.get(key)
            if sc is None:
                continue
            if surface is not None:
                if key not in smoothed:
                    smoothed[key] = surface.smooth(sc)
                sc = smoothed[key]
            lo, hi = _grown(boxes[qid], NAME_BOX_GROW)
            inside = np.all((centres >= lo) & (centres <= hi), axis=1)
            # 5.51: with a surface, a part may reach past its planned box (up to NAME_REACH of it each way) as
            # long as its piece starts inside the grown box: the Corvette's T-top masks scored 1.0 over the whole
            # roof, which sits 0.5 m behind where the plan put the T-tops
            if surface is not None:
                lo2, hi2 = _grown(boxes[qid], NAME_REACH)
                reach = np.all((centres >= lo2) & (centres <= hi2), axis=1)
            else:
                reach = inside
            c = (np.asarray(boxes[qid][0]) + np.asarray(boxes[qid][1])) / 2
            d = np.linalg.norm(centres - c, axis=1)
            ids.append(qid)
            seeds.append(inside)
            raws.append(np.where(reach, np.asarray(sc, float), -1.0))
            rows.append(raws[-1] - 1e-6 * d)                      # ties (one name, two doors): the nearer box
    if not ids:
        return {}
    M = np.vstack(rows)
    R = np.vstack(raws)
    found = {}
    for _ in range(3):                    # pieces that never touch the part's own box are offered to the others
        best = np.argmax(M, axis=0)
        on = R[best, np.arange(n)] >= NAME_MIN_SCORE
        if taken is not None:
            on &= ~taken
        found, dropped = {}, False
        for i, qid in enumerate(ids):
            sel = on & (best == i)
            if surface is not None and sel.any():
                for f in surface.pieces(sel):
                    if not seeds[i][f].any():
                        sel[f] = False
                        M[i, f] = -2.0
                        R[i, f] = -2.0
                        dropped = True
            fs = np.nonzero(sel)[0]
            if len(fs) >= NAME_MIN_FACES:
                found[qid] = fs
        if not dropped:
            break
    # a smaller part its name did not find keeps the faces inside its own box for the box cut: on the 5.49.4 Corvette
    # the hood's mask covered the closed pop-up headlights and left them 22 and 13 triangles
    # 5.63.0: only out of a found part that really covers the missing part's place (it holds most of the model's
    # surface in that box, as the hood held the headlights), never most of the found part, and never out of a turning
    # part. The test was box volume alone: the cart's unfound handle, whose box crossed the front of the cart, cut
    # both found front wheels down to 91 % along a straight plane, and its own box cut then took the slices
    vol = {qid: float(np.prod(np.asarray(boxes[qid][1]) - np.asarray(boxes[qid][0]))) for qid in boxes}
    missing = [qid for qids in queries.values() for qid in qids if qid not in found]
    reserved = {qid: np.zeros(n, bool) for qid in found}
    area = surface.area if surface is not None else np.ones(n)
    for m in missing:
        lo, hi = (np.asarray(v) for v in boxes[m])
        in_m = np.all((centres >= lo) & (centres <= hi), axis=1)
        a_m = float(area[in_m].sum())
        for qid in list(found):
            if vol[m] < vol[qid] and qid not in (no_carve or ()):
                fs = found[qid]
                cut = float(area[fs[in_m[fs]]].sum())
                if cut <= 0 or cut < CARVE_HOLD * a_m or cut > CARVE_MAX * float(area[fs].sum()):
                    continue
                found[qid] = fs[~in_m[fs]]
                reserved[qid] |= in_m                  # and the hole it leaves is not filled again below
    if surface is not None:
        owner = np.full(n, -1)
        for i, qid in enumerate(found):
            owner[found[qid]] = i
        for i, qid in enumerate(list(found)):
            blocked = ((owner >= 0) & (owner != i)) | reserved[qid]
            if taken is not None:
                blocked |= taken
            found[qid] = surface.clean(found[qid], blocked)
            owner[owner == i] = -1
            owner[found[qid]] = i
    return {qid: fs for qid, fs in found.items() if len(fs) >= NAME_MIN_FACES}


def part_votes(id_maps: list, masks: list, n_faces: int, normals, inbox: np.ndarray,
               seen: Optional[np.ndarray] = None) -> np.ndarray:
    """One part's vote: views are used only when their mask marks something inside the part's grown box (a view
    whose mask found nothing there is no evidence against it: the Corvette's pop-up headlights were marked in the two
    front three-quarter views and missed in the top and front views, and stayed at 0.45 < 0.5), and never when the
    mask covers most of the object (the top view marked the whole car as "t-top"). seen (5.63.0, bool per face): set
    where a view that is used shows the face, so the caller can tell "no view shows it" from "seen and not marked"."""
    use = []
    for ids, m in zip(id_maps, masks):
        if m is None:
            use.append(None)
            continue
        ok = ids >= 0
        on = ok & (m > 0.5)
        cover = float(on.sum()) / max(float(ok.sum()), 1.0)
        f = ids[on]
        f = f[f < n_faces]
        use.append(m if (cover <= SKIP_COVER and len(f) and inbox[f].any()) else None)
        if seen is not None and use[-1] is not None:
            seen[ids[ok & (ids < n_faces)]] = True
    return vote_faces(id_maps, use, n_faces, normals, NAME_VIEWS)


def pair_boxes(queries: dict, boxes: dict) -> dict:
    """Two parts asked for by one name on either side (the doors, the T-tops) share the width between them: each box
    reaches the middle, and the nearer box decides each face (the planned T-top boxes covered 0.28 m of a 0.5 m
    panel)."""
    out = dict(boxes)
    for qids in queries.values():
        if len(qids) != 2:
            continue
        a, b = qids
        ca = (out[a][0][0] + out[a][1][0]) / 2
        cb = (out[b][0][0] + out[b][1][0]) / 2
        if ca * cb >= 0:
            continue
        for q in (a, b):
            lo, hi = np.array(out[q][0], float), np.array(out[q][1], float)
            if lo[0] > 0:
                lo[0] = 0.0
            if hi[0] < 0:
                hi[0] = 0.0
            out[q] = (lo, hi)
    return out


def name_parts(client, jid: str, whole, todo: list, boxes: dict, work: Path, obj: str,
               surface: Optional["Surface"] = None, taken: Optional[np.ndarray] = None,
               info: Optional[dict] = None) -> dict:
    """Find the planned parts by their names on pictures of the model (WeVisOne-VL), and vote the masks back onto the
    model's faces through face-index pictures drawn from the same cameras (the rig service's Blender). Parts the
    name does not find are asked for again by their look. -> {part id: face indices}. info (5.63.0): gets "seen"
    {part id: bool per face, a view used for that part shows the face} and "scores" {part id: its votes}, for
    completing the parts on the sides no view shows."""
    import zipfile
    import mesh_tools as MT
    import engines28
    pack = work / "faceviews.zip"
    whole.export(work / "fv_model.glb")
    _ids_mesh(whole).export(work / "fv_ids.glb")
    with zipfile.ZipFile(pack, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(work / "fv_model.glb", "model.glb")
        z.write(work / "fv_ids.glb", "ids.glb")
    rid = f"{jid}fv"
    dbg = work / "debug"
    dbg.mkdir(exist_ok=True)
    try:
        res = MT.rig_run(None, rid, {"kind": "faceviews", "base": "fv", "views": NAME_VIEWS, "size": NAME_SIZE}, pack)
        loc = res["local"]
        views = []
        for i in range(len(NAME_VIEWS)):            # copied out: the rig folder is removed below (5.49.2 lost them)
            dst = work / f"fv_view_{i}.png"
            shutil.copyfile(loc[f"view_{i}"], dst)
            shutil.copyfile(loc[f"id_{i}"], dbg / f"id_{i}.png")
            views.append(dst)
        id_maps = [decode_ids(Path(loc[f"id_{i}"]).read_bytes()) for i in range(len(NAME_VIEWS))]
    finally:
        MT.rig_cleanup(rid)
    for i, v in enumerate(views):
        shutil.copyfile(v, dbg / f"view_{i}.png")
    ups = [S._comfy_upload(client, v, f"mcp_{jid}_fv{i}.png", jid) for i, v in enumerate(views)]
    from PIL import Image
    centres = whole.triangles_center
    normals = surface.normals if surface is not None else None
    n = len(whole.faces)
    byid = {q["id"]: q for q in todo}
    spin = {q["id"] for q in todo if (q.get("joint") or {}).get("type") == "spin"}
    seen_by: dict = {}

    def masks_for(qtexts: list, tag: str) -> dict:
        def graph():
            g = engines28._G()
            imgs = [g.n(f"v{i}", "LoadImage", image=u) for i, u in enumerate(ups)]
            # 5.51: ImageBatch is deprecated in ComfyUI 0.49; Batch Images takes every view at once
            batch = g.n("batch", "BatchImagesNode", **{f"images.image{i}": im for i, im in enumerate(imgs)})
            for k, (qt, mask) in enumerate(engines28.wevis_nodes(g, batch, qtexts)):
                g.n(f"m{k}", "MaskToImage", mask=mask)
                g.n(f"s{k}", "SaveImage", images=[f"m{k}", 0], filename_prefix=f"mcp/{jid}/names_{tag}{k}")
            return dict(g)
        entry = S._comfy_exec(client, jid, f"assembly_names_{tag}", graph) or {}
        out = {}
        for k, qt in enumerate(qtexts):
            imgs = ((entry.get("outputs") or {}).get(f"s{k}") or {}).get("images") or []
            ms = []
            for i, im in enumerate(imgs[:len(views)]):
                raw = _view(client, im["filename"], im.get("subfolder") or "")
                (dbg / f"mask_{tag}{k}_v{i}.png").write_bytes(raw)
                ms.append(np.asarray(Image.open(io.BytesIO(raw)).convert("L")).astype(float) / 255.0)
            while len(ms) < len(views):
                ms.append(None)
            out[qt] = ms
        return out

    def votes(queries: dict, masks: dict, bx: dict) -> dict:
        sc = {}
        for qt, qids in queries.items():
            for qid in qids:
                lo, hi = _grown(bx[qid], NAME_BOX_GROW)
                inbox = np.all((centres >= lo) & (centres <= hi), axis=1)
                seen_by[qid] = np.zeros(n, bool)
                sc[qid] = part_votes(id_maps, masks[qt], n, normals, inbox, seen_by[qid])
        return sc

    queries: dict = {}
    for q in todo:
        queries.setdefault(part_query(q, obj), []).append(q["id"])
    bx = pair_boxes(queries, boxes)
    masks = masks_for(list(queries), "q")
    scores = votes(queries, masks, bx)
    found = claim_faces(scores, queries, centres, bx, surface, taken, spin)
    log_q = {f"q{k}": [qt, queries[qt]] for k, qt in enumerate(queries)}
    # a second wording, from the plan's look, for the parts the name missed
    missing = [byid[qid] for qid in byid if qid not in found]
    again: dict = {}
    for q in missing:
        lq = look_query(q, obj)
        if lq and lq not in queries:
            again.setdefault(lq, []).append(q["id"])
    if again:
        masks2 = masks_for(list(again), "l")
        scores.update(votes(again, masks2, pair_boxes(again, boxes)))
        queries2 = {**{qt: [x for x in qids if x not in {i for v in again.values() for i in v}]
                       for qt, qids in queries.items()}, **again}
        queries2 = {qt: qids for qt, qids in queries2.items() if qids}
        bx = pair_boxes(queries2, boxes)
        found = claim_faces(scores, queries2, centres, bx, surface, taken, spin)
        log_q.update({f"l{k}": [qt, again[qt]] for k, qt in enumerate(again)})
    np.savez_compressed(dbg / "name_scores.npz", **{qid: s.astype(np.float32) for qid, s in scores.items()})
    if info is not None:
        info.update(seen=seen_by, scores=scores)
    (dbg / "name_queries.json").write_text(json.dumps(log_q, indent=1))
    return found


def complete_named(found: dict, surface: "Surface", taken: np.ndarray, boxes: dict, units: Optional[list] = None,
                   seen: Optional[dict] = None, spin: Optional[set] = None, scores: Optional[dict] = None) -> tuple:
    """5.63.0: make the parts found by name whole. -> ({part id: faces}, {part id: {"segments", "grown"}}).
    All nine views look down from above the horizon, so a part's far side (a wheel's inner face, its underside) is in
    no picture, scores 0 and stayed on the body: each wheel of a cart came off as an open shell (78 % of its faces,
    42 % of its inner side) and part of it stood still. Two steps:
    - units (P3-SAM's segments that matched no planned part, face index arrays): a segment the part marked at least
      NAME_SEG_SHARE of (of what the views show of it) and that lies in the part's reach goes to it whole; P3-SAM
      segments in 3D, so the hidden side comes with it;
    - seen ({part id: bool per face, a view used for the part shows it}): the part grows over the faces joined to it
      that no view shows, inside its own box (a turning part: inside the cylinder in that box). Faces within two
      faces of a hidden one count as hidden (seen edge-on in a pixel or two), and so do the faces the part's own
      votes (scores) marked but the smoothing took away next to the hidden side: both would wall the hidden side off
      from the part. A face that is seen and not marked is evidence against, and stops the growth."""
    n = surface.n
    owner = np.full(n, -1)
    for i, fs in enumerate(found.values()):
        owner[fs] = i
    out, did, used = {}, {}, set()
    for i, (qid, fs) in enumerate(found.items()):
        sel = np.zeros(n, bool)
        sel[fs] = True
        k = 0
        seen_q = np.asarray(seen[qid], bool) if seen is not None and qid in seen else None
        reach = _grown(boxes[qid], NAME_REACH)
        for ui, u in enumerate(units or []):
            if ui in used or not sel[u].any():
                continue
            ua = surface.area[u]
            base = float(ua.sum())
            if seen_q is not None:                     # of what can be seen of it; a segment hardly seen: of a third
                base = max(float(ua[seen_q[u]].sum()), 0.3 * base)
            if float(ua[sel[u]].sum()) < NAME_SEG_SHARE * base:
                continue
            if _inside_share(*_robust_box(surface.centres[u], ua), *reach) < 0.5:
                continue
            sel[u[((owner[u] < 0) | (owner[u] == i)) & ~taken[u]]] = True
            used.add(ui)
            k += 1
        grown = 0
        if seen_q is not None and sel.any():
            hidden = ~seen_q
            for _ in range(2):
                hidden = hidden | ((surface.W @ hidden.astype(float)) > 0)
            if scores is not None and qid in scores:
                hidden = hidden | (np.asarray(scores[qid], float) >= NAME_MIN_SCORE)
            f0 = np.nonzero(sel)[0]
            c = surface.centres[f0]
            lo, hi = c.min(0), c.max(0)
            # (the box of face centres stops half a face short of a flat side: a face's size is added)
            pad = (hi - lo) * 0.03 + math.sqrt(2.0 * float(np.median(surface.area[f0])))
            inb = np.all((surface.centres >= lo - pad) & (surface.centres <= hi + pad), axis=1)
            if qid in (spin or ()):
                ax = int(np.argmin(hi - lo))
                o = [a for a in range(3) if a != ax]
                r = float(np.max((hi - lo)[o])) / 2
                inb &= np.linalg.norm(surface.centres[:, o] - ((lo + hi) / 2)[o], axis=1) <= r * 1.03
            f1 = surface.grow(f0, inb & hidden & ~taken & (owner < 0))
            grown = len(f1) - len(f0)
            sel[f1] = True
        out[qid] = np.nonzero(sel)[0]
        owner[out[qid]] = i
        did[qid] = {"segments": k, "grown": grown}
    return out, did


def can_name_parts() -> bool:
    """WeVisOne-VL installed on a ComfyUI 0.49 and the rig service able to draw face maps."""
    try:
        import engines28
        import mesh_tools as MT
        h = MT.rig_health() or {}
        return bool(h.get("faceviews")) and engines28.ready() and engines28.WEVIS in S._available_models("text_encoders")
    except Exception:  # noqa: BLE001
        return False


def _export_matches(glb_path, parts_path, tol: float = 0.02, expect_faces: Optional[int] = None):
    """True when the exported GLB, at rest, has the same bounds (within 2% of its size) and triangle count as the
    parts it was built from; else a warning that says what differs. expect_faces: the count after the rig service's
    decimation (5.49.3 compared against the undecimated parts and warned on every run)."""
    import trimesh
    try:
        a = trimesh.load(str(glb_path), force="scene")
        b = trimesh.load(str(parts_path), force="scene")
        ba, bb = np.asarray(a.bounds), np.asarray(b.bounds)
        size = float(np.max(bb[1] - bb[0])) or 1.0
        off = float(np.max(np.abs(ba - bb))) / size
        fa = sum(len(g.faces) for g in a.dump()) if hasattr(a, "dump") else 0
        fb = expect_faces or (sum(len(g.faces) for g in b.dump()) if hasattr(b, "dump") else 0)
    except Exception as exc:  # noqa: BLE001
        return f"the exported GLB could not be checked against its parts ({str(exc)[:120]})"
    if off > tol or (fb and abs(fa - fb) > 0.01 * fb):
        return (f"the exported GLB does not match its parts (bounds off by {off:.0%} of its size, {fa:,} against "
                f"{fb:,} triangles): look at it in the viewer before using it")
    return True


CRUMB_FACES = 20          # a loose piece smaller than this is a crumb
SHATTER_CRUMBS = 40       # a delivered part with more crumbs than this is called broken up
RIM_RATIO_WARN = 5.0      # a cut part whose open edge is this many times a clean outline of its area is called ragged


def glb_report(glb_path) -> dict:
    """What the delivered GLB holds, per mesh: {name: {"faces", "pieces", "crumbs", "textured"}}, the pieces counted
    with the vertices joined across UV islands (5.49.3 to 5.49.5 delivered a body of 1,634 pieces and nothing said
    so)."""
    import trimesh
    out = {}
    sc = trimesh.load(str(glb_path), force="scene", process=False)
    for nm, g in sc.geometry.items():
        if not isinstance(g, trimesh.Trimesh) or not len(g.faces):
            continue
        w = trimesh.Trimesh(np.asarray(g.vertices), np.asarray(g.faces), process=False)
        w.merge_vertices(digits_vertex=6)
        lab = trimesh.graph.connected_component_labels(w.face_adjacency, node_count=len(w.faces))
        sizes = np.bincount(lab)
        vis = g.visual
        tex = bool(getattr(vis, "kind", None) == "texture" and getattr(vis, "uv", None) is not None
                   and getattr(getattr(vis, "material", None), "baseColorTexture", None) is not None)
        col = getattr(vis, "kind", None) == "vertex" or "color" in (getattr(vis, "vertex_attributes", None) or {})
        out[nm[:-4] if nm.endswith("_Geo") else nm] = {"faces": int(len(g.faces)), "pieces": int(len(sizes)),
                                                       "crumbs": int((sizes < CRUMB_FACES).sum()),
                                                       "textured": tex or col}
    return out


def run_assembly(client, jid: str) -> None:
    import trimesh
    from scipy.spatial import cKDTree
    import mesh_tools as MT
    job = S._get(jid)
    p = dict(job["params"])
    prod = dict(job.get("prod") or {})
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now())
    work = S.STATE_DIR / "assembly" / jid
    work.mkdir(parents=True, exist_ok=True)
    notes, warns = [], []
    # 5.50: reuse_from: the whole model, the built parts and the segmentation of an earlier assembly, so trying a fix
    # takes minutes (every Corvette run rebuilt the same model from the same picture and seed: 60 of its 70 minutes)
    if p.get("reuse_from") and not prod.get("reused_from"):
        old = S._get(str(p["reuse_from"])) or {}
        op, oprod = dict(old.get("params") or {}), dict(old.get("prod") or {})
        if old.get("tool") != "create_3d_assembly" or not oprod.get("whole"):
            raise RuntimeError(f"reuse_from: job {p['reuse_from']} is not an assembly with a whole model to reuse")
        for k, v in oprod.items():
            cj = S._get(v) if isinstance(v, str) else None
            ok = bool(cj and cj.get("status") == "done" and any(
                (S._url_to_path(u) or Path("/nonexistent")).is_file() for u in (cj.get("files") or {}).values()))
            if (k == "whole" or k.startswith(("pic_", "model_"))) and ok:
                prod.setdefault(k, v)
        if "front_flip" in oprod and prod.get("whole") == oprod.get("whole"):
            prod.setdefault("front_flip", oprod["front_flip"])      # 5.63.0: the same model: the same front
        old_work = S.STATE_DIR / "assembly" / old["id"]
        for fn in ("segments.npz", "xpart_parts.glb"):
            if (old_work / fn).is_file() and not (work / fn).is_file() and prod.get("whole") == oprod.get("whole"):
                shutil.copyfile(old_work / fn, work / fn)
        if not p["inputs"].get("image") and (op.get("inputs") or {}).get("image"):
            p["inputs"]["image"] = op["inputs"]["image"]
        if not p.get("plan") and op.get("plan"):
            p["plan"] = op["plan"]
            if op.get("plan_raw"):
                p["plan_raw"] = op["plan_raw"]
        p["seed"] = op.get("seed", p.get("seed"))
        prod["reused_from"] = old["id"]
        S._update(jid, prod=prod, params=p)
        notes.append(f"reused from job {old['id']}: " + ", ".join(
            k for k in ("whole", *sorted(x for x in prod if x.startswith(("pic_", "model_")))) if prod.get(k))
            + (", the segmentation" if (work / "segments.npz").is_file() else ""))
    image = Path(p["inputs"]["image"]) if p["inputs"].get("image") else None
    lib = job["library"]
    name = job.get("name") or "assembly"

    # 1. plan
    plan = p.get("plan")
    if not plan:
        if image is None:
            raise RuntimeError("a plan or a picture is needed")
        S._update(jid, progress="planning the parts, joints and motions (prompt LLM)")
        plan = S.with_llm(jid, lambda: make_plan(p["prompt"], image, p.get("category")))
        p["plan_raw"] = plan
    plan = normalise_plan(json.loads(json.dumps(plan)))
    p["plan"] = plan
    S._update(jid, params=p)
    parts = plan["parts"]
    byid = {q["id"]: q for q in parts}
    root_id = plan["root"]

    # 2. the whole model
    if p["inputs"].get("model"):
        whole_path = Path(p["inputs"]["model"])
    else:
        import reuse
        ref = reuse._as_upload(image, f"{jid}_ref{image.suffix.lower()}")
        cj = _child(client, jid, prod, "whole", "generate_3d_model", "building the whole model from the picture",
                    library=lib, image=ref, name=f"{name}_whole", route="single", game_faces=WHOLE_FACES,
                    game_mesh="decimate", texture=True, texture_size=2048, keep_detail=False, part_check=False,
                    fix_pose=False, leg_retry=False, qa=False, seed=int(p.get("seed") or 0),
                    description=plan.get("object"))
        whole_path = _file(cj, "glb")
    whole = _load(whole_path)
    src_lo, src_hi = whole.bounds[0].copy(), whole.bounds[1].copy()      # the model's own frame (X-Part's too)
    src_v = whole.vertices.copy()                                         # for lining up the segmentation

    # 3. orientation, size, ground
    S._update(jid, progress="lining the model up (front, up, size)")
    # 5.63.0: straightened first, for every kind of object: the plan's regions become axis-aligned boxes, and a model
    # built from a three-quarter picture stands at a yaw (the wooden cart: 0 of 5 planned parts matched). The turn is
    # put back at the end (_turn_back), so the assembly is delivered standing as the model stood
    yaw = 0.0
    try:
        yaw = float(straighten_yaw(whole))
    except Exception as exc:  # noqa: BLE001
        log.info("job %s: yaw not measured: %s", jid, exc)
    Y0 = np.eye(4)
    if yaw:
        Y0[:3, :3] = _rot(np.array([0, 1.0, 0]), yaw)
        whole.apply_transform(Y0)
        notes.append(f"the model stood turned by {abs(yaw):.1f} degrees: it was straightened to find and cut the "
                     "parts, and the assembly is delivered standing as the model stood")
    T, onote = orient(whole, plan["category"], None, plan.get("front") or "")
    whole.apply_transform(T)
    T = T @ Y0
    if onote:
        notes.append(onote)
    if plan["category"] in ELONGATED and not p.get("front_checked"):
        try:
            # 5.63.0: asked once per whole model. front_checked was read and never set, so a reuse_from run asked
            # again and could turn the same model the other way round
            if "front_flip" in prod:
                flip = prod["front_flip"]
            else:
                side = MT.render(MT._as_glb(_export_tmp(whole, work / "orient.glb"), work), work / "side", 0, 640,
                                 "#c0c2c6", orbits=[(90, 88)])
                flip = front_flip(side[0], plan.get("object") or "the object", plan.get("front") or "")
                try:                                    # 5.63.1: the shape decides when it can (profile_says_turn)
                    says = profile_says_turn(whole, parts)
                    if says is not None and says != bool(flip):
                        prod["front_shape"] = "could not tell" if flip is None else "said the opposite"
                        flip = says
                except Exception as exc:  # noqa: BLE001
                    log.info("job %s: height profile not compared: %s", jid, exc)
                prod["front_flip"] = flip
                S._update(jid, prod=prod)
            shape = prod.get("front_shape")
            if flip:
                R = np.eye(4)
                R[:3, :3] = _rot(np.array([0, 1.0, 0]), 180)
                whole.apply_transform(R)
                T = R @ T
                notes.append(f"turned round: its tall end is where the plan's is (the vision check {shape})" if shape
                             else "turned round: the vision check put its front at the other end")
            elif shape:
                notes.append("not turned round: its tall end is where the plan's is (the vision check put its front "
                             "at the other end)")
            elif flip is None:
                notes.append("the vision check could not tell the front from the back: check the motions' directions")
        except Exception as exc:  # noqa: BLE001
            log.info("job %s: front check skipped: %s", jid, exc)
    lo, hi = whole.bounds
    scale = 1.0
    if plan.get("length_m"):
        scale = float(plan["length_m"]) / max(float(np.max(hi - lo)), 1e-9)
    G = np.eye(4)
    G[:3, :3] *= scale
    whole.apply_transform(G)
    lo, hi = whole.bounds
    off = np.array([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    whole.apply_translation(off)
    M = np.eye(4)
    M[:3, 3] = off
    M = M @ G @ T                                     # source frame -> canonical frame
    lo, hi = whole.bounds
    surface = Surface(whole)          # the faces joined across UV islands, for pieces, holes and smoothing
    part_faces: dict = {}             # part id -> the whole model's face indices it was cut from
    try:                                              # 5.63.3: the plan's length is fitted to the model's (fit_plan_length)
        fitted = fit_plan_length(whole, parts, root_id)
        if fitted:
            notes.append(fitted)
    except Exception as exc:  # noqa: BLE001
        log.info("job %s: the plan was not fitted to the model's length: %s", jid, exc)
    boxes, snapped = {}, []
    for q in parts:
        reg, moved = _snap_region(q, root_id)
        boxes[q["id"]] = _box_of(reg, lo, hi)
        if moved:
            snapped.append(q["name"])
    if snapped:
        notes.append("taken out to the model's side or top (the plan stopped short): " + ", ".join(snapped))

    # 4. parts
    meshes: dict = {}
    how: dict = {}
    taken = np.zeros(len(whole.faces), bool)
    engine = p.get("parts_engine") or "auto"
    want_whole = [q for q in parts if q["source"] == "whole" and q["id"] != root_id]
    seg = None
    why_box: list = []                # 5.63.0: why parts fell back to the box cut, said with the warning below
    coloured: set = set()             # how parts without UVs got their colour (_vertex_colours_from)
    spin_ids = {q["id"] for q in parts if q["joint"]["type"] == "spin"}
    min_pad = MATCH_PAD_MIN * float(np.max(hi - lo))
    if engine == "region":
        why_box.append('parts_engine is "region"')
    if want_whole and engine in ("auto", "segment"):
        have = __import__("mesh3d").nodes_ready(SEG_NODES)
        if not have:
            why_box.append("the Hunyuan3D-Part nodes are not installed in ComfyUI, so P3-SAM did not segment the model")
        if have:
            # 5.49.2: off by default. X-Part's rebuilt parts carry no texture (only vertex colours taken from the
            # model), so the 5.49.1 Corvette came back as flat colour blocks; P3-SAM's labels split the textured
            # model itself, and the parts still missing go on to the name finder and the box cut
            xp = bool(p.get("complete_parts", False)) and __import__("mesh3d").nodes_ready(XPART_NODES)
            try:
                seg = segment(client, jid, whole_path, work, int(p.get("seed") or 0) % (2 ** 31), xp,
                              int(p.get("xpart_octree") or 256))
            except S.JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                warns.append(f"the part segmentation failed ({str(exc)[:160]}); parts were cut by their boxes")
                why_box.append("the segmentation failed")
        elif engine == "segment":
            raise RuntimeError("parts_engine=\"segment\" needs the Hunyuan3D-Part nodes in ComfyUI")
    total_area = float(whole.area)
    assigned: dict = {q["id"]: [] for q in parts}
    tentative: dict = {}              # 5.63.0: part id -> segments matched by place only, waiting for the name finder
    can_name: Optional[bool] = None
    if seg is not None and seg.get("parts"):
        # X-Part: closed parts; line their union up with the model, colour them from it, match them to the plan
        xs = [g for g in seg["parts"] if isinstance(g, trimesh.Trimesh) and len(g.faces)]
        sizes = np.cumsum([0] + [len(g.vertices) for g in xs])
        ainfo: dict = {}
        allv = _align_to_source(np.concatenate([g.vertices for g in xs]), src_v, info=ainfo)   # X-Part's frame -> ours
        if ainfo.get("mirrored"):
            notes.append("X-Part's parts came in a mirrored frame: they were mirrored back and their faces turned out")
        for i, g in enumerate(xs):
            g.vertices = allv[sizes[i]:sizes[i + 1]]
            if ainfo.get("mirrored"):
                g.invert()                                        # 5.63.0: a mirror image is inside out
            g.apply_transform(M)                                  # -> the canonical frame
            gl, gh = g.bounds
            best, score = root_id, MATCH_MIN
            for q in want_whole:
                s = _match_score(gl, gh, *boxes[q["id"]], min_pad=min_pad)
                if s > score or (abs(s - score) < 1e-6 and best != root_id and
                                 np.prod(boxes[q["id"]][1] - boxes[q["id"]][0]) < np.prod(boxes[best][1] - boxes[best][0])):
                    best, score = q["id"], s
            coloured.add(_vertex_colours_from(g, whole))
            assigned[best].append(g)
        for qid, gs in assigned.items():
            if gs:
                meshes[qid] = trimesh.util.concatenate(gs)
                how[qid] = "segmented and completed (P3-SAM + X-Part)"
        taken[:] = True
        # what no plan part took stays the root, and the parts still missing are cut out of it by their boxes below
        # (5.49.1 left them in the body: the doors, T-tops and hatch of the Corvette never came off)
        xp_rest = meshes.pop(root_id, None)
        n_ok = sum(1 for q in want_whole if assigned[q['id']])
        notes.append(f"P3-SAM found {len(xs)} parts; X-Part rebuilt each one closed; "
                     f"{n_ok} of {len(want_whole)} planned parts matched")
        if n_ok < len(want_whole):
            why_box.append("no X-Part part matched their place")
        if 2 * n_ok < len(want_whole):
            warns.append(f"only {n_ok} of {len(want_whole)} planned parts matched one of X-Part's parts: check the "
                         "plan's regions against the model (plan_json), or the model's pose")
    elif seg is not None:
        # P3-SAM labels: split the textured model's faces
        sm = seg["seg_mesh"].copy()
        sm.vertices = _align_to_source(sm.vertices, src_v)        # P3-SAM's frame -> the model's own frame
        sm.apply_transform(M)
        lab = seg["labels"]
        tree = cKDTree(sm.triangles_center)
        _, idx = tree.query(whole.triangles_center, workers=-1)
        flab = lab[idx]
        # 5.63.0: the units are each segment's pieces on the joined surface (a stray face labelled far away no
        # longer moves its box), scored per axis on robust boxes, joined when together they fit (match_segments)
        labels = np.unique(flab[flab >= 0])
        units = []
        for L in labels:
            ps = surface.pieces(flab == L)
            big = float(surface.area[ps[0]].sum()) if ps else 0.0
            # a loose piece is a unit of its own when it is a fair share of its segment or of the model (a handle
            # P3-SAM left in the body's label, but which is a shell of its own); crumbs are not
            units += [f for f in ps if float(surface.area[f].sum()) >= min(SEG_KEEP * big, SEG_OWN * total_area)]
        order = [q["id"] for q in sorted(want_whole, key=lambda q: np.prod(boxes[q["id"]][1] - boxes[q["id"]][0]))]
        got, said, strength = match_segments(units, whole.triangles_center, surface.area,
                                             {k: boxes[k] for k in order}, order, surface, min_pad)
        # a match under MATCH_SURE is by place only (a generous box that crosses other parts catches their segments
        # at about the score of its own thin part): with the name finder at hand it waits for the names, and is used
        # only when the part's name is not found
        can_name = bool(p.get("name_parts", True)) and can_name_parts()
        for qid, ids in got.items():
            if ids and can_name and strength.get(qid, 0.0) < MATCH_SURE:
                tentative[qid] = [units[i] for i in ids]
            else:
                assigned[qid] = [units[i] for i in ids]
        owner = np.full(len(whole.faces), -1)
        for i, (qid, fl) in enumerate(assigned.items()):
            if fl:
                owner[np.concatenate(fl)] = i
        for i, (qid, fl) in enumerate(assigned.items()):
            if fl:
                # cleaned on the joined surface: the v8 wheels were 13 to 84 pieces each
                f = surface.clean(np.concatenate(fl), (owner >= 0) & (owner != i))
                owner[owner == i] = -1
                owner[f] = i
                if len(f) < NAME_MIN_FACES:
                    continue
                meshes[qid] = whole.submesh([f], append=True)
                part_faces[qid] = f
                taken[f] = True
                how[qid] = "segmented (P3-SAM labels)" + (f", {len(fl)} segments joined" if len(fl) > 1 else "")
        n_ok = sum(1 for q in want_whole if q['id'] in meshes)
        notes.append(f"P3-SAM found {len(labels)} parts; {n_ok} of {len(want_whole)} planned parts matched"
                     + (f", {len(tentative)} more by place only (their names decide)" if tentative else "")
                     + "".join(f"; {byid[qid]['name']}: {txt}" for qid, txt in said if qid in meshes))
        seg_free = [u for u in units if float(surface.area[u[~taken[u]]].sum()) > 0.5 * float(surface.area[u].sum())]
        if n_ok < len(want_whole):
            why_box.append("no P3-SAM segment matched their place")
        # 5.63.0: a warning, not a note, when the segmentation mostly missed the plan ("0 of 5 planned parts matched"
        # stood among the notes of the cart job)
        if 2 * (n_ok + len(tentative)) < len(want_whole):
            warns.append(f"P3-SAM's segments matched only {n_ok + len(tentative)} of {len(want_whole)} planned parts ("
                         + ", ".join(q["name"] for q in want_whole
                                     if q["id"] not in meshes and q["id"] not in tentative)[:200]
                         + " did not match): these are looked for by name on pictures of the model, which is weaker")
    # 5.49: parts still missing are looked for by name (not after X-Part: its closed parts already cover the model)
    seg_free = seg_free if (seg is not None and not seg.get("parts")) else []
    if (not (seg is not None and seg.get("parts")) and p.get("name_parts", True) and engine != "region"
            and any(q["id"] not in meshes for q in want_whole)):
        todo = [q for q in want_whole if q["id"] not in meshes]
        if not (can_name_parts() if can_name is None else can_name):
            why_box.append("the name finder is not available (WeVisOne-VL in ComfyUI and face pictures from the rig "
                           "service)")
            todo = []
        try:
            if todo:
                S._update(jid, progress="finding the parts by name")
                ninfo: dict = {}
                found = name_parts(client, jid, whole, todo, boxes, work, plan.get("object") or "", surface, taken,
                                   ninfo)
                found = {qid: fl[~taken[fl]] for qid, fl in found.items()}
                found = {qid: fl for qid, fl in found.items() if len(fl) >= NAME_MIN_FACES}
                # 5.63.0: made whole on the sides no picture shows, from the P3-SAM segments that matched no planned
                # part (they used to be dropped) or by growing over the hidden faces joined to the part
                found, did = complete_named(found, surface, taken, boxes, seg_free, ninfo.get("seen"), spin_ids,
                                            ninfo.get("scores"))
                mine = np.full(len(taken), -1)
                for i, fl in enumerate(found.values()):
                    mine[fl] = i
                for i, (qid, fl) in enumerate(found.items()):
                    fl = surface.clean(fl, taken | ((mine >= 0) & (mine != i)))
                    if len(fl) < NAME_MIN_FACES:
                        continue
                    meshes[qid] = whole.submesh([fl], append=True)
                    part_faces[qid] = fl
                    taken[fl] = True
                    d = did.get(qid) or {}
                    how[qid] = (f"found by name (WeVisOne-VL on {len(NAME_VIEWS)} views)"
                                + (f", made whole from {d['segments']} P3-SAM segment"
                                   f"{'s' if d['segments'] != 1 else ''}" if d.get("segments") else "")
                                + (f", grown over {d['grown']:,} hidden faces" if d.get("grown") else ""))
                byname = [q["name"] for q in todo if q["id"] in meshes]
                notes.append(f"parts found by name: {len(byname)} of {len(todo)} (the rest are cut by their place)")
                if byname:
                    # 5.63.0: said in plain words; a warning when the segmentation ran and missed them
                    msg = ("found by name on pictures only (" + ", ".join(byname)[:300] + "): such a part is what "
                           "nine views from above show of it, completed from P3-SAM's segments or over the hidden "
                           "faces joined to it; look at its far side")
                    (warns if seg is not None else notes).append(msg)
                if len(byname) < len(todo):
                    why_box.append("their names were not found on the pictures")
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            warns.append(f"finding the parts by name failed ({str(exc)[:160]}); they were cut by their place")
            why_box.append("the name finder failed")

    def still_free(us: list) -> list:
        return [u for u in us if float(surface.area[u[~taken[u]]].sum()) > 0.5 * float(surface.area[u].sum())]

    after_names = still_free(seg_free)
    weak = []
    for qid, us in tentative.items():
        if qid in meshes:
            continue
        us = still_free(us)
        f = surface.clean(np.concatenate([u[~taken[u]] for u in us]), taken) if us else np.zeros(0, int)
        if len(f) < NAME_MIN_FACES:
            continue
        meshes[qid] = whole.submesh([f], append=True)
        part_faces[qid] = f
        taken[f] = True
        how[qid] = "segmented (P3-SAM labels), matched by its place only"
        weak.append(byid[qid]["name"])
    if weak:
        warns.append("matched to a P3-SAM segment by place only, a weak match (the segment fills little of the planned "
                     "box, and the part's name was not found on the pictures): " + ", ".join(weak)[:300]
                     + ". Check that these are the right pieces")
    if seg_free:
        # 5.63.0: P3-SAM's segments that matched nothing are not dropped in silence
        left = still_free(after_names)
        notes.append(f"{len(seg_free)} P3-SAM segment{'s' if len(seg_free) != 1 else ''} matched no planned part for "
                     f"sure: {len(seg_free) - len(after_names)} went to parts found by name, "
                     f"{len(after_names) - len(left)} to parts matched by place only, {len(left)} stayed with "
                     f"{byid[root_id]['name']} (the root part)")
    # region cut for whole-source parts still missing (smallest boxes first, so a lens comes off before its pod)
    remaining = None
    boxcut: list = []
    if seg is not None and seg.get("parts"):
        remaining = xp_rest
    elif root_id not in meshes:
        rest = np.nonzero(~taken)[0]
        remaining = whole.submesh([rest], append=True) if len(rest) else None
    for q in sorted(want_whole, key=lambda q: np.prod(boxes[q["id"]][1] - boxes[q["id"]][0])):
        if q["id"] in meshes:
            continue
        piece, rest_m = (_box_split(remaining, boxes[q["id"]], whole, coloured) if remaining is not None
                         else (None, None))
        if piece is None or len(piece.faces) < 8:
            warns.append(f"{q['name']}: nothing of the model lies in its box; left out")
            continue
        meshes[q["id"]] = piece
        remaining = rest_m
        how[q["id"]] = "cut out by its box"
        boxcut.append(q["name"])
    if boxcut:
        # 5.63.0: the weakest way, said as a warning with the reason ("cut out by its box" stood only in the notes)
        warns.append("cut out by a straight box at the place the plan gives, the weakest way ("
                     + ("; ".join(dict.fromkeys(why_box)) or "nothing finer found them")
                     + "): " + ", ".join(boxcut)[:300] + ". Such a cut follows the box, not the part's outline")
    if "nearest" in coloured:
        notes.append("parts without the texture took their colours from the nearest vertex of the textured model "
                     "(rtree is not installed, so not from the nearest point of its surface: a little coarser)")
    if None in coloured:
        warns.append("the colours could not be taken from the textured model for some rebuilt or re-cut parts: they "
                     "have no colour")
    if root_id not in meshes:
        if remaining is not None and len(remaining.faces):
            meshes[root_id] = remaining
            how[root_id] = "the model minus the cut parts"
        else:
            # 5.63.0: no copy of the whole model as the root. With every X-Part part matched, or the parts taking
            # every face, the root used to be the complete model again under all its parts: doubled wheels and doors,
            # double the triangles
            warns.append(f"{byid[root_id]['name']}: the other parts took the whole model, so the root part has no mesh "
                         "of its own and was left out; its parts stand on their own")
    # build parts (hidden ones), once per group, placed per instance
    builds = [q for q in parts if q["source"] == "build" and q["id"] != root_id]
    # 5.63.0: 0 means none (`or 6` read max_build=0 as 6 and started up to six builds of 10 to 20 minutes each)
    max_build = 6 if p.get("max_build") is None else int(p["max_build"])
    done_groups: dict = {}
    for q in builds:
        g = q.get("group") or q["id"]
        if g not in done_groups:
            if len(done_groups) >= max_build:
                warns.append(f"{q['name']}: over the max_build limit ({max_build}); left out")
                continue
            if image is None and not p.get("build_without_picture"):
                warns.append(f"{q['name']}: no picture to draw it from; left out")
                continue
            try:
                ref = __import__("reuse")._as_upload(image, f"{jid}_ref{image.suffix.lower()}")
                ij = _child(client, jid, prod, f"pic_{g}", "edit_image", f"drawing the {q['name']} on its own",
                            library=lib, images=[ref], enhance_prompt=False, name=f"{name}_{g}_pic",
                            seed=int(p.get("seed") or 0) + len(done_groups) + 1,
                            prompt=BUILD_PROMPT.format(name=q["name"].replace("_", " ").lower(),
                                                       obj=plan.get("object") or "object", look=q["look"],
                                                       without=_without(q, parts)))
                pic = _file(ij, "png", "webp", "jpg")
                pref = __import__("reuse")._as_upload(pic, f"{jid}_{g}_pic{pic.suffix.lower()}")
                mj = _child(client, jid, prod, f"model_{g}", "generate_3d_model", f"building the {q['name']} in 3D",
                            library=lib, image=pref, name=f"{name}_{g}", route="single", game_mesh="decimate",
                            game_faces=8000, texture=True, texture_size=1024, keep_detail=False, part_check=False,
                            fix_pose=False, leg_retry=False, qa=False, seed=int(p.get("seed") or 0) + 7,
                            description=q["look"],
                            # 512 voxels from the start: a hidden part is 8,000 triangles, and the Corvette's V8 ran
                            # out of memory twice at 1024 (about 15 minutes each) before falling back to 512
                            params_extra={"shape_512": True})
                done_groups[g] = _load(_file(mj, "glb"))
            except S.JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                warns.append(f"{q['name']}: could not be built ({str(exc)[:140]}); left out")
                done_groups[g] = None
        base = done_groups.get(g)
        if base is None:
            continue
        m = base.copy()
        first = next((x for x in builds if (x.get("group") or x["id"]) == g), q)
        if q is not first and np.sign(_centre(q["region"])[0] - 0.5) != np.sign(_centre(first["region"])[0] - 0.5):
            m.apply_transform(np.diag([-1.0, 1, 1, 1]))          # the other side: mirrored
        meshes[q["id"]] = _fit_into(m, boxes[q["id"]])
        how[q["id"]] = "built from its own picture"

    # face budgets: applied in the rig service's Blender (Decimate keeps the UVs and vertex colours). trimesh's
    # decimation drops both, so once 5.49.2 installed it the Corvette's body and wheels came out white
    budgets = {qid: _budget(float(m.area), total_area, qid == root_id) for qid, m in meshes.items()}

    # 5.50: how clean each cut is (pieces, and its open edge against a clean outline of the same area)
    cut_notes, ragged, shells = [], [], []
    for qid, fl in part_faces.items():
        if qid not in meshes:
            continue
        r = surface.report(fl)
        ratio = r["rim_m"] / max(2.0 * math.sqrt(math.pi * max(r["area"], 1e-9)), 1e-9)
        cut_notes.append(f"{byid[qid]['name']} {r['pieces']} piece{'s' if r['pieces'] != 1 else ''}, "
                         f"edge x{ratio:.1f}")
        if ratio > RIM_RATIO_WARN or r["pieces"] > 6:
            ragged.append(byid[qid]["name"])
        # 5.63.0: a turning part that is an open shell shows its hole as it turns; the cut check (1 piece, edge
        # x1.1) saw nothing wrong with a wheel that had lost its inner side
        if qid in spin_ids:
            op = surface.open_share(fl)
            if op > SHELL_OPEN:
                shells.append(f"{byid[qid]['name']} (about {op:.0%} open)")
    if cut_notes:
        notes.append("cut check (pieces; open edge against a clean outline of the same area): " + "; ".join(cut_notes))
    if ragged:
        warns.append("ragged or broken cuts: " + ", ".join(ragged))
    if shells:
        warns.append("open shells, not whole parts (a side no picture shows is missing, or the part is fused to the "
                     "body there; the hole shows when it turns): " + ", ".join(shells))
    try:                                            # what the cutting saw, for replaying it offline
        dbg = work / "debug"
        dbg.mkdir(exist_ok=True)
        (dbg / "boxes.json").write_text(json.dumps({k: [np.asarray(v[0]).tolist(), np.asarray(v[1]).tolist()]
                                                    for k, v in boxes.items()}, indent=1))
        np.savez_compressed(dbg / "part_faces.npz", **{k: np.asarray(v, np.int32) for k, v in part_faces.items()})
        np.save(dbg / "to_canonical.npy", M)
        (dbg / "yaw.json").write_text(json.dumps({"straightened_by_degrees": yaw}))
    except Exception as exc:  # noqa: BLE001
        log.info("job %s: debug data not saved: %s", jid, exc)

    # 5.49: repeated spinning parts share the best copy; box-cut parts get an inner panel behind them
    if p.get("reuse_instances", True):
        odd: list = []
        for qid, src in reuse_instances(parts, meshes, boxes, root_id, how, odd, whole):
            how[qid] = f"a copy of {byid[src]['name']} (repeated part, the most complete cut)"
        if odd:
            warns.append("no copy of the best one was put there, because the model has nothing like it at that "
                         "place (their place in the plan is probably wrong): " + ", ".join(odd))
    # 5.63.1: a part the plan puts in the middle (a handle, a mast, a spine) that the 3D model has off to one side.
    # The shape model builds what one three-quarter picture seems to show; nothing said so, and the owner saw a cart
    # with its handle on a corner. Only for parts cut by their own outline (a box cut sits where the plan says).
    off_centre = []
    width = max(float(hi[0] - lo[0]), 1e-9)
    for q in parts:
        m = meshes.get(q["id"])
        r = q.get("region")
        if m is None or not r or q["id"] == root_id or "by its box" in how.get(q["id"], "") or len(m.faces) < 8:
            continue
        lr = r["left_right"]
        if abs((lr[0] + lr[1]) / 2 - 0.5) <= 0.08 and lr[1] - lr[0] <= 0.5:
            cx = float((m.bounds[0][0] + m.bounds[1][0]) / 2 - (lo[0] + hi[0]) / 2)
            if abs(cx) > 0.15 * width:
                off_centre.append(f"{q['name']} ({abs(cx) / width:.0%} of the width to one side)")
    if off_centre:
        warns.append("in the middle in the plan, but off to one side on the 3D model: " + ", ".join(off_centre)
                     + ". The model was built that way from the picture; a picture that shows the object from the "
                     "front or straight from the side (or several views) gives the shape model less to guess")
    if p.get("backing", True):
        depth = 0.012 * float(np.max(hi - lo))
        built = [boxes[x["id"]] for x in parts if how.get(x["id"]) == "built from its own picture"]
        under = None
        for q in list(parts):
            # name-found parts too: on the 5.49.3 Corvette the doors, hood and hatch were found by name and opened
            # onto bare holes
            # 5.63.0: not behind a turning part: a still, dark copy of a wheel behind the wheel
            if (how.get(q["id"], "").startswith(("cut out by its box", "found by name")) and q["id"] in meshes
                    and q["joint"]["type"] != "spin"):
                # a built part under it (the V8 under the hood): the panel goes below it, as the bay's floor, instead
                # of hiding it (5.49.4)
                mlo, mhi = meshes[q["id"]].bounds
                drop = 0.0
                for blo, bhi in built:
                    over = np.all(np.minimum(mhi[[0, 2]], bhi[[0, 2]]) > np.maximum(mlo[[0, 2]], blo[[0, 2]]))
                    if over and bhi[1] <= mhi[1] + 0.05 and blo[1] < mlo[1]:
                        # the panel's top to the built part's bottom, but never under the ground
                        drop = max(drop, min(float(mhi[1] - blo[1]), float(mlo[1]) - depth - 0.01))
                made = backing_part(q, meshes[q["id"]], depth, root_id, drop)
                if made and drop > 0 and root_id in meshes:
                    # ... but kept inside the body: each point no lower than the body's underside there (5.50.0's
                    # floor under the V8 poked out below the Corvette's nose)
                    if under is None:
                        under = _underside(meshes[root_id])
                    v = made[1].vertices.copy()
                    v[:, 1] = np.maximum(v[:, 1], under(v[:, [0, 2]]) + depth)
                    made[1].vertices = v
                if made:
                    bp, bm = made
                    parts.append(bp)
                    byid[bp["id"]] = bp
                    meshes[bp["id"]] = bm
                    how[bp["id"]] = "an inner panel behind its cut-out part"

    # 5. joints and motions
    S._update(jid, progress="placing the hinges and writing the motions")
    obj_lo, obj_hi = lo, hi
    pivots, finals, jinfo = {}, {}, {}
    tracks_by_part = {}
    moved_hinges = {}
    for q in parts:
        if q["id"] not in meshes:
            continue
        m = meshes[q["id"]]
        mlo, mhi = m.bounds
        if q["joint"]["type"] == "fixed" or q["id"] == root_id:
            pivots[q["id"]] = ((mlo + mhi) / 2) if q["id"] != root_id else np.zeros(3)
            continue
        piv, tr, pose, info = joint_track(q, mlo, mhi, m.centroid, obj_lo, obj_hi)
        if q["joint"]["type"] == "hinge" and meshes.get(q.get("parent") or root_id) is not None:
            at = hinge_at_contact(m, meshes[q.get("parent") or root_id], piv, info["axis"],
                                  float(np.linalg.norm(obj_hi - obj_lo)))
            if at is not None:
                piv, tr, pose, info = joint_track(q, mlo, mhi, m.centroid, obj_lo, obj_hi, pivot_at=at)
                moved_hinges[q["id"]] = at
                notes.append(f"{q['name']}: hinged where it meets {byid.get(q.get('parent') or root_id, {}).get('name') or 'the body'}; "
                             f"the plan's {q['joint'].get('edge') or 'auto'} edge of the part is its free end")
        if q["joint"]["type"] == "spin":
            # 5.63.0: the hub from the circle through the rim: the box of a wheel that was cut short is off-centre,
            # and the wheel wobbled about it
            piv = _wheel_fit(m, int(np.argmax(np.abs(info["axis"]))))[0]
        pivots[q["id"]] = piv
        tracks_by_part[q["id"]] = tr
        finals[q["id"]] = pose
        jinfo[q["id"]] = info
    # 5.49: the joint review: draw the model with every hinge open and ask the vision model whether each part opens
    # from the right edge (the first Corvette's hood opened from the front); a part it says is wrong, with a clear edge
    # to use instead, is hinged again there
    hinged = [q for q in parts if q["id"] in tracks_by_part and q["joint"]["type"] in ("hinge", "slide")]
    if hinged and p.get("joint_review", True) and not p.get("plan_given_joints_final"):
        try:
            S._update(jid, progress="checking the hinges against the object")
            sc = []
            for q in parts:
                if q["id"] not in meshes:
                    continue
                mm = meshes[q["id"]].copy()
                if q["id"] in finals and not jinfo[q["id"]].get("loop"):
                    mm.apply_transform(finals[q["id"]])
                sc.append(mm)
            g_open = work / "joint_review.glb"
            trimesh.Scene(sc).export(g_open)
            pics = MT.render(MT._as_glb(g_open, work), work / "jr", 0, 768, "#c0c2c6", orbits=[(45, 70), (300, 65)])
            for r in review_joints(plan.get("object") or "the object", pics, hinged):
                q = byid.get(r["id"])
                if not q or q["id"] not in tracks_by_part or r["ok"] != "no":
                    continue
                # a plan passed in (plan=) was written or checked by a person: the review only reports on it. On
                # the 5.49.2 Corvette it moved the C3's rear glass from its roof hinge to the tail, and called the
                # front-hinged doors (correct) rear-hinged
                if q["id"] in moved_hinges:           # hinged where it meets its parent: no edge of its box is better
                    continue
                if (not _edge_ok(r["hinge_edge"]) or r["hinge_edge"] == (q["joint"].get("edge") or "")
                        or "plan_raw" not in p):
                    notes.append(f"joint review: {q['name']} may open the wrong way ({r['why']}); left as planned")
                    continue
                old_edge = q["joint"].get("edge") or "auto"
                q["joint"]["edge"] = r["hinge_edge"]
                m = meshes[q["id"]]
                piv, tr, pose, info = joint_track(q, *m.bounds, m.centroid, obj_lo, obj_hi)
                pivots[q["id"]], tracks_by_part[q["id"]], finals[q["id"]], jinfo[q["id"]] = piv, tr, pose, info
                notes.append(f"joint review: {q['name']} hinged at its {r['hinge_edge']} edge instead of "
                             f"{old_edge} ({r['why']})")
        except S.JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            log.info("job %s: joint review skipped: %s", jid, exc)
    obj_c = (obj_lo + obj_hi) / 2
    if yaw:
        obj_c = _turn_back(-yaw, meshes, pivots, tracks_by_part, finals, jinfo) @ obj_c
    motions, open_pose, explode_pose = [], {}, {}
    depth = {}
    for q in parts:
        d, x = 0, q
        while x.get("parent") and x["parent"] in byid and d < 20:
            d += 1
            x = byid[x["parent"]]
        depth[q["id"]] = d
    for mo in plan["motions"]:
        trs = []
        for pid in mo["parts"]:
            if pid not in meshes:
                continue
            if mo.get("explode"):
                m = meshes[pid]
                tr, pose = explode_track((m.bounds[0] + m.bounds[1]) / 2, obj_c, obj_hi - obj_lo,
                                         depth.get(pid, 1))
                explode_pose[pid] = pose
            elif pid in tracks_by_part:
                tr = tracks_by_part[pid]
                if not jinfo[pid].get("loop"):
                    open_pose[pid] = finals[pid]
            else:
                continue
            trs.append({"part": byid[pid]["name"], **tr})
        if trs:
            loop = any(jinfo.get(pid, {}).get("loop") for pid in mo["parts"])
            motions.append({"name": mo["name"], "label": mo.get("label") or "", "seconds": mo["seconds"],
                            "loop": bool(loop and not mo.get("explode")), "tracks": trs})
    if sum(1 for m in motions if not m["loop"] and m["name"] != "Explode") > 1:
        allt = []
        for m in motions:
            if not m["loop"] and m["name"] != "Explode":
                allt += m["tracks"]
        names = [t["part"] for t in allt]
        if len(names) == len(set(names)):
            motions.append({"name": "Open_All", "label": "open everything", "seconds": 2.0, "loop": False,
                            "tracks": allt})

    # 6. assemble (rig service)
    S._update(jid, progress="assembling the parts in Blender")
    pack = work / "pack"
    shutil.rmtree(pack, ignore_errors=True)
    (pack / "parts").mkdir(parents=True)
    spec_parts = []
    for q in parts:
        if q["id"] not in meshes:
            continue
        f = f"parts/{q['id']}.glb"
        meshes[q["id"]].export(pack / f)
        par = q.get("parent")
        while par and par not in meshes:
            par = byid[par].get("parent")
        spec_parts.append({"name": q["name"], "file": f, "parent": byid[par]["name"] if par else None,
                           "pivot": [float(v) for v in pivots.get(q["id"], np.zeros(3))], "layer": q["layer"],
                           "role": q["joint"]["type"], "label": q["look"][:120],
                           "faces": int(budgets.get(q["id"]) or PART_FACES_MAX)})
    (pack / "assembly.json").write_text(json.dumps({"parts": spec_parts, "motions": [
        {k: v for k, v in m.items() if k != "label"} for m in motions]}, indent=1))
    zpath = work / "assembly.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for fpath in pack.rglob("*"):
            if fpath.is_file():
                z.write(fpath, fpath.relative_to(pack).as_posix())
    base = MT._base(job, jid)
    folder = S._dest(lib, "3d")
    files = {}
    try:                                # 5.63.0: the rig job's files go even when the step or the copying fails
        res = MT.rig_run(None, jid, {"kind": "assembly", "base": base, "formats": p.get("formats") or ["glb"]}, zpath)
        for key, path in sorted(res["local"].items(), key=lambda kv: kv[0] != "assembly_glb"):
            out = folder / Path(path).name
            shutil.copyfile(path, out)
            files[{"assembly_glb": "glb", "assembly_fbx": "fbx"}.get(key, key)] = S._url(out)
    finally:
        MT.rig_cleanup(jid)
    glb_out = Path(S._url_to_path(files["glb"]))
    rig_tris = {n: int(v.get("triangles") or 0) for n, v in (res.get("parts") or {}).items() if isinstance(v, dict)}

    def tris(qid: str) -> int:
        """Triangles as delivered (after the rig service's decimation), else as cut."""
        return rig_tris.get(byid[qid]["name"]) or int(len(meshes[qid].faces))

    # 7. previews, viewer, joints JSON, plan
    S._update(jid, progress="drawing the previews")
    st = MT._studio()
    tmpw = st._work(jid)
    try:
        def posed(poses: dict, dest: Path) -> Optional[Path]:
            world = {}
            order = sorted([q for q in parts if q["id"] in meshes], key=lambda q: depth.get(q["id"], 0))
            ms = []
            for q in order:
                par = q.get("parent")
                Wp = world.get(par, np.eye(4)) if par else np.eye(4)
                world[q["id"]] = Wp @ poses.get(q["id"], np.eye(4))
                mm = meshes[q["id"]].copy()
                mm.apply_transform(world[q["id"]])
                ms.append(mm)
            sc = trimesh.Scene(ms)
            sc.export(dest)
            return dest
        sheets = {"closed": {}, "open": open_pose, "exploded": explode_pose}
        # the closed sheet is drawn from the exported GLB itself, so what the viewer and game get is what is checked
        # (the sheets used to come from the parts here only, and looked right while Victor's viewer did not)
        glb_ok = _export_matches(glb_out, posed({}, tmpw / "closed_parts.glb"),
                                 expect_faces=sum(tris(q["id"]) for q in parts if q["id"] in meshes) if rig_tris
                                 else None)
        if glb_ok is not True:
            warns.append(glb_ok)
        # 5.50: measure what was delivered, part by part
        try:
            rep = glb_report(glb_out)
            broken = [f"{n} ({r['pieces']} pieces)" for n, r in rep.items() if r["crumbs"] > SHATTER_CRUMBS]
            bare = [n for n, r in rep.items() if not r["textured"]]
            if broken:
                warns.append("broken into loose pieces in the GLB: " + ", ".join(broken))
            if bare:
                warns.append("no texture or colour in the GLB: " + ", ".join(bare))
            notes.append("delivered: " + "; ".join(f"{n} {r['faces']:,} triangles, {r['pieces']} "
                                                   f"piece{'s' if r['pieces'] != 1 else ''}" for n, r in rep.items()))
        except Exception as exc:  # noqa: BLE001
            log.info("job %s: GLB report skipped: %s", jid, exc)
        for label, poses in sheets.items():
            if label != "closed" and not poses:
                continue
            g = glb_out if (label == "closed" and glb_ok is True) else posed(poses, tmpw / f"{label}.glb")
            png = MT.angles_sheet(g, tmpw / f"a_{label}", folder / f"{base}_{label}.png")
            if png:
                files[f"{label}_png"] = S._url(png)
        th = MT.thumbnail(glb_out, tmpw, folder / f"{base}_assembly_thumb.png")
        if th:
            files["preview_png"] = S._url(th)
    finally:
        shutil.rmtree(tmpw, ignore_errors=True)
    labels = {m["name"]: m.get("label") or m["name"].replace("_", " ") for m in motions}
    html = folder / f"{base}_viewer.html"
    html.write_text(viewer_html(plan.get("object") or name, f"{len(spec_parts)} parts, {len(motions)} motions. "
                                "Drag to turn, scroll to zoom.", glb_out.name, labels))
    files["viewer_html"] = S._url(html)
    joints = {"object": plan.get("object"), "category": plan["category"], "units": "metres",
              "parts": [{"name": sp["name"], "parent": sp["parent"], "pivot": sp["pivot"], "layer": sp["layer"],
                         "joint": jinfo.get(q["id"], {"type": "fixed"}), "made": how.get(q["id"]),
                         "triangles": tris(q["id"])}
                        for sp, q in zip(spec_parts, [q for q in parts if q["id"] in meshes])],
              "motions": [{"name": m["name"], "label": m.get("label"), "seconds": m["seconds"], "loop": m["loop"],
                           "parts": [t["part"] for t in m["tracks"]]} for m in motions]}
    jpath = folder / f"{base}_joints.json"
    jpath.write_text(json.dumps(joints, indent=1))
    files["joints_json"] = S._url(jpath)
    ppath = folder / f"{base}_plan.json"
    ppath.write_text(json.dumps({**plan, "parts": [q for q in parts if q.get("source") != "backing"]}, indent=1))
    files["plan_json"] = S._url(ppath)
    # notes
    notes.insert(0, f"{plan.get('object') or 'object'} ({plan['category']}): {len(spec_parts)} parts, "
                    f"{len(motions)} motions ({', '.join(m['name'] for m in motions) or 'none'}).")
    notes.append("parts: " + "; ".join(f"{byid[qid]['name']} ({how.get(qid)}, {tris(qid):,} triangles)"
                                       for qid in meshes))
    if any((h or "").startswith(("cut out by its box", "found by name")) for h in how.values()):
        if p.get("backing", True):
            notes.append("Cut-out parts are surface pieces: each has a dark inner panel behind it, so an opened door "
                         "shows a panel, not a hole. complete_parts=true (X-Part) rebuilds them closed, without the "
                         "texture.")
        else:
            notes.append("Cut-out parts are open underneath (the body under them shows a hole when they open); "
                         "backing=true adds an inner panel behind each.")
    notes.append("viewer_html plays every motion (buttons), toggles layers and explodes the parts; joints_json lists "
                 "each pivot and axis (metres, glTF axes: +Y up, +Z front); plan_json is the part plan: edit it and "
                 "pass it back as plan= to change a hinge, a part or a motion without re-planning.")
    if p.get("debug", True):
        try:
            dz = folder / f"{base}_debug.zip"
            with zipfile.ZipFile(dz, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted((work / "debug").glob("*")):
                    z.write(f, f.name)
                if (work / "segments.npz").is_file():
                    z.write(work / "segments.npz", "segments.npz")
                z.writestr("plan.json", json.dumps(plan, indent=1))
                z.writestr("notes.json", json.dumps({"notes": notes, "warnings": warns}, indent=1))
            files["debug_zip"] = S._url(dz)
        except Exception as exc:  # noqa: BLE001
            log.info("job %s: debug pack skipped: %s", jid, exc)
    S._update(jid, status="done", finished=S.now(), progress=None, files=files, notes=notes,
              warning="; ".join(warns) if warns else None, prod=prod)
    shutil.rmtree(work / "pack", ignore_errors=True)


def _export_tmp(m, path: Path) -> Path:
    m.export(path)
    return path


DOC = """Make a 3D model broken into separate, working parts from a picture and a description: the parts that move
move (doors, hood, hatch and pop-up headlights on hinges, a removable roof that lifts off and stows, wheels that
spin, sliding parts), each on a pivot at its real hinge, with one animation per motion; machines and engines can be
pulled apart (exploded); layered subjects (anatomy: skin, muscle, skeleton, organs, vessels) come as layers to show
or hide. Works for any kind of object: cars, trains, aircraft, boats, engines, furniture, anatomy.
How: the prompt LLM looks at the picture and plans the part tree (each part's place, parent, joint and motion);
generate_3d_model builds the whole object from the picture; the parts it shows are cut from it (with the
Hunyuan3D-Part nodes: P3-SAM's segments split the textured model, or with complete_parts X-Part rebuilds each part
closed; parts the segmentation misses are looked for by name on pictures of the model; what is left is cut by its
place, which the job warns about); parts the
picture doesn't show (an engine under a closed hood, seats, a chassis, inner layers) are drawn on their own (FLUX
Klein, the picture as reference) and built separately; Blender in the rig service assembles everything with the
hinges and motions. 30-120 minutes, more with many hidden parts.
prompt: what to make and which parts should move or be shown, e.g. "a 1982 Corvette: pop-up headlights, opening
  doors, hood and rear glass hatch, removable T-tops that stow in the back, spinning wheels, the engine and chassis
  underneath".
image: the picture of the object (a photo, render or drawing). model: instead of building from a picture, break an
  existing 3D model down (a generate_3d_model job_id, an upload: or a /files/ link); the image is still used for
  hidden parts if given.
plan: a part plan (the plan_json of an earlier run, edited) instead of planning again.
reuse_from: the job id of an earlier create_3d_assembly: its whole model, hidden parts, segmentation, picture, plan and
  seed are reused (a plan given here wins), so a new try of the cutting and joints takes minutes instead of an hour.
category: "auto" (default) or vehicle, train, aircraft, boat, machine, engine, anatomy, furniture, building, creature,
  character, other.
parts_engine: "auto" (default): segmentation when the Hunyuan3D-Part nodes are installed, else cut by place;
  "segment" requires them; "region" always cuts by place.
complete_parts: (default false) with segmentation, X-Part rebuilds each part closed (no hole under a door), but the
  rebuilt parts lose the texture (vertex colours only). Off, P3-SAM's labels split the textured model and each cut-out
  part gets a backing panel.
max_build: how many hidden parts may be built separately (default 6; each takes 10-20 minutes).
formats: "glb" (default) and/or "fbx".
Gives: glb (the assembly: a node per part at its pivot, one animation per motion, layers as extras), viewer_html
(open it: buttons for every motion, layer toggles, explode slider), closed_png / open_png / exploded_png (10 views
each), joints_json, plan_json, preview_png, debug_zip (what the cutting saw, for replaying it). The notes measure each
cut ("cut check") and what the GLB holds ("delivered")."""


def register(server) -> None:
    init(server)
    S.LOCAL_RUNNERS.update({"assembly3d": run_assembly})
    S.BUILDERS["assembly_segment"] = lambda p, prefix, names: seg_graph(names["model"], int(p.get("seed") or 0),
                                                                         prefix, bool(p.get("xpart", True)), 256)
    S.RUN_TIMEOUTS["assembly3d"] = 6 * 3600
    S.MODEL_LICENSES.update({"Hunyuan3D-Part (P3-SAM, X-Part)": "Tencent Hunyuan community licence (not in the EU, UK "
                                                                "or South Korea); used privately here"})
    mcp = S.mcp

    @mcp.tool(description=DOC + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE)
    def create_3d_assembly(prompt: str, library: str, image: Optional[str] = None, model: Optional[str] = None,
                           plan: Optional[dict] = None, category: Literal[
                               "auto", "vehicle", "train", "aircraft", "boat", "machine", "engine", "anatomy",
                               "furniture", "building", "creature", "character", "other"] = "auto",
                           parts_engine: Literal["auto", "segment", "region"] = "auto", complete_parts: bool = False,
                           max_build: int = 6, formats: Optional[list[Literal["glb", "fbx"]]] = None,
                           reuse_from: Optional[str] = None, seed: Optional[int] = None,
                           name: Optional[str] = None) -> str:
        import mesh_tools as MT
        lib = S._check_library(library)
        if not (prompt or "").strip():
            raise ValueError("prompt: say what to make and which parts should move")
        if reuse_from:
            old = S._get(str(reuse_from).strip())
            if not old or old.get("tool") != "create_3d_assembly" or not (old.get("prod") or {}).get("whole"):
                raise ValueError("reuse_from: give the job id of an earlier create_3d_assembly that built its whole "
                                 "model. Nothing was queued.")
            reuse_from = old["id"]
        if not image and not model and not plan and not reuse_from:
            raise ValueError("give image (a picture of the object), or model (a 3D model to break down)")
        if not S._llm_ready() and not plan and not reuse_from:
            raise ValueError("planning the parts needs the prompt LLM (PROMPT_LLM_URL); or pass a plan")
        if not MT.RIG_URL:
            raise ValueError("assembling the parts needs the rig service (RIG_URL). Nothing was queued.")
        h = MT.rig_health()
        if h is not None and not h.get("assembly") and not S.install_check_off():
            raise ValueError("The rig service on the media server is older than 5.48.0 (no assembly step): rebuild the "
                             "media-rig container from this version's rig folder. Nothing was queued.")
        max_build = int(S._check_range("max_build", max_build, 0, 12))
        fmts = [f for f in (formats or ["glb"]) if f in ("glb", "fbx")] or ["glb"]
        inputs = {}
        if image:
            inputs["image"] = S._media(image, "image", "image")
            try:
                import bodymotion
                why = bodymotion.likeness_check(inputs["image"])
            except Exception:  # noqa: BLE001
                why = None
            if why:
                raise ValueError(f"Not made: {why}. Nothing was queued.")
        if model:
            inputs["model"] = S._media(model, "model", "model")
        if plan is not None:
            plan = normalise_plan(json.loads(json.dumps(plan)))
        params = {"prompt": prompt.strip()[:2000], "inputs": inputs, "plan": plan, "category": category,
                  "parts_engine": parts_engine, "complete_parts": bool(complete_parts), "max_build": max_build,
                  "formats": fmts, "seed": S._seed(seed), **({"reuse_from": reuse_from} if reuse_from else {})}
        return S.submit(tool="create_3d_assembly", workflow="assembly3d", kind="model3d_assembly", library=lib,
                        name=S.slug(name or "assembly", "assembly"), params=params,
                        model_label="assembly: plan + generate_3d_model + parts + Blender",
                        eta="30-120 minutes (more with many hidden parts)")
