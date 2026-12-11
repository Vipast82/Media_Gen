"""Parts route assembly (attach.attach_points / attach.assemble) on synthetic bodies and props (no GPU, no Blender).

- a capsule biped in A-pose (arms out and down, fists at the ends) with a textured base colour: the points are found
  where the geometry puts them (head top on the head, hands at the fists, waist sides on the torso's surface, the eye
  line under the head's middle); a hat, a sack in the right hand, a long briefcase in the left hand (it would reach
  through the ground: shrunk or lifted), two bombs on the waist sides and a bedroll on the back are placed: none
  floats, none is swallowed (<= 40 % inside), the hat stays above the eyes and its opening matches the head, the held
  props hang from the hand (handle at the hand) above the ground, the worn props face outward
- a box quadruped (head at +Z): head top, back top and flanks found; a bedroll lies across the back (long axis X),
  a canteen sits on the left flank, a top hat on the head
- the output GLB: one node per part (body + props, named), the body's texture bytes unchanged, every prop's texture
  copied, and trimesh loads it with the right number of meshes

Run: python3 mcp/tests/check_attach.py"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import attach as A  # noqa: E402


# ------------------------------------------------------------------ synthetic geometry

def _cap(p, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1) - r


def _box(p, c, h, r=0.02):
    q = np.abs(p - np.asarray(c, float)) - (np.asarray(h, float) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(axis=-1), 0) - r


def surface_from_sdf(sdf, lo, hi, step):
    """A closed surface round {sdf < 0}: the voxel boundary faces (shared corners), Taubin-smoothed."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / step).astype(int) + 1
    g = np.stack(np.meshgrid(*[lo[i] + step * (np.arange(n[i]) + 0.5) for i in range(3)], indexing="ij"), -1)
    inside = np.pad(sdf(g.reshape(-1, 3)).reshape(tuple(n)) < 0, 1)
    quads = []
    corner = {}

    def vid(i, j, k):
        key = (i, j, k)
        if key not in corner:
            corner[key] = len(corner)
        return corner[key]
    for ax in range(3):
        a = inside
        b = np.roll(inside, -1, axis=ax)
        for sgn, mask in ((1, a & ~b), (-1, ~a & b)):
            for i, j, k in np.argwhere(mask):
                c = [i, j, k]
                c[ax] += 1                                    # the face between cell and its +ax neighbour
                u, v = [(1, 2), (0, 2), (0, 1)][ax]
                pts = []
                for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    q = list(c)
                    q[u] += du
                    q[v] += dv
                    pts.append(vid(*q))
                if (sgn > 0) == (ax == 1):
                    pts = pts[::-1]
                quads.append(pts)
    V = np.zeros((len(corner), 3))
    for (i, j, k), idx in corner.items():
        V[idx] = lo + step * (np.array([i, j, k]) - 1.0)
    Q = np.array(quads)
    F = np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    m = trimesh.Trimesh(V, F, process=True)
    m.fix_normals()
    trimesh.smoothing.filter_taubin(m, iterations=12)
    return m


def textured(mesh, img, uv):
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=0.9)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    return mesh


def palette_image(cols, stripes=True):
    """A small colour map: one column band per colour (striped bands so a lost texture shows)."""
    w = 16 * len(cols)
    im = np.zeros((16, w, 3), np.uint8)
    for i, c in enumerate(cols):
        im[:, 16 * i: 16 * (i + 1)] = c
        if stripes:
            im[::4, 16 * i: 16 * (i + 1)] = np.clip(np.array(c) * 0.6, 0, 255)
    return Image.fromarray(im)


def multi_part(parts, cols):
    """One mesh from [(mesh, colour index)], textured from a palette (each part's UVs inside its colour band)."""
    meshes, uvs = [], []
    n = len(cols)
    for m, ci in parts:
        v = m.vertices
        t = (v[:, 1] - v[:, 1].min()) / max(np.ptp(v[:, 1]), 1e-9)
        uvs.append(np.stack([(ci + 0.2 + 0.6 * (np.arctan2(v[:, 0], v[:, 2]) / (2 * math.pi) + 0.5)) / n,
                             0.1 + 0.8 * t], 1))
        meshes.append(m)
    out = trimesh.util.concatenate(meshes)
    return textured(out, palette_image(cols), np.vstack(uvs))


def save(mesh, path):
    trimesh.Scene(mesh).export(str(path))
    return Path(path)


def make_props(d: Path) -> dict:
    """Synthetic props, each front +Z, up +Y, its own textured material: {name: path}."""
    C = trimesh.creation
    out = {}
    # fedora: wide thin brim, narrower crown with a band
    brim = C.cylinder(radius=0.5, height=0.04, sections=40)
    brim.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    brim.apply_translation([0, 0.02, 0])
    crown = C.cylinder(radius=0.3, height=0.32, sections=40)
    crown.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    crown.apply_translation([0, 0.2, 0])
    band = C.cylinder(radius=0.305, height=0.06, sections=40)
    band.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    band.apply_translation([0, 0.08, 0])
    out["fedora"] = save(multi_part([(brim, 0), (crown, 0), (band, 1)], [(70, 45, 35), (20, 20, 20)]), d / "fedora.glb")
    # top hat: small brim, tall crown
    brim = C.cylinder(radius=0.38, height=0.04, sections=40)
    brim.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    brim.apply_translation([0, 0.02, 0])
    crown = C.cylinder(radius=0.25, height=0.6, sections=40)
    crown.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    crown.apply_translation([0, 0.34, 0])
    out["tophat"] = save(multi_part([(brim, 0), (crown, 0)], [(25, 25, 30)]), d / "tophat.glb")
    # crown: a gold ring with spikes and a red gem at the front
    ring = C.annulus(r_min=0.4, r_max=0.5, height=0.25, sections=40)
    ring.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    ring.apply_translation([0, 0.125, 0])
    spikes = []
    for i in range(8):
        a = 2 * math.pi * i / 8
        s = C.cone(radius=0.08, height=0.25, sections=12)
        s.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
        s.apply_translation([0.45 * math.sin(a), 0.25, 0.45 * math.cos(a)])
        spikes.append((s, 0))
    gem = C.icosphere(1, radius=0.07)
    gem.apply_translation([0, 0.13, 0.5])
    out["crown"] = save(multi_part([(ring, 0)] + spikes + [(gem, 1)], [(230, 180, 40), (200, 20, 30)]), d / "crown.glb")
    # sack: a squashed ball, a neck and a tied top
    ball = C.icosphere(3, radius=0.5)
    ball.apply_scale([1.0, 0.85, 0.9])
    neck = C.cylinder(radius=0.12, height=0.25, sections=20)
    neck.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    neck.apply_translation([0, 0.5, 0])
    knot = C.icosphere(2, radius=0.16)
    knot.apply_translation([0, 0.66, 0])
    out["sack"] = save(multi_part([(ball, 0), (neck, 1), (knot, 1)], [(150, 110, 60), (110, 75, 40)]), d / "sack.glb")
    # canteen: a flat disc facing front, a spout on top
    disc = C.cylinder(radius=0.4, height=0.16, sections=32)               # axis along Z: the flat face is the front
    spout = C.cylinder(radius=0.07, height=0.15, sections=12)
    spout.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    spout.apply_translation([0, 0.45, 0])
    out["canteen"] = save(multi_part([(disc, 0), (spout, 1)], [(60, 110, 60), (40, 40, 40)]), d / "canteen.glb")
    # bedroll: a horizontal roll along X with two straps
    roll = C.cylinder(radius=0.17, height=1.0, sections=24)
    roll.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
    straps = []
    for x in (-0.3, 0.3):
        s = C.cylinder(radius=0.18, height=0.06, sections=24)
        s.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
        s.apply_translation([x, 0, 0])
        straps.append((s, 1))
    out["bedroll"] = save(multi_part([(roll, 0)] + straps, [(200, 50, 40), (70, 45, 30)]), d / "bedroll.glb")
    # briefcase: a box with a handle on top
    case = C.box((0.8, 0.6, 0.2))
    handle = trimesh.util.concatenate([C.box((0.05, 0.12, 0.05), transform=trimesh.transformations.translation_matrix(
        [x, 0.36, 0])) for x in (-0.12, 0.12)] + [C.box((0.29, 0.05, 0.05),
                                                         transform=trimesh.transformations.translation_matrix(
                                                             [0, 0.43, 0]))])
    out["briefcase"] = save(multi_part([(case, 0), (handle, 1)], [(90, 50, 30), (30, 30, 30)]), d / "briefcase.glb")
    # bomb: a black ball with a fuse
    ball = C.icosphere(3, radius=0.4)
    cap = C.cylinder(radius=0.1, height=0.1, sections=12)
    cap.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    cap.apply_translation([0, 0.42, 0])
    fuse = C.cylinder(radius=0.025, height=0.2, sections=8)
    fuse.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    fuse.apply_translation([0, 0.55, 0])
    out["bomb"] = save(multi_part([(ball, 0), (cap, 1), (fuse, 2)], [(35, 35, 45), (120, 120, 120), (220, 180, 90)]),
                       d / "bomb.glb")
    return out


BIPED_EYE_Y = 0.88          # the synthetic biped's head centre (its eyes' height)
BIPED_HANDS = {"hand_left": np.array([0.44, 0.38, 0.0]), "hand_right": np.array([-0.44, 0.38, 0.0])}


def make_biped(path):
    def sdf(p):
        d = np.minimum(_cap(p, [0.1, 0.06, 0], [0.1, 0.36, 0], 0.075), _cap(p, [-0.1, 0.06, 0], [-0.1, 0.36, 0], 0.075))
        d = np.minimum(d, _cap(p, [0, 0.42, 0], [0, 0.58, 0], 0.16))
        d = np.minimum(d, np.linalg.norm(p - [0, BIPED_EYE_Y, 0], axis=-1) - 0.15)
        for s in (1, -1):
            d = np.minimum(d, _cap(p, [s * 0.15, 0.64, 0], [s * 0.42, 0.4, 0], 0.045))
            d = np.minimum(d, np.linalg.norm(p - [s * 0.44, 0.38, 0], axis=-1) - 0.06)
        return d
    m = surface_from_sdf(sdf, [-0.6, -0.05, -0.3], [0.6, 1.1, 0.3], 0.012)
    m.apply_translation([0, -m.bounds[0][1], 0])          # ground at y = 0
    v = m.vertices
    uv = np.stack([(v[:, 0] + 0.6) / 1.2, v[:, 1] / 1.1], 1)
    img = Image.fromarray(np.kron(np.indices((8, 8)).sum(0) % 2 * 120 + 70, np.ones((16, 16))).astype(np.uint8)
                          ).convert("RGB")
    return save(textured(m, img, uv), path), m


def make_quad(path):
    def sdf(p):
        d = _box(p, [0, 0.5, 0], [0.2, 0.17, 0.45], 0.06)
        for x in (0.13, -0.13):
            for z in (0.33, -0.33):
                d = np.minimum(d, _box(p, [x, 0.18, z], [0.06, 0.18, 0.06], 0.02))
        d = np.minimum(d, _box(p, [0, 0.66, 0.55], [0.14, 0.13, 0.13], 0.05))
        return d
    m = surface_from_sdf(sdf, [-0.3, -0.05, -0.6], [0.3, 0.9, 0.75], 0.012)
    m.apply_translation([0, -m.bounds[0][1], 0])
    v = m.vertices
    uv = np.stack([(v[:, 2] + 0.6) / 1.35, v[:, 1] / 0.9], 1)
    img = Image.fromarray(np.kron(np.indices((8, 8)).sum(0) % 2 * 100 + 90, np.ones((16, 16))).astype(np.uint8)
                          ).convert("RGB")
    return save(textured(m, img, uv), path), m


# ------------------------------------------------------------------ checks

def _images(glb):
    g, b = A._read_glb(glb)
    out = []
    for im in g.get("images", []):
        bv = g["bufferViews"][im["bufferView"]]
        out.append(b[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]])
    return g, out


def _check_glb(body, props, out, n_props):
    g, imgs = _images(out)
    bg, bimgs = _images(body)
    mesh_nodes = [nd for nd in g["nodes"] if "mesh" in nd]
    assert len(mesh_nodes) == 1 + n_props, f"{len(mesh_nodes)} mesh nodes, want {1 + n_props}"
    assert mesh_nodes[0]["name"] == "Body", mesh_nodes[0]
    assert imgs[: len(bimgs)] == bimgs, "the body's images changed"
    assert len(imgs) == len(bimgs) + sum(len(_images(p)[1]) for p in props), "prop images missing"
    body_mat = g["materials"][g["meshes"][mesh_nodes[0]["mesh"]]["primitives"][0]["material"]]
    assert "baseColorTexture" in body_mat["pbrMetallicRoughness"], "the body lost its colour map"
    for nd in mesh_nodes[1:]:
        mat = g["materials"][g["meshes"][nd["mesh"]]["primitives"][0]["material"]]
        ti = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        src = g["textures"][ti]["source"]
        assert src >= len(bimgs), f"{nd['name']}'s texture points at the body's image"
    sc = trimesh.load(str(out), force="scene")
    assert len(sc.geometry) == 1 + n_props, f"trimesh sees {len(sc.geometry)} meshes"
    for name, geom in sc.geometry.items():
        mat = getattr(geom.visual, "material", None)
        assert mat is not None and getattr(mat, "baseColorTexture", None) is not None, f"{name}: no texture on load"
    return g


def _check_common(res, H):
    for r in res["placed"]:
        assert r["touching"], f"{r['name']} floats {r['gap']}"
        assert r["swallowed"] <= A.SWALLOW_MAX + 1e-6, f"{r['name']} swallowed {r['swallowed']}"
        assert r["above_ground"], f"{r['name']} below the ground"
        assert r["bone"], r


def main():
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        props = make_props(d)
        # ---------------------------------------------------------------- biped
        body, m = make_biped(d / "biped.glb")
        H = float(np.ptp(m.vertices[:, 1]))
        pts = A.attach_points(body, "biped")
        assert not [k for k in pts["_failed"] if not k.startswith("_")], pts["_failed"]
        ht = np.array(pts["head_top"]["pos"])
        assert abs(ht[1] - m.vertices[:, 1].max()) < 0.02 and abs(ht[0]) < 0.02, ht
        for k, want in BIPED_HANDS.items():
            got = np.array(pts[k]["pos"])
            assert np.linalg.norm(got - want) < 0.07, (k, got)
        eye = pts["_info"]["eye_y"]
        assert abs(eye - BIPED_EYE_Y) < 0.06, eye
        for k, sgn in (("waist_left", 1), ("waist_right", -1)):
            p = np.array(pts[k]["pos"])
            assert sgn * p[0] > 0.1 and abs(p[0]) < 0.2 and pts[k]["normal"][0] * sgn > 0.8, (k, p)
        assert pts["face_front"]["pos"][2] > 0.1 and pts["back_upper"]["pos"][2] < -0.1
        parts = [{"glb": props["fedora"], "name": "fedora", "attach": "head_top", "kind": "hat"},
                 {"glb": props["sack"], "name": "sack", "attach": "hand_right", "kind": "held", "rel_height": 0.25},
                 {"glb": props["briefcase"], "name": "briefcase", "attach": "hand_left", "kind": "held",
                  "rel_height": 0.6},
                 {"glb": props["bomb"], "name": "bomb", "attach": "waist_left", "kind": "worn_side"},
                 {"glb": props["bomb"], "name": "bomb", "attach": "waist_right", "kind": "worn_side"},
                 {"glb": props["bedroll"], "name": "bedroll", "attach": "back_upper", "kind": "back"},
                 {"glb": props["canteen"], "name": "nothing", "attach": "flank_middle"}]
        out = d / "biped_out.glb"
        res = A.assemble(body, parts, out, "biped")
        assert [s["name"] for s in res["skipped"]] == ["nothing"], res["skipped"]
        _check_common(res, H)
        P = {r["name"]: r for r in res["placed"]}
        assert set(P) == {"fedora", "sack", "briefcase", "bomb", "bomb_2", "bedroll"}, list(P)
        hat = P["fedora"]
        assert hat["front_low_y"] > BIPED_EYE_Y, hat
        assert hat["bounds"][0][1] < ht[1] < hat["bounds"][1][1], "the hat does not hold the head's top"
        hb = hat["bounds"]
        assert 0.3 < hb[1][0] - hb[0][0] < 0.6, hb                # brim (5/3 of the opening) round a 0.3 wide head
        assert abs(hat["opening_world"] - A.HAT_FIT * hat["head_width"]) < 0.01 or "rel_height" in hat["scale_reason"]
        assert hat["rel_used"] is False, hat                       # no rel_height: sized by the head fit
        # 5.42.1: a rel_height the head fit overrules is reported, so placefit fits the size with the wide range
        r2 = A.assemble(body, [{"glb": props["fedora"], "name": "fedora", "attach": "head_top", "kind": "hat",
                                "rel_height": 0.02}], d / "biped_rel.glb", "biped")
        assert r2["placed"][0]["rel_used"] is False and "disagree" in " ".join(r2["notes"]), r2["placed"][0]
        for name, k in (("sack", "hand_right"), ("briefcase", "hand_left")):
            r = P[name]
            hand = np.array(pts[k]["pos"])
            assert np.linalg.norm(np.array(r["handle_world"]) - hand) < 0.02 * H, (name, r["handle_world"], hand)
            assert r["bounds"][0][1] >= -1e-6 and r["bounds"][1][1] <= hand[1] + 0.03 * H, r
        assert any("briefcase" in n and ("shrunk" in n or "lifted" in n) for n in res["notes"]), res["notes"]
        for name, sgn in (("bomb", 1), ("bomb_2", -1)):
            r = P[name]
            assert sgn * r["centre"][0] > sgn * pts["waist_left" if sgn > 0 else "waist_right"]["pos"][0], r
            assert r["overlap"] < 0.1 * r["depth"] + 0.004, r
        br = P["bedroll"]["bounds"]
        assert br[1][0] - br[0][0] > 2 * (br[1][2] - br[0][2]), "bedroll not across the back"
        assert P["bedroll"]["centre"][2] < 0, P["bedroll"]
        assert P["fedora"]["bone"] == "Head" and P["sack"]["bone"] == "RightHand" and P["bomb"]["bone"] == "LowerTorso"
        _check_glb(body, [props[k] for k in ("fedora", "sack", "briefcase", "bomb", "bomb", "bedroll")], out, 6)
        json.dumps(res["parts"])
        # ---------------------------------------------------------------- quadruped
        body, m = make_quad(d / "quad.glb")
        H = float(np.ptp(m.vertices[:, 1]))
        pts = A.attach_points(body, "quadruped")
        assert "hand_left" not in pts
        ht = np.array(pts["head_top"]["pos"])
        assert ht[2] > 0.4 and abs(ht[1] - 0.79) < 0.03, ht
        bt = np.array(pts["back_top"]["pos"])
        assert abs(bt[2]) < 0.08 and abs(bt[1] - 0.67) < 0.03 and pts["back_top"]["normal"][1] > 0.9, bt
        fl = np.array(pts["flank_left"]["pos"])
        assert abs(fl[0] - 0.2) < 0.03 and pts["flank_left"]["normal"][0] > 0.9, fl
        parts = [{"glb": props["bedroll"], "name": "bedroll", "attach": "back_top", "kind": "back"},
                 {"glb": props["canteen"], "name": "canteen", "attach": "flank_left", "kind": "worn_side",
                  "rel_height": 0.2},
                 {"glb": props["tophat"], "name": "top hat", "attach": "head_top", "kind": "hat"}]
        out = d / "quad_out.glb"
        res = A.assemble(body, parts, out, "quadruped")
        assert not res["skipped"], res["skipped"]
        _check_common(res, H)
        P = {r["name"]: r for r in res["placed"]}
        br = P["bedroll"]["bounds"]
        assert br[1][0] - br[0][0] > 2 * (br[1][2] - br[0][2]) and br[0][1] > 0.6, br
        cb = P["canteen"]["bounds"]
        assert cb[0][0] > 0.15 and cb[1][2] - cb[0][2] > 1.5 * (cb[1][0] - cb[0][0]), cb   # flat face outward (+X)
        assert P["top hat"]["bounds"][0][1] > P["top hat"]["eye_y"], P["top hat"]
        assert P["bedroll"]["bone"] == "Spine" and P["top hat"]["bone"] == "Head"
        g = _check_glb(body, [props["bedroll"], props["canteen"], props["tophat"]], out, 3)
        assert [nd["name"] for nd in g["nodes"] if "mesh" in nd] == ["Body", "bedroll", "canteen", "top_hat"]
    print(f"attach ok ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
