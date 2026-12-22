"""Blender (bpy 4.2) step for build_vehicle: a generated car body -> a Roblox-ready vehicle with separate wheels.

    rig_blender.py vehicle <body.glb> <out_dir> <base> [options json]

The 3D models make one fused mesh, wheels included. This step
  1. lines the body up (Blender frame: up +Z, front -Y = glTF +Z, width X) and scales it to `length` units
     (1 unit = 1 stud with Studio's 3D Importer in studs);
  2. finds the axles from the side profile of the body's outer side panels: either the wheels' ground contacts
     (a body generated with wheels) or the raised wheel arches (a body generated without them); options override;
  3. cuts a clean wheel arch for each wheel (boolean difference with a cylinder; it also removes fused wheels), the new
     faces taking the darkest colour of the body's own texture;
  4. adds four procedural wheels (tyre, rim with spokes, hub; a small colour atlas), each its own object with its
     origin at the hub and its axle along X: Wheel_FL, Wheel_FR, Wheel_RL, Wheel_RR (left = the car's left = +X);
  5. puts the wheels' bottoms on the ground (z = 0) and the car centred, and writes <base>_CarSetup.lua, a Roblox
     Script that turns the imported Model into a drivable car (suspension, steering, drive) and a JSON report.
"""
from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

WHEELS = ("FL", "FR", "RL", "RR")


def _hex(c: str, default=(0.8, 0.8, 0.8)):
    try:
        c = c.lstrip("#")
        return tuple(int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except (ValueError, AttributeError, IndexError):
        return default


def _verts_world(o) -> np.ndarray:
    m = np.array(o.matrix_world)
    co = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    return co @ m[:3, :3].T + m[:3, 3]


def _surface_points(o, v: np.ndarray, per_side: int = 4) -> np.ndarray:
    """Points spread over every triangle (a barycentric grid), so a decimated mesh's big triangles still give the
    side profile a bottom in every bin."""
    o.data.calc_loop_triangles()
    n = len(o.data.loop_triangles)
    tri = np.empty(n * 3, dtype=np.int64)
    o.data.loop_triangles.foreach_get("vertices", tri)
    t = v[tri.reshape(-1, 3)]
    ws = [(i / per_side, j / per_side) for i in range(per_side + 1) for j in range(per_side + 1 - i)]
    pts = [t[:, 0] * (1 - a - b) + t[:, 1] * a + t[:, 2] * b for a, b in ws]
    return np.concatenate(pts)


def _join_body(meshes, armatures, strip_rig) -> "bpy.types.Object":
    notes = []
    if armatures:
        strip_rig()
        notes.append("the skeleton was removed (a vehicle's wheels turn on Roblox constraints, not bones)")
    for o in meshes:
        if o.parent is not None:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
    for e in [o for o in bpy.context.scene.objects if o.type == "EMPTY"]:
        bpy.data.objects.remove(e, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    body = bpy.context.view_layer.objects.active
    body.name = "Body"
    body.data.name = "Body"
    return body, notes


def _weld(o, dist: float) -> None:
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    bm.to_mesh(o.data)
    bm.free()


def _side_profile(v: np.ndarray, L: float, W: float, nb: int = 240):
    """Bottom height per length bin (y) of the outer side panels (the outer 12 % of the width on each side),
    from vertices plus edge midpoints. NaN where a bin is empty."""
    x0 = 0.5 * (v[:, 0].max() + v[:, 0].min())
    outer = np.abs(v[:, 0] - x0) > 0.38 * W          # the outer side panels (and the wheels)
    pts = v[outer] if outer.sum() > 50 else v
    y0 = v[:, 1].min()
    idx = np.clip(((pts[:, 1] - y0) / L * nb).astype(int), 0, nb - 1)
    prof = np.full(nb, np.nan)
    for i in range(nb):
        z = pts[idx == i, 2]
        if len(z):
            prof[i] = z.min()
    # fill small gaps
    ok = ~np.isnan(prof)
    if ok.sum() >= 2:
        prof = np.interp(np.arange(nb), np.nonzero(ok)[0], prof[ok])
    ys = y0 + (np.arange(nb) + 0.5) / nb * L
    return ys, prof


def _close(mask: np.ndarray, gap: int) -> np.ndarray:
    """Join runs of True separated by at most `gap` False bins (sparse vertices leave holes in the profile)."""
    m = mask.copy()
    idx = np.nonzero(mask)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= gap + 1:
            m[a:b] = True
    return m


def _runs(mask: np.ndarray):
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def _find_axles(v: np.ndarray, L: float, W: float, H: float):
    """[(front y, radius, centre z, how), (rear ...)] or None. Front is -Y."""
    ys, prof = _side_profile(v, L, W)
    nb = len(ys)
    zmin = float(prof.min())
    mid = nb // 2
    # A: wheels in the model: the ground contacts, one cluster in each half, a raised sill between them
    gap = max(2, nb // 40)
    contact = _close(prof < zmin + 0.035 * H, gap)
    found = []
    for lo, hi in ((0, mid), (mid, nb)):
        runs = [r for r in _runs(contact[lo:hi]) if r[1] - r[0] >= 1]
        if not runs:
            break
        r = max(runs, key=lambda r: r[1] - r[0])
        found.append((lo + r[0], lo + r[1]))
    if len(found) == 2:
        between = prof[found[0][1] + 1: found[1][0]]
        sill = float(np.median(between)) if len(between) else zmin
        narrow = all((b - a + 1) / nb < 0.35 for a, b in found)
        if sill > zmin + 0.06 * H and narrow:
            axles = []
            for a, b in found:
                ci = 0.5 * (a + b)
                yc = float(np.interp(ci, np.arange(nb), ys))
                # circle fit on the wheel's lower outline: e = z - zmin at distance d from the centre gives
                # r = (d^2 + e^2) / (2 e)
                rs = []
                for i in range(nb):
                    d = abs(ys[i] - yc)
                    e = prof[i] - zmin
                    if 0.02 * H < e < (sill - zmin) * 0.95 and d < 0.25 * L:
                        rs.append((d * d + e * e) / (2 * e))
                r = float(np.median(rs)) if rs else 0.25 * (sill - zmin + 0.1 * H)
                r = float(np.clip(r, 0.05 * L, 0.2 * L))
                axles.append((yc, r, zmin + r, "wheels in the model"))
            return axles
    # B: no wheels: the arches are raised notches in the sill's bottom line
    base = np.percentile(prof, 25)
    raised = _close(prof > base + 0.05 * H, gap)
    axles = []
    for lo, hi in ((0, mid), (mid, nb)):
        runs = [r for r in _runs(raised[lo:hi]) if (r[1] - r[0] + 1) / nb > 0.06]
        # an arch has body on both sides of it (not the raised nose or tail end)
        runs = [r for r in runs if lo + r[0] > 2 and lo + r[1] < nb - 3]
        if not runs:
            return None
        a, b = max(runs, key=lambda r: r[1] - r[0])
        a, b = lo + a, lo + b
        yc = float(0.5 * (ys[a] + ys[b]))
        half = 0.5 * (ys[b] - ys[a])
        top = float(prof[a:b + 1].max())
        r = float(np.clip(0.88 * half, 0.05 * L, 0.2 * L))
        cz = top - 1.06 * r
        axles.append((yc, r, cz, "wheel arches"))
    return axles


def _half_width_at(v: np.ndarray, y: float, r: float) -> float:
    band = np.abs(v[:, 1] - y) < max(r, 1e-6)
    pts = v[band] if band.sum() > 10 else v
    return float(np.abs(pts[:, 0]).max())


def _darkest_uv(body):
    """UV of the darkest texel of the body's base-colour image (for faces the boolean adds), or None."""
    for slot in body.material_slots:
        m = slot.material
        if not m or not m.use_nodes:
            continue
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and n.image.size[0] > 0:
                img = n.image
                w, h = img.size
                px = np.empty(w * h * 4, dtype=np.float32)
                img.pixels.foreach_get(px)
                px = px.reshape(h, w, 4)[..., :3]
                lum = px @ np.array([0.299, 0.587, 0.114])
                # a dark spot inside a dark area: blur by block mean
                k = max(2, w // 64)
                hh, ww = (h // k) * k, (w // k) * k
                blk = lum[:hh, :ww].reshape(hh // k, k, ww // k, k).mean(axis=(1, 3))
                iy, ix = np.unravel_index(np.argmin(blk), blk.shape)
                return ((ix + 0.5) * k / w, (iy + 0.5) * k / h)   # Blender image rows run bottom-up, as UVs do
    return None


def _cut_arch(body, centre: Vector, r: float, w: float, dark_uv) -> bool:
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=r, depth=w, location=centre,
                                        rotation=(0.0, math.pi / 2, 0.0))
    cutter = bpy.context.active_object
    # 5.63.0: success was "the modifier applied without an exception", and a boolean on an open game mesh applies
    # with an unchanged or an empty result, so "only N of 4 arches could be cut" was never shown. The polygon count
    # is compared, and an emptied body is put back from a copy of its mesh
    n0 = len(body.data.polygons)
    keep = body.data.copy()
    mod = body.modifiers.new("arch", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter
    bpy.context.view_layer.objects.active = body
    try:
        bpy.ops.object.modifier_apply(modifier=mod.name)
        ok = True
    except RuntimeError:
        body.modifiers.remove(mod)
        ok = False
    bpy.data.objects.remove(cutter, do_unlink=True)
    n1 = len(body.data.polygons)
    if ok and n1 == 0:
        gone, name = body.data, body.data.name
        body.data = keep
        bpy.data.meshes.remove(gone)
        keep.name = name
        return False
    bpy.data.meshes.remove(keep)
    if ok and n1 == n0:
        return False                                  # applied, and cut nothing
    if ok and dark_uv is not None and body.data.uv_layers.active:
        # faces from the cutter carry no useful UVs: paint them with the body's darkest colour. 5.63.0: the flat end
        # faces of the cut too (only the round wall was painted, and the arch's ends showed patches of the body)
        uv = body.data.uv_layers.active.data
        c = Vector(centre)
        for p in body.data.polygons:
            pc = p.center
            dyz = math.hypot(pc.y - c.y, pc.z - c.z)
            dx = abs(pc.x - c.x)
            wall = abs(dyz - r) < r * 0.03 and dx < w * 0.5 + 1e-4
            end = dyz < r * 1.03 and abs(dx - w * 0.5) < max(1e-4, w * 0.01)
            if wall or end:
                for li in p.loop_indices:
                    uv[li].uv = dark_uv
    return ok


def _atlas(name: str, colours: list) -> "bpy.types.Image":
    """A tiny colour atlas: one 8x8 cell per colour in a row."""
    n = len(colours)
    img = bpy.data.images.new(name, 8 * n, 8, alpha=False)
    px = np.zeros((8, 8 * n, 4), dtype=np.float32)
    for i, c in enumerate(colours):
        px[:, i * 8:(i + 1) * 8, :3] = c
        px[:, i * 8:(i + 1) * 8, 3] = 1.0
    img.pixels.foreach_set(px.reshape(-1))
    img.pack()
    return img


def _wheel_mesh(r: float, w: float, spokes: int, colours: list) -> "bpy.types.Mesh":
    """One wheel, axle along X, outer face at +X: tyre (rounded), rim face, spokes and hub; UVs point at the colour
    atlas cells (0 tyre, 1 sidewall, 2 rim, 3 hub)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    n_cells = len(colours)

    def cell_uv(i):
        return ((i + 0.5) / n_cells, 0.5)

    def add(geom_faces, cell):
        for f in geom_faces:
            for loop in f.loops:
                loop[uv_layer].uv = cell_uv(cell)

    def cylinder(radius, depth, x, verts=40, cell=0, cap_cell=None):
        res = bmesh.ops.create_cone(bm, cap_ends=True, segments=verts, radius1=radius, radius2=radius, depth=depth,
                                    matrix=Matrix.Translation((x, 0, 0)) @ Matrix.Rotation(math.pi / 2, 4, "Y"))
        faces = {f for v in res["verts"] for f in v.link_faces}
        caps = [f for f in faces if len(f.verts) > 4]
        sides = [f for f in faces if len(f.verts) <= 4]
        add(sides, cell)
        add(caps, cap_cell if cap_cell is not None else cell)
        return res

    # tyre: tread and dark sidewalls, slightly rounded by a second, narrower ring
    cylinder(r, w * 0.82, 0.0, cell=0, cap_cell=1)
    cylinder(r * 0.94, w, 0.0, cell=1, cap_cell=1)
    # rim face and hub on the outer side
    cylinder(r * 0.62, w * 0.06, w * 0.5 + w * 0.02, cell=2)
    cylinder(r * 0.16, w * 0.12, w * 0.5 + w * 0.07, verts=20, cell=3)
    # spokes
    for k in range(max(0, int(spokes))):
        a = 2 * math.pi * k / max(1, spokes)
        res = bmesh.ops.create_cube(bm, size=1.0)
        m = (Matrix.Translation((w * 0.5 + w * 0.06, math.cos(a) * r * 0.36, math.sin(a) * r * 0.36))
             @ Matrix.Rotation(a, 4, "X") @ Matrix.Diagonal((w * 0.06, r * 0.42, r * 0.1, 1.0)))
        bmesh.ops.transform(bm, matrix=m, verts=res["verts"])
        add({f for v in res["verts"] for f in v.link_faces}, 2)
    me = bpy.data.meshes.new("Wheel")
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = False
    return me


def _wheel_material(colours: list) -> "bpy.types.Material":
    mat = bpy.data.materials.new("Wheel")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = _atlas("wheel_colours", colours)
    tex.interpolation = "Closest"
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.75
    return mat


def build_vehicle(opts: dict, helpers: dict) -> dict:
    meshes, armatures, strip_rig = helpers["meshes"](), helpers["armatures"](), helpers["strip_rig"]
    if not meshes:
        raise SystemExit("the file has no mesh to build a vehicle from")
    body, notes = _join_body(meshes, armatures, strip_rig)
    v = _verts_world(body)
    ext = v.max(0) - v.min(0)
    # length along Y (Blender; glTF Z). A model lying with its length across X is turned a quarter
    if ext[0] > ext[1] * 1.15:
        body.rotation_euler = (0, 0, math.pi / 2)
        bpy.ops.object.transform_apply(rotation=True)
        notes.append("the model was longer across than front to back, so it was turned a quarter turn; if the front "
                     "ends up at the back, pass flip=true")
        v = _verts_world(body)
        ext = v.max(0) - v.min(0)
    if opts.get("flip"):
        body.rotation_euler = (0, 0, math.pi)
        bpy.ops.object.transform_apply(rotation=True)
        v = _verts_world(body)
    # scale to the asked length and centre on the origin (ground fixed later)
    length = float(opts.get("length") or 16.0)
    s = length / float(ext[1])
    body.scale = (s, s, s)
    bpy.ops.object.transform_apply(scale=True)
    v = _verts_world(body)
    centre = 0.5 * (v.max(0) + v.min(0))
    body.location = (-centre[0], -centre[1], -v[:, 2].min())
    bpy.ops.object.transform_apply(location=True)
    v = _verts_world(body)
    W, L, H = (v.max(0) - v.min(0)).tolist()          # X = width, Y = length, Z = height
    _weld(body, 1e-4 * L)
    v = _verts_world(body)

    axles = _find_axles(_surface_points(body, v), L, W, H)
    how = "found from " + axles[0][3] if axles else None
    if not axles:
        r = min(0.12 * L, 0.32 * H)
        axles = [(-0.32 * L, r, r * 0.95, "guessed"), (0.32 * L, r, r * 0.95, "guessed")]
        how = "guessed (no wheels or wheel arches found in the side profile)"
    # options: fractions of the length from the front (0) to the back (1), radius as a fraction of the length
    y_front = v[:, 1].min()
    for i, key in enumerate(("front_axle", "rear_axle")):
        if opts.get(key) is not None:
            yc, r, cz, h = axles[i]
            axles[i] = (y_front + float(opts[key]) * L, r, cz, "given")
    if opts.get("wheel_radius"):
        r_new = float(opts["wheel_radius"]) * L
        axles = [(yc, r_new, cz - r + r_new, h) for yc, r, cz, h in axles]
    wf = float(opts.get("wheel_width") or 0.0)
    wheels = {}
    for (yc, r, cz, _), (name_l, name_r) in zip(axles, (("FL", "FR"), ("RL", "RR"))):
        w = wf * L if wf else 0.55 * r
        hw = _half_width_at(v, yc, r)
        x = max(hw - 0.42 * w, 0.25 * W)
        wheels[name_l] = (Vector((x, yc, cz)), r, w)        # car's left = +X (front is -Y)
        wheels[name_r] = (Vector((-x, yc, cz)), r, w)
    if opts.get("symmetrize") in ("left", "right"):
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        # "left": keep the car's left half (+X) and mirror it onto the right
        bpy.ops.mesh.symmetrize(direction="POSITIVE_X" if opts["symmetrize"] == "left" else "NEGATIVE_X")
        bpy.ops.object.mode_set(mode="OBJECT")
        notes.append(f"the body was made symmetric from its {opts['symmetrize']} half (lettering on the other side "
                     "comes out mirrored)")
    cut = 0
    if opts.get("cut_arches", True):
        dark = _darkest_uv(body)
        for key, (c, r, w) in wheels.items():
            if _cut_arch(body, c, r * 1.1, w * 1.7 + 0.04 * W, dark):
                cut += 1
        if cut < 4:
            notes.append(f"only {cut} of 4 wheel arches could be cut (the body's surface isn't closed there)")
    # wheels
    colours = [_hex(opts.get("tyre_color") or "#1e1e1e"), _hex(opts.get("tyre_color") or "#1e1e1e", (0.1, 0.1, 0.1)),
               _hex(opts.get("rim_color") or "#c8c8c8"), _hex(opts.get("hub_color") or "#808080")]
    colours[1] = tuple(min(1.0, c * 1.35 + 0.03) for c in colours[0])          # sidewall a shade lighter
    mat = _wheel_material(colours)
    for key, (c, r, w) in wheels.items():
        me = _wheel_mesh(r, w, int(opts.get("spokes", 5)), colours)
        me.materials.append(mat)
        o = bpy.data.objects.new(f"Wheel_{key}", me)
        bpy.context.scene.collection.objects.link(o)
        o.location = c
        if c.x < 0:                                   # right side: outer face to -X
            o.rotation_euler = (0, 0, math.pi)
        me.name = f"Wheel_{key}"
    # ground: wheel bottoms at z = 0
    low = min(c.z - r for c, r, w in wheels.values())
    for o in [body] + [bpy.data.objects[f"Wheel_{k}"] for k in WHEELS]:
        o.location.z -= low
    bpy.context.view_layer.update()
    # the body's origin at its own centre (Roblox uses it as the part's pivot)
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    info = {"length": round(L, 3), "width": round(W, 3), "height": round(H, 3), "axles": how,
            "wheels": {k: {"centre": [round(x, 3) for x in bpy.data.objects[f"Wheel_{k}"].location],
                           "radius": round(r, 3), "width": round(w, 3)} for k, (c, r, w) in wheels.items()},
            "arches_cut": cut, "front": "-Y in Blender = +Z in the GLB"}
    wb = abs(wheels["FL"][0].y - wheels["RL"][0].y)
    notes.insert(0, f"vehicle: {L:.1f} x {W:.1f} x {H:.1f} units long/wide/high (1 unit = 1 stud when imported in "
                    f"studs), wheels {how}: radius {wheels['FL'][1]:.2f}, wheelbase {wb:.1f}, track "
                    f"{2 * wheels['FL'][0].x:.1f}; {cut} arches cut")
    return {"notes": notes, "vehicle": info}


CAR_SETUP_LUA = r'''-- CarSetup: made by Media_Gen build_vehicle. Put this Script inside the imported car Model (the Model that holds
-- Body, Wheel_FL, Wheel_FR, Wheel_RL and Wheel_RR) and press Play. It builds the suspension, steering and drive with
-- Roblox constraints, adds a VehicleSeat if the Model has none, and drives the car from the seat.
-- Tune it with the Model's attributes (they appear in the Properties window after the first run, or add them):
--   MaxSpeed (studs/s), Torque (0 = from the car's mass), SteerAngle (degrees), Drive ("AWD", "RWD", "FWD"),
--   SuspensionTravel (studs), SpringStiffness (0 = from the mass), Friction, InvertDrive / InvertSteer (true if the
--   car drives backwards or steers the wrong way).
-- First version: check it in Studio and tune; nothing here is anchored after setup.

local RunService = game:GetService("RunService")
local Players = game:GetService("Players")

local model = script.Parent
local DEFAULTS = {MaxSpeed = 70, Torque = 0, SteerAngle = 30, Drive = "AWD", SuspensionTravel = 0, SpringStiffness = 0,
	Friction = 1.6, InvertDrive = false, InvertSteer = false}
local function cfg(name)
	local v = model:GetAttribute(name)
	if v == nil then
		model:SetAttribute(name, DEFAULTS[name])
		v = DEFAULTS[name]
	end
	return v
end

local body = model:FindFirstChild("Body", true)
assert(body and body:IsA("BasePart"), "CarSetup: no Body part in " .. model:GetFullName())
local meshes = {}
for _, key in ipairs({"FL", "FR", "RL", "RR"}) do
	local p = model:FindFirstChild("Wheel_" .. key, true)
	assert(p and p:IsA("BasePart"), "CarSetup: no Wheel_" .. key .. " part")
	meshes[key] = p
end

for _, p in ipairs(model:GetDescendants()) do
	if p:IsA("BasePart") then
		p.Anchored = true
	end
end

-- the car's frame from where its wheels are
local up = Vector3.yAxis
local frontMid = (meshes.FL.Position + meshes.FR.Position) / 2
local rearMid = (meshes.RL.Position + meshes.RR.Position) / 2
local fwd = frontMid - rearMid
fwd = Vector3.new(fwd.X, 0, fwd.Z).Unit
local right = fwd:Cross(up).Unit

local function frame(pos, xAxis, yAxis)
	return CFrame.fromMatrix(pos, xAxis, yAxis)
end

local function attach(part, worldCFrame, name)
	local a = Instance.new("Attachment")
	a.Name = name
	a.Parent = part
	a.WorldCFrame = worldCFrame
	return a
end

local function helperPart(name, cf, size)
	local p = Instance.new("Part")
	p.Name = name
	p.Size = size
	p.CFrame = cf
	p.Transparency = 1
	p.CanCollide = false
	p.CanQuery = false
	p.CanTouch = false
	p.Anchored = true
	p.Parent = model
	return p
end

-- seat
local seat = model:FindFirstChildWhichIsA("VehicleSeat", true)
if not seat then
	seat = Instance.new("VehicleSeat")
	seat.Name = "DriveSeat"
	seat.Size = Vector3.new(2, 1, 2)
	local c = body.Position
	seat.CFrame = CFrame.lookAt(c + up * (body.Size.Y * 0.15) - fwd * (body.Size.Z * 0.05), c + up * (body.Size.Y * 0.15) + fwd * 10)
	seat.Transparency = 1
	seat.Anchored = true
	seat.Parent = model
end
seat.MaxSpeed = cfg("MaxSpeed")
local weld = Instance.new("WeldConstraint")
weld.Part0 = body
weld.Part1 = seat
weld.Parent = seat

body.CustomPhysicalProperties = PhysicalProperties.new(0.7, 0.3, 0.5)
model.PrimaryPart = body

local wheelRadius = {}
local motors, servos = {}, {}
local totalMass = body.Mass + seat.Mass
local springs = {}

for key, mesh in pairs(meshes) do
	local centre = mesh.Position
	local dims = {mesh.Size.X, mesh.Size.Y, mesh.Size.Z}
	table.sort(dims)
	local radius = dims[3] / 2
	local width = dims[1]
	wheelRadius[key] = radius
	mesh.CanCollide = false
	mesh.Massless = true
	mesh.Anchored = true
	-- the physical wheel: a cylinder (its axis is the part's X axis) under the visual wheel mesh
	local wheel = Instance.new("Part")
	wheel.Name = "Physics_" .. key
	wheel.Shape = Enum.PartType.Cylinder
	wheel.Size = Vector3.new(width, radius * 2, radius * 2)
	wheel.CFrame = frame(centre, right, up)
	wheel.Transparency = 1
	wheel.CustomPhysicalProperties = PhysicalProperties.new(1.5, cfg("Friction"), 0.1, 100, 1)
	wheel.Anchored = true
	wheel.Parent = model
	local w2 = Instance.new("WeldConstraint")
	w2.Part0 = wheel
	w2.Part1 = mesh
	w2.Parent = wheel
	local nc = Instance.new("NoCollisionConstraint")   -- the body's collision box can reach into the arch
	nc.Part0 = body
	nc.Part1 = wheel
	nc.Parent = wheel
	totalMass += wheel.Mass

	-- strut: slides up and down on the body (suspension)
	local strut = helperPart("Strut_" .. key, frame(centre, right, up), Vector3.new(0.4, 0.4, 0.4))
	local slideBody = attach(body, frame(centre, up, fwd), "Slide_" .. key)
	local slideStrut = attach(strut, frame(centre, up, fwd), "Slide")
	local slide = Instance.new("PrismaticConstraint")
	slide.Attachment0 = slideBody
	slide.Attachment1 = slideStrut
	slide.LimitsEnabled = true
	slide.Parent = strut
	local spring = Instance.new("SpringConstraint")
	local top = attach(body, frame(centre + up * radius * 2, up, fwd), "SpringTop_" .. key)
	spring.Attachment0 = top
	spring.Attachment1 = slideStrut
	spring.FreeLength = radius * 2
	spring.Parent = strut
	springs[key] = {slide = slide, spring = spring}

	-- knuckle: turns for steering (front) or is fixed to the strut (rear)
	local knuckle = strut
	if key == "FL" or key == "FR" then
		knuckle = helperPart("Knuckle_" .. key, frame(centre, right, up), Vector3.new(0.4, 0.4, 0.4))
		local a0 = attach(strut, frame(centre, up, fwd), "Steer")
		local a1 = attach(knuckle, frame(centre, up, fwd), "Steer")
		local steer = Instance.new("HingeConstraint")
		steer.Attachment0 = a0
		steer.Attachment1 = a1
		steer.ActuatorType = Enum.ActuatorType.Servo
		steer.AngularSpeed = 4
		steer.LimitsEnabled = true
		steer.UpperAngle = 45
		steer.LowerAngle = -45
		steer.Parent = knuckle
		servos[key] = steer
	end

	-- axle: the wheel spins on the knuckle; motor on driven wheels
	local ax0 = attach(knuckle, frame(centre, right, up), "Axle")
	local ax1 = attach(wheel, frame(centre, right, up), "Axle")
	local axle = Instance.new("HingeConstraint")
	axle.Attachment0 = ax0
	axle.Attachment1 = ax1
	axle.ActuatorType = Enum.ActuatorType.Motor
	axle.MotorMaxTorque = 0
	axle.Parent = wheel
	motors[key] = axle
end

-- suspension and torque from the car's mass
local g = workspace.Gravity
local travel = cfg("SuspensionTravel")
if travel <= 0 then
	travel = wheelRadius.FL * 0.5
end
local k = cfg("SpringStiffness")
if k <= 0 then
	k = totalMass * g / 4 / (travel * 0.5)
end
for _, s in pairs(springs) do
	s.slide.LowerLimit = -travel
	s.slide.UpperLimit = travel
	s.spring.Stiffness = k
	s.spring.Damping = 2 * math.sqrt(k * totalMass / 4) * 0.4
end
local torque = cfg("Torque")
if torque <= 0 then
	torque = totalMass * g * wheelRadius.FL * 0.6
end

local function driven(key)
	local d = string.upper(tostring(cfg("Drive")))
	if d == "FWD" then
		return key == "FL" or key == "FR"
	elseif d == "RWD" then
		return key == "RL" or key == "RR"
	end
	return true
end

for _, p in ipairs(model:GetDescendants()) do
	if p:IsA("BasePart") then
		p.Anchored = false
	end
end

seat:GetPropertyChangedSignal("Occupant"):Connect(function()
	local hum = seat.Occupant
	local player = hum and Players:GetPlayerFromCharacter(hum.Parent)
	pcall(function()
		body:SetNetworkOwner(player)
	end)
end)

RunService.Heartbeat:Connect(function()
	local throttle = seat.ThrottleFloat
	local steer = seat.SteerFloat
	local maxSpeed = cfg("MaxSpeed")
	local speed = body.AssemblyLinearVelocity:Dot(fwd)
	for key, m in pairs(motors) do
		local r = wheelRadius[key]
		if throttle ~= 0 and driven(key) then
			-- the wheels roll forward when they spin about -right
			m.AngularVelocity = -throttle * maxSpeed / r * (cfg("InvertDrive") and -1 or 1)
			m.MotorMaxTorque = torque
		elseif throttle == 0 then
			m.AngularVelocity = 0
			m.MotorMaxTorque = torque * 0.05          -- rolling resistance
		else
			m.MotorMaxTorque = 0
		end
		if throttle ~= 0 and speed * throttle < -2 then
			m.AngularVelocity = 0                     -- braking: pressing against the motion
			m.MotorMaxTorque = torque * 1.5
		end
	end
	local angle = cfg("SteerAngle") * (1 - math.clamp(math.abs(speed) / (maxSpeed * 2), 0, 0.5))
	for _, s in pairs(servos) do
		s.ServoMaxTorque = torque * 4
		s.TargetAngle = -steer * angle * (cfg("InvertSteer") and -1 or 1)   -- positive angles turn left (about up)
	end
end)
'''
