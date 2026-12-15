"""Blender (bpy 4.2) steps for the rig service: game-ready clean-up of a rigged model and format conversion.

    python rig_blender.py finish  <in.glb|fbx> <out_dir> <base_name> [options json]
    python rig_blender.py convert <in.glb|fbx|obj|stl> <out_dir> <base_name> [options json]
    python rig_blender.py animate <puppet folder> <out_dir> <base_name> [options json]
    python rig_blender.py vehicle <body.glb|fbx|obj> <out_dir> <base_name> [options json]   (see rig_vehicle.py)
    python rig_blender.py inspect <in>                                   (prints a JSON report)

finish:  every skinned mesh gets at most 4 bone influences per vertex (Roblox's limit), weights normalised,
         rotation and scale applied (bones frozen at scale 1, rotation 0), the root at the origin, then
         <base>_rigged.glb and <base>_rigged.fbx are written plus <base>_rig.json (bones, meshes, triangles, influences).
         options["skeleton"] == "r15": the UniRig skeleton is read as a humanoid and replaced by Roblox's standard R15
         skeleton (to_r15), with surface-following weights and, with options["split"] (default), the 15 <Part>_Geo
         body-part meshes; a skeleton that isn't a humanoid stops with the reason.
convert: writes <base>.<fmt> for each fmt in options["formats"] (fbx, glb, obj, stl); options["strip_rig"] removes an
         existing skeleton, weights and animations first; options["remesh"] == "quad" rebuilds the model as an all-quad
         mesh (QuadriFlow, about options["target_faces"] quads) with new UVs and the original's colour and normal
         maps baked onto it (options["bake_size"] px), see quad_remesh.
animate: <in> is a folder from the puppet service: mesh.obj (+ material.mtl and its texture), rig.txt (RigNet text:
         joints / root / skin / hier, in the OBJ's coordinates and vertex order) and motion.npz (D: per frame and
         joint the 4x4 skinning matrix, v' = sum_j w_j D_j v, in the same coordinates; names; fps). Builds the mesh
         straight from the OBJ's arrays (its vertex order is what the weights refer to), an armature with a bone per
         joint, at most 4 influences per vertex, keys every bone so the armature reproduces D exactly, checks that
         against the skinning formula, and writes <base>_animated.glb / .fbx.
Each run is its own process, so Blender's state never leaks between jobs."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bpy

MAX_INFLUENCES = 4
_BAKE_DIRS: list = []          # baked maps' scratch folders, removed when the run ends


def reset() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def load(path: str) -> None:
    ext = Path(path).suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path, automatic_bone_orientation=True)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=path)
    else:
        raise SystemExit(f"unsupported input format {ext}")
    drop_bone_shapes()


def drop_bone_shapes() -> None:
    """The glTF importer adds an Icosphere as the display shape of every bone; it isn't part of the model and
    would be exported as a stray mesh."""
    shapes = set()
    for a in [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]:
        for pb in a.pose.bones:
            if pb.custom_shape is not None:
                shapes.add(pb.custom_shape)
                pb.custom_shape = None
    for o in shapes:
        if not any(m.type == "ARMATURE" for m in getattr(o, "modifiers", [])):
            bpy.data.objects.remove(o, do_unlink=True)


def meshes():
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def armatures():
    return [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]


def triangles(obj) -> int:
    obj.data.calc_loop_triangles()
    return len(obj.data.loop_triangles)


def max_influences(obj) -> int:
    best = 0
    names = {g.index for g in obj.vertex_groups}
    for v in obj.data.vertices:
        n = sum(1 for g in v.groups if g.group in names and g.weight > 1e-4)
        best = max(best, n)
    return best


def skinned(obj) -> bool:
    return any(m.type == "ARMATURE" and m.object for m in obj.modifiers) and len(obj.vertex_groups) > 0


def report() -> dict:
    ms = meshes()
    arms = armatures()
    out = {
        "meshes": [{"name": o.name, "triangles": triangles(o), "vertices": len(o.data.vertices),
                    "skinned": skinned(o), "max_influences": max_influences(o) if skinned(o) else 0,
                    "materials": len(o.data.materials)} for o in ms],
        "armatures": [{"name": a.name, "bones": len(a.data.bones),
                       "root_bones": [b.name for b in a.data.bones if b.parent is None][:8],
                       "location": [round(x, 4) for x in a.location], "scale": [round(x, 4) for x in a.scale],
                       "rotation": [round(x, 4) for x in a.rotation_euler]} for a in arms],
        "animations": len(bpy.data.actions),
    }
    out["triangles"] = sum(m["triangles"] for m in out["meshes"])
    out["bones"] = sum(a["bones"] for a in out["armatures"])
    return out


def select_only(objs) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    if objs:
        bpy.context.view_layer.objects.active = objs[0]


def strip_rig() -> list[str]:
    """Remove an existing skeleton, its weights and animations (the mesh goes back to its rest pose), so UniRig rigs a
    plain mesh."""
    notes = []
    arms = armatures()
    if arms:
        notes.append(f"the model already had a skeleton ({sum(len(a.data.bones) for a in arms)} bones); it was replaced")
    for o in meshes():
        for m in [m for m in o.modifiers if m.type == "ARMATURE"]:
            o.modifiers.remove(m)
        o.vertex_groups.clear()
        if o.parent is not None and o.parent.type == "ARMATURE":
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
    for a in arms:
        bpy.data.objects.remove(a, do_unlink=True)
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)
    for o in bpy.context.scene.objects:
        if o.animation_data:
            o.animation_data_clear()
    return notes


def skeleton_fit() -> float:
    """Share of bone joints that sit inside the model's bounding box (grown by 10%). A skeleton that doesn't fit the
    model (a bad prediction) scores low."""
    from mathutils import Vector
    pts = [o.matrix_world @ Vector(c) for o in meshes() for c in o.bound_box]
    arms = armatures()
    if not pts or not arms:
        return 1.0
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    pad = [(hi[i] - lo[i]) * 0.1 + 1e-6 for i in range(3)]
    joints = [a.matrix_world @ b.head_local for a in arms for b in a.data.bones] + \
             [a.matrix_world @ b.tail_local for a in arms for b in a.data.bones]
    inside = sum(1 for j in joints if all(lo[i] - pad[i] <= j[i] <= hi[i] + pad[i] for i in range(3)))
    return inside / max(1, len(joints))


def finish_rig(keep_animations: bool = False) -> list[str]:
    notes = []
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    if not keep_animations:
        for a in list(bpy.data.actions):
            bpy.data.actions.remove(a)
        for o in bpy.context.scene.objects:
            if o.animation_data:
                o.animation_data_clear()
    for o in meshes():
        if not skinned(o):
            continue
        before = max_influences(o)
        select_only([o])
        bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=MAX_INFLUENCES)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
        bpy.ops.object.vertex_group_clean(group_select_mode="ALL", limit=0.001, keep_single=True)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
        if before > MAX_INFLUENCES:
            notes.append(f"{o.name}: up to {before} bones moved each vertex; limited to {MAX_INFLUENCES} and re-normalised")
    # freeze transforms: bones at scale 1 and rotation 0 (Roblox), the whole rig standing at the origin. glTF files
    # often hang everything under an empty node (a unit scale such as 0.01): lift the rig out of it and drop it
    for o in armatures() + meshes():
        if o.parent is not None and o.parent.type == "EMPTY":
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
    for e in [o for o in bpy.context.scene.objects if o.type == "EMPTY" and not o.children]:
        bpy.data.objects.remove(e, do_unlink=True)
    objs = armatures() + meshes()
    for o in objs:
        o.hide_set(False)
        o.hide_viewport = False
    roots = [o for o in objs if o.parent is None]
    for r in roots:
        r.location = (0.0, 0.0, r.location[2]) if r.type == "ARMATURE" else r.location
    select_only(objs)
    try:
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    except RuntimeError as exc:
        notes.append(f"could not apply rotation and scale: {str(exc)[:120]}")
    for a in armatures():
        a.location = (0.0, 0.0, 0.0)
    return notes


def _clear_parents() -> None:
    for o in meshes():
        if o.parent is not None:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
    for e in [o for o in bpy.context.scene.objects if o.type == "EMPTY"]:
        bpy.data.objects.remove(e, do_unlink=True)


def _bake_target(lo, size: int, name: str, non_color: bool):
    img = bpy.data.images.new(name, size, size, alpha=False, float_buffer=False)
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    mat = lo.data.materials[0]
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    for n in mat.node_tree.nodes:
        n.select = False
    node.select = True
    mat.node_tree.nodes.active = node
    return img, node


def _save_pack(img) -> None:
    """A baked image saved as a PNG file and packed, so both exporters embed it (FBX skips unsaved images)."""
    import tempfile
    folder = Path(tempfile.mkdtemp(prefix="bake_"))
    _BAKE_DIRS.append(folder)
    img.filepath_raw = str(folder / f"{img.name}.png")
    img.file_format = "PNG"
    img.save()
    img.pack()


def quad_remesh(target_faces: int = 10000, bake_size: int = 1024, bake_normals: bool = True) -> list[str]:
    """Rebuild the model as a clean all-quad mesh with even edge flow (QuadriFlow), unwrap it, and bake the original's
    colours (and its surface detail as a normal map) onto it. The shape is first fused into one closed surface (voxel
    remesh), because QuadriFlow needs a manifold mesh and generated models seldom are. target_faces counts quads (the
    exported triangle count is about twice that). Skeletons and weights can't survive a remesh, so they are removed."""
    import bmesh
    from mathutils import Vector
    notes = []
    if armatures():
        strip_rig()
        notes.append("the skeleton and animations were removed: a remesh changes every vertex, so rig the remeshed "
                     "model again")
    _clear_parents()
    src = meshes()
    if not src:
        raise SystemExit("the file has no mesh to remesh")
    before = sum(triangles(o) for o in src)
    # the high-detail source (kept for the bake): one object, transforms applied
    select_only(src)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(src) > 1:
        bpy.ops.object.join()
    hi = bpy.context.view_layer.objects.active
    hi.name = "remesh_source"
    pts = [Vector(c) for c in hi.bound_box]
    diag = (Vector([max(p[i] for p in pts) for i in range(3)]) - Vector([min(p[i] for p in pts) for i in range(3)])).length
    # the new surface: a copy, welded, fused into one closed shell, then QuadriFlow
    lo = hi.copy()
    lo.data = hi.data.copy()
    lo.name = "model"
    bpy.context.scene.collection.objects.link(lo)
    lo.data.materials.clear()
    bm = bmesh.new()
    bm.from_mesh(lo.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=diag * 1e-4)
    bm.to_mesh(lo.data)
    bm.free()
    select_only([lo])
    lo.data.remesh_voxel_size = diag / 220.0
    lo.data.use_remesh_fix_poles = True
    bpy.ops.object.voxel_remesh()
    ok = False
    for seed in (0, 1, 2):
        try:
            res = bpy.ops.object.quadriflow_remesh(mode="FACES", target_faces=int(target_faces), seed=seed,
                                                   use_mesh_symmetry=False, use_preserve_sharp=False,
                                                   use_preserve_boundary=False, smooth_normals=False)
        except RuntimeError as exc:
            notes.append(f"QuadriFlow try {seed + 1} failed: {str(exc)[:120]}")
            continue
        if "FINISHED" in res and len(lo.data.polygons) > 0:
            ok = True
            break
    if not ok:
        raise SystemExit("QuadriFlow could not remesh this model (it needs one closed surface); try the model as it is")
    quads = sum(1 for p in lo.data.polygons if len(p.vertices) == 4)
    # project the new surface back onto the original so the silhouette keeps its detail
    sw = lo.modifiers.new("fit", "SHRINKWRAP")
    sw.target = hi
    sw.wrap_method = "PROJECT"
    sw.use_negative_direction = True
    sw.use_positive_direction = True
    sw.project_limit = diag * 0.02
    bpy.ops.object.modifier_apply(modifier="fit")
    for p in lo.data.polygons:
        p.use_smooth = True
    # UVs
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15192, island_margin=0.003, area_weight=0.0, correct_aspect=True,
                             scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    # material on the new mesh, then bake from the original
    mat = bpy.data.materials.new("model_baked")
    mat.use_nodes = True
    lo.data.materials.append(mat)
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.8
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = diag * 0.01
    scene.render.bake.max_ray_distance = diag * 0.04
    scene.render.bake.margin = 8
    select_only([hi, lo])
    bpy.context.view_layer.objects.active = lo
    has_tex = any(n.type == "TEX_IMAGE" and n.image for m in hi.data.materials if m and m.use_nodes
                  for n in m.node_tree.nodes)
    col, col_node = _bake_target(lo, bake_size, "model_basecolor", non_color=False)
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"})
    _save_pack(col)
    mat.node_tree.links.new(col_node.outputs["Color"], bsdf.inputs["Base Color"])
    if bake_normals:
        nrm, nrm_node = _bake_target(lo, bake_size, "model_normal", non_color=True)
        bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT")
        _save_pack(nrm)
        nm = mat.node_tree.nodes.new("ShaderNodeNormalMap")
        mat.node_tree.links.new(nrm_node.outputs["Color"], nm.inputs["Color"])
        mat.node_tree.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    mat.node_tree.nodes.active = col_node
    bpy.data.objects.remove(hi, do_unlink=True)
    after = triangles(lo)
    notes.append(f"quad remesh: {before:,} triangles -> {quads:,} quads ({after:,} triangles), new UVs, "
                 f"{bake_size} px colour{' and normal' if bake_normals else ''} maps baked from the original")
    if not has_tex:
        notes.append("the original had no texture, so the colour map holds its material colours only")
    return notes


def export(path: str) -> None:
    ext = Path(path).suffix.lower()
    if ext == ".fbx":
        bpy.ops.export_scene.fbx(
            filepath=path, use_selection=False, object_types={"ARMATURE", "MESH", "EMPTY"},
            apply_unit_scale=True, apply_scale_options="FBX_SCALE_ALL", bake_space_transform=False,
            add_leaf_bones=False, primary_bone_axis="Y", secondary_bone_axis="X", armature_nodetype="NULL",
            use_armature_deform_only=True, bake_anim=bool(bpy.data.actions), path_mode="COPY", embed_textures=True,
            mesh_smooth_type="FACE", use_mesh_modifiers=False)
    elif ext == ".glb":
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_skins=True,
                                  export_animations=bool(bpy.data.actions), export_apply=False,
                                  export_yup=True)
    elif ext == ".obj":
        bpy.ops.wm.obj_export(filepath=path, export_materials=True, path_mode="COPY", export_uv=True,
                              export_normals=True, apply_modifiers=True)
    elif ext == ".stl":
        bpy.ops.wm.stl_export(filepath=path, apply_modifiers=True, ascii_format=False)
    else:
        raise SystemExit(f"unsupported output format {ext}")


# ------------------------------------------------------------------ R15 (Roblox's humanoid skeleton)
R15_PARENT = {
    "Root": None, "HumanoidRootNode": "Root", "LowerTorso": "HumanoidRootNode", "UpperTorso": "LowerTorso",
    "Head": "UpperTorso",
    "LeftUpperArm": "UpperTorso", "LeftLowerArm": "LeftUpperArm", "LeftHand": "LeftLowerArm",
    "RightUpperArm": "UpperTorso", "RightLowerArm": "RightUpperArm", "RightHand": "RightLowerArm",
    "LeftUpperLeg": "LowerTorso", "LeftLowerLeg": "LeftUpperLeg", "LeftFoot": "LeftLowerLeg",
    "RightUpperLeg": "LowerTorso", "RightLowerLeg": "RightUpperLeg", "RightFoot": "RightLowerLeg",
}
R15_PARTS = [n for n in R15_PARENT if n not in ("Root", "HumanoidRootNode")]     # the 15 body parts


class NotHumanoid(Exception):
    pass


def humanoid_map(names: list, parent: dict, pos: dict, top_z: float = None) -> dict:
    """Read a UniRig skeleton as a humanoid. pos: joint -> (x, y, z) in Blender's frame (Z up, the model's front
    towards -Y, its left side towards +X). Finds the two legs (the lowest leaf on each side and where their paths meet),
    the spine (from there to the highest leaf near the middle), the two arms (the side branches of the spine that reach
    furthest out) and picks the knee / ankle and elbow / wrist joints along each limb by length. Returns
    {"part": joint -> R15 part, "joints": R15 bone -> (head, tail), "notes": [...]}; raises NotHumanoid."""
    import numpy as np
    P = {n: np.array(pos[n], dtype=float) for n in names}
    kids: dict = {n: [] for n in names}
    for n in names:
        if parent.get(n) is not None:
            kids[parent[n]].append(n)
    leaves = [n for n in names if not kids[n]]
    allp = np.array(list(P.values()))
    lo, hi = allp.min(0), allp.max(0)
    H = max(hi[2] - lo[2], 1e-6)
    Wd = max(hi[0] - lo[0], 1e-6)

    def path_up(n):
        out = [n]
        while parent.get(out[-1]) is not None:
            out.append(parent[out[-1]])
        return out                                   # n ... root

    def subtree(n):
        out, st = [], [n]
        while st:
            m = st.pop()
            out.append(m)
            st.extend(kids[m])
        return out

    # legs: the lowest leaf on each side of the middle
    mid = float(np.median(allp[:, 0]))
    low = [n for n in leaves if P[n][2] < lo[2] + 0.35 * H]
    left = sorted([n for n in low if P[n][0] > mid], key=lambda n: P[n][2])
    right = sorted([n for n in low if P[n][0] < mid], key=lambda n: P[n][2])
    if not left or not right:
        raise NotHumanoid("found no pair of legs (a leaf bone low on each side)")
    lt, rt = left[0], right[0]
    up_l, up_r = path_up(lt), path_up(rt)
    lca = next((n for n in up_l if n in set(up_r)), None)
    if lca is None:
        raise NotHumanoid("the two legs don't join")
    leg_chain = {"Left": list(reversed(up_l[:up_l.index(lca)])), "Right": list(reversed(up_r[:up_r.index(lca)]))}
    if min(len(c) for c in leg_chain.values()) < 2:
        raise NotHumanoid("a leg has fewer than two bones")
    cx = float(P[lca][0])
    in_legs = {j for side in leg_chain.values() for top in side[:1] for j in subtree(top)}

    # spine and head: the path from where the legs join up to the highest leaf (the top of the head, or an ear or a
    # hat on it: the head joint is the first spine joint above the arms either way)
    above = [n for n in leaves if n not in in_legs and lca in path_up(n) and n != lca]
    if not above:
        raise NotHumanoid("found nothing above the legs")
    head_leaf = max(above, key=lambda n: P[n][2])
    spine = list(reversed(path_up(head_leaf)))
    spine = spine[spine.index(lca):]                    # lca ... head leaf
    on_spine = set(spine)

    # arms: on each side, the branch off the spine (above the legs) that reaches furthest out
    best = {"Left": (0.0, None, None), "Right": (0.0, None, None)}
    for i, s in enumerate(spine[1:], start=1):
        for c in kids[s]:
            if c in on_spine:
                continue
            sub = subtree(c)
            if len(sub) < 2:
                continue
            for side, sign in (("Left", 1.0), ("Right", -1.0)):
                reach = max(sign * (P[j][0] - cx) for j in sub)
                if reach > best[side][0]:
                    best[side] = (reach, c, i)
    for side in ("Left", "Right"):
        if best[side][1] is None or best[side][0] < 0.12 * Wd:
            raise NotHumanoid(f"found no {side.lower()} arm (a branch of the spine reaching out to that side)")
    if best["Left"][1] == best["Right"][1]:
        raise NotHumanoid("found one arm only")
    notes = []

    def far_leaf(c):
        """The joint at the end of the longest path down from c (the finger tip)."""
        best_n, best_d = c, 0.0
        st = [(c, 0.0)]
        while st:
            m, d = st.pop()
            if d > best_d:
                best_n, best_d = m, d
            for k in kids[m]:
                st.append((k, d + float(np.linalg.norm(P[k] - P[m]))))
        return best_n

    def chain_to(c, tip):
        return list(reversed(path_up(tip)[:path_up(tip).index(c) + 1]))

    def pick(chain, mid_frac, end_frac):
        """(index of the middle joint, index of the end joint) along a limb chain by length."""
        s = [0.0]
        for a, b in zip(chain, chain[1:]):
            s.append(s[-1] + float(np.linalg.norm(P[b] - P[a])))
        L = s[-1] or 1.0
        n = len(chain)
        if n == 2:
            return None, 1
        if n == 3:
            return 1, 2
        mi = min(range(1, n - 1), key=lambda i: abs(s[i] - mid_frac * L))
        ei = min(range(mi + 1, n), key=lambda i: abs(s[i] - end_frac * L))
        return mi, ei

    part: dict = {}
    J: dict = {}

    def lerp(a, b, t):
        return a + (b - a) * t

    for side in ("Left", "Right"):
        c = best[side][1]
        chain = chain_to(c, far_leaf(c))
        reach = abs(P[chain[-1]][0] - cx)
        d0 = P[chain[1]] - P[chain[0]]
        if len(chain) >= 4 and abs(P[chain[0]][0] - cx) < 0.4 * reach and abs(d0[2]) < 0.6 * abs(d0[0]):
            part[chain[0]] = "UpperTorso"                  # a collarbone: short, level, starting near the middle
            chain = chain[1:]
        mi, ei = pick(chain, 0.45, 0.82)
        sh = P[chain[0]]
        wr = P[chain[ei]]
        el = P[chain[mi]] if mi is not None else lerp(sh, wr, 0.5)
        if mi is None:
            notes.append(f"the {side.lower()} arm has no elbow joint: its elbow is placed halfway")
        for k, j in enumerate(chain):
            part[j] = f"{side}UpperArm" if (mi is not None and k < mi) or (mi is None and k == 0) else \
                f"{side}LowerArm" if k < ei else f"{side}Hand"
        tip = P[chain[-1]] if ei < len(chain) - 1 else wr + (wr - el) * 0.35
        J[f"{side}UpperArm"] = (sh, el)
        J[f"{side}LowerArm"] = (el, wr)
        J[f"{side}Hand"] = (wr, tip)

        legc = leg_chain[side]
        ki, ai = pick(legc, 0.45, 0.72)
        hp, an = P[legc[0]], P[legc[ai]]
        kn = P[legc[ki]] if ki is not None else lerp(hp, an, 0.5)
        if ki is None:
            notes.append(f"the {side.lower()} leg has no knee joint: its knee is placed halfway")
        for k, j in enumerate(legc):
            part[j] = f"{side}UpperLeg" if (ki is not None and k < ki) or (ki is None and k == 0) else \
                f"{side}LowerLeg" if k < ai else f"{side}Foot"
        toe = P[legc[-1]] if ai < len(legc) - 1 else an + np.array([0.0, -0.08 * H, 0.0])
        J[f"{side}UpperLeg"] = (hp, kn)
        J[f"{side}LowerLeg"] = (kn, an)
        J[f"{side}Foot"] = (an, toe)

    # a humanoid stands on its legs: the hands are well above the feet and the shoulders above the hips (a
    # four-legged animal's front legs would pass as arms otherwise)
    feet_z = min(float(J["LeftFoot"][1][2]), float(J["RightFoot"][1][2]), float(J["LeftFoot"][0][2]),
                 float(J["RightFoot"][0][2]))
    for side in ("Left", "Right"):
        if float(J[f"{side}Hand"][0][2]) < feet_z + 0.25 * H:
            raise NotHumanoid(f"the {side.lower()} 'arm' reaches down to the ground like a leg (a four-legged animal?)")
        if float(J[f"{side}UpperArm"][0][2]) < max(float(J["LeftUpperLeg"][0][2]), float(J["RightUpperLeg"][0][2])) + 0.1 * H:
            raise NotHumanoid("the shoulders are not above the hips")

    # torso and head along the spine
    ia = max(best["Left"][2], best["Right"][2])        # where the arms join
    if ia >= len(spine) - 1:
        raise NotHumanoid("found no head above the arms")
    n_low = max(1, (ia + 1) // 2)
    lower, upper, head = spine[:n_low], spine[n_low:ia + 1], spine[ia + 1:]
    for j in lower:
        part[j] = "LowerTorso"
    for j in upper:
        part[j] = "UpperTorso"
    for j in head:
        part[j] = "Head"
    for n in names:                               # everything else (tail, cape, ears, the root below the legs):
        if n in part:                             # the part of its nearest classified ancestor; the root and the
            continue                              # joints above it belong to the lower torso
        m = parent.get(n)
        chain = [n]
        while m is not None and m not in part:
            chain.append(m)
            m = parent.get(m)
        for c in chain:
            part[c] = part[m] if m is not None else "LowerTorso"
    hips = (J["LeftUpperLeg"][0] + J["RightUpperLeg"][0]) / 2
    waist = P[upper[0]] if upper else lerp(hips, P[head[0]], 0.5)
    neck = P[head[0]]
    top = np.array([neck[0], neck[1], max(hi[2], top_z if top_z is not None else hi[2])])   # the top of the model
    J["LowerTorso"] = (hips, waist)
    J["UpperTorso"] = (waist, neck)
    J["Head"] = (neck, top if top[2] - neck[2] > 0.02 * H else neck + np.array([0, 0, 0.1 * H]))
    J["HumanoidRootNode"] = (hips, hips + np.array([0, 0, 0.05 * H]))
    J["Root"] = (hips, hips + np.array([0, 0, 0.05 * H]))
    for k, (a, b) in J.items():                   # no zero-length bones
        if float(np.linalg.norm(b - a)) < 1e-4 * H:
            J[k] = (a, a + np.array([0, 0, 0.02 * H]))
    return {"part": part, "joints": {k: (tuple(map(float, a)), tuple(map(float, b))) for k, (a, b) in J.items()},
            "notes": notes, "hips": tuple(map(float, hips))}


def to_r15(split: bool = True) -> tuple[list[str], dict]:
    """Replace the UniRig skeleton with Roblox's R15 skeleton: bones named and parented as Roblox's standard R15 rig
    (Root > HumanoidRootNode > LowerTorso > ...), every UniRig bone's weights summed into the R15 part it belongs to
    (a tail or a cape follows the torso it hangs from, ears the head), the hips moved to the origin (LowerTorso and
    Root at 0, 0, 0), and with split=True the mesh cut into the 15 body-part meshes R15 imports expect
    (<Part>_Geo, each face to the part that moves most of it; every part keeps the shared weights, so seams bend
    together)."""
    import numpy as np
    from mathutils import Matrix, Vector
    arms = armatures()
    if len(arms) != 1:
        raise NotHumanoid(f"expected one skeleton, found {len(arms)}")
    old = arms[0]
    mw = old.matrix_world
    names = [b.name for b in old.data.bones]
    parent = {b.name: (b.parent.name if b.parent else None) for b in old.data.bones}
    pos = {b.name: tuple(mw @ b.head_local) for b in old.data.bones}
    top_z = max(((o.matrix_world @ v.co)[2] for o in meshes() for v in o.data.vertices), default=None)
    m = humanoid_map(names, parent, pos, top_z)
    notes = list(m["notes"])
    shift = Vector(m["hips"])
    # the new armature, in world space, moved so the hips are at the origin
    data = bpy.data.armatures.new("R15")
    rig = bpy.data.objects.new("R15", data)
    bpy.context.scene.collection.objects.link(rig)
    select_only([rig])
    bpy.ops.object.mode_set(mode="EDIT")
    eb = {}
    for name in R15_PARENT:
        b = data.edit_bones.new(name)
        h, t = m["joints"][name]
        b.head = Vector(h) - shift
        b.tail = Vector(t) - shift
        eb[name] = b
    for name, par in R15_PARENT.items():
        if par:
            eb[name].parent = eb[par]
            eb[name].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    for name in ("Root", "HumanoidRootNode"):
        data.bones[name].use_deform = False            # Roblox drops influences on these two
    # the meshes: off the old skeleton, moved with the hips to the origin; UniRig's weights summed per R15 part are
    # kept as the fallback
    col = {p: i for i, p in enumerate(R15_PARTS)}
    merged = {}
    skinned_meshes = [o for o in meshes() if skinned(o)]
    for o in skinned_meshes:
        idx = {g.index: m["part"].get(g.name) for g in o.vertex_groups}
        acc = np.zeros((len(o.data.vertices), len(R15_PARTS)))
        for v in o.data.vertices:
            for g in v.groups:
                p = idx.get(g.group)
                if p is not None and g.weight > 0:
                    acc[v.index, col[p]] += g.weight
        merged[o.name] = acc
        for mod in [x for x in o.modifiers if x.type == "ARMATURE"]:
            o.modifiers.remove(mod)
        o.vertex_groups.clear()
        wm = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = Matrix.Translation(-shift) @ wm
        select_only([o])
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.data.objects.remove(old, do_unlink=True)
    method = "geodesic"
    for o in skinned_meshes:
        ok = _geodesic_weights(o, rig)
        if not ok:
            method = "unirig"
            o.vertex_groups.clear()
            acc = merged[o.name]
            groups = [o.vertex_groups.new(name=p) for p in R15_PARTS]
            for vi in range(len(acc)):
                row = acc[vi]
                tot = row.sum()
                if tot <= 0:
                    row = np.zeros(len(R15_PARTS))
                    row[col["LowerTorso"]] = 1.0
                    tot = 1.0
                for pi in np.nonzero(row)[0]:
                    groups[pi].add([vi], float(row[pi] / tot), "REPLACE")
            for mod in [x for x in o.modifiers if x.type == "ARMATURE"]:
                o.modifiers.remove(mod)
            mod = o.modifiers.new("Armature", "ARMATURE")
            mod.object = rig
            o.parent = rig
    if method == "geodesic":
        notes.append("R15 skin weights follow the surface from each body-part bone, so a tail, cape or big head moves "
                     "with the body part it grows from")
    else:
        notes.append("R15 skin weights are UniRig's weights summed per body part (the surface weights couldn't reach "
                     "every body part on this mesh)")
    counts = {}
    if split:
        parts_done = split_parts(col_names=R15_PARTS)
        counts = parts_done
        missing = [p for p in R15_PARTS if not parts_done.get(p)]
        if missing:
            notes.append("no faces moved mostly by " + ", ".join(missing) + ": those body-part meshes are missing")
    return notes, {"parts": counts, "bones": len(R15_PARENT)}


def _geodesic_weights(o, rig, sigma_frac: float = 0.035) -> bool:
    """R15 skin weights that follow the surface: each body-part bone claims the ring of surface vertices around it
    (the vertices nearest to points along the bone), then every vertex gets the parts whose rings are nearest when
    walking over the mesh (Dijkstra on the welded mesh, so UV seams don't cut it). A tail, a cape or an ear is reached
    through the body part it grows from, so it moves with that part, not with a limb that happens to be near it in
    space. Weights blend over a short distance at each joint (sigma_frac of the height), at most 4 per vertex.
    Pieces not connected to the body take the weights of the nearest connected vertex."""
    import heapq
    import numpy as np
    import bmesh
    from mathutils import kdtree
    me = o.data
    V = np.array([v.co[:] for v in me.vertices])
    if not len(V):
        return False
    size = float(np.ptp(V, axis=0).max()) or 1.0
    H = float(np.ptp(V[:, 2])) or size
    # welded graph: original vertex -> welded index
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    tree = kdtree.KDTree(len(V))
    for i, p in enumerate(V):
        tree.insert(p, i)
    tree.balance()
    weld = np.arange(len(V))
    eps = size * 1e-5
    for i, p in enumerate(V):
        if weld[i] != i:
            continue
        for _, j, _ in tree.find_range(p, eps):
            if j > i and weld[j] == j:
                weld[j] = i
    nodes = np.unique(weld)
    nidx = {int(n): k for k, n in enumerate(nodes)}
    W = V[nodes]
    adj = [[] for _ in nodes]
    for e in bm.edges:
        a, b = nidx[int(weld[e.verts[0].index])], nidx[int(weld[e.verts[1].index])]
        if a != b:
            d = float(np.linalg.norm(W[a] - W[b]))
            adj[a].append((b, d))
            adj[b].append((a, d))
    bm.free()
    wtree = kdtree.KDTree(len(W))
    for i, p in enumerate(W):
        wtree.insert(p, i)
    wtree.balance()
    # seeds: the ring of surface around each deforming bone
    bones = [b for b in rig.data.bones if b.use_deform and b.name in R15_PARTS]
    mw = rig.matrix_world
    seeds = {}                                   # welded vertex -> (distance to bone, bone index)
    radius = []
    segs = []
    for bi, b in enumerate(bones):
        h, t = np.array(mw @ b.head_local), np.array(mw @ b.tail_local)
        segs.append((h, t))
        ring = []
        for s in np.linspace(0.1, 0.9, 9):
            q = h + (t - h) * s
            _, j0, d0 = wtree.find(q)
            ring.append(d0)
            for _, j, d in wtree.find_range(q, d0 * 1.15 + 1e-9):
                if j not in seeds or d < seeds[j][0]:
                    seeds[j] = (d, bi)
        radius.append(float(np.median(ring)))
    if len({bi for _, bi in seeds.values()}) < len(bones):
        return False
    # geodesic distance from each bone's ring
    D = np.full((len(bones), len(W)), np.inf)
    for bi in range(len(bones)):
        dist = D[bi]
        heap = []
        for j, (_, b2) in seeds.items():
            if b2 == bi:
                dist[j] = 0.0
                heap.append((0.0, j))
        heapq.heapify(heap)
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(heap, (nd, v))
    # a limb only reaches as far as its own thickness: a tail lying against a thigh, or a big cheek next to a shoulder,
    # goes to the torso or head it grows from instead. Hands are not limited: what they hold (a staff, a fan) is
    # reached through the hand and should move with it.
    for bi, b in enumerate(bones):
        if b.name in ("LowerTorso", "UpperTorso", "Head", "LeftHand", "RightHand"):
            continue
        h, t = segs[bi]
        d = t - h
        u = np.clip(((W - h) @ d) / max(float(d @ d), 1e-12), 0.0, 1.0)
        e = np.linalg.norm(W - (h + u[:, None] * d), axis=1)
        D[bi, e > 2.2 * radius[bi] + 0.02 * H] = np.inf
    reach = np.isfinite(D).any(axis=0)
    if reach.sum() < 0.5 * len(W):
        return False
    if not reach.all():                          # loose pieces (a crown, a monocle): the nearest connected vertex
        rt = kdtree.KDTree(int(reach.sum()))
        idx = np.nonzero(reach)[0]
        for k, i in enumerate(idx):
            rt.insert(W[i], k)
        rt.balance()
        for i in np.nonzero(~reach)[0]:
            _, k, _ = rt.find(W[i])
            D[:, i] = D[:, idx[k]]
    sigma = sigma_frac * H
    dmin = D.min(axis=0)
    A = np.exp(-(D - dmin) / sigma)
    A[~np.isfinite(A)] = 0.0
    top = np.argsort(-A, axis=0)[:MAX_INFLUENCES]
    o.vertex_groups.clear()
    groups = [o.vertex_groups.new(name=b.name) for b in bones]
    for vi in range(len(V)):
        k = nidx[int(weld[vi])]
        ids = [int(x) for x in top[:, k] if A[x, k] > 0.02]
        tot = sum(A[x, k] for x in ids)
        for x in ids:
            groups[x].add([vi], float(A[x, k] / tot), "REPLACE")
    for mod in [x for x in o.modifiers if x.type == "ARMATURE"]:
        o.modifiers.remove(mod)
    mod = o.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    o.parent = rig
    return True


def _heat_weights(o, rig) -> bool:
    """Blender's automatic (bone heat) weights for the R15 bones. Game meshes are split at UV seams, which heat
    weighting can't solve, so the weights are worked out on a welded copy and copied back vertex by vertex. False
    when it still leaves vertices or body parts without weights."""
    import bmesh
    from mathutils import kdtree
    tmp = o.copy()
    tmp.data = o.data.copy()
    tmp.modifiers.clear()
    tmp.vertex_groups.clear()
    tmp.parent = None
    bpy.context.scene.collection.objects.link(tmp)
    try:
        size = max(o.dimensions) or 1.0
        bm = bmesh.new()
        bm.from_mesh(tmp.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=size * 1e-5)
        bm.to_mesh(tmp.data)
        bm.free()
        bpy.ops.object.select_all(action="DESELECT")
        tmp.select_set(True)
        rig.select_set(True)
        bpy.context.view_layer.objects.active = rig
        try:
            bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        except RuntimeError:
            return False
        names = {g.index: g.name for g in tmp.vertex_groups}
        weights, seen = [], set()
        for v in tmp.data.vertices:
            ws = [(names[g.group], g.weight) for g in v.groups if g.group in names and g.weight > 1e-4]
            weights.append(ws)
            seen.update(n for n, _ in ws)
        if sum(1 for w in weights if w) < 0.98 * len(weights) or len(seen & set(R15_PARTS)) < len(R15_PARTS):
            return False
        tree = kdtree.KDTree(len(tmp.data.vertices))
        for v in tmp.data.vertices:
            tree.insert(v.co, v.index)
        tree.balance()
        o.vertex_groups.clear()
        groups = {p: o.vertex_groups.new(name=p) for p in R15_PARTS}
        for v in o.data.vertices:
            _, j, _ = tree.find(v.co)
            ws = weights[j]
            tot = sum(w for _, w in ws)
            for n, w in ws:
                if n in groups:
                    groups[n].add([v.index], w / tot, "REPLACE")
        for mod in [x for x in o.modifiers if x.type == "ARMATURE"]:
            o.modifiers.remove(mod)
        mod = o.modifiers.new("Armature", "ARMATURE")
        mod.object = rig
        o.parent = rig
        return True
    finally:
        bpy.data.objects.remove(tmp, do_unlink=True)


def split_parts(col_names: list) -> dict:
    """Cut every skinned mesh into one mesh per R15 part (<Part>_Geo): each face goes to the part with the largest
    summed weight over its corners. Returns part -> triangles."""
    import bmesh
    out: dict = {}
    srcs = [o for o in meshes() if skinned(o)]
    for o in srcs:
        names = {g.index: g.name for g in o.vertex_groups}
        best = []
        for v in o.data.vertices:
            w = {}
            for g in v.groups:
                n = names.get(g.group)
                if n in col_names:
                    w[n] = w.get(n, 0.0) + g.weight
            best.append(w)
        face_part = []
        for f in o.data.polygons:
            tot: dict = {}
            for vi in f.vertices:
                for n, w in best[vi].items():
                    tot[n] = tot.get(n, 0.0) + w
            face_part.append(max(tot, key=tot.get) if tot else "LowerTorso")
        for part in col_names:
            sel = [i for i, p in enumerate(face_part) if p == part]
            if not sel:
                continue
            dup = o.copy()
            dup.data = o.data.copy()
            dup.name = dup.data.name = f"{part}_Geo"
            bpy.context.scene.collection.objects.link(dup)
            bm = bmesh.new()
            bm.from_mesh(dup.data)
            keep = set(sel)
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.index not in keep], context="FACES")
            loose = [v for v in bm.verts if not v.link_faces]
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
            bm.to_mesh(dup.data)
            bm.free()
            out[part] = out.get(part, 0) + triangles(dup)
        bpy.data.objects.remove(o, do_unlink=True)
    return out


# ------------------------------------------------------------------ animate (Puppeteer motion)
def _parse_obj(path: Path) -> dict:
    v, vt, faces, mtl = [], [], [], None
    for ln in path.read_text(errors="replace").splitlines():
        p = ln.split()
        if not p:
            continue
        if p[0] == "v":
            v.append(tuple(float(x) for x in p[1:4]))
        elif p[0] == "vt":
            vt.append((float(p[1]), float(p[2]) if len(p) > 2 else 0.0))
        elif p[0] == "f":
            corners = []
            for t in p[1:]:
                bits = t.split("/")
                vi = int(bits[0])
                ti = int(bits[1]) if len(bits) > 1 and bits[1] else None
                corners.append((vi - 1 if vi > 0 else len(v) + vi,
                                None if ti is None else (ti - 1 if ti > 0 else len(vt) + ti)))
            faces.append(corners)
        elif p[0] == "mtllib" and mtl is None:
            mtl = ln.split(None, 1)[1].strip()
    tex = None
    if mtl and (path.parent / mtl).is_file():
        for ln in (path.parent / mtl).read_text(errors="replace").splitlines():
            if ln.strip().lower().startswith("map_kd"):
                cand = path.parent / ln.split(None, 1)[1].strip().split()[-1]
                tex = cand if cand.is_file() else None
                break
    return {"v": v, "vt": vt, "f": faces, "texture": tex}


def _read_rig(path: Path) -> dict:
    joints, order, skin, hier, root = {}, [], {}, [], None
    for ln in path.read_text().splitlines():
        p = ln.split()
        if not p:
            continue
        if p[0] == "joints":
            joints[p[1]] = tuple(float(x) for x in p[2:5])
            order.append(p[1])
        elif p[0] == "root":
            root = p[1]
        elif p[0] == "skin":
            skin[int(p[1])] = [(p[k], float(p[k + 1])) for k in range(2, len(p) - 1, 2)]
        elif p[0] == "hier":
            hier.append((p[1], p[2]))
    return {"joints": joints, "order": order, "root": root or (order[0] if order else None), "skin": skin, "hier": hier}


def animate_model(folder: Path, base: str, opts: dict) -> dict:
    """Mesh + armature + keyframes from the puppet service's output (see the module docstring)."""
    import numpy as np
    from mathutils import Matrix
    obj = _parse_obj(folder / "mesh.obj")
    rig = _read_rig(folder / "rig.txt")
    mot = np.load(folder / "motion.npz")
    D = mot["D"].astype(np.float64)
    names = [str(n) for n in mot["names"]]
    fps = float(mot["fps"]) if "fps" in mot else 10.0
    if names != rig["order"]:
        raise SystemExit("motion.npz and rig.txt name different joints")
    T, J = D.shape[:2]
    # the OBJ is Y-up (glTF's own axes); Blender is Z-up: (x, y, z) -> (x, -z, y), the same as its OBJ importer
    C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    Ci = np.linalg.inv(C)
    to_b = lambda p: (p[0], -p[2], p[1])  # noqa: E731

    # mesh, in the OBJ's vertex order
    me = bpy.data.meshes.new(base)
    me.from_pydata([to_b(p) for p in obj["v"]], [], [[c[0] for c in f] for f in obj["f"]])
    if obj["vt"] and all(c[1] is not None for f in obj["f"] for c in f):
        uv = me.uv_layers.new(name="UVMap")
        k = 0
        for f in obj["f"]:
            for c in f:
                uv.data[k].uv = obj["vt"][c[1]]
                k += 1
    me.update()
    mesh_obj = bpy.data.objects.new(base, me)
    bpy.context.scene.collection.objects.link(mesh_obj)
    mat = bpy.data.materials.new(base + "_material")
    mat.use_nodes = True
    if obj["texture"] is not None:
        nt = mat.node_tree
        img = nt.nodes.new("ShaderNodeTexImage")
        img.image = bpy.data.images.load(str(obj["texture"]))
        nt.links.new(img.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    me.materials.append(mat)

    # armature: a bone per joint at its rest position, pointing at its (first) child
    arm_data = bpy.data.armatures.new(base + "_armature")
    arm = bpy.data.objects.new(base + "_rig", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    parent = {c: p for p, c in rig["hier"]}
    kids: dict = {}
    for p, c in rig["hier"]:
        kids.setdefault(p, []).append(c)
    vs = np.array(obj["v"])
    size = float(np.ptp(vs, axis=0).max()) or 1.0
    eb = {}
    for n in names:
        b = arm_data.edit_bones.new(n)
        head = np.array(to_b(rig["joints"][n]))
        tail = None
        for c in kids.get(n, []):
            t = np.array(to_b(rig["joints"][c]))
            if np.linalg.norm(t - head) > size * 1e-3:
                tail = t
                break
        if tail is None:                          # a leaf (or a child on top of it): a short bone, along the parent's
            up = np.array([0, 0, 1.0])
            if n in parent:
                d = head - np.array(to_b(rig["joints"][parent[n]]))
                if np.linalg.norm(d) > size * 1e-3:
                    up = d / np.linalg.norm(d)
            tail = head + up * size * 0.05
        b.head, b.tail = head.tolist(), tail.tolist()
        eb[n] = b
    for c, p in parent.items():
        if c in eb and p in eb:
            eb[c].parent = eb[p]
            eb[c].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")

    # weights: at most 4 per vertex, normalised (Roblox's limit)
    groups = {n: mesh_obj.vertex_groups.new(name=n) for n in names}
    W = np.zeros((len(obj["v"]), J))
    col = {n: i for i, n in enumerate(names)}
    unweighted = 0
    for vi in range(len(obj["v"])):
        lst = sorted(rig["skin"].get(vi, []), key=lambda t: -t[1])[:MAX_INFLUENCES]
        tot = sum(w for _, w in lst)
        if tot <= 0:
            unweighted += 1
            lst, tot = [(rig["root"], 1.0)], 1.0
        for n, w in lst:
            groups[n].add([vi], w / tot, "REPLACE")
            W[vi, col[n]] += w / tot
    mesh_obj.parent = arm
    mod = mesh_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm

    # keys: the pose matrix that makes the deform matrix equal D is  P_j = D'_j @ R_j  (R_j: the bone's rest matrix,
    # D' = D in Blender's axes); matrix_basis follows from the parent's pose matrix
    rest = {n: np.array(arm_data.bones[n].matrix_local) for n in names}
    order, seen = [], set()
    def visit(n):
        if n in seen:
            return
        seen.add(n)
        order.append(n)
        for c in kids.get(n, []):
            visit(c)
    for n in [rig["root"], *names]:
        if n not in parent:
            visit(n)
    for n in names:
        visit(n)
    scene = bpy.context.scene
    scene.render.fps = max(1, int(round(fps)))
    scene.frame_start, scene.frame_end = 1, T
    arm.animation_data_create()
    arm.animation_data.action = bpy.data.actions.new(base + "_motion")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    for t in range(T):
        pose = {}
        for n in order:
            j = col[n]
            P = C @ D[t, j] @ Ci @ rest[n]
            pose[n] = P
            if n in parent and parent[n] in pose:
                p = parent[n]
                basis = np.linalg.inv(rest[n]) @ rest[p] @ np.linalg.inv(pose[p]) @ P
            else:
                basis = np.linalg.inv(rest[n]) @ P
            loc, rot, _ = Matrix(basis.tolist()).decompose()
            pb = arm.pose.bones[n]
            pb.location = loc
            pb.rotation_quaternion = rot
            pb.scale = (1.0, 1.0, 1.0)
            pb.keyframe_insert("location", frame=t + 1)
            pb.keyframe_insert("rotation_quaternion", frame=t + 1)
    for fc in arm.animation_data.action.fcurves:          # Puppeteer's motion is per frame: no easing in between
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"

    # check: Blender's deformed mesh against the skinning formula, at a few frames
    v_b = np.array([to_b(p) for p in obj["v"]])
    vh = np.c_[v_b, np.ones(len(v_b))]
    worst = 0.0
    for t in sorted({0, T // 2, T - 1}):
        scene.frame_set(t + 1)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = mesh_obj.evaluated_get(dg)
        got = np.array([(ev.matrix_world @ vv.co)[:] for vv in ev.data.vertices])
        Db = np.einsum("ab,jbc,cd->jad", C, D[t], Ci)
        want = np.einsum("vj,jab,vb->va", W, Db, vh)[:, :3]
        worst = max(worst, float(np.abs(got - want).max()) / size)
    scene.frame_set(1)
    notes = [f"{J} bones, {T} frames at {scene.render.fps} fps ({T / max(scene.render.fps, 1):.1f} s)"]
    if unweighted:
        notes.append(f"{unweighted} vertices had no weights and follow the root bone")
    if worst > 1e-3:
        notes.append(f"WARNING: the exported motion differs from Puppeteer's by up to {worst:.1%} of the model size")
    return {"notes": notes, "motion_error": worst, "frames": T, "bones": J}


def main(argv: list[str]) -> None:
    mode = argv[0]
    if mode == "inspect":
        reset()
        load(argv[1])
        print(json.dumps(report()))
        return
    src, out_dir, base = argv[1], Path(argv[2]), argv[3]
    opts = json.loads(argv[4]) if len(argv) > 4 and argv[4] else {}
    out_dir.mkdir(parents=True, exist_ok=True)
    reset()
    if mode == "animate":
        result = animate_model(Path(src), base, opts)
        result["files"] = {}
        for fmt in opts.get("formats") or ["glb", "fbx"]:
            out = out_dir / f"{base}_animated.{fmt}"
            export(str(out))
            result["files"][f"animated_{fmt}"] = out.name
        result["after"] = report()
        (out_dir / f"{base}_blender.json").write_text(json.dumps(result, indent=1))
        print("RESULT " + json.dumps(result))
        return
    if mode == "faceviews":                    # 5.49.0: create_3d_assembly part naming (rig_faceviews.py)
        import rig_faceviews
        result = rig_faceviews.run(Path(src), out_dir, base, opts)
        (out_dir / f"{base}_blender.json").write_text(json.dumps(result, indent=1))
        print("RESULT " + json.dumps(result))
        return
    if mode == "assembly":                     # 5.48.0: create_3d_assembly (rig_assembly.py)
        import rig_assembly
        result = rig_assembly.run(Path(src), out_dir, base, opts)
        result["after"] = report()
        (out_dir / f"{base}_blender.json").write_text(json.dumps(result, indent=1))
        print("RESULT " + json.dumps(result))
        return
    load(src)
    result: dict = {"before": report(), "files": {}}
    if mode == "finish":
        result["notes"] = finish_rig(keep_animations=bool(opts.get("keep_animations")))
        fit = skeleton_fit()
        result["skeleton_fit"] = round(fit, 3)
        if fit < 0.85:
            result["notes"].append(f"WARNING: only {fit:.0%} of the skeleton's joints are inside the model, so the "
                                   "skeleton doesn't fit it well; run rig_3d_model again with another seed")
        if opts.get("skeleton") == "r15":
            try:
                more, info = to_r15(split=opts.get("split", True))
            except NotHumanoid as exc:
                raise SystemExit(f"R15 needs a humanoid skeleton (two legs, two arms, a head); {exc}. Run "
                                 "rig_3d_model again with another seed, or with skeleton=\"auto\" for a custom rig")
            result["notes"] += more
            result["r15"] = info
            finish_rig()                              # the merged weights: at most 4, normalised (they already are)
        for fmt in opts.get("formats") or ["glb", "fbx"]:
            out = out_dir / f"{base}_rigged.{fmt}"
            export(str(out))
            result["files"][f"rigged_{fmt}"] = out.name
    elif mode == "convert":
        if opts.get("strip_rig"):
            result["notes"] = strip_rig()
        if opts.get("remesh") == "quad":
            result["notes"] = (result.get("notes") or []) + quad_remesh(
                target_faces=int(opts.get("target_faces") or 10000), bake_size=int(opts.get("bake_size") or 1024),
                bake_normals=opts.get("bake_normals", True))
        for fmt in opts.get("formats") or ["fbx"]:
            out = out_dir / f"{base}.{fmt}"
            export(str(out))
            result["files"][fmt] = out.name
    elif mode == "vehicle":
        import rig_vehicle
        res = rig_vehicle.build_vehicle(opts, {"meshes": meshes, "armatures": armatures, "strip_rig": strip_rig})
        result.update(res)
        for fmt in opts.get("formats") or ["glb", "fbx"]:
            out = out_dir / f"{base}_vehicle.{fmt}"
            export(str(out))
            result["files"][f"vehicle_{fmt}"] = out.name
        lua = out_dir / f"{base}_CarSetup.lua"
        lua.write_text(rig_vehicle.CAR_SETUP_LUA)
        result["files"]["car_setup_lua"] = lua.name
    else:
        raise SystemExit(f"unknown mode {mode}")
    result["after"] = report()
    (out_dir / f"{base}_blender.json").write_text(json.dumps(result, indent=1))
    print("RESULT " + json.dumps(result))
    import shutil
    for d in _BAKE_DIRS:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except SystemExit as exc:
        print(f"ERROR {exc}", flush=True)
        if os.environ.get("RIG_ERROR_FILE"):
            Path(os.environ["RIG_ERROR_FILE"]).write_text(str(exc))
        os._exit(2)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"ERROR {type(exc).__name__}: {exc}", flush=True)
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)            # bpy sometimes crashes while tearing down; the results are already written
