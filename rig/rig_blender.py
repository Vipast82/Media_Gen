"""Blender (bpy 4.2) steps for the rig service: game-ready clean-up of a rigged model and format conversion.

    python rig_blender.py finish  <in.glb|fbx> <out_dir> <base_name> [options json]
    python rig_blender.py convert <in.glb|fbx|obj|stl> <out_dir> <base_name> [options json]
    python rig_blender.py animate <puppet folder> <out_dir> <base_name> [options json]
    python rig_blender.py inspect <in>                                   (prints a JSON report)

finish:  every skinned mesh gets at most 4 bone influences per vertex (Roblox's limit), weights normalised,
         rotation and scale applied (bones frozen at scale 1, rotation 0), the root at the origin, then
         <base>_rigged.glb and <base>_rigged.fbx are written plus <base>_rig.json (bones, meshes, triangles, influences).
convert: writes <base>.<fmt> for each fmt in options["formats"] (fbx, glb, obj, stl); options["strip_rig"] removes an
         existing skeleton, weights and animations first.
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
    load(src)
    result: dict = {"before": report(), "files": {}}
    if mode == "finish":
        result["notes"] = finish_rig(keep_animations=bool(opts.get("keep_animations")))
        fit = skeleton_fit()
        result["skeleton_fit"] = round(fit, 3)
        if fit < 0.85:
            result["notes"].append(f"WARNING: only {fit:.0%} of the skeleton's joints are inside the model, so the "
                                   "skeleton doesn't fit it well; run rig_3d_model again with another seed")
        for fmt in opts.get("formats") or ["glb", "fbx"]:
            out = out_dir / f"{base}_rigged.{fmt}"
            export(str(out))
            result["files"][f"rigged_{fmt}"] = out.name
    elif mode == "convert":
        if opts.get("strip_rig"):
            result["notes"] = strip_rig()
        for fmt in opts.get("formats") or ["fbx"]:
            out = out_dir / f"{base}.{fmt}"
            export(str(out))
            result["files"][fmt] = out.name
    else:
        raise SystemExit(f"unknown mode {mode}")
    result["after"] = report()
    (out_dir / f"{base}_blender.json").write_text(json.dumps(result, indent=1))
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except SystemExit as exc:
        print(f"ERROR {exc}", flush=True)
        os._exit(2)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"ERROR {type(exc).__name__}: {exc}", flush=True)
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)            # bpy sometimes crashes while tearing down; the results are already written
