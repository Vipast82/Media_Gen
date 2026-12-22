"""Blender (bpy 4.2) step for create_3d_assembly: separate part meshes -> one articulated model.

    rig_blender.py assembly <assembly.json> <out_dir> <base> [options json]

assembly.json (written by media-gen's assembly3d.py; every vector in glTF axes: +Y up, +Z front, +X the model's left):
  {"parts": [{"name": "Hood", "file": "parts/hood.glb", "parent": "Body" | null, "pivot": [x, y, z],
              "layer": "exterior", "role": "hinge"}],
   "motions": [{"name": "Hood_Open", "fps": 30, "seconds": 1.5, "loop": false,
                "tracks": [{"part": "Hood", "rotation": [[t, [qx, qy, qz, qw]], ...],
                            "translation": [[t, [dx, dy, dz]], ...]}]}]}

Each part becomes a pivot empty named after the part, placed at its hinge (pivot) and parented to its parent part's
pivot, with the part's mesh under it as "<Name>_Geo" (its vertices where they were). A motion animates pivots only;
the keys arrive already eased and densely sampled, so they are inserted with linear interpolation. Every motion is its
own NLA track, and glTF export with NLA_TRACKS merges the tracks of one name across objects into one glTF animation:
the GLB carries one animation per motion (Hood_Open, Doors_Open, Wheels_Spin, ...). Custom properties (layer, role)
are exported as glTF extras, so a viewer can toggle layers. Parts with vertex colours (cut from the whole model) get a
material that uses them, so the colours survive the export."""
from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector


def gl2bl(v) -> Vector:
    """glTF (+Y up, +Z front) -> Blender (+Z up, -Y front)."""
    x, y, z = (float(a) for a in v)
    return Vector((x, -z, y))


def gl2bl_quat(q) -> Quaternion:
    """A rotation given in glTF axes as (x, y, z, w) -> the same rotation in Blender axes."""
    x, y, z, w = (float(a) for a in q)
    return Quaternion((w, x, -z, y))


def _import_part(path: Path, name: str):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    if not meshes:
        for o in new:
            bpy.data.objects.remove(o, do_unlink=True)
        raise SystemExit(f"part {name}: {path.name} has no mesh")
    for o in meshes:                                   # keep where they are, out of the importer's empties
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.name = f"{name}_Geo"
    obj.data.name = f"{name}_Geo"
    _vertex_colour_material(obj)
    return obj


def _decimate(obj, faces) -> None:
    """Bring a part down to its triangle budget with Blender's Decimate (collapse), which keeps the UVs and vertex
    colours (5.49.3: media-mcp's trimesh decimation dropped them and the parts came out white)."""
    if not faces:
        return
    tris = sum(len(f.vertices) - 2 for f in obj.data.polygons)
    if tris <= int(faces):
        return
    # 5.50: join the vertices first. The glTF import keeps one vertex per UV island (the Corvette had 1,293 islands),
    # and Decimate collapsed each island on its own: the body came out in 1,634 pieces with cracks between them (the
    # speckle). Joined, the UVs stay per corner and the seams stay seams.
    import bmesh
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    size = max(obj.dimensions) or 1.0
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=size * 1e-6)
    bm.to_mesh(me)
    bm.free()
    mod = obj.modifiers.new("Budget", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = max(0.001, min(1.0, float(faces) / tris * 0.98))
    mod.use_collapse_triangulate = True
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)


def _vertex_colour_material(obj) -> None:
    """A part cut from the whole model carries its colours per vertex: make its material use them."""
    me = obj.data
    if not getattr(me, "color_attributes", None) or not len(me.color_attributes):
        return
    mats = [m for m in me.materials if m]
    if any(n.type == "TEX_IMAGE" for m in mats if m.use_nodes for n in m.node_tree.nodes):
        return
    attr = me.color_attributes[0].name
    mat = bpy.data.materials.new(f"{obj.name}_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    col = nt.nodes.new("ShaderNodeVertexColor")
    col.layer_name = attr
    nt.links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.55
    me.materials.clear()
    me.materials.append(mat)


def _share_images() -> int:
    """5.63.0: every part is its own GLB with the whole model's texture inside, imported on its own, so a 23-part
    assembly carried 23 copies of the same map. Images with the same size and the same packed bytes become one
    (every user is pointed at the first, the others removed). -> how many copies went. Never stops the assembly."""
    import hashlib
    first, gone = {}, 0
    try:
        for img in list(bpy.data.images):
            if img.packed_file is None or not img.size[0]:
                continue
            key = (int(img.size[0]), int(img.size[1]), hashlib.sha1(bytes(img.packed_file.data)).hexdigest())
            if key not in first:
                first[key] = img
                continue
            img.user_remap(first[key])
            bpy.data.images.remove(img)
            gone += 1
    except Exception as exc:  # noqa: BLE001
        print(f"assembly: the parts' textures were not merged: {exc}")
    return gone


def build(spec: dict, root: Path) -> dict:
    parts = spec["parts"]
    order, done = [], set()
    while len(order) < len(parts):                    # parents before children
        moved = False
        for p in parts:
            if p["name"] in done:
                continue
            if not p.get("parent") or p["parent"] in done:
                order.append(p)
                done.add(p["name"])
                moved = True
        if not moved:
            raise SystemExit("the part tree has a loop or a missing parent: " +
                             ", ".join(p["name"] for p in parts if p["name"] not in done))
    bpy.context.scene.render.fps = 30
    bpy.context.scene.render.fps_base = 1.0
    pivots, info = {}, {}
    for p in order:
        geo = _import_part(root / p["file"], p["name"])
        _decimate(geo, p.get("faces"))
        piv = bpy.data.objects.new(p["name"], None)
        piv.empty_display_type = "ARROWS"
        piv.empty_display_size = 0.05
        bpy.context.scene.collection.objects.link(piv)
        piv.location = gl2bl(p.get("pivot") or [0, 0, 0])
        piv.rotation_mode = "QUATERNION"
        for k in ("layer", "role", "label"):
            if p.get(k):
                piv[k] = str(p[k])
        bpy.context.view_layer.update()
        if p.get("parent"):
            par = pivots[p["parent"]]
            piv.parent = par
            piv.matrix_parent_inverse = par.matrix_world.inverted()
        bpy.context.view_layer.update()
        geo.parent = piv
        geo.matrix_parent_inverse = piv.matrix_world.inverted()
        pivots[p["name"]] = piv
        info[p["name"]] = {"triangles": sum(len(f.vertices) - 2 for f in geo.data.polygons),
                           "parent": p.get("parent")}
    bpy.context.view_layer.update()
    shared = _share_images()
    base_loc = {n: o.location.copy() for n, o in pivots.items()}
    motions = []
    for m in spec.get("motions") or []:
        fps = 30
        secs = float(m.get("seconds") or 1.0)
        used = []
        for tr in m.get("tracks") or []:
            obj = pivots.get(tr.get("part"))
            if obj is None:
                continue
            obj.animation_data_create()
            act = bpy.data.actions.new(f"{m['name']}__{obj.name}")
            obj.animation_data.action = act
            for t, q in tr.get("rotation") or []:
                obj.rotation_quaternion = gl2bl_quat(q)
                obj.keyframe_insert("rotation_quaternion", frame=float(t) * secs * fps)
            for t, d in tr.get("translation") or []:
                obj.location = base_loc[obj.name] + gl2bl(d)
                obj.keyframe_insert("location", frame=float(t) * secs * fps)
            for fc in act.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
                if m.get("loop"):
                    fc.modifiers.new("CYCLES")
            obj.animation_data.action = None
            track = obj.animation_data.nla_tracks.new()
            track.name = m["name"]
            strip = track.strips.new(m["name"], 0, act)
            strip.action_frame_start, strip.action_frame_end = 0, secs * fps
            track.mute = False
            obj.rotation_quaternion = Quaternion()
            obj.location = base_loc[obj.name]
            used.append(obj.name)
        if used:
            motions.append({"name": m["name"], "parts": used, "seconds": secs, "loop": bool(m.get("loop"))})
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = int(max([mm["seconds"] for mm in motions] or [1]) * 30)
    return {"parts": info, "motions": motions, "images_shared": shared}


def export_glb(path: Path) -> None:
    kw = dict(filepath=str(path), export_format="GLB", export_animations=True, export_extras=True,
              export_yup=True, export_apply=False)
    try:
        bpy.ops.export_scene.gltf(**kw, export_animation_mode="NLA_TRACKS", export_vertex_color="MATERIAL",
                                  export_force_sampling=True)
    except TypeError:                                   # an older exporter without these options
        bpy.ops.export_scene.gltf(**kw)


def export_fbx(path: Path) -> None:
    bpy.ops.export_scene.fbx(filepath=str(path), use_selection=False, bake_anim=True, bake_anim_use_nla_strips=True,
                             bake_anim_use_all_actions=False, add_leaf_bones=False, path_mode="COPY",
                             embed_textures=True, axis_forward="-Z", axis_up="Y")


def run(spec_path: Path, out_dir: Path, base: str, opts: dict) -> dict:
    spec = json.loads(spec_path.read_text())
    res = build(spec, spec_path.parent)
    res["files"] = {}
    for fmt in opts.get("formats") or ["glb"]:
        out = out_dir / f"{base}_assembly.{fmt}"
        (export_glb if fmt == "glb" else export_fbx)(out)
        res["files"][f"assembly_{fmt}"] = out.name
    return res
