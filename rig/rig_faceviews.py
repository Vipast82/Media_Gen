"""5.49.0, create_3d_assembly part naming: pictures of a model from a few sides, each with a face-index picture
taken from exactly the same camera, so a mask drawn on a picture (WeVisOne-VL: "the door") can be voted back onto the
model's faces.

    python rig_blender.py faceviews <model.glb> <out_dir> <base> '{"views": [[az, el], ...], "size": 768,
                                                                  "ids": "ids.glb"}'

model.glb is the model as it looks (textured or vertex-coloured). ids.glb is the same model with every triangle on
its own three vertices, in the model's face order. Each polygon gets the colour of its index + 1 (24 bits over R, G,
B; black is the background), rendered flat, unlit, without anti-aliasing and with the Raw view transform, so every
pixel of id_<i>.png is exactly one face (or none). Writes view_<i>.png and id_<i>.png per view."""
from __future__ import annotations

import math
from pathlib import Path


def _clear():
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import(path: Path):
    import bpy
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=False)
    objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not objs:
        raise SystemExit(f"{path.name} has no mesh")
    return objs


def _bounds(objs):
    import mathutils
    pts = [o.matrix_world @ mathutils.Vector(c) for o in objs for c in o.bound_box]
    lo = mathutils.Vector([min(p[i] for p in pts) for i in range(3)])
    hi = mathutils.Vector([max(p[i] for p in pts) for i in range(3)])
    return lo, hi


def _camera(scene, lo, hi, az: float, el: float, size: int):
    """An orthographic camera looking at the model's centre from azimuth az (0 = from the front, glTF +Z, which is
    Blender -Y after the import; 90 = from the model's left, +X) and elevation el above the horizon."""
    import bpy
    import mathutils
    c = (lo + hi) / 2
    ext = max(hi - lo)
    a, e = math.radians(az), math.radians(el)
    d = mathutils.Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    cam = bpy.data.objects.get("FVCam")
    if cam is None:
        cam = bpy.data.objects.new("FVCam", bpy.data.cameras.new("FVCam"))
        scene.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = ext * 1.12
    cam.data.clip_start = ext * 0.01
    cam.data.clip_end = ext * 20
    cam.location = c + d * ext * 4
    cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100


def _workbench(scene, colour_mode: str):
    scene.render.engine = "BLENDER_WORKBENCH"
    sh = scene.display.shading
    if colour_mode == "ids":
        sh.light = "FLAT"
        sh.color_type = "VERTEX"              # the active colour attribute (4.2's name for "Attribute")
        scene.display.render_aa = "OFF"
        scene.view_settings.view_transform = "Raw"
        scene.view_settings.look = "None"
        scene.render.dither_intensity = 0.0
        sh.show_shadows = False
        sh.show_cavity = False
        sh.show_object_outline = False
        sh.show_specular_highlight = False
        sh.background_type = "VIEWPORT"
        sh.background_color = (0.0, 0.0, 0.0)
        scene.render.film_transparent = False
    else:
        sh.light = "STUDIO"
        sh.color_type = "TEXTURE"
        scene.display.render_aa = "8"
        scene.view_settings.view_transform = "Standard"
        sh.background_type = "VIEWPORT"
        sh.background_color = (0.76, 0.77, 0.79)
        scene.render.dither_intensity = 1.0
    import bpy
    if scene.world is None:
        scene.world = bpy.data.worlds.new("FVWorld")
    scene.world.color = (0.0, 0.0, 0.0) if colour_mode == "ids" else (0.55, 0.56, 0.58)   # what Workbench renders over
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"


def _face_ids(objs):
    """A corner-domain colour attribute, the same on a polygon's three corners: index + 1 over 24 bits, as exact
    multiples of 1/255 (flat, so no blending across a face)."""
    n0 = 0
    for o in objs:
        me = o.data
        attr = me.color_attributes.new("fid", "FLOAT_COLOR", "CORNER")
        for p in me.polygons:
            k = n0 + p.index + 1
            col = ((k & 255) / 255.0, ((k >> 8) & 255) / 255.0, ((k >> 16) & 255) / 255.0, 1.0)
            for li in p.loop_indices:
                attr.data[li].color = col
        me.color_attributes.active_color_name = "fid"
        me.color_attributes.default_color_name = "fid"
        n0 += len(me.polygons)
        for slot in o.material_slots:
            slot.material = None
    return n0


def run(src: Path, out_dir: Path, base: str, opts: dict) -> dict:
    import bpy
    out_dir.mkdir(parents=True, exist_ok=True)
    views = [tuple(v) for v in (opts.get("views") or [[35, 22], [325, 22], [145, 22], [215, 22]])]
    size = int(opts.get("size") or 768)
    ids_path = src.parent / (opts.get("ids") or "ids.glb")
    result = {"files": {}, "views": [list(v) for v in views], "size": size}
    # the pictures
    _clear()
    scene = bpy.context.scene
    objs = _import(src)
    lo, hi = _bounds(objs)
    _workbench(scene, "texture")
    for i, (az, el) in enumerate(views):
        _camera(scene, lo, hi, az, el, size)
        scene.render.filepath = str(out_dir / f"view_{i}.png")
        bpy.ops.render.render(write_still=True)
        result["files"][f"view_{i}"] = f"view_{i}.png"
    # the face-index pictures, from the same cameras (the bounds of the same geometry)
    _clear()
    scene = bpy.context.scene
    objs = _import(ids_path)
    result["faces"] = _face_ids(objs)
    _workbench(scene, "ids")
    for i, (az, el) in enumerate(views):
        _camera(scene, lo, hi, az, el, size)
        scene.render.filepath = str(out_dir / f"id_{i}.png")
        bpy.ops.render.render(write_still=True)
        result["files"][f"id_{i}"] = f"id_{i}.png"
    return result
