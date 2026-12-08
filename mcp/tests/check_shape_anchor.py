"""5.38.0: a character is built from one anchor drawing, turned to face forward, checked, and only then painted.

Checks without ComfyUI: the graphs (anchor picture in, no extra views to the refiner, the clean-up remesh, the
no-refiner route, seam padding), turning a model and telling its facing from the drawings' outlines (on a real build
when given), what starts a rebuild, and how two builds are scored.

Run: python3 mcp/tests/check_shape_anchor.py [model.glb front.png left.png back.png]"""
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import mesh3d  # noqa: E402
import texproject  # noqa: E402

FILES = {k: k + ".safetensors" for k in ("birefnet", "pixal3d", "pixal3d_mv", "trellis2", "dino3", "shape_vae",
                                         "texture_vae", "moge", "hi3d", "dinov2", "clip_l")}
BASE = dict(files=FILES, seed=1, shape_resolution=1024, steps=25, detail="1024", game_faces=20000, texture=True,
            texture_size=1024, keep_detail=True)
NAMES = {"image": "front.png", "view_left": "left.png", "view_back": "back.png", "shape_image": "left.png"}


def graphs() -> None:
    g = mesh3d.build_mesh3d({**BASE, "model": "pixal3d", "refiner": "hi3d", "clean_mesh": True}, "p", NAMES)
    cls = {n["class_type"] for n in g.values()}
    assert g["1"]["inputs"]["image"] == "left.png", "the shape is built from the anchor drawing"
    assert "Pixal3DConditioning" in cls and "Pixal3DMultiViewConditioning" not in cls
    assert g["55"]["class_type"] == "RemeshMesh" and g["55"]["inputs"]["sign_mode"] == "solid"
    assert g["61"]["inputs"]["mesh"] == ["55", 0] and g["64"]["inputs"]["high_poly"] == ["55", 0], \
        "the game mesh and the bakes come from the clean solid"
    assert g["50"]["inputs"]["mesh"] != ["55", 0], "the detailed .glb stays the refined mesh"
    assert g["63"]["inputs"]["padding"] == 3
    g = mesh3d.build_mesh3d({**BASE, "model": "pixal3d", "refiner": "none", "clean_mesh": True}, "p", NAMES)
    cls = {n["class_type"] for n in g.values()}
    assert not any(c.startswith(("Hi3D", "Direct3D")) for c in cls) and "55" not in g
    assert g["61"]["inputs"]["mesh"] == ["36", 0]
    g = mesh3d.build_mesh3d({**BASE, "model": "trellis2", "refiner": "none", "clean_mesh": True, "clean_always": True},
                            "p", NAMES)
    assert g["55"]["class_type"] == "RemeshMesh" and g["61"]["inputs"]["mesh"] == ["55", 0], \
        'clean_mesh="always": the unrefined shape is rebuilt as one solid too'
    assert mesh3d._tm_kw({"clean_always": True, "clean_mesh": True})["clean_mesh"] == "always"
    # 5.38.4: TRELLIS.2 from several drawings at once, more sampling steps, 1536 shape
    g = mesh3d.build_mesh3d({**BASE, "model": "trellis2", "refiner": "none", "clean_mesh": True,
                             "shape_views": ["back", "front"], "sampling": "high", "shape_resolution": 1536},
                            "p", {**NAMES, "shape_image": "front.png"})
    combs = [k for k, v in g.items() if v["class_type"] == "ConditioningCombine"]
    conds = [k for k, v in g.items() if v["class_type"] == "Trellis2Conditioning"]
    assert len(conds) == 2 and len(combs) == 1, "the front is the anchor: only the back is added"
    assert g["24"]["inputs"]["positive"] == [combs[0], 0] and g["24"]["inputs"]["negative"] == ["14", 1]
    assert g["29"]["inputs"]["positive"] == [combs[0], 0], "every stage reads the combined drawings"
    # 5.38.6: the added drawing counts half and only over the first part of each stage's steps
    add = g[combs[0]]["inputs"]["conditioning_2"][0]
    assert g[add]["class_type"] == "ConditioningSetTimestepRange" and g[add]["inputs"]["end"] == mesh3d.SHAPE_EXTRA_UNTIL
    st = g[add]["inputs"]["conditioning"][0]
    assert g[st]["class_type"] == "ConditioningSetAreaStrength" and g[st]["inputs"]["strength"] == mesh3d.SHAPE_EXTRA_WEIGHT
    assert g[st]["inputs"]["conditioning"][0] in conds and g[combs[0]]["inputs"]["conditioning_1"] == ["14", 0]
    assert g["24"]["inputs"]["steps"] == 50 and g["30"]["inputs"]["steps"] == 50 and g["32"]["inputs"]["steps"] == 25
    assert g["31"]["inputs"]["target_resolution"] == 1536
    g0 = mesh3d.build_mesh3d({**BASE, "model": "trellis2", "refiner": "none", "clean_mesh": True}, "p", NAMES)
    assert g0["24"]["inputs"]["steps"] == 12 and g0["24"]["inputs"]["positive"] == ["14", 0]
    assert not any(v["class_type"] == "ConditioningCombine" for v in g0.values())
    kw = mesh3d._tm_kw({"shape_views_arg": ["back"], "sampling": "high", "shape_resolution_arg": 1536})
    assert kw["shape_views"] == ["back"] and kw["sampling"] == "high" and kw["shape_resolution"] == 1536
    g = mesh3d.build_mesh3d({**BASE, "model": "trellis2", "refiner": "direct3d", "clean_mesh": False}, "p", NAMES)
    assert g["91"]["class_type"] == "Direct3DV3RefineMesh", "one drawing: the refiner gets no other views"
    assert "55" not in g and g["61"]["inputs"]["mesh"] == ["92", 0]
    g = mesh3d.build_mesh3d({**BASE, "model": "pixal3d_mv", "refiner": "direct3d", "clean_mesh": True},
                            "p", {k: v for k, v in NAMES.items() if k != "shape_image"})
    assert g["91"]["class_type"] == "Direct3DV3RefineMeshMultiview" and g["1"]["inputs"]["image"] == "front.png"
    assert mesh3d.roles("pixal3d", True, "none") == ["birefnet", "pixal3d", "dino3", "shape_vae", "moge", "texture_vae"]
    assert mesh3d._label("pixal3d", "none") == "Pixal3D (no refiner)"
    assert mesh3d.pick_refiner("none", True, "1024") == ("none", [])
    kw = mesh3d._tm_kw({"texture_model": "ultratex", "shape_from_arg": "anchor", "anchor_model": "trellis2",
                        "clean_mesh": False})
    assert kw["shape_from"] == "anchor" and kw["anchor_model"] == "trellis2" and kw["clean_mesh"] is False
    assert mesh3d._tm_kw({})["shape_from"] == "auto" and mesh3d._tm_kw({})["clean_mesh"] is True
    print("  graphs ok")


def turning(argv: list) -> None:
    assert np.allclose(np.array([-1.0, 0, 0]) @ texproject._yaw(90).T, [0, 0, 1]), "+90 turns -X to +Z"
    assert np.allclose(np.array([1.0, 0, 0]) @ texproject._yaw(270).T, [0, 0, 1]), "270 turns +X to +Z"
    assert mesh3d.YAW_FOR == {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}
    if len(argv) < 4:
        print("  turning: maths only (no model and drawings given)")
        return
    glb, front, left, back = (Path(a) for a in argv[:4])
    drawn = {"front": str(front), "left": str(left), "back": str(back)}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sc = texproject.orientation_scores(glb, drawn)
        assert max(sc, key=sc.get) == 0.0 and sc[0.0] > sc[180.0] + 0.04, sc
        posed = tmp / "posed.glb"                       # as Pixal3D leaves a build from the left drawing
        texproject.rotate_y(glb, -90, out=posed)
        sc2 = texproject.orientation_scores(posed, drawn)
        assert max(sc2, key=sc2.get) == 90.0, sc2
        S = types.SimpleNamespace(_url_to_path=lambda u: u)
        mesh3d.S = S
        files = {"glb": str(posed)}
        note = mesh3d._face_front("job", {"shape_view": "left", "model": "pixal3d", "inputs": {
            "image": str(front), "view_left": str(left), "view_back": str(back)}}, files)
        a, b = texproject._load(glb), texproject._load(posed)
        assert np.abs(a[2] - b[2]).max() < 1e-6 and np.abs(a[5] - b[5]).max() < 1e-6, "turned back to face +Z"
        assert note and "quarter turn" in note, note
        # a build that came out facing the other way is caught by the outlines
        texproject.rotate_y(glb, 90, out=posed)
        note = mesh3d._face_front("job", {"shape_view": "left", "model": "pixal3d", "inputs": {
            "image": str(front), "view_left": str(left), "view_back": str(back)}}, files)
        b = texproject._load(posed)
        assert np.abs(a[2] - b[2]).max() < 1e-6 and "270" in note, note
        gl, _ = texproject._read_glb(posed)
        acc = gl["accessors"][gl["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
        assert np.allclose(acc["min"], a[2].min(axis=0), atol=1e-5) and np.allclose(acc["max"], a[2].max(axis=0), atol=1e-5)
        # a build posed to a three-quarter picture: its facing is found from the drawings' outlines
        for turned in (-40.0, 137.0):
            texproject.rotate_y(glb, turned, out=posed)
            note = mesh3d._face_front("job", {"shape_view": "three_quarter", "model": "pixal3d", "inputs": {
                "image": str(front), "view_left": str(left), "view_back": str(back)}}, files)
            b = texproject._load(posed)
            err = np.linalg.norm(a[2] - b[2], axis=1).mean() / np.ptp(a[2], axis=0).max()
            assert err < 0.03 and "three-quarter" in note, (turned, err, note)
        # a model standing a few degrees askew is straightened; a straight one is left alone
        assert texproject.symmetry_yaw(glb) == 0.0
        texproject.rotate_y(glb, 7, out=posed)
        assert abs(texproject.symmetry_yaw(posed) + 7.0) <= 1.0, texproject.symmetry_yaw(posed)
        # the width a side drawing cannot show is brought to the front and back drawings
        thin = tmp / "thin.glb"
        texproject.transform_model(glb, np.diag([0.75, 1.0, 1.0]), out=thin)
        axis, factor = texproject.proportion_fix(thin, drawn, "left")
        base_axis, base_factor = texproject.proportion_fix(glb, drawn, "left")
        assert axis == 0 and 1.15 < factor / base_factor < 1.4, (axis, factor, base_factor)
        # 5.38.5: when the front or back drawing shaped the model too, its width is not a guess and stays
        for shaped in (["front"], ["back", "right"], ("front", "back")):
            assert texproject.proportion_fix(thin, drawn, "left", shaped=shaped) == (None, 1.0), shaped
        assert texproject.proportion_fix(thin, drawn, "left", shaped=["right"])[0] == 0   # the right side tells no width
        ext0, ext1 = np.ptp(a[2], axis=0), np.ptp(texproject._load(thin)[2], axis=0)
        assert abs(ext1[0] / ext0[0] - 0.75) < 1e-4 and abs(ext1[1] / ext0[1] - 1) < 1e-6
        n = texproject._load(thin)[5]
        assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-3), "normals stay unit length after a scale"
        # colours drifted away from the drawings are pulled back
        import colorsys  # noqa: F401
        gltf, binary, _p, _f, _uv, _n, img_i = texproject._load(glb)
        img = texproject._image_array(gltf, binary, img_i).convert("RGB")
        arr = np.asarray(img).astype(np.float32)
        arr[..., 0] = np.clip(arr[..., 0] * 1.25 + 12, 0, 255)                   # push it orange
        arr[..., 2] = arr[..., 2] * 0.7
        from PIL import Image
        off = tmp / "orange.glb"
        texproject._write_glb(off, gltf, binary, {img_i: (texproject._png_bytes(Image.fromarray(arr.astype(np.uint8))),
                                                         "image/png")})
        fixed = tmp / "fixed.glb"
        r = texproject.match_drawing_colours(off, drawn, out=fixed)
        assert r["shifted"] and r["groups"] >= 1, r

        def mean_lab(path):
            g2, b2, _p2, _f2, _u2, _n2, i2 = texproject._load(path)
            px = np.asarray(texproject._image_array(g2, b2, i2).convert("RGB")).reshape(-1, 3).astype(np.float32)
            return texproject._lab(px[::97]).mean(axis=0)
        want, was, now = mean_lab(glb), mean_lab(off), mean_lab(fixed)
        assert np.linalg.norm(now - want) < 0.6 * np.linalg.norm(was - want), (want, was, now)
    print(f"  turning ok ({sc})")


def checks() -> None:
    import geomcheck
    import legs
    mesh3d.S = types.SimpleNamespace(_get=lambda j: None)
    state = {}
    legs.count_legs = lambda glb, want, other: state["lc"]
    geomcheck.surface_quality = lambda glb: state["sq"]
    job = {"params": {"expected_legs": 4, "description": "a boar standing on four legs"}}
    fine = {"roughness": 0.05, "problems": [], "note": "surface fine"}

    def run(lc, sq=fine):
        state.update(lc=lc, sq=sq)
        return mesh3d.build_checks(job, Path("x.glb"))
    c = run({"legs": 4, "reaching": 4, "stubs": 0, "extra": 0, "problems": [], "note": "4 legs"})
    assert not c["retry"] and not c["problems"]
    c = run({"legs": 4, "reaching": 3, "stubs": 1, "extra": 0, "problems": ["1 leg stops above the ground"], "note": ""})
    assert not c["retry"] and c["problems"], "a stub is a warning, not a rebuild"
    c = run({"legs": 3, "reaching": 3, "stubs": 0, "extra": 0, "problems": ["3 legs where 4 are expected"], "note": ""})
    assert not c["retry"], "one leg short is a warning"
    c = run({"legs": 6, "reaching": 6, "stubs": 0, "extra": 0, "problems": ["6 legs where 4 are expected"], "note": ""})
    assert c["retry"] == ["too many legs"]
    boar = {"legs": 4, "reaching": 4, "stubs": 0, "extra": 3, "problems": ["3 more leg-like parts"], "note": ""}
    c = run(boar)
    assert c["retry"] == ["too many legs"] and c["score"][1] == 3, "extra leg-like parts count as legs off"
    c2 = run({"legs": 2, "reaching": 2, "stubs": 0, "extra": 0, "problems": ["2 legs where 4 are expected"], "note": ""})
    assert c2["retry"] == ["too few legs"]
    c3 = run({"legs": 4, "reaching": 4, "stubs": 0, "extra": 0, "problems": [], "note": ""},
             {"roughness": 0.36, "problems": ["crumpled surface"], "note": ""})
    assert c3["retry"] == ["crumpled surface"]
    # scoring: the eight-hoofed boar loses to a four-legged build with one stub; a vision "unsure" counts
    stub = run({"legs": 4, "reaching": 3, "stubs": 1, "extra": 0, "problems": ["1 leg stops"], "note": ""})
    assert mesh3d._build_score(stub, None) < mesh3d._build_score(run(boar), None)
    good = run({"legs": 4, "reaching": 4, "stubs": 0, "extra": 0, "problems": [], "note": ""})
    unsure = (None, None, {"verdict": "unsure", "problems": [], "defects": [{"area": "tail", "what": "second tail"}]})
    assert mesh3d._build_score(good, unsure) == 2 and mesh3d._build_score(good, None) == 0
    assert mesh3d._build_score(c3, None) == 3
    # 5.38.2: a part that is a piece of its own, clear of the body (a tail on the ground beside the character)
    import trimesh
    body = trimesh.creation.box(extents=(0.6, 1.0, 0.5))
    tail = trimesh.creation.icosphere(subdivisions=2, radius=0.18)
    with tempfile.TemporaryDirectory() as d:
        def glb_of(*meshes, name="m.glb"):
            m = trimesh.util.concatenate(list(meshes))
            m.visual = trimesh.visual.TextureVisuals(
                uv=np.zeros((len(m.vertices), 2)),
                material=trimesh.visual.material.PBRMaterial(baseColorTexture=__import__("PIL.Image").Image.new(
                    "RGB", (8, 8), (120, 90, 60))))
            path = Path(d) / name
            m.export(str(path))
            return path
        apart = glb_of(body, tail.copy().apply_translation((0.6, -0.3, 0.0)), name="apart.glb")
        sp = texproject.separate_parts(apart)
        assert len(sp) == 1 and sp[0]["share"] > 0.05 and sp[0]["gap"] > 0.05, sp
        assert texproject.separate_parts(glb_of(body, tail.copy().apply_translation((0.35, -0.3, 0.0)))) == [], \
            "a part that pokes into the body is joined"
        assert texproject.separate_parts(glb_of(body)) == []
        crumb = trimesh.creation.icosphere(subdivisions=1, radius=0.03).apply_translation((0.6, 0.0, 0.0))
        assert texproject.separate_parts(glb_of(body, crumb)) == [], "a crumb is not a part"
        state.update(lc={"legs": 4, "reaching": 4, "stubs": 0, "extra": 0, "problems": [], "note": ""}, sq=fine)
        cs = mesh3d.build_checks(job, apart)
        assert cs["retry"] == ["separate part"] and "separate piece" in cs["problems"][0], cs
        assert mesh3d._build_score(cs, None) == 3 and mesh3d._build_score(good, None) == 0
    print("  checks and scoring ok")


def drawings() -> None:
    """The outline glow of elite concept art and the plan-coloured wing of a wings-spread view, on made-up pictures."""
    import cv2
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bg = np.full((512, 512, 3), (190, 190, 196), np.uint8)

        def body(colour):
            im = bg.copy()
            cv2.ellipse(im, (256, 280), (150, 110), 0, 0, 360, colour, -1)
            cv2.ellipse(im, (150, 200), (60, 50), 0, 0, 360, colour, -1)
            return im
        plain = body((120, 110, 100))
        m = (np.abs(plain.astype(int) - bg.astype(int)).max(axis=2) > 30).astype(np.uint8)
        halo = cv2.GaussianBlur(cv2.dilate(m, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 1.5)[..., None]
        glow = (bg * (1 - halo) + np.array((255, 205, 90)) * halo).astype(np.uint8)
        glow[m > 0] = plain[m > 0]
        Image.fromarray(glow).save(tmp / "glow.png")
        r = texproject.strip_rim_glow(tmp / "glow.png")
        after = np.asarray(Image.open(tmp / "glow.png"))
        left = (np.abs(after.astype(int) - bg.astype(int)).max(axis=2) > 30)
        assert r["stripped"] and r["ring"] > 0.8, r
        assert abs(int(left.sum()) - int(m.sum())) < 0.06 * m.sum(), "the drawing is back to its own outline"
        assert (after[m > 0] == plain[m > 0]).mean() > 0.97, "the body itself is untouched"
        Image.fromarray(plain).save(tmp / "plain.png")
        assert not texproject.strip_rim_glow(tmp / "plain.png")["stripped"]
        Image.fromarray(body((235, 200, 60))).save(tmp / "yellow.png")       # a yellow character has no ring
        assert not texproject.strip_rim_glow(tmp / "yellow.png")["stripped"]

        # a wings-spread view with one wing in rigging colours
        bird = bg.copy()
        cv2.ellipse(bird, (256, 256), (40, 80), 0, 0, 360, (120, 80, 50), -1)
        cv2.fillPoly(bird, [np.array([(216, 230), (40, 180), (60, 300)])], (140, 100, 60))
        clean = bird.copy()
        cv2.fillPoly(clean, [np.array([(296, 230), (472, 180), (452, 300)])], (140, 100, 60))
        cv2.fillPoly(bird, [np.array([(296, 230), (500, 170), (480, 310)])], (60, 120, 220))    # blue, and longer
        Image.fromarray(clean).save(tmp / "front.png")
        Image.fromarray(bird).save(tmp / "wings.png")
        r = texproject.mirror_clean_half(tmp / "wings.png", tmp / "front.png", out=tmp / "sym.png")
        assert r["mirrored"] and r["side"] == "right", r
        sym = np.asarray(Image.open(tmp / "sym.png")).astype(int)
        assert (np.abs(sym - np.array((60, 120, 220))).sum(axis=2) < 40).sum() == 0, "no plan colour left"
        assert np.abs(sym[:, 300:460] - sym[:, 52:212][:, ::-1]).mean() < 6, "the right wing mirrors the left"
        r = texproject.mirror_clean_half(tmp / "front.png", tmp / "front.png", out=tmp / "same.png")
        assert not r["mirrored"], "a clean picture is left alone"
    print("  drawings ok")


def agreement() -> None:
    """5.38.5: front and back drawings that disagree about a part do not both shape the model."""
    import tempfile
    from PIL import Image, ImageDraw
    import texproject
    tmp = Path(tempfile.mkdtemp())

    def figure(name, tail=None, wide=1.0):
        im = Image.new("RGB", (512, 512), (200, 200, 205))
        d = ImageDraw.Draw(im)
        d.ellipse((256 - 90 * wide, 140, 256 + 90 * wide, 470), fill=(110, 90, 70))     # body
        d.ellipse((196, 40, 316, 160), fill=(110, 90, 70))                              # head
        d.ellipse((170, 30, 215, 80), fill=(110, 90, 70))                               # ears
        d.ellipse((297, 30, 342, 80), fill=(110, 90, 70))
        if tail == "right":
            d.ellipse((330, 330, 470, 440), fill=(60, 50, 40))                          # a tail beside it
        im.save(tmp / f"{name}.png")
        return str(tmp / f"{name}.png")

    front, back_same, back_wider = figure("f"), figure("b"), figure("bw", wide=1.08)
    front_tail = figure("ft", tail="right")
    side = figure("s")
    r = texproject.mirror_agreement(front, back_same)
    assert not r["disagree"] and r["iou"] > 0.97, r
    assert not texproject.mirror_agreement(front, back_wider)["disagree"], "a few % of perspective is not a part"
    r = texproject.mirror_agreement(front_tail, back_same)
    assert r["disagree"] and r["part"]["in"] == "a" and r["part"]["x"] > 0.67 and r["part"]["y"] > 0.6, r
    # a front anchor keeps a back that agrees and leaves out one that does not
    kept, out, _n = texproject.shape_view_check({"front": front, "back": back_same, "left": side}, "front", ["back"])
    assert kept == ["back"] and not out
    kept, out, _n = texproject.shape_view_check({"front": front_tail, "back": back_same}, "front", ["back"])
    assert kept == [] and "bottom right" in out["back"], out
    # a side anchor leaves out the drawing that shows the extra part (5.38.6: it was always the back)
    kept, out, _n = texproject.shape_view_check({"front": front_tail, "back": back_same, "left": side}, "left",
                                                ["front", "back"])
    assert kept == ["back"] and list(out) == ["front"], (kept, out)
    # the anchor is never left out: with the front as anchor and the part in the front, the back goes
    kept, out, _n = texproject.shape_view_check({"front": front_tail, "back": back_same}, "front", ["back"])
    assert kept == [] and list(out) == ["back"], (kept, out)
    # "auto": a drawing with no partner to check against does not shape the model; a named one still does
    kept, out, _n = texproject.shape_view_check({"front": front, "left": side}, "left", ["front"], need_check=True)
    assert kept == [] and "no back drawing" in out["front"], (kept, out)
    kept, out, _n = texproject.shape_view_check({"front": front, "left": side}, "left", ["front"])
    assert kept == ["front"], kept
    print("  drawing agreement ok")


if __name__ == "__main__":
    agreement()
    drawings()
    graphs()
    turning(sys.argv[1:])
    checks()
    print("OK")
