"""5.38.0: UltraTex paints colour only, from the front drawing plus the side and back drawings that match the model.

Checks, without ComfyUI: the graphs (no metallic/roughness pass, extra references wired by UltraTex's view names),
fit_extras (a matching side drawing goes in, a mirrored or mismatching one stays out with a note) and
texproject.make_matte (non-metal material, metallic map taken off) on a real GLB when one is at hand.

Run: python3 mcp/tests/check_ultratex_refs.py [model.glb]"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import texproject  # noqa: E402
import ultratex  # noqa: E402


def side_shape(flip: bool = False, size: int = 1024) -> Image.Image:
    """A side drawing on a grey background: a long body with the head at the image's left (the model's left side as
    its +X camera sees it), a tail at the right."""
    img = Image.new("RGB", (size, size), (200, 200, 205))
    d = ImageDraw.Draw(img)
    d.ellipse((260, 420, 820, 640), fill=(150, 90, 40))          # body
    d.ellipse((140, 330, 330, 500), fill=(170, 110, 60))         # head, left
    d.polygon([(800, 500), (930, 380), (900, 540)], fill=(120, 70, 30))   # tail, right
    for x in (320, 420, 660, 750):
        d.rectangle((x, 620, x + 46, 760), fill=(130, 80, 35))
    return img.transpose(Image.FLIP_LEFT_RIGHT) if flip else img


def main() -> None:
    # graphs
    names = {"mesh": "m.glb", "reference": "r.png", "reference_mask": "k.png"}
    g = ultratex.build({"variant": "int8"}, "p", names)
    classes = [n["class_type"] for n in g.values()]
    assert classes.count("KSampler") == 1, "one sampler pass (colour only)"
    assert "SplitImageChannels" not in classes and "metallic_roughness_lora" not in str(g), "no metallic/roughness pass"
    assert set(g["50"]["inputs"]) == {"mesh", "base_color"}, g["50"]["inputs"]
    assert g["27"]["inputs"]["extra_views"] == "off"
    g = ultratex.build({"variant": "int8"}, "p", {**names, "extra": {"right": "a.png", "back": "b.png", "junk": "c.png"}})
    ins = g["27"]["inputs"]
    assert ins["extra_views"] == "on" and set(k for k in ins if k.startswith("extra_views.")) == {
        "extra_views.right", "extra_views.back"}, ins
    f = ultratex.build_frame({}, "p", {"mesh": "m.glb"})
    assert f["7"]["inputs"]["count"] == 4 and f["4"]["inputs"]["camera_info"] == ["7", 0]
    assert not any("metallic_roughness_lora" in f for f in ultratex.files())

    # fitting the side drawings: the +X camera ("right" for UltraTex) shows the model's left side
    assert ultratex.DRAWING_FOR == {"right": "left", "back": "back", "left": "right"}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        left = tmp / "left.png"
        side_shape().save(left)
        wrong = tmp / "wrong.png"
        side_shape(flip=True).save(wrong)
        sil = np.asarray(texproject._drawing_mask(np.asarray(side_shape().resize((768, 768)))))
        canvas = np.zeros((1024, 1024), bool)
        canvas[128:896, 128:896] = sil                      # the model's silhouette, smaller and centred
        fitted, ious, notes = ultratex.fit_extras({"left": str(left)}, {"right": canvas}, tmp)
        assert "right" in fitted and ious["left"] > 0.9 and not notes, (fitted, ious, notes)
        got = np.asarray(Image.open(fitted["right"]).convert("RGB")).astype(int)
        inside = (np.abs(got - 255).sum(axis=2) > 30)
        assert ultratex._iou(inside, canvas) > 0.85, "the fitted drawing sits on the silhouette"
        fitted, ious, notes = ultratex.fit_extras({"left": str(wrong)}, {"right": canvas}, tmp)
        assert not fitted and notes and "other way" in notes[0], (fitted, notes)
        blob = np.zeros((1024, 1024), bool)
        blob[300:700, 450:560] = True                       # an upright silhouette: the side drawing does not fit
        fitted, ious, notes = ultratex.fit_extras({"left": str(left)}, {"right": blob}, tmp)
        assert not fitted and notes and "does not match" in notes[0], (fitted, ious, notes)
        # stretch: a drawing 10 % too long still meets the silhouette's box
        wide = side_shape().resize((1126, 1024))
        wide.save(tmp / "wide.png")
        fitted, ious, notes = ultratex.fit_extras({"left": str(tmp / "wide.png")}, {"right": canvas}, tmp)
        assert "right" in fitted and ious["left"] > 0.85, (ious, notes)

        # 5.38.2: a model that is the same on both sides takes the side drawing, mirrored, for the other flank
        sym = np.zeros((1024, 1024), bool)
        sym[200:800, 300:724] = True
        mir = canvas[:, ::-1]
        both = {"front": sym, "back": sym, "right": canvas, "left": mir}
        fitted, ious, notes = ultratex.fit_extras({"left": str(left)}, both, tmp)
        assert set(fitted) == {"right", "left"} and "right" in ious, (fitted, ious, notes)
        assert any("mirrored" in n and "right side too" in n for n in notes), notes
        got = np.asarray(Image.open(fitted["left"]).convert("RGB")).astype(int)
        assert ultratex._iou(np.abs(got - 255).sum(axis=2) > 30, mir) > 0.85, "the mirrored drawing sits on the flank"
        lop = sym.copy()
        lop[500:800, 724:900] = True                        # a tail out to one side: not the same on both sides
        fitted, ious, notes = ultratex.fit_extras({"left": str(left)}, {**both, "front": lop, "back": lop[:, ::-1]},
                                                  tmp)
        assert set(fitted) == {"right"} and not notes, (fitted, notes)
        fitted, ious, notes = ultratex.fit_extras({"left": str(left)}, both, tmp, top_sym=0.6)
        assert set(fitted) == {"right"}, "a model lopsided from above keeps Hi3D on the undrawn flank"
        assert ultratex._mirror_iou(sym) > 0.99 and ultratex._mirror_iou(lop) < 0.9 and ultratex._mirror_iou(None) == 0
        # 5.39.0: a one-sided part in the description (the Elephant's monocle) is not mirrored onto the other side
        fitted, ious, notes = ultratex.fit_extras({"left": str(left)}, both, tmp, one_sided="monocle")
        assert set(fitted) == {"right"} and any("one-sided" in n for n in notes), (fitted, notes)
        assert ultratex.one_sided_part("a stylised elephant, small top hat, gold monocle") == "monocle"
        assert ultratex.one_sided_part("a bear in a vest and sunglasses") is None

        # matte material
        glb = Path(sys.argv[1]) if len(sys.argv) > 1 else None
        if glb and glb.is_file():
            out = tmp / "matte.glb"
            r = texproject.make_matte(glb, out=out)
            gltf, _ = texproject._read_glb(out)
            for mat in gltf["materials"]:
                pbr = mat["pbrMetallicRoughness"]
                assert pbr["metallicFactor"] == 0.0 and "metallicRoughnessTexture" not in pbr, pbr
                assert "baseColorTexture" in pbr
            texproject._load(out)                           # still a readable, textured model
            print(f"  matte: {r}")
        else:
            print("  matte: skipped (no GLB given)")
    print("OK")


if __name__ == "__main__":
    main()
