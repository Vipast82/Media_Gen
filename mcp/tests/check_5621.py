"""5.62.1: the UltraTex bake is reduced to its final size before the blends (memory), each clean-up step has a label,
and the clay picture step's label says what it is for."""
import os, sys, inspect, tempfile, pathlib
_tmp = pathlib.Path(tempfile.mkdtemp())
os.environ.update(STATE_DIR=str(_tmp / "state"), OUTPUT_ROOT=str(_tmp / "out"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import mesh3d  # noqa: E402

src = inspect.getsource(mesh3d._ultratex_paint)
i_resize, i_hybrid = src.find("resize_colour_map"), src.find("hybrid_with(")
assert 0 < i_resize < i_hybrid, "the bake must be reduced before the blend"
assert src.count("resize_colour_map") == 1, "reduced once"
for label in ("reducing the baked colour map", "blending with the Hi3D paint", "repainting detail",
              "mending the texture seams"):
    assert label in src, label
print("  resize before blend, labels ok")
clay = inspect.getsource(mesh3d._ensure_clay)
assert "\"refiner\"" in clay and "\"shape\" if use" in clay and "Direct3D-V3 refine" in clay
print("  clay label ok")
print("5.62.1 checks ok")

# the 1536 thin-sheet warning: flagged, not rebuilt; 1024 and feathery thin with a crumpled surface are left alone
import geomcheck, legs, texproject  # noqa: E402
legs.count_legs = lambda *a, **k: None
texproject.separate_parts = lambda *a, **k: []
def run(detail, thin, refiner="direct3d_native", problems=()):
    geomcheck.surface_quality = lambda g: {"thin_sheet_share": thin, "problems": list(problems), "note": "surface"}
    return mesh3d.build_checks({"params": {"refiner": refiner, "detail": detail}}, pathlib.Path("x.glb"))
r = run("1536", 0.52)
assert any("1536 Direct3D-V3 refine" in x for x in r["problems"]) and not r["retry"], r
assert not run("1024", 0.52)["problems"]
assert not run("1536", 0.10)["problems"]
assert not run("1536", 0.52, refiner="hi3d")["problems"]
assert not any("1536 Direct3D" in x for x in run("1536", 0.52, problems=["crumpled"])["problems"])
print("  1536 thin-sheet warning ok")
