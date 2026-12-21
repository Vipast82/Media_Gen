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
