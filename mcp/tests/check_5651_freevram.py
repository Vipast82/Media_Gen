"""5.65.1: every model is unloaded right before sampling with a model larger than the card (freevram.py)."""
import copy, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.makedirs(d + "/st/jobs", exist_ok=True); os.makedirs(d + "/out", exist_ok=True)
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
import server as S  # noqa: E402
import bodymotion as B  # noqa: E402
import freevram as F  # noqa: E402

SAMPLERS = ("SamplerCustom", "SamplerCustomAdvanced", "KSampler", "KSamplerAdvanced")


def prepared(graph):
    g = copy.deepcopy(graph)
    return g, F.add_free_vram(g), F.add_free_before_sampling(g)


def links_ok(g):
    for n in g.values():
        for v in n["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int):
                assert v[0] in g, v


dancer = B.build_dancer({"prompt": "x", "width": 480, "height": 832, "seconds": 5, "style": "street", "energy": "high",
                         "plan": "careful", "seed": 1}, "p", {"image": "a.png", "audio": "a.flac"})
g, dec, smp = prepared(dancer)
assert smp == 2, f"the global and the local pass each get one ({smp})"
links_ok(g)
for nid, n in g.items():
    if n["class_type"] in SAMPLERS:
        src = g[n["inputs"]["latent_image"][0]]
        assert src["class_type"] == F.NODE and src["_meta"]["title"] == "Free VRAM before sampling", nid
        made_by = g[src["inputs"]["value"][0]]["class_type"]
        assert made_by == "WanDancerVideo", f"the latent comes from the node that built the conditioning ({made_by})"
assert dec >= 1, "the steps before the decodes are still added"
assert sum(1 for n in g.values() if n["class_type"] == F.NODE) == dec + smp
assert F.add_free_before_sampling(g) == 0, "a second pass over the same graph adds nothing"

for name, graph, want in (
        ("scail2", B.build_scail2({"prompt": "x", "width": 480, "height": 832, "length": 81, "seed": 3}, "p",
                                  {"image": "p.png", "pose": "c.mp4"}), "WanSCAILToVideo"),
        ("animate2", B.build_animate2({"prompt": "x", "width": 480, "height": 832, "length": 77, "seed": 3}, "p",
                                      {"image": "p.png", "pose": "c.mp4"}), "WanAnimate2ToVideo")):
    g, dec, smp = prepared(graph)
    assert smp == 1, (name, smp)
    links_ok(g)
    s = next(n for n in g.values() if n["class_type"] in SAMPLERS)
    f = g[s["inputs"]["latent_image"][0]]
    assert f["class_type"] == F.NODE and g[f["inputs"]["value"][0]]["class_type"] == want, name

# a model that fits the card is left alone: unloading its text encoder for every prompt would cost more than it gives
small = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux3-image-klein-int8-convrot.safetensors"}},
         "2": {"class_type": "EmptyLatentImage", "inputs": {}},
         "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "latent_image": ["2", 0]}}}
assert F.add_free_before_sampling(small) == 0 and small["3"]["inputs"]["latent_image"] == ["2", 0]
big = copy.deepcopy(small); big["1"]["inputs"]["unet_name"] = "Wan2.2_Dancer_14B_global_fp8_scaled.safetensors"
assert F.add_free_before_sampling(big) == 1 and big[big["3"]["inputs"]["latent_image"][0]]["class_type"] == F.NODE
os.environ["FREE_BEFORE_SAMPLING_MODELS"] = "flux3-image-klein"
try:
    assert F.add_free_before_sampling(copy.deepcopy(small)) == 1, "another model can be named in the environment"
finally:
    del os.environ["FREE_BEFORE_SAMPLING_MODELS"]
# 5.65.2: off by default (it gave nothing when measured: 499 s and 467 s against 454 s for a Wan Animate 2 window)
assert F.sampling_enabled() is False
os.environ["FREE_BEFORE_SAMPLING"] = "1"
try:
    assert F.sampling_enabled() is True
finally:
    del os.environ["FREE_BEFORE_SAMPLING"]
src = open(S.__file__).read()
assert "freevram.add_free_before_sampling(graph) if freevram.sampling_enabled() else 0" in src
print("check_5651_freevram: all passed")
