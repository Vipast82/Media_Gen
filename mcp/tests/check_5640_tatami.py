"""5.64.0: Comfy Tatami for generate_texture. The graph is ComfyUI's image_tatami_i2mat template; the node inputs are
the ones the running ComfyUI 0.49.0 reported (/object_info, 2026-12-23)."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.makedirs(d + "/st/jobs", exist_ok=True); os.makedirs(d + "/out", exist_ok=True)
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import server as S  # noqa: E402,F401
import gameassets as G  # noqa: E402
import requirements as R  # noqa: E402

# what each node takes on the server (required inputs only), as read from /object_info
NODES = {"LoadImage": {"image"}, "UNETLoader": {"unet_name", "weight_dtype"}, "SeamlessTiling": {"model", "tile_x", "tile_y"},
         "ModelSamplingAuraFlow": {"model", "shift", "sampling"}, "DisableNoise": set(), "KSamplerSelect": {"sampler_name"},
         "ManualSigmas": {"sigmas"}, "VAELoader": {"vae_name"}, "SeamlessTilingVAE": {"vae", "tile_x", "tile_y"},
         "VAEEncode": {"pixels", "vae"}, "ConditioningLoader": {"conditioning_name"},
         "LoraLoaderModelOnly": {"model", "lora_name", "strength_model"}, "BasicGuider": {"model", "conditioning"},
         "SamplerCustomAdvanced": {"noise", "guider", "sampler", "sigmas", "latent_image"}, "VAEDecode": {"samples", "vae"},
         "MarigoldV2PostProcess": {"image", "prediction"}, "SaveImage": {"images", "filename_prefix"}}
g = G.build_tatami({"tile": True}, "mcp/j1/tatami", {"image": "t.png"})
for k, n in g.items():
    assert n["class_type"] in NODES and set(n["inputs"]) == NODES[n["class_type"]], (k, n)
    for v in n["inputs"].values():                       # every link points at a node of the graph
        if isinstance(v, list):
            assert v[0] in g and v[1] == 0, (k, v)
count = lambda c: sum(1 for n in g.values() if n["class_type"] == c)
assert count("LoraLoaderModelOnly") == 5 and count("SamplerCustomAdvanced") == 5 and count("SaveImage") == 5
assert count("VAELoader") == 3 and count("ConditioningLoader") == 3 and count("VAEEncode") == 3 and count("UNETLoader") == 1
assert count("MarigoldV2PostProcess") == 3
# one deterministic step: no noise, sigmas 0.5 -> 0, shift 1.73 in the image-to-image mode, no text encoder anywhere
assert g["7"]["inputs"]["sigmas"] == "0.5, 0" and g["4"]["inputs"] == {"model": ["3", 0], "shift": 1.73, "sampling": "img_to_img_velocity"}
assert not any("CLIP" in n["class_type"] for n in g.values())
# each map: its LoRA, its family's conditioning and VAE (encode and decode through the same tiling VAE), its post step
pair = {"basecolor": ("albedo", "albedo"), "roughness": ("albedo", None), "ao": ("depth", None), "height": ("depth", "depth"),
        "normal": ("normals", "normals")}
for m, (fam, post) in pair.items():
    assert g[f"l_{m}"]["inputs"]["lora_name"] == f"comfy_tatami_{m}.safetensors" and g[f"l_{m}"]["inputs"]["model"] == ["4", 0]
    assert g[f"g_{m}"]["inputs"]["conditioning"] == [f"c_{fam}", 0]
    assert g[f"s_{m}"]["inputs"]["latent_image"] == [f"e_{fam}", 0] and g[f"d_{m}"]["inputs"]["vae"] == [f"t_{fam}", 0]
    assert (f"p_{m}" in g) == bool(post) and (not post or g[f"p_{m}"]["inputs"]["prediction"] == post)
    assert g[f"o_{m}"]["inputs"]["filename_prefix"] == f"mcp/j1/tatami_{m}"
assert g["c_depth"]["inputs"]["conditioning_name"] == "marigold_v2_depth_conditioning.safetensors"
assert g["v_depth"]["inputs"]["vae_name"] == "marigold_v2_depth_log_stage2_vae.safetensors"
# a picture that does not wrap: tiling off on the model and on every VAE
g2 = G.build_tatami({"tile": False}, "p", {"image": "t.png"})
assert all(n["inputs"]["tile_x"] is False and n["inputs"]["tile_y"] is False for n in g2.values() if n["class_type"].startswith("SeamlessTiling"))
# the files: every name the graph uses is in the catalogue, in the folder its loader reads, at the repo's own path
used = {n["inputs"][k] for n in g.values() for k in ("unet_name", "lora_name", "vae_name", "conditioning_name") if k in n["inputs"]}
assert used == set(R.SETS["tatami"]) and len(used) == 12
folder = {"unet_name": "diffusion_models", "lora_name": "loras", "vae_name": "vae", "conditioning_name": "embeddings"}
for n in g.values():
    for k, f in folder.items():
        if k in n["inputs"]:
            src = R.SOURCES[n["inputs"][k]]
            assert src[0] == f and src[1] == "Comfy-Org/Comfy-Tatami" and src[2] == f"{f}/{n['inputs'][k]}", src
assert "tatami" in R.SET_LABELS
assert "tatami" in R.needs("generate_texture", {})["optional"] and "tatami" in R.needs("generate_texture", {"maps": "learned"})["required"]
assert "tatami" not in R.needs("generate_texture", {"maps": "learned"})["optional"]
# the maps into this tool's own form: DirectX normal -> OpenGL (green turned over), metalness kept, sizes matched
w = d + "/w"; os.makedirs(w)
Image.new("RGB", (64, 64), (200, 150, 100)).save(w + "/basecolor.png")
Image.new("L", (64, 64), 128).save(w + "/roughness.png"); Image.new("L", (64, 64), 230).save(w + "/ao.png")
Image.new("L", (32, 32), 64).save(w + "/height.png")
Image.new("RGB", (64, 64), (128, 200, 240)).save(w + "/normal.png")          # green above the middle: +Y in DirectX = down
derived = {k: np.zeros((64, 64, 3)) if k in ("color", "normal") else np.full((64, 64), 0.25) for k in ("color", "normal", "roughness", "ao", "height", "metalness")}
out = G.learned_maps({m: w + f"/{m}.png" for m in G.TATAMI_MAPS}, derived)
assert set(out) == set(derived) and all(out[k].shape[:2] == (64, 64) for k in out)
assert out["normal"][0, 0, 1] < 0.5 < out["normal"][0, 0, 2] and abs(out["normal"][0, 0, 0] - 0.5) < 0.02      # green turned over
nv = out["normal"][0, 0] * 2 - 1
assert abs(np.linalg.norm(nv) - 1) < 0.02
assert abs(out["roughness"][3, 3] - 128 / 255) < 0.01 and abs(out["height"][5, 5] - 64 / 255) < 0.02 and out["metalness"][0, 0] == 0.25
assert abs(out["color"][0, 0, 0] - 200 / 255) < 0.01
steep = G.learned_maps({m: w + f"/{m}.png" for m in G.TATAMI_MAPS}, derived, 2.0)
assert steep["normal"][0, 0, 1] < out["normal"][0, 0, 1]                     # a stronger normal leans further
assert G.tatami_installed() is False                                        # no models folder here: derived maps
print("check_5640_tatami: all passed")
