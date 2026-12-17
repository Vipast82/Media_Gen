"""5.47.0: bakecheck reads a game model's maps and UV layout, and takes a broken normal / AO map off the material."""
import os, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import trimesh
import bakecheck as B
ok = 0
def check(c, msg):
    global ok
    assert c, msg
    ok += 1
tmp = Path(tempfile.mkdtemp())


def make(name, colour, normal, ao):
    m = trimesh.creation.icosphere(subdivisions=3)
    m = m.unwrap() if hasattr(m, "unwrap") else m
    if getattr(m.visual, "uv", None) is None:
        # spherical UVs, cut per face so every face is its own island-ish
        v = m.vertices
        uv = np.stack([0.5 + np.arctan2(v[:, 2], v[:, 0]) / (2 * np.pi), 0.5 - np.arcsin(np.clip(v[:, 1], -1, 1)) / np.pi], 1)
        m.visual = trimesh.visual.TextureVisuals(uv=uv)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(colour),
                                              normalTexture=Image.fromarray(normal),
                                              occlusionTexture=Image.fromarray(ao))
    m.visual = trimesh.visual.TextureVisuals(uv=m.visual.uv, material=mat)
    p = tmp / name
    m.export(p)
    return p


rng = np.random.default_rng(0)
S = 256
good_col = (rng.random((S, S, 3)) * 255).astype(np.uint8)
good_nrm = np.zeros((S, S, 3), np.uint8); good_nrm[...] = (128, 128, 255)
good_nrm[..., 0] = (128 + 20 * np.sin(np.arange(S) / 9))[None, :].astype(np.uint8)
good_ao = np.full((S, S, 3), 200, np.uint8); good_ao[::7] = 150
p = make("good.glb", good_col, good_nrm, good_ao)
r = B.check(p)
check(r["uv"] and r["uv"]["islands"] >= 1 and 0 < r["uv"]["coverage"] <= 1, f"uv stats read {r['uv']}")
check(not r["problems"], f"good maps pass ({r['problems']})")
bad_nrm = np.zeros((S, S, 3), np.uint8); bad_nrm[...] = (128, 128, 20)            # pointing into the surface
bad_ao = np.full((S, S, 3), 5, np.uint8)                                         # black
p2 = make("bad.glb", good_col, bad_nrm, bad_ao)
r2 = B.check(p2, repair=True)
check(any("flipped" in x for x in r2["problems"]), f"flipped normal map found {r2['problems']}")
check(any("black" in x for x in r2["problems"]), "black AO found")
check(set(r2["removed"]) == {"normal", "occlusion"}, f"both taken off ({r2['removed']})")
r3 = B.check(p2)
check("normal" not in r3["maps"] and "occlusion" not in r3["maps"], "the repaired GLB has no normal / AO map")
flat = np.full((S, S, 3), 128, np.uint8)
r4 = B.check(make("flat.glb", flat, good_nrm, good_ao))
check(any("flat colour" in x or "empty" in x for x in r4["problems"]), f"flat colour map found {r4['problems']}")
check("islands" in (B.summary(r) or ""), "summary line")
# 5.51: the AO goes into the colour map (Roblox has no AO slot) and comes off the material
col_flat = np.full((S, S, 3), 200, np.uint8)
ao_half = np.full((S, S, 3), 255, np.uint8); ao_half[:, : S // 2] = 0
p5 = make("ao.glb", col_flat, good_nrm, ao_half)
note = B.ao_into_colour(p5, 0.5)
import texproject as T
g5, b5 = T._read_glb(p5)
mat5 = g5["materials"][0]
c5 = B._image(g5, b5, mat5["pbrMetallicRoughness"]["baseColorTexture"])
check(note and "occlusionTexture" not in mat5, "AO baked in and taken off the material")
check(abs(c5[:, : S // 4].mean() - 100 / 255) < 0.03 and abs(c5[:, -S // 4:].mean() - 200 / 255) < 0.03,
      f"occluded half darkened by the strength, open half kept ({c5[:, :S//4].mean():.3f}, {c5[:, -S//4:].mean():.3f})")
check(B.ao_into_colour(p5, 0.5) is None, "a second pass finds no AO and changes nothing")
check(B.ao_into_colour(p5, 0) is None, "AO_IN_COLOUR=0 turns it off")

print(f"check_bakecheck: {ok} checks passed")
