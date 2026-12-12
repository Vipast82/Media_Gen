"""5.45.8: INT8 attention pass on video models (polish.add_attention)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import polish
import engines26 as E

ok = 0
def check(c, msg):
    global ok
    assert c, msg
    ok += 1

g = E.build_infinitetalk({"prompt": "x", "length": 81, "seed": 1, "resolution": "480p_vertical"}, "p",
                         {"audio": "a.wav", "image": "i.png"})
have = lambda c: True
n = polish.polish(g, have, lambda c, i: ["pytorch attention", "comfy kitchen attention"])
att = [k for k, v in g.items() if v.get("class_type") == "ModelAttentionBackend"]
check(len(att) == 1, "one attention node")
check(g["179"]["inputs"]["model"] == [att[0], 0], "LoRA reads the patched model")
check(g[att[0]]["inputs"]["model"] == ["13", 0], "attention reads the UNET")
check(any("INT8" in x for x in n), "note written")
g2 = E.build_infinitetalk({"prompt": "x", "length": 81, "seed": 1}, "p", {"audio": "a.wav", "image": "i.png"})
polish.polish(g2, have, lambda c, i: ["pytorch attention"])
check(not any(v.get("class_type") == "ModelAttentionBackend" for v in g2.values()), "not installed: untouched")
g3 = E.build_infinitetalk({"prompt": "x", "length": 81, "seed": 1}, "p", {"audio": "a.wav", "image": "i.png"})
polish.polish(g3, have)
check(not any(v.get("class_type") == "ModelAttentionBackend" for v in g3.values()), "no options callback: untouched")
os.environ["ATTN_BACKEND"] = "off"
g4 = E.build_infinitetalk({"prompt": "x", "length": 81, "seed": 1}, "p", {"audio": "a.wav", "image": "i.png"})
polish.polish(g4, have, lambda c, i: ["comfy kitchen attention"])
check(not any(v.get("class_type") == "ModelAttentionBackend" for v in g4.values()), "off: untouched")
os.environ["ATTN_BACKEND"] = "auto"
img = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-3-klein.safetensors"}},
       "2": {"class_type": "KSampler", "inputs": {"model": ["1", 0]}}}
polish.polish(img, have, lambda c, i: ["comfy kitchen attention"])
check(img["2"]["inputs"]["model"] == ["1", 0], "picture models stay on PyTorch attention")
print(f"check_5458: {ok} checks passed")
