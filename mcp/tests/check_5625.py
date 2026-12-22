"""5.62.5: a character sheet's views and takes in one ComfyUI prompt (same pictures, models loaded once), falling back
to one by one; a 3D assembly waits for the prompt LLM instead of failing when it is briefly away."""
import os, sys, tempfile, pathlib
_t = pathlib.Path(tempfile.mkdtemp()); os.environ.update(STATE_DIR=str(_t / "s"), OUTPUT_ROOT=str(_t / "o"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import httpx
from PIL import Image
import server as S, gameassets as G  # noqa: E402
(S.STATE_DIR / "jobs").mkdir(parents=True, exist_ok=True)
shots = [(f"<sks> {v} view", 50 + 7919 * k) for v in ("front", "right", "back") for k in range(2)]
g = G.build_qwen_angles({"shots": shots}, "mcp/x/views", {"image": "a.png"})
for nid, n in g.items():                                   # every link points at a node that exists
    for v in n["inputs"].values():
        if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
            assert v[0] in g, (nid, v)
kinds = [n["class_type"] for n in g.values()]
assert kinds.count("KSampler") == 6 and kinds.count("VAEDecode") == 1 and kinds.count("SaveImage") == 1
assert [g[f"s{i}"]["inputs"]["seed"] for i in range(6)] == [s for _, s in shots]
one = G.build_qwen_angle({"prompt": shots[0][0], "seed": 50}, "x", {"image": "a.png"})["15"]["inputs"]
assert all(g["s0"]["inputs"][k] == one[k] for k in one if k not in ("positive", "seed"))
rng = [n["inputs"] for n in g.values() if n["class_type"] == "ConditioningSetTimestepRange"]
assert len(rng) == 3 and all(r["start"] == r["end"] == 1.0 for r in rng), "0.0 is active on a flow model's first step"
def text_of(i):                                            # the prompt that is really sampled for shot i
    return g[g[g[g[f"s{i}"]["inputs"]["positive"][0]]["inputs"]["conditioning_1"][0]]["inputs"]["conditioning"][0]]["inputs"]["prompt"]
assert [text_of(i) for i in range(6)] == [t for t, _ in shots]
order, link = [], g["16"]["inputs"]["samples"][0]          # batch order = shot order
while link.startswith("b"):
    order.append(g[link]["inputs"]["samples2"][0]); link = g[link]["inputs"]["samples1"][0]
assert [link] + order[::-1] == [f"s{i}" for i in range(6)]
print("  batch graph ok")

src = _t / "a.png"; Image.new("RGB", (8, 8)).save(src)
def job(jid):
    S._save({"id": jid, "tool": "create_character_sheet", "kind": "image", "name": "t", "status": "running", "params": {}}) \
        if hasattr(S, "_save") else S._JOBS.__setitem__(jid, {"id": jid, "status": "running", "params": {}})
steps, calls = {}, []
G._steps = lambda jid: dict(steps)
G._remember = lambda jid, key, path: steps.__setitem__(key, str(path))
G._progress = lambda *a, **k: None
work = _t / "w"; work.mkdir()
G._studio = lambda: type("St", (), {"_cancelled": staticmethod(lambda j: False), "_work": staticmethod(lambda j: work)})
S._update = lambda *a, **k: None
S._comfy_upload = lambda c, f, n: n
S._take = lambda item, dest: Image.new("RGB", (8, 8), item["c"]).save(dest)
def ex(client, jid, key, make):
    n = sum(x["class_type"] == "KSampler" for x in make().values()); calls.append(n)
    return {"n": n}
S._comfy_exec = ex
S._outputs = lambda e, kind: [{"c": (i, 0, 0)} for i in range(e["n"])]
todo = [(f"k{i}", f"view {i // 2}", i) for i in range(10)]
G._draw_sheet_views(None, "j1", todo, str(src))
assert calls == [8, 2] and len(steps) == 10, (calls, len(steps))
assert Image.open(steps["k3"]).getpixel((0, 0)) == (3, 0, 0) and Image.open(steps["k9"]).getpixel((0, 0)) == (1, 0, 0)
calls.clear(); G._draw_sheet_views(None, "j1", todo, str(src)); assert calls == [], "drawn ones are not drawn again"
steps.clear()
S._outputs = lambda e, kind: [{"c": (0, 0, 0)}]            # ComfyUI saved too few: nothing remembered, one by one
G._draw_sheet_views(None, "j1", todo, str(src)); assert not steps
def boom(*a): raise S.JobCancelled()
S._comfy_exec = boom
try:
    G._draw_sheet_views(None, "j1", todo, str(src)); raise SystemExit("cancel must pass through")
except S.JobCancelled:
    pass
print("  sheet batches ok")

S._get = lambda jid: {"id": jid, "status": "running", "progress": "planning"}
S.time = type("T", (), {"time": staticmethod(iter(range(0, 10 ** 6, 5)).__next__), "sleep": staticmethod(lambda s: None)})
tries, ups = [], iter([False, True])
def ask():
    tries.append(1)
    if len(tries) == 1:
        raise httpx.ConnectError("[Errno 111] Connection refused")
    return "plan"
def models(url, **k):
    if not next(ups): raise httpx.ConnectError("down")
    return type("R", (), {"raise_for_status": lambda self: None})()
real = httpx.get; httpx.get = models
assert S.with_llm("j", ask) == "plan" and len(tries) == 2
def down(*a, **k): raise httpx.ConnectError("down")
httpx.get = down
try:
    S.with_llm("j", lambda: down()); raise SystemExit("should give up")
except RuntimeError as exc:
    assert "did not come back" in str(exc)
try:                                                        # other errors are not waited on
    S.with_llm("j", lambda: (_ for _ in ()).throw(ValueError("bad plan"))); raise SystemExit("should raise")
except ValueError:
    pass
httpx.get = real
print("5.62.5 checks ok")
