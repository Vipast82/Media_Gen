"""5.62.2: ComfyUI-MediaGen's /mediagen/release_ram logic against stand-ins for ComfyUI's queue and memory manager."""
import sys, types, threading, time, importlib.util, os
calls = []
torch = types.ModuleType("torch"); torch.Tensor = object
torch.cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: calls.append("empty_cache"))
torch._C = types.SimpleNamespace(_host_emptyCache=lambda: calls.append("host_empty"))
sys.modules["torch"] = torch
api = types.ModuleType("comfy_api.latest")
class _IO:
    ComfyNode = object
    class Schema:  # noqa: D401
        def __init__(self, **k): pass
    AnyType = types.SimpleNamespace(Input=lambda *a, **k: None, Output=lambda *a, **k: None)
api.IO = _IO; api.ComfyExtension = object; api.Types = types.SimpleNamespace()
sys.modules["comfy_api"] = types.ModuleType("comfy_api"); sys.modules["comfy_api.latest"] = api
te = types.ModuleType("typing_extensions"); te.override = lambda f: f; sys.modules["typing_extensions"] = te
mm = types.ModuleType("comfy.model_management")
mm.unload_all_models = lambda: calls.append("unload_here"); mm.soft_empty_cache = lambda *a: calls.append("soft_empty")
sys.modules["comfy"] = types.ModuleType("comfy"); sys.modules["comfy.model_management"] = mm

class Q:
    def __init__(self): self.flags = {}; self.running = []
    def get_current_queue(self): return self.running, []
    def set_flag(self, k, v): self.flags[k] = v
class Routes:
    def __init__(self): self.paths = {}
    def post(self, path):
        def deco(f): self.paths[path] = f; return f
        return deco
q = Q(); routes = Routes()
srv = types.ModuleType("server"); srv.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(prompt_queue=q, routes=routes))
sys.modules["server"] = srv
aio = types.ModuleType("aiohttp"); aio.web = types.SimpleNamespace(json_response=lambda d, status=200: (status, d)); sys.modules["aiohttp"] = aio

p = os.path.join(os.path.dirname(__file__), "..", "..", "comfyui", "addons", "ComfyUI-MediaGen", "__init__.py")
spec = importlib.util.spec_from_file_location("cmg", p); cmg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cmg)
assert "/mediagen/release_ram" in routes.paths, routes.paths

# the worker takes the flags (as ComfyUI's prompt_worker does with get_flags(reset=True))
def worker():
    time.sleep(0.3); q.flags.clear()
threading.Thread(target=worker).start()
rep = cmg.release_ram(wait_s=5)
assert rep["ok"] and "models unloaded and node cache cleared" in rep["steps"], rep
assert "host_empty" in calls and "unload_here" not in calls, calls
assert any(s.startswith("heap trimmed") or s.startswith("malloc_trim") for s in rep["steps"])
# the worker does not answer: unloaded here
calls.clear(); rep = cmg.release_ram(wait_s=0.5)
assert "unload_here" in calls and "did not take" in rep["steps"][0], rep
# refused while a prompt runs
q.flags.clear(); q.running = [("x",)]
try:
    cmg.release_ram(); raise SystemExit("should refuse")
except RuntimeError:
    pass
import asyncio
status, body = asyncio.run(routes.paths["/mediagen/release_ram"](None))
assert status == 409 and not body["ok"], (status, body)
print("release_ram checks ok")

# media-mcp side: the idle timer asks for the RAM release, falls back to /free on an older image; stages use /free
sys.modules.pop("server", None)
for m in ("torch", "comfy", "comfy.model_management", "aiohttp", "typing_extensions", "comfy_api", "comfy_api.latest"):
    sys.modules.pop(m, None)
import tempfile, pathlib
_t = pathlib.Path(tempfile.mkdtemp()); os.environ.update(STATE_DIR=str(_t / "s"), OUTPUT_ROOT=str(_t / "o"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import server as S  # noqa: E402
class R:
    def __init__(self, code, js=None): self.status_code = code; self._js = js or {}
    def json(self): return self._js
class C:
    def __init__(self, codes): self.codes = codes; self.paths = []
    def post(self, path, **k):
        self.paths.append(path); return R(self.codes.get(path, 200), {"rss_before_gb": 27.0, "rss_after_gb": 3.0})
c = C({}); S._comfy_free(c); assert c.paths == ["/free"], c.paths
c = C({}); S._comfy_free(c, release_ram=True); assert c.paths == ["/mediagen/release_ram"], c.paths
c = C({"/mediagen/release_ram": 404}); S._comfy_free(c, release_ram=True); assert c.paths == ["/mediagen/release_ram", "/free"]
c = C({"/mediagen/release_ram": 409}); S._comfy_free(c, release_ram=True); assert c.paths == ["/mediagen/release_ram"]
src = open(os.path.join(os.path.dirname(__file__), "..", "build", "server.py")).read()
assert "_comfy_free(client, release_ram=True)" in src
ui = open(os.path.join(os.path.dirname(__file__), "..", "build", "ui", "index.html")).read()
assert 'id="release"' in ui and "/api/comfy/release" in ui
print("media-mcp release checks ok")
