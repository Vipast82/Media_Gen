"""5.63.0 (code review of the server, findings S-02, S-08, S-09, S-10, S-32): the console API over HTTP.
- the library trash, the notice settings, the model usage list, the private tools' presets and model lists follow the
  private PIN;
- wrong passwords are limited overall, X-Real-IP is believed only from TRUSTED_PROXY, the table is pruned;
- MCP_TOKEN without GUI_PASSWORD no longer leaves POST /api/tools/<tool> open; /files and /upload check the Host
  when ALLOWED_HOSTS is a list;
- the job list and the overview copy only the jobs they show, off the event loop.
No network, no GPU. Run: d=$(mktemp -d); STATE_DIR=$d/st OUTPUT_ROOT=$d/out python3 mcp/tests/check_5630_console.py"""
import asyncio, json, logging, os, sys, threading, time, types
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
BASE = "http://192.0.2.9:8190"
os.environ.update(GUI_PASSWORD="", MCP_TOKEN="tok-test-5630", PUBLIC_BASE_URL=BASE, COMFY_URL="http://127.0.0.1:9",
                  SINGER_URL="", LEVO_URL="", PROMPT_LLM_URL="", TRUSTED_PROXY="192.0.2.2", LOGIN_MAX_HOUR="14",
                  WORKFLOW_DIR=str(REPO / "mcp" / "workflows"))
os.environ.pop("ALLOWED_HOSTS", None)
sys.path.insert(0, str(REPO / "mcp" / "build"))
import server as S  # noqa: E402
import private as P  # noqa: E402
import libtrash  # noqa: E402
import insight  # noqa: E402
import mcp_compat  # noqa: E402
from PIL import Image  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402
logging.disable(logging.CRITICAL)

ok = 0


def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1


S.load_state()
app = S.build_app()
S.create_library("secretlib", "private", "x")
P.change_pin("4821")
d = S.OUTPUT_ROOT / "secretlib" / "image"
d.mkdir(parents=True, exist_ok=True)


def private_job(jid: str, name: str) -> Path:
    f = d / f"{name}_{jid[:8]}.png"
    Image.new("RGB", (64, 64), (200, 10, 10)).save(f)
    job = {"id": jid, "tool": "generate_image", "workflow": "klein_t2i", "kind": "image", "library": "secretlib",
           "name": name, "model": "FLUX", "params": {"prompt": name.replace("_", " "), "seed": 1}, "status": "done",
           "created": S.now(), "finished": S.now(), "seq": 1, "files": {"png": S._url(f)}, "error": None}
    with S._lock:
        S._jobs[jid] = job
        S._save(job)
    return f


f1 = private_job("aaaaaaaa0001", "my_secret_prompt_words")
f2 = private_job("aaaaaaaa0002", "another_secret")
H = {"host": "192.0.2.9:8190", "x-mg": "1"}
_real_sleep = asyncio.sleep


async def _fast(_s, *a, **k):
    return await _real_sleep(0)

# a stand-in for requirements.py (the models folder is not mounted here): the routes' PIN handling is what is tested
rq = types.ModuleType("requirements")
rq.M = object()
rq.S = None
rq.PRIVATE_TOOLS = ("private_image", "private_video", "create_private_image", "create_private_video")
rq.usage_report = lambda hide_private=False: {"hide_private": hide_private}
rq.status = lambda tool, args: {"known": True, "ready": True, "files": [{"file": "secret_model.safetensors"}], "optional": []}
rq.check_job = lambda *a, **k: None
real_rq = sys.modules.get("requirements")
sys.modules["requirements"] = rq
mcp_compat.FULL_SCHEMAS.setdefault("private_image", {"properties": {}}).setdefault("properties", {})["preset"] = {
    "anyOf": [{"type": "string"}, {"type": "null"}], "x-presets": ["my_secret_preset"]}

lifespan = TestClient(app, base_url=BASE, client=("192.0.2.5", 5555))     # the app's lifespan runs once
c = lifespan.__enter__()
# ---------------------------------------------------------------- S-09: the MCP token is the console's password
r = c.get("/api/session", headers=H)
check(r.json()["auth_required"] is True, "MCP_TOKEN without GUI_PASSWORD: the console asks for a password")
r = c.post("/api/tools/media_list_jobs", json={"args": {}}, headers=H)
check(r.status_code == 401, f"a tool call through the console needs the login now, got {r.status_code}")
check(c.get("/api/jobs", headers=H).status_code == 401, "the job list too")
r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers={"host": "192.0.2.9:8190"})
check(r.status_code == 401, "/mcp still needs the token")
r = c.post("/api/tools/media_list_jobs", json={"args": {}}, headers={**H, "authorization": "Bearer tok-test-5630"})
check(r.status_code == 200, f"a script that sends the token as it does to /mcp can use the console API: {r.status_code}")
r = c.post("/api/tools/media_list_jobs", json={"args": {}}, headers={**H, "authorization": "Bearer wrong"})
check(r.status_code == 401, "a wrong token cannot")

# ---------------------------------------------------------------- S-08: wrong-password limits
asyncio.sleep = _fast                     # skip the 1 s penalty; the limits are unchanged
try:
    codes = [c.post("/api/login", json={"password": f"bad{i}"}, headers=H).status_code for i in range(10)]
    check(codes == [401] * 8 + [429] * 2, f"8 wrong tries per client: {codes}")
    # the peer (192.0.2.5) is not the trusted proxy: its X-Real-IP is not believed, so it is still the same client
    codes = [c.post("/api/login", json={"password": "bad"}, headers={**H, "x-real-ip": f"203.0.113.{i}"}).status_code
             for i in range(5)]
    check(codes == [429] * 5, f"a new X-Real-IP per try from an untrusted peer gets no new allowance: {codes}")
finally:
    asyncio.sleep = _real_sleep

px = TestClient(app, base_url=BASE, client=("192.0.2.2", 4444))      # the trusted proxy
asyncio.sleep = _fast
try:
    codes = [px.post("/api/login", json={"password": "bad"}, headers={**H, "x-real-ip": f"203.0.113.{i}"}).status_code
             for i in range(10)]
    # 8 wrong tries were counted above; the overall limit here is 14 an hour: six more, then everyone waits
    check(codes == [401] * 6 + [429] * 4, f"the overall limit holds whatever the client address: {codes}")
    r = px.post("/api/login", json={"password": "bad"}, headers={**H, "x-real-ip": "not an address <script>"})
    check(r.status_code == 429, "still limited")
finally:
    asyncio.sleep = _real_sleep


# the table of wrong tries lives in webui.register()'s closure: reach it through the login handler
def closure_var(fn, name):
    seen, todo = set(), [fn]
    while todo:
        f = todo.pop()
        if id(f) in seen or not hasattr(f, "__closure__"):
            continue
        seen.add(id(f))
        for var, cellv in zip(f.__code__.co_freevars, f.__closure__ or ()):
            try:
                val = cellv.cell_contents
            except ValueError:
                continue
            if var == name:
                return val
            if callable(val):
                todo.append(val)
    return None


def find_route(path):
    a = app
    while not hasattr(a, "router"):
        a = a.app
    return next(r.endpoint for r in a.router.routes if getattr(r, "path", "") == path)


table = closure_var(find_route("/api/login"), "_login_fail")
check(isinstance(table, dict) and table, "found the table of wrong tries")
check(all(k in ("l:*", "p:*") or k.replace(".", "").replace("p:", "").isdigit() for k in table),
      f"only addresses are keys (no free text from X-Real-IP): {list(table)}")
for k in list(table):
    table[k] = [time.time() - 7200]           # all of it older than the longest window
table["203.0.113.250"] = [time.time()]
closure_var(find_route("/api/login"), "_prune_fails")()
check(list(table) == ["203.0.113.250"], f"old entries are pruned: {list(table)}")
table.clear()

r = c.post("/api/login", json={"password": "tok-test-5630"}, headers=H)
check(r.status_code == 200, f"the MCP token logs the console in: {r.status_code} {r.text[:120]}")
check(c.get("/api/jobs", headers=H).status_code == 200, "logged in")

# ---------------------------------------------------------------- S-02: the PIN and the trash, notices, usage
r = c.post("/api/notify", json={"enabled": True, "webhook_url": "http://192.0.2.77:9/hook", "private_details": True,
                                "min_seconds": 0}, headers=H)
check(r.status_code == 403, f"private_details cannot be switched on without the PIN: {r.status_code}")
check(not insight.notify_settings().get("private_details"), "and it was not saved")
r = c.post("/api/notify", json={"enabled": True, "webhook_url": "http://192.0.2.77:9/hook", "min_seconds": 0}, headers=H)
check(r.status_code == 200, "other notice settings still save without the PIN")
check(c.get("/api/models/usage", headers=H).json() == {"hide_private": True}, "model usage: preset names hidden")
r = c.post("/api/requirements", json={"tool": "private_image", "args": {"preset": "my_secret_preset"}}, headers=H)
check(r.json() == {"known": False}, f"a private tool's model list needs the PIN: {r.text[:120]}")
r = c.post("/api/requirements", json={"tool": "generate_image", "args": {}}, headers=H)
check(r.json().get("known") is True, "other tools' model lists are unchanged")
tools = {t["name"]: t for t in c.get("/api/tools", headers=H).json()["tools"]}
check(tools["private_image"]["schema"]["properties"]["preset"]["x-presets"] == [], "preset names not listed without the PIN")

r = c.post("/api/private/unlock", json={"pin": "4821"}, headers=H)
check(r.status_code == 200, "unlocked")
tools = {t["name"]: t for t in c.get("/api/tools", headers=H).json()["tools"]}
check(tools["private_image"]["schema"]["properties"]["preset"]["x-presets"] == ["my_secret_preset"], "listed with the PIN")
check(c.get("/api/models/usage", headers=H).json() == {"hide_private": False}, "model usage: named with the PIN")
r = c.post("/api/requirements", json={"tool": "private_image", "args": {"preset": "my_secret_preset"}}, headers=H)
check(r.json().get("known") is True, "with the PIN the model list is there")
r = c.post("/api/notify", json={"private_details": True}, headers=H)
check(r.status_code == 200 and insight.notify_settings().get("private_details") is True, "with the PIN it can be switched on")
for jid in ("aaaaaaaa0001", "aaaaaaaa0002"):
    r = c.request("DELETE", f"/api/jobs/{jid}", headers={**H, "x-mg-view": "secretlib"})
    check(r.status_code == 200, f"deleted with the PIN: {r.text[:120]}")
# a delete from the Files page records no library on its group: the library comes from the paths
f3 = d / "loose_secret_file.png"
Image.new("RGB", (32, 32), (1, 2, 3)).save(f3)
tg = libtrash.Group("files", "secretlib/image/loose_secret_file.png")
tg.move(f3)
tg.commit()
# and one group of an ordinary library
pd = S.OUTPUT_ROOT / "personal" / "image"
pd.mkdir(parents=True, exist_ok=True)
f4 = pd / "open_file.png"
Image.new("RGB", (32, 32), (1, 2, 3)).save(f4)
tg = libtrash.Group("files", "personal/image/open_file.png")
tg.move(f4)
open_group = tg.commit()["id"]
groups = c.get("/api/library/trash", headers=H).json()["groups"]
check(len(groups) == 4, f"with the PIN the trash lists everything: {len(groups)}")
secret_ids = [g["id"] for g in groups if g["id"] != open_group]

c.cookies.delete("mg_private")            # the browser is locked again
body = c.get("/api/library/trash", headers=H)
check("secret" not in body.text, f"no private name or path in the trash list without the PIN: {body.text[:300]}")
check([g["id"] for g in body.json()["groups"]] == [open_group], "the ordinary library's group is still listed")
r = c.post("/api/library/trash/restore", json={"ids": secret_ids}, headers=H)
check(r.status_code == 200 and r.json()["restored"] == [], f"restore of a private group without the PIN does nothing: {r.text[:200]}")
check(not f1.exists() and S._get("aaaaaaaa0001") is None, "the private job and file stayed in the trash")
r = c.post("/api/library/trash/empty", json={"ids": secret_ids}, headers=H)
check(r.json()["deleted"] == [], "a private group cannot be emptied without the PIN")
r = c.post("/api/library/trash/empty", json={}, headers=H)
check(r.json()["deleted"] == [open_group], f"emptying the whole trash leaves the private groups: {r.text[:200]}")
check(len(libtrash.list_groups()["groups"]) == 3, "the three private groups are still there")
r = c.post("/api/notify", json={"webhook_url": "http://192.0.2.99:9/elsewhere"}, headers=H)
check(r.status_code == 403, "while notices carry private details, their address needs the PIN")
check(insight.notify_settings()["webhook_url"] == "http://192.0.2.77:9/hook", "the address is unchanged")
r = c.post("/api/notify", json={"private_details": False}, headers=H)
check(r.status_code == 403, "and private_details cannot be changed either way without it")
r = c.post("/api/notify", json={"on_failed": True, "webhook_url": "http://192.0.2.77:9/hook"}, headers=H)
check(r.status_code == 200, "an unchanged address with other settings still saves")

r = c.post("/api/private/unlock", json={"pin": "4821"}, headers=H)
r = c.post("/api/library/trash/restore", json={"ids": secret_ids}, headers=H)
check(sorted(r.json()["restored"]) == sorted(secret_ids), "with the PIN the groups are restored")
check(f1.exists() and f2.exists() and f3.exists() and S._get("aaaaaaaa0001"), "files and jobs are back")

# ---------------------------------------------------------------- S-09: Host check on /files and /upload
pf = pd / "shown.png"
Image.new("RGB", (32, 32), (9, 9, 9)).save(pf)
evil = {"host": "evil.example:8190"}
check(c.get("/files/personal/image/shown.png", headers=evil).status_code == 200, "ALLOWED_HOSTS unset: any name, as before")
os.environ["ALLOWED_HOSTS"] = "mediagen.test:8190"
try:
    check(c.get("/files/personal/image/shown.png", headers=evil).status_code == 403, "ALLOWED_HOSTS a list: unknown Host refused on /files")
    check(c.get("/upload", headers=evil).status_code == 403, "and on /upload")
    check(c.get("/files/personal/image/shown.png", headers={"host": "192.0.2.9:8190"}).status_code == 200, "an IP address is fine")
    check(c.get("/upload", headers={"host": "192.0.2.9:8190"}).status_code == 200, "the upload page too")
finally:
    os.environ.pop("ALLOWED_HOSTS", None)

# ---------------------------------------------------------------- S-10: the job list copies only what it shows
N = 600
for i in range(N):
    jid = f"{i:012x}"
    S._jobs[jid] = {"id": jid, "tool": "generate_image", "workflow": "klein_t2i", "kind": "image", "library": "personal",
                    "name": f"job{i}", "model": "FLUX 3 Klein", "params": {"prompt": f"needle{i} " + "a detailed prompt " * 20, "seed": i},
                    "status": "queued" if i < 3 else "done", "created": S.now(), "started": S.now(), "finished": S.now(),
                    "seq": i, "files": {}, "error": None}
big, threads = [], []
real_dumps, real_pos = json.dumps, S._position

def counting_dumps(obj, *a, **k):
    if isinstance(obj, list) and len(obj) >= N and all(isinstance(x, dict) and "params" in x for x in obj[:3]):
        big.append(len(obj))
    return real_dumps(obj, *a, **k)

def watching_pos(jid):
    threads.append(threading.current_thread().name)
    return real_pos(jid)
json.dumps, S._position = counting_dumps, watching_pos
try:
    r = c.get("/api/jobs?limit=5", headers=H)
    check(r.status_code == 200 and r.json()["total"] >= N and len(r.json()["jobs"]) == 5, "the job list answers")
    check(r.json()["tools"] == ["generate_image"], f"with the tool names: {r.json()['tools']}")
    check(not big, f"listing 5 jobs does not copy all {N} records in full (copied {big})")
    r = c.get("/api/overview", headers=H)
    check(r.status_code == 200 and r.json()["counts"]["queued"] == 3 and len(r.json()["active"]) == 3, "the overview answers")
    check(not big, f"the overview does not copy every record either (copied {big})")
    check(threads and all(t.startswith("asyncio_") for t in threads), f"summaries are built off the event loop: {set(threads)}")
    r = c.get("/api/jobs?q=needle77&limit=5", headers=H)
    check([j["name"] for j in r.json()["jobs"]] == ["job77"], "a text search still reads the prompts")
    r = c.get("/api/jobs?status=queued&limit=50", headers=H)
    check(r.json()["total"] == 3 and all("position" in j for j in r.json()["jobs"]), "filters and queue positions as before")
finally:
    json.dumps, S._position = real_dumps, real_pos
# a private job that waits shows as a nameless placeholder to a locked browser, also through the page copy
with S._lock:
    S._jobs["aaaaaaaa0001"].update(status="queued", created="2099-01-01T00:00:00+00:00")
c.cookies.delete("mg_private")
r = c.get("/api/jobs?limit=3", headers=H)
first = r.json()["jobs"][0]
check(first["name"] == "Private job" and "secret" not in r.text, f"placeholder only: {first}")
r = c.get("/api/overview", headers=H)
check("secret" not in r.text and any(j["name"] == "Private job" for j in r.json()["active"]), "the overview too")

lifespan.__exit__(None, None, None)
if real_rq is not None:
    sys.modules["requirements"] = real_rq
print(f"check_5630_console: {ok} checks passed ... ok")
