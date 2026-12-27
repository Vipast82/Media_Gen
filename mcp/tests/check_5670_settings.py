"""5.67.0: settings that change while the server runs (livesettings.py, the Settings page, the one prompt LLM function).
- every environment variable the server reads is on the Settings page, or on the list of those that need a restart;
- a live change gives each module the same value a restart would, and what the page calls the default is the default;
- the saved file wins over the YAML, "undo" goes back to the YAML, a bad value changes nothing;
- the language model's address, key and model change together; a key never goes to another address; pictures go to their
  own model; Foundry-Router's late errors (status 200, error in the body) are errors; a job waits while it has no model;
- the console API: secrets stay secret, the PIN, the password, running jobs and locking oneself out are respected;
- /mcp follows the token and the host names at once.
No network outside this machine, no GPU. Run: d=$(mktemp -d); STATE_DIR=$d/st OUTPUT_ROOT=$d/out python3 mcp/tests/check_5670_settings.py"""
import ast, http.server, json, logging, os, re, stat, sys, tempfile, threading
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
BUILD = REPO / "mcp" / "build"
_t = Path(tempfile.mkdtemp())
os.environ.setdefault("STATE_DIR", str(_t / "s"))
os.environ.setdefault("OUTPUT_ROOT", str(_t / "o"))
sys.path.insert(0, str(BUILD))
import livesettings as L  # noqa: E402
for _n in L.LIVE:                       # only what this file sets
    os.environ.pop(_n, None)
os.environ.update(COMFY_URL="http://127.0.0.1:9", PUBLIC_BASE_URL="http://192.0.2.9:8190", MAX_QUEUE="33",
                  PROMPT_LLM_URL="http://127.0.0.1:9/v1", PROMPT_LLM_KEY="yaml-key-111", PROMPT_LLM_MODEL="yaml-model",
                  WORKFLOW_DIR=str(REPO / "mcp" / "workflows"))
STATE = Path(os.environ["STATE_DIR"])
STATE.mkdir(parents=True, exist_ok=True)
SET = STATE / "settings.json"
SET.write_text(json.dumps({"JOB_TIMEOUT_SECONDS": "2400", "MAX_UPLOAD_MB": "not a number", "NO_SUCH": "1"}))
import server as S  # noqa: E402
import private as P  # noqa: E402
import bodymotion, webui  # noqa: E402,E401
from starlette.testclient import TestClient  # noqa: E402
logging.disable(logging.CRITICAL)

ok = 0


def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1


def refused(fn, words=""):
    try:
        fn()
    except ValueError as exc:
        return words.lower() in str(exc).lower()
    return False


# ---- 1. every variable the server reads is accounted for
read = set()
for f in BUILD.glob("*.py"):
    src = f.read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        name = None
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            fn = ast.unparse(node.func)
            if fn.endswith("environ.get") or fn.endswith("getenv") or fn in ("_env_seconds", "_env_float"):
                name = node.args[0].value
        elif isinstance(node, ast.Subscript) and ast.unparse(node.value).endswith("environ") and isinstance(node.slice, ast.Constant):
            name = node.slice.value
        if isinstance(name, str) and f.name != "livesettings.py":
            read.add(name)
known = set(L.LIVE) | set(L.FIXED) | set(L.ELSEWHERE)
check(len(read) > 100, f"the scan finds the settings ({len(read)})")
check(not read - known, f"settings neither on the Settings page nor listed with a reason for a restart: {sorted(read - known)}")
check(not known - read, f"settings listed that nothing reads: {sorted(known - read)}")
check(not set(L.LIVE) & set(L.FIXED), "a setting is live or fixed, not both")
groups = {g[0] for g in L.GROUPS}
check(all(d["group"] in groups and d["label"] for d in L.LIVE.values()), "every setting has a group and a name")
docker = (BUILD / "Dockerfile").read_text()
check("livesettings.py" in docker, "the image carries livesettings.py")

# ---- 2. at start: the saved file wins, a bad line in it is left out, the YAML holds for the rest
check(S.JOB_TIMEOUT == 2400, "a saved value is there before the modules read theirs")
check(S.MAX_UPLOAD_MB == 500 and S.MAX_QUEUE == 33, "a bad saved value is left out; the YAML's value stays")
L.change({"JOB_TIMEOUT_SECONDS": None})
check(S.JOB_TIMEOUT == 1800, "undo goes back to the default when the YAML says nothing")


# ---- 3. what the page calls the default is what the code does; a live change equals a restart
MODS = [m for m in sys.modules.values() if getattr(m, "__file__", None) and Path(m.__file__).parent == BUILD and m is not L]


def values():
    return {(m.__name__, k): getattr(m, k) for m in MODS for _, _, _, sets in L._env_lines(m.__file__) for k in sets if k != "LOG_BUFFER"}


def differ(now):
    return {k: (v, start[k]) for k, v in now.items() if v != start[k]}


probe = {"url": "http://192.0.2.77:1234/v1", "secret": "abc", "text": "zz", "model": "zz", "json": '{"a": 1}', "list": "192.0.2.1,192.0.2.2"}
start = values()
for name, d in L.LIVE.items():
    yaml = L._yaml[name]
    if yaml is None and d["default"] is not None:
        L.change({name: d["default"]})
        diff = differ(values())
        check(not diff, f"{name}: the default on the page ({d['default']!r}) is what the server does without it: {diff}")
        L.change({name: None})
    if d["kind"] == "switch":
        new = "0" if L._shown(d, L.current(name)) == "1" else "1"
    elif d["kind"] == "choice":
        new = [c for c in d["choices"] if c != L.current(name)][0]
    elif d["kind"] in ("int", "float"):
        new = L.clean(name, d["min"] if L.current(name) and float(L.current(name)) != d["min"] else d["max"])
    else:
        new = probe[d["kind"]]
    changed = L.change({name: new})
    check(name in changed and os.environ[name] == L.clean(name, new), f"{name} takes {new!r}")
    now = values()
    at_module = any(name in words for m in MODS for _, words, _, _ in L._env_lines(m.__file__))
    check(now != start or not at_module or name in ("LOG_BUFFER_LINES", "CONSOLE_OPEN"), f"{name}: the module's value follows ({new!r})")
    L.change({name: None})
    if name == "PROMPT_LLM_URL":
        check(S.PROMPT_LLM_KEY == "yaml-key-111", "back at the YAML's address, the YAML's key is back too")
    diff = differ(values())
    check(not diff, f"{name}: undo restores every module: {diff}")
check(json.loads(SET.read_text()) == {}, "nothing is left in the file after undoing everything")
check(stat.S_IMODE(SET.stat().st_mode) == 0o600, "only the server can read the file (it holds keys)")

L.change({"VIDEO_MAX_SECONDS": 15, "VIDEO_LONG_MAX_SECONDS": 5})
check(S.LTX_MAX_SECONDS == 15 and S.LONG_MAX_SECONDS == 15, "a limit worked out from another one follows it")
tool = lambda n: S.mcp._tool_manager.get_tool(n)  # noqa: E731
listed = json.dumps([tool("generate_video").description, tool("generate_video").parameters])
check("2-15 for one clip" in listed and "2-10 for one clip" not in listed, "chat programs are told the new clip length")
L.change({"VIDEO_MAX_SECONDS": None, "VIDEO_LONG_MAX_SECONDS": None})
check("2-10 for one clip" in json.dumps([tool("generate_video").description, tool("generate_video").parameters]), "and the old one again")
L.change({"PUBLIC_BASE_URL": "https://media.example.org/"})
check("https://media.example.org/upload" in S.mcp._mcp_server.instructions and "192.0.2.9" not in S.mcp._mcp_server.instructions,
      "the instructions name the new address")
check(S._url(S.OUTPUT_ROOT / "game" / "a.png") == "https://media.example.org/files/game/a.png", "new links use it")
check("http://192.0.2.9:8190" in S._CLIENT_BASES, "links given out before still resolve")
L.change({"PUBLIC_BASE_URL": None})
L.change({"COMMERCIAL_LIMITS": True})
check(S.COMMERCIAL_LIMITS and "commercial ones only use" in S.mcp._mcp_server.instructions, "licence limits: rule and text change together")
L.change({"COMMERCIAL_LIMITS": None})
check("every model works in every library" in S.mcp._mcp_server.instructions, "and back")
L.change({"MEDIAGEN_SCAIL_UNET": "wan2.1_14B_SCAIL_2_int8_convrot.safetensors"})
import requirements  # noqa: E402
check(requirements.SETS["scail2"][0] == bodymotion.SCAIL_UNET == "wan2.1_14B_SCAIL_2_int8_convrot.safetensors", "the missing-files check asks for the build in use")
L.change({"MEDIAGEN_SCAIL_UNET": None})
S.LOG_BUFFER.append("a line from before")
L.change({"LOG_BUFFER_LINES": 200})
check(S.LOG_BUFFER.maxlen == 200 and "a line from before" in S.LOG_BUFFER, "the log keeps its lines")
L.change({"LOG_BUFFER_LINES": None})
S.RUN_TIMEOUTS["zz"] = 3600
check(S._run_timeout({"workflow": "zz"}) == 3600, "a heavy step keeps its longer limit")
L.change({"JOB_TIMEOUT_SECONDS": 7200})
check(S._run_timeout({"workflow": "zz"}) == 7200 and S._run_timeout({"workflow": "q"}) == 7200, "a longer general limit holds for it too")
L.change({"JOB_TIMEOUT_SECONDS": None})

# ---- 4. bad values: refused in words, nothing changed, nothing written
before = (values(), SET.read_text())
for name, bad, words in (("MAX_QUEUE", "abc", "number"), ("MAX_QUEUE", 0, "between"), ("MAX_QUEUE", "2.5", "whole"), ("TRUE_PEAK_DB", "nan", "between"),
                         ("VIDEO_ENGINE", "sora", "pick one"), ("COMFY_URL", "", "needed"), ("COMFY_URL", "ftp://x", "http"),
                         ("PROMPT_LLM_URL", "http://user:pw@host/v1", "without"), ("PROMPT_LLM_EXTRA", "[1]", "JSON object"),
                         ("PROMPT_LLM_KEY", "a\nb", "control"), ("TRUSTED_PROXY", "proxy.lan", "not an address"), ("PORT", "1", "restart"),
                         ("PATH", "/x", "no such"), ("UI_HOSTS", ["a"], "single")):
    check(refused(lambda: L.change({"JOB_TIMEOUT_SECONDS": 99, name: bad}), words), f"{name}={bad!r} is refused, with a reason")
check((values(), SET.read_text()) == before, "a change with one bad value changes nothing at all")
_w, L._write = L._write, lambda data: (_ for _ in ()).throw(OSError("disk full"))
try:
    L.change({"MAX_QUEUE": 44})
    check(False, "a failed save must be reported")
except OSError:
    check(S.MAX_QUEUE == 33 and os.environ["MAX_QUEUE"] == "33", "a value that could not be saved is not in use either")
L._write = _w
check(L.clean("PROMPT_LLM_URL", "http://router:11435") == "http://router:11435/v1" and
      L.clean("PROMPT_LLM_URL", "http://router:11435/v1/chat/completions") == "http://router:11435/v1", "Foundry-Router's address works as its pages show it")

# ---- 5. the language model: two stand-in servers
seen: list = []
mode = {"b": "ok"}


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        seen.append((self.server.tag, self.path, self.headers.get("authorization"), None))
        self.send(200, {"data": [
            {"id": "Media-Writer", "architecture": {"input_modalities": ["text"]}, "foundry": {"description": "Writes", "routing": "strict", "served_model": "qwen"}},
            {"id": "Media-Eyes", "architecture": {"input_modalities": ["text", "image"]}, "foundry": {"routing": "flexible"}},
            {"id": "bge", "capabilities": {"embedding": True}, "foundry": {"kind": "embedding"}}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        seen.append((self.server.tag, self.path, self.headers.get("authorization"), body))
        if mode["b"] == "late" and self.server.tag == "b":
            return self.send(200, {"error": {"message": "nothing reachable", "code": "route_unavailable"}})
        if mode["b"] == "budget" and self.server.tag == "b":
            return self.send(429, {"error": {"message": "over budget", "code": "budget_denied"}})
        pic = S.has_pictures(body["messages"])
        text = '<think>hm {"no": 1}</think>{"colour": "red"}' if pic else '{"word": "anvil"}'
        self.send(200, {"choices": [{"message": {"content": text}}], "served_by": "qwen @ strata"})


def serve(tag):
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    s.tag = tag
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{s.server_port}"


A, B = serve("a"), serve("b")
L.change({"PROMPT_LLM_URL": A, "PROMPT_LLM_KEY": "key-aaa", "PROMPT_LLM_MODEL": "one"})
check(S._llm_json("x", "y") == {"word": "anvil"} and seen[-1][:3] == ("a", "/v1/chat/completions", "Bearer key-aaa") and seen[-1][3]["model"] == "one",
      "the next request goes to the new address")
check(seen[-1][3]["chat_template_kwargs"] == {"enable_thinking": False}, "with the extra fields")
L.change({"PROMPT_LLM_URL": B})
S._llm_json("x", "y")
check(seen[-1][0] == "b" and seen[-1][2] is None, "a key is never sent to an address it was not given for")
L.change({"PROMPT_LLM_KEY": None})
check(S.PROMPT_LLM_KEY == "", "undoing the key alone does not send the YAML's key to the other address")
L.change({"PROMPT_LLM_KEY": "key-bbb", "PROMPT_LLM_MODEL": "Media-Writer", "PROMPT_LLM_VISION_MODEL": "Media-Eyes"})
pic = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}, {"type": "text", "text": "?"}]
import producer  # noqa: E402
for fn in (S._llm_json, producer._llm_json, P._llm):
    check(fn("x", pic) == {"colour": "red"} and seen[-1][3]["model"] == "Media-Eyes", f"{fn.__module__}: a picture goes to the model for pictures")
    fn("x", "words")
    check(seen[-1][3]["model"] == "Media-Writer" and seen[-1][2] == "Bearer key-bbb", f"{fn.__module__}: words go to the model for writing")
check(S.LLM_LAST["pictures"]["served_by"] == "qwen @ strata", "who really answered is remembered for the Health page")
S._VISION.update(state="not answering pictures (old)", at=9e9)
L.change({"PROMPT_LLM_VISION_MODEL": ""})
check(S._VISION["at"] == 0 and "old" not in S._VISION["state"], "the picture check forgets what it knew about the old model")
S._llm_json("x", pic)
check(seen[-1][3]["model"] == "Media-Writer", "without a model for pictures the one for writing looks at them")
mode["b"] = "late"
try:
    S._llm_json("x", "y")
    check(False, "an error in a 200 answer is an error")
except S.LLMDown as exc:
    check("nothing reachable" in str(exc), "and says what the router said")
mode["b"] = "budget"
try:
    S._llm_json("x", "y")
    check(False, "a refusal is an error")
except S.LLMDown:
    check(False, "a refusal is not waited for")
except RuntimeError as exc:
    check("over budget" in str(exc) and "429" in str(exc), "a refusal is passed on, not waited for")
mode["b"] = "late"
S.load_state()
with S._lock:
    S._jobs["aaaaaaaa0009"] = {"id": "aaaaaaaa0009", "status": "running", "library": "game", "tool": "x", "name": "x", "params": {}, "created": S.now(), "seq": 1}
_sleep, naps = S.time.sleep, []
S.time.sleep = lambda s: (naps.append(s), mode.update(b="ok") if len(naps) == 3 else None)
try:
    check(S.with_llm("aaaaaaaa0009", lambda: S._llm_json("x", "y")) == {"word": "anvil"} and len(naps) >= 3, "a job waits until the router has a model again")
finally:
    S.time.sleep = _sleep
src = "".join(f.read_text(encoding="utf-8") for f in BUILD.glob("*.py"))
check(len(re.findall(r"/chat/completions\"", src.replace('removesuffix("/chat/completions")', ""))) == 1, "one place talks to the language model")

# ---- 6. the console API
app = S.build_app()
HD = {"host": "192.0.2.9:8190", "x-mg": "1"}
with TestClient(app, base_url="http://192.0.2.9:8190") as c:
    get = lambda: c.get("/api/settings", headers=HD)  # noqa: E731
    post = lambda ch, h=HD, **k: c.post("/api/settings", headers=h, json={"changes": ch, **k})  # noqa: E731
    r = get()
    rows = {s["name"]: s for s in r.json()["settings"]}
    check(r.status_code == 200 and set(rows) == set(L.LIVE), "the page gets every setting")
    check("key-bbb" not in r.text and "yaml-key-111" not in r.text and rows["PROMPT_LLM_KEY"]["set"] is True, "a secret only says that it is set")
    check(rows["MAX_QUEUE"]["source"] == "yaml" and rows["PROMPT_LLM_MODEL"]["source"] == "page" and rows["MIN_FREE_GB"]["source"] == "default", "where each value comes from")
    r = post({"MAX_QUEUE": "55"})
    check(r.status_code == 200 and r.json()["changed"] == ["MAX_QUEUE"] and S.MAX_QUEUE == 55, "a saved value is in use at once")
    check(json.loads(SET.read_text())["MAX_QUEUE"] == "55", "and kept for the next start")
    r = post({"MAX_QUEUE": "x"})
    check(r.status_code == 400 and "number" in r.json()["error"] and S.MAX_QUEUE == 55, "a bad value is a 400 in words")
    check(c.post("/api/settings", headers={"host": HD["host"]}, json={"changes": {"MAX_QUEUE": 1}}).status_code == 403, "another site cannot change settings")
    # models and test, from values that are not saved
    seen.clear()
    r = c.post("/api/settings/llm/models", headers=HD, json={"url": A})
    check([m["id"] for m in r.json()["models"]] == ["Media-Writer", "Media-Eyes"] and r.json()["foundry"], "the list of personas, without embedding models")
    check(r.json()["models"][0]["pictures"] is False and r.json()["models"][1]["pictures"] is True and r.json()["models"][0]["served_model"] == "qwen", "with what each can do")
    check(seen[-1][0] == "a" and seen[-1][2] is None, "the saved key is not sent to an address being tried out")
    c.post("/api/settings/llm/models", headers=HD, json={})
    check(seen[-1][0] == "b" and seen[-1][2] == "Bearer key-bbb", "but is to the saved one")
    r = c.post("/api/settings/llm/test", headers=HD, json={"url": A, "key": "k9", "model": "Media-Writer", "vision_model": "Media-Eyes"}).json()
    check(r["text"]["ok"] and r["pictures"]["ok"] and {s[3]["model"] for s in seen[-2:]} == {"Media-Writer", "Media-Eyes"}, f"the test asks both models ({r})")
    check(S.PROMPT_LLM_URL == B + "/v1", "trying does not change what is in use")
    check(c.post("/api/settings/llm/models", headers=HD, json={"url": "http://127.0.0.1:9"}).status_code == 502, "an address that does not answer says so")
    # running jobs
    S.CURRENT_JOB["id"] = "aaaaaaaa0009"
    check(post({"COMFY_URL": "http://other:8188"}).status_code == 409 and S.COMFY_URL == "http://127.0.0.1:9", "no new ComfyUI address under a running job")
    check(post({"PROMPT_LLM_MODEL": "Media-Eyes"}).status_code == 200 and S.PROMPT_LLM_MODEL == "Media-Eyes", "the language model can change under one")
    S.CURRENT_JOB["id"] = None
    # the PIN
    S.create_library("secretlib", "private", "x")
    P.change_pin("4821")
    check(post({"PROMPT_LLM_URL": A}).status_code == 403 and S.PROMPT_LLM_URL == B + "/v1", "with a PIN set, where private prompts go needs the PIN")
    check(post({"MAX_QUEUE": 20}).status_code == 200, "other settings do not")
    P.change_pin("", "4821")
    # not locking oneself out
    named = dict(HD, host="media.lan")
    check(post({"UI_HOSTS": "media.lan"}).status_code == 200 and c.get("/api/settings", headers=named).status_code == 200, "a new console name works at once")
    r = post({"UI_HOSTS": ""}, named)
    check(r.status_code == 409 and "lock you out" in r.json()["error"], "the name in use cannot be taken away from under oneself")
    # /mcp: token and host names
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}
    mcp = lambda **h: c.post("/mcp", headers={"accept": "application/json, text/event-stream", "host": "192.0.2.9:8190", **h}, json=init).status_code  # noqa: E731
    check(mcp() == 200, "/mcp is open without a token")
    r = post({"MCP_TOKEN": "tok-new", "CONSOLE_OPEN": True})
    check(r.status_code == 200 and mcp() == 401 and mcp(authorization="Bearer tok-new") == 200, "a token set on the page guards /mcp at once")
    post({"MCP_TOKEN": "", "CONSOLE_OPEN": None})
    check(mcp() == 200, "and removing it opens it again")
    post({"ALLOWED_HOSTS": "good.lan:8190"})
    check(mcp() == 421 and mcp(host="good.lan:8190") == 200, "the host names chat programs may use change at once")
    post({"ALLOWED_HOSTS": None})
    check(mcp() == 200, "and back")
    # the password
    r = post({"GUI_PASSWORD": "first-pw"})
    check(r.status_code == 200 and "first-pw" not in r.text and get().status_code == 200, "this browser stays signed in after setting a password")
    other = TestClient(app, base_url="http://192.0.2.9:8190")       # no "with": the app is started once
    check(other.get("/api/settings", headers=HD).status_code == 401, "every other one has to sign in")
    check(post({"GUI_PASSWORD": "second-pw"}).status_code == 403, "changing it asks for the current one")
    check(post({"GUI_PASSWORD": "second-pw"}, password="wrong").status_code == 403 and webui.GUI_PASSWORD == "first-pw", "a wrong one changes nothing")
    check(post({"MAX_QUEUE": 21}).status_code == 200, "ordinary settings do not ask for it")
    check(post({"GUI_PASSWORD": "second-pw"}, password="first-pw").status_code == 200 and webui.GUI_PASSWORD == "second-pw" and get().status_code == 200, "the right one does")
    check(post({"GUI_PASSWORD": ""}, password="second-pw").status_code == 200 and not webui.GUI_PASSWORD, "and it can be taken off")

print(f"check_5670_settings: {ok} checks passed")
