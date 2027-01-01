#!/usr/bin/env python3
"""5.74.0: what belongs to a private library stays behind its PIN when the library is removed, when a step fails and when a file it
uses is deleted; an empty choice deletes nothing; the file with the notice address is the owner's only."""
import json
import logging
import os
import pathlib
import sys
import tempfile

D = pathlib.Path(tempfile.mkdtemp())
ROOT = pathlib.Path(__file__).resolve().parents[2]
os.environ.update(STATE_DIR=str(D / "st"), OUTPUT_ROOT=str(D / "out"), GUI_PASSWORD="", PUBLIC_BASE_URL="http://192.0.2.9:8190", COMFY_URL="http://127.0.0.1:9",
                  SINGER_URL="", LEVO_URL="", PROMPT_LLM_URL="", WORKFLOW_DIR=str(ROOT / "mcp/workflows"))
sys.path.insert(0, str(ROOT / "mcp/build"))
import insight  # noqa: E402
import private as P  # noqa: E402
import server as S  # noqa: E402
from PIL import Image  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

logging.disable(50)
n = 0


def check(ok, what, more=""):
    global n
    n += 1
    if not ok:
        print("FAIL:", what, more)
        sys.exit(1)


S.load_state()
app = S.build_app()
BASE, H = "http://192.0.2.9:8190", {"host": "192.0.2.9:8190", "x-mg": "1"}
S.create_library("closed", "private", "x")
P.change_pin("4821")


def picture(lib, name):
    f = S._dest(lib, "image") / name
    Image.new("RGB", (64, 64)).save(f)
    return f


def job(jid, lib, f=None, status="done", **p):
    j = {"id": jid, "tool": "generate_image", "workflow": "klein_t2i", "kind": "image", "library": lib, "name": "one", "model": "F",
         "params": {"prompt": "red barn", **p}, "status": status, "created": S.now(), "finished": S.now(), "seq": 1,
         "files": {"png": S._url(f)} if f else {}, "error": None}
    S._jobs[jid] = j
    S._save(j)


f = picture("closed", "one_aaaaaaaa.png")
url = "/files/" + f.relative_to(S.OUTPUT_ROOT).as_posix()
job("aaaaaaaa0001", "closed", f)
with TestClient(app, base_url=BASE) as owner:
    anon = TestClient(app, base_url=BASE)
    jobs = lambda c: c.get("/api/jobs", headers=H).json()["total"]
    hidden = lambda: jobs(anon) == 0 and anon.get(url, headers=H).status_code in (403, 404) and "red barn" not in S.media_list_jobs() + S.media_check_job("aaaaaaaa0001")
    check(hidden(), "closed before")

    S.UPLOAD_DIR.mkdir(exist_ok=True, parents=True)
    u = S.UPLOAD_DIR / "12345678_me.png"
    Image.new("RGB", (8, 8)).save(u)
    job("bbbbbbbb0002", "closed", None, "running", inputs={"image": str(u)})
    anon.post("/api/uploads/delete", json={"names": [u.name]}, headers=H)
    check(u.exists(), "an upload that a private job uses is not deleted")
    S._jobs.pop("bbbbbbbb0002"), S._job_file("bbbbbbbb0002").unlink()
    anon.post("/api/uploads/delete", json={"names": [u.name]}, headers=H)
    check(not u.exists(), "the same upload goes when nothing uses it")

    picture("personal", "a.png")
    check(anon.post("/api/files/delete", json={"paths": ["personal/image/a.png"]}, headers=H).status_code == 200, "a file to the trash")
    groups = len(anon.get("/api/library/trash", headers=H).json().get("groups", []))
    for path in ("/api/library/trash/empty", "/api/models/trash/empty"):
        r = anon.post(path, json={"ids": "all"}, headers=H)
        check(r.status_code in (400, 404), "ids that are no list are refused", (path, r.status_code))
    anon.post("/api/library/trash/empty", json={"ids": []}, headers=H)
    check(groups == 1 and len(anon.get("/api/library/trash", headers=H).json()["groups"]) == 1, "an empty choice empties nothing")
    anon.post("/api/library/trash/empty", json={}, headers=H)
    check(not anon.get("/api/library/trash", headers=H).json()["groups"], "no choice empties all, as before")

    check(owner.post("/api/private/unlock", json={"pin": "4821"}, headers=H).status_code == 200, "opened with the PIN")
    r = owner.request("DELETE", "/api/libraries/closed", json={"confirm": "closed", "delete_files": False}, headers=H)
    check(r.status_code == 200, "removed, files kept", r.text)
    check(hidden(), "its jobs and files stay hidden after that")
    check("closed" not in anon.get("/api/private/status", headers=H).text, "the name is not shown")
    check(f.exists(), "the file is kept")
    for kind in ("personal", "private"):
        r = anon.post("/api/libraries", json={"name": "closed", "type": kind}, headers=H)
        check(r.status_code == 400 and "pick another name" in r.text, "a locked browser can't take the name", (kind, r.text))
    check(owner.post("/api/libraries", json={"name": "closed", "type": "personal"}, headers=H).status_code == 400, "nobody can make it an open library")
    check((S._removed_file().stat().st_mode & 0o077) == 0, "the list of names is the owner's only")
    S._jobs.clear()
    S.load_state()
    check(hidden(), "hidden after a restart")
    check(owner.post("/api/libraries", json={"name": "closed", "type": "private"}, headers=H).status_code == 200, "made again as private")
    check(hidden() and owner.get(url, headers=H).status_code == 200, "open with the PIN, closed without")
    r = owner.request("DELETE", "/api/libraries/closed", json={"confirm": "closed", "delete_files": True}, headers=H)
    check(r.status_code == 200, "removed with its files", r.text)
    check(hidden(), "nothing shows after that either")

# a library that an older version removed
(S.STATE_DIR / "private" / "older").mkdir(parents=True)
g = S.OUTPUT_ROOT / "older"
g.mkdir(parents=True, exist_ok=True)
S._find_removed_private()
check(S.is_private("older"), "a private library removed by an older version is found")
check(not S.is_private("personal"), "others are not")

insight.save_notify({"webhook_url": "http://192.0.2.1/x"})
check(insight._notify_file().stat().st_mode & 0o077 == 0, "the notice address is the owner's only")


# ComfyUI forgets a private prompt also when the step fails
class Answer:
    status_code, text = 200, ""

    def json(self):
        return {"prompt_id": "p1"}


class Client:
    def post(self, *a, **k):
        return Answer()

    get = post


told = []
S._comfy_forget = lambda *a, **k: told.append(a)
S._comfy_settled = lambda *a, **k: None
for name in ("_ram_guard", "_polish_graph", "_free_before_decode"):
    setattr(S, name, lambda *a, **k: None)
S.create_library("closed2", "private", "x")
for lib, want in (("closed2", True), ("personal", False)):
    for error in (None, RuntimeError("out of memory"), S.JobCancelled(), TimeoutError()):
        job("c" * 12, lib, None, "running")

        def wait(*a, **k):
            if error:
                raise error
            return {}
        S._wait = wait
        told.clear()
        try:
            S._comfy_exec_once(Client(), "c" * 12, "k", lambda: {})
        except Exception as exc:  # noqa: BLE001
            check(exc is error, "the step's own error comes through", repr(exc))
        check(bool(told) == want, "cleared from ComfyUI", (lib, error))
print(f"private libraries: all {n} checks passed")
