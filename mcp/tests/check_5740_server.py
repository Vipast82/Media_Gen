#!/usr/bin/env python3
"""5.74.0: helper services that could not start a job are free again, resumes end, old job records can go, tool groups for chat, the
fixed package versions, and a loose disc in two halves."""
import asyncio
import http.client
import importlib
import json
import logging
import os
import pathlib
import re
import sys
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer

D = pathlib.Path(tempfile.mkdtemp())
ROOT = pathlib.Path(__file__).resolve().parents[2]
os.environ.update(STATE_DIR=str(D / "st"), OUTPUT_ROOT=str(D / "out"), COMFY_URL="http://127.0.0.1:9", WORK_DIR=str(D), DATA_DIR=str(D), PROMPT_LLM_URL="",
                  WORKFLOW_DIR=str(ROOT / "mcp/workflows"))
sys.path.insert(0, str(ROOT / "mcp/build"))
import assembly3d as A  # noqa: E402
import livesettings as L  # noqa: E402
import mcp_compat as M  # noqa: E402
import numpy as np  # noqa: E402
import private as P  # noqa: E402
import server as S  # noqa: E402
import trimesh  # noqa: E402

logging.disable(50)
n = 0


def check(ok, what, more=""):
    global n
    n += 1
    if not ok:
        print("FAIL:", what, more)
        sys.exit(1)


# ---- helper services: a start that fails (the job's folder can't be made) leaves the service free
jid = "0123456789ab"
for folder, mod, path, body in (("levo", "levo_api", "/generate", {"lyrics": "x", "duration": 10}), ("singer", "singer_api", "/jobs", {"kind": "analyze"}),
                                ("rig", "rig_api", "/jobs", {}), ("puppet", "puppet_api", "/jobs", {"kind": "rig"})):
    sys.path.insert(0, str(ROOT / folder))
    m = importlib.import_module(mod)
    if path == "/jobs" and "kind" not in body:
        body["kind"] = list(m.KINDS)[0]
    m.WORK = D / f"w_{folder}"
    m.WORK.mkdir()
    (m.WORK / jid).write_text("x")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), m.Handler)
    srv.handle_error = lambda *a: None
    m.Handler.log_message = lambda *a: None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
    c.request("POST", path, json.dumps({"id": jid, **body}))
    status = c.getresponse().status
    check(status == 500 and not m._busy.get("id"), f"{folder}: answers with the error and is free again", (status, m._busy))
    srv.shutdown()

# ---- resumes and old records
S.load_state()
ago = lambda days: (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def job(i, status="done", days=100, lib="personal", **k):
    j = {"id": i, "tool": "generate_image", "workflow": "klein_t2i", "kind": "image", "library": lib, "name": "x", "model": "F", "params": {"prompt": "x"},
         "status": status, "created": ago(days), "finished": ago(days) if status != "running" else None, "seq": 1, "files": {}, "error": None, **k}
    S._jobs[i] = j
    S._save(j)


job("a" * 12, "running", 0, resumes=S.RESUMES_MOST)
job("b" * 12, "running", 0, resumes=S.RESUMES_MOST - 1)
S._jobs.clear()
S.load_state()
check(S._jobs["a" * 12]["status"] == "failed" and S._jobs["a" * 12]["error"], "after too many restarts a job is given up, with a reason")
check(S._jobs["b" * 12]["status"] != "failed", "one restart less goes on", S._jobs["b" * 12]["status"])
S._jobs.clear()
S.create_library("closed", "private", "x")
job("000000000001", children=["000000000002"])
job("000000000002", parent="000000000001")
job("000000000003", days=5)
job("000000000004", project="film")
job("000000000005", lib="closed")
check(S.drop_old_jobs() == 0, "off as delivered")
S.JOB_KEEP_DAYS = 30
S.drop_old_jobs()
check(sorted(S._jobs) == ["000000000003", "000000000004", "000000000005"], "old ones go with their steps; new, project and private ones stay", sorted(S._jobs))
check(not S._job_file("000000000002").exists(), "their records are gone from the disk")

# ---- tool groups for chat
S.build_app()
names = {t.name for t in asyncio.run(S.mcp.list_tools())}
grouped = [t for g in M.CHAT_GROUPS.values() for t in g]
check(len(grouped) == len(set(grouped)), "a tool is in one group")
ALWAYS = {"media_check_job", "media_list_jobs", "media_cancel_job", "media_status", "search_library", "list_assets"}
private_tools = set(P.PRIVATE_TOOLS)
check(set(grouped) <= names, "every grouped tool exists", set(grouped) - names)
check(names - set(grouped) - private_tools == ALWAYS, "a new tool belongs in a group of mcp_compat.CHAT_GROUPS", names - set(grouped) - private_tools ^ ALWAYS)
keys = {f"CHAT_TOOLS_{g}" for g in M.CHAT_GROUPS}
check(keys == {k for k in L.LIVE if k.startswith("CHAT_TOOLS_")}, "every group has its switch")


def listed():
    import mcp.types as T
    r = asyncio.run(S.mcp._mcp_server.request_handlers[T.ListToolsRequest](T.ListToolsRequest(method="tools/list")))
    return {t.name for t in r.root.tools}


everything = listed()
check(set(grouped) | ALWAYS <= everything, "all on: chat sees them all")
M.CHAT_TOOLS_PRINT = "0"
check(everything - listed() == set(M.CHAT_GROUPS["PRINT"]), "a group switched off is not listed")
check("get_3d_print_guide" in {t.name for t in asyncio.run(S.mcp.list_tools())}, "and still there for the console and by name")
M.CHAT_TOOLS_PRINT = "1"

# ---- fixed versions
low = lambda s: re.split(r"[\[=<>~! ]", s.strip())[0].lower().replace("_", "-")
rows = lambda f: [x for x in (ROOT / "mcp/build" / f).read_text().splitlines() if x.strip() and not x.startswith("#")]
lock = rows("requirements.lock")
check(all("==" in x for x in lock), "the lock names one version of each", [x for x in lock if "==" not in x])
missing = {low(x) for x in rows("requirements.in")} - {low(x) for x in lock}
check(not missing, "everything asked for is in the lock", missing)
check("opencv-python" not in {low(x) for x in lock}, "opencv-python stays out (it hides the headless build)")
docker = (ROOT / "mcp/build/Dockerfile").read_text()
check("--no-deps -r /tmp/requirements.lock" in docker and "COPY requirements.lock" in docker, "the image installs the lock")

# ---- 3D assembly: a loose disc that came in two halves joins the wheel it lies in
disc = trimesh.creation.cylinder(0.3, 0.1, sections=48)
for _ in range(2):
    disc = disc.subdivide()
tyre = trimesh.creation.annulus(1.1, 1.5, 0.4, sections=48)
for _ in range(2):
    tyre = tyre.subdivide()
both = trimesh.util.concatenate([tyre, disc])
c, area = both.triangles_center, both.area_faces
k = len(tyre.faces)
left = np.arange(len(both.faces)) >= k
units = [np.arange(k), np.flatnonzero(left & (c[:, 0] < 0)), np.flatnonzero(left & (c[:, 0] >= 0))]
box = {"wheel": (both.bounds[0], both.bounds[1])}
surface = A.Surface(both) if A.Surface.__init__.__code__.co_argcount == 2 else A.Surface(both.vertices, both.faces)
got, _, _ = A.match_segments(units, c, area, box, ["wheel"], surface)
check(sorted(got["wheel"]) == [0, 1, 2], "both halves are part of the wheel", got)
print(f"server and services: all {n} checks passed")
