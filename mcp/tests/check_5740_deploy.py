#!/usr/bin/env python3
"""deploy.sh (5.74.0) with a stand-in for docker: running jobs are not cut off unasked, settings are saved without the keys, and the
earlier image can be started again."""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
n = 0


def check(ok, what, more=""):
    global n
    n += 1
    if not ok:
        print("FAIL:", what, more)
        sys.exit(1)


d = pathlib.Path(tempfile.mkdtemp())
rel, state, fake = d / "rel", d / "state", d / "bin"
for p in (rel / "mcp/build", rel / "slicer", state / "jobs", state / "secrets", state / "models", state / "private/mine/refs", state / "voices/personal", fake):
    p.mkdir(parents=True)
shutil.copy(ROOT / "deploy.sh", rel)
(rel / "compose.yaml").write_text("services: {}\n")
(rel / "mcp/build/server.py").write_text('SERVER_VERSION = "9.9.9"\n')
for p in ("prefs.json", "ui_secret", "secrets/llm.json", "models/big.bin", "private/settings.json", "private/mine/refs/a.png", "voices/personal/amy.json"):
    (state / p).write_text("{}")
# images are files that hold an id; `exec` runs the command here
(fake / "docker").write_text(r'''#!/usr/bin/env python3
import os, subprocess, sys, pathlib
a = sys.argv[1:]; d = pathlib.Path(os.environ["FAKE"]); im = d / "images"; im.mkdir(exist_ok=True)
name = lambda t: im / t.replace("/", "_")
open(d / "log", "a").write(" ".join(a)[:200].replace("\n", " ") + "\n")
if a[0] == "compose":
    a = a[a.index("-f") + 2:]
    if a[0] == "exec":
        if os.environ.get("DOWN"): sys.exit(1)
        sys.exit(subprocess.call(a[3:], env={**os.environ, "STATE_DIR": str(d / "state")}))
    sys.exit(0)
if a[0] == "build": name(a[2]).write_text(os.environ["BUILD"])
elif a[0] == "tag":
    src = im / a[1].replace("/", "_"); name(a[2]).write_text(src.read_text() if src.exists() else a[1])
elif a[:2] == ["image", "inspect"]:
    f = name(a[-1])
    if not f.exists(): sys.exit(1)
    print(f.read_text())
''')
(fake / "docker").chmod(0o755)
(fake / "python").symlink_to(sys.executable)


def run(*args, build="new", **env):
    (d / "log").write_text("")
    r = subprocess.run(["bash", "deploy.sh", *args], cwd=rel, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
                       env={**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "FAKE": str(d), "BUILD": build, "MG_COMPOSE": "compose.yaml", **env})
    return r, (d / "log").read_text()


def image(tag):
    f = d / "images" / tag.replace("/", "_")
    return f.read_text() if f.exists() else None


r, log = run(build="v1")
check(r.returncode == 0 and "up -d --force-recreate --no-deps media-mcp" in log, "nothing running: it deploys", r.stdout + r.stderr)
check(image("foundry/media-mcp:previous") is None, "a first build has no earlier image")
tars = list((rel / "backups").glob("*.tar.gz"))
check(len(tars) == 1 and (tars[0].stat().st_mode & 0o077) == 0, "one backup, readable by its owner only", tars)
names = [m.removeprefix("./") for m in tarfile.open(tars[0]).getnames()]
check({"prefs.json", "voices/personal/amy.json", "private/settings.json", "jobs"} <= set(names), "settings, voices and jobs are in it", names)
check(not [x for x in names if x.startswith(("secrets", "models", "ui_secret")) or "refs/" in x], "no keys, models or private pictures", names)

r, log = run(build="v2")
check((image("foundry/media-mcp:local"), image("foundry/media-mcp:previous")) == ("v2", "v1"), "the image that ran is kept")
r, log = run(build="v2")
check(image("foundry/media-mcp:previous") == "v1", "the same build again does not push the earlier one out")
r, log = run("back")
check(r.returncode == 0 and " build" not in log and "up -d" in log, "back builds nothing and restarts", r.stdout + r.stderr)
check((image("foundry/media-mcp:local"), image("foundry/media-mcp:previous")) == ("v1", "v2"), "back starts the earlier image")
run("back")
check(image("foundry/media-mcp:local") == "v2", "a second back returns to the newer one")
r, log = run("back", "slicer")
check(r.returncode == 1 and "no earlier image" in r.stdout and "up -d" not in log, "no earlier image: said, and nothing restarted", r.stdout)

job = state / "jobs/a.json"
job.write_text(json.dumps({"id": "a", "status": "running"}))
(state / "jobs/b.json").write_text(json.dumps({"id": "b", "status": "running", "parent": "a"}))
r, log = run(build="v3")
check(r.returncode == 2 and "1 job(s) running" in r.stdout and "up -d" not in log, "a running job: not restarted unasked; its step is not counted", r.stdout)
check(image("foundry/media-mcp:previous") == "v2", "a stopped deploy keeps the image that runs")
r, log = run("--now", build="v3")
check(r.returncode == 0 and "up -d" in log, "--now restarts", r.stdout + r.stderr)
(fake / "sleep").write_text('#!/bin/sh\necho \'{"id": "a", "status": "done"}\' > "$FAKE/state/jobs/a.json"\n')
(fake / "sleep").chmod(0o755)
r, log = run("--wait", build="v3")
check(r.returncode == 0 and "waiting for 1" in r.stdout and "up -d" in log, "--wait waits for the job, then restarts", r.stdout + r.stderr)
r, log = run(build="v3", DOWN="1")
check(r.returncode == 0 and "no backup" in r.stdout and "up -d" in log, "media-mcp not up: it says so and starts it", r.stdout + r.stderr)
for k in range(8):
    (rel / f"backups/state-2020010{k}-000000.tar.gz").write_text("x")
(state / "jobs/b.json").unlink()
run(build="v3")
left = sorted(p.name for p in (rel / "backups").glob("state-*"))
check(len(left) == 5 and left[-1] > "state-2026", "the five newest backups stay", left)
shutil.rmtree(d)
print(f"deploy: all {n} checks passed")
