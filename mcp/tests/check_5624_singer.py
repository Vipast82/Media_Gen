"""5.62.4: the singer service sends score jobs to one long-lived scorer (judges stay loaded), stops it when idle,
and reports a crash; other kinds keep their own process. Uses a stand-in singer_job.py."""
import json, os, shutil, sys, tempfile, time, importlib.util, pathlib
src = pathlib.Path(__file__).resolve().parents[2] / "singer" / "singer_api.py"
tmp = pathlib.Path(tempfile.mkdtemp())
shutil.copy(src, tmp / "singer_api.py")
(tmp / "singer_job.py").write_text('''
import json, os, sys, time, pathlib
assert sys.argv[1:] == ["--serve-score"]
for line in sys.stdin:
    d = pathlib.Path(line.strip())
    spec = json.loads((d / "spec.json").read_text())
    if spec.get("crash"):
        sys.exit(3)
    st = json.loads((d / "status.json").read_text())
    st.update(state="done", result={"scores": [{"aes": 1}] * len(spec["items"]), "pid": os.getpid()})
    (d / "status.json").write_text(json.dumps(st))
''')
os.environ.update(SINGER_DIR=str(tmp / "root"), SOULX_DIR=str(tmp), SCORE_KEEP_SECONDS="1")
spec_ = importlib.util.spec_from_file_location("singer_api", tmp / "singer_api.py")
api = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(api)
api.WORK = tmp / "work"; api.WORK.mkdir(parents=True)
def job(j, **extra):
    d = api.WORK / j; d.mkdir()
    (d / "spec.json").write_text(json.dumps({"id": j, "kind": "score", "items": [{}, {}], **extra}))
    api.write_status(j, state="queued"); api._busy["id"] = j
    api.run(j)
    return api.read_status(j)
a, b = job("s1"), job("s2")
assert a["state"] == "done" and b["state"] == "done", (a, b)
assert a["result"]["pid"] == b["result"]["pid"], "the scorer should be reused"
assert api._busy["id"] is None
c = job("s3", crash=True)
assert c["state"] == "failed" and "exited" in c["error"], c
d = job("s4")
assert d["state"] == "done" and d["result"]["pid"] != a["result"]["pid"], "a new scorer after the crash"
# idle stop: the reaper's check, run once by hand
api._scorer["last"] = time.time() - 5
p = api._scorer["proc"]
with api._lock:
    if p and p.poll() is None and not api._busy["id"] and time.time() - api._scorer["last"] > api.SCORE_KEEP_SECONDS:
        p.terminate(); api._scorer["proc"] = None
p.wait(timeout=5); assert p.poll() is not None
print("singer scorer checks ok")
