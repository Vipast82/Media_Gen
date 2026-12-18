"""5.57.0: the library trash. Deleting a job or library files in the console moves them (and the job records) into
OUTPUT_ROOT/.trash/<group>; a group can be restored or deleted for good; groups past LIB_TRASH_KEEP_DAYS go for good."""
import json, os, sys, tempfile, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="mg557_"))
os.environ.update(STATE_DIR=str(tmp / "state"), OUTPUT_ROOT=str(tmp / "out"), WORKFLOW_DIR=str(REPO / "mcp" / "workflows"),
                  UI_HOSTS="testserver")
(tmp / "state" / "jobs").mkdir(parents=True)
(tmp / "out").mkdir()
sys.path.insert(0, str(REPO / "mcp" / "build"))
import server as S  # noqa: E402
import libtrash as T  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


img = S._dest("personal", "image")
for n in ("fox_aaaa1111.png", "fox_aaaa1111_alt1.png", "owl_bbbb2222.png"):
    (img / n).write_bytes(b"\x89PNG" + n.encode() * 50)
(img / "fox_aaaa1111.png.json").write_text(json.dumps({"job": "aaaa11112222"}))
shots = img / "fox_aaaa1111"
shots.mkdir()
(shots / "shot1.png").write_bytes(b"x" * 100)
rec = {"id": "aaaa11112222", "tool": "generate_image", "kind": "image", "library": "personal", "name": "fox",
       "status": "done", "created": "2026-12-18T00:00:00+00:00", "params": {},
       "files": {"png": S._url(img / "fox_aaaa1111.png"), "alt1": S._url(img / "fox_aaaa1111_alt1.png")},
       "children": ["cccc33334444"]}
child = {"id": "cccc33334444", "tool": "edit_image", "kind": "image", "library": "personal", "name": "fox_step",
         "status": "done", "created": "2026-12-18T00:00:00+00:00", "params": {}, "files": {}, "parent": "aaaa11112222"}
for r in (rec, child):
    S._jobs[r["id"]] = r
    S._job_file(r["id"]).write_text(json.dumps(r))

H = {"X-MG": "1", "Origin": "http://testserver"}
app = S.mcp.streamable_http_app()
with TestClient(app) as c:
    r = c.delete("/api/jobs/aaaa11112222", headers=H)
    check(r.status_code == 200 and r.json()["files_removed"] >= 2 and r.json()["trash"], f"delete a job: {r.status_code} {r.text[:200]}")
    gid = r.json()["trash"]
    check(not (img / "fox_aaaa1111.png").exists() and not (img / "fox_aaaa1111_alt1.png").exists() and not shots.exists(),
          "the job's files, alternate and shots folder left the library")
    check((T.root() / gid / "personal" / "image" / "fox_aaaa1111.png").is_file()
          and (T.root() / gid / "personal" / "image" / "fox_aaaa1111" / "shot1.png").is_file(),
          "they sit in the trash at the same place under the libraries")
    check("aaaa11112222" not in S._jobs and "cccc33334444" not in S._jobs and not S._job_file("aaaa11112222").exists(),
          "the job and its step left the job list")
    t = c.get("/api/library/trash", headers=H).json()
    g = t["groups"][0]
    check(len(t["groups"]) == 1 and g["kind"] == "job" and set(g["jobs"]) == {"aaaa11112222", "cccc33334444"}
          and g["bytes"] > 0 and g["expires"] and t["keep_days"] == 7, f"the trash lists the delete ({g})")
    check((img / "owl_bbbb2222.png").is_file(), "other files are untouched")

    r = c.post("/api/library/trash/restore", headers=H, json={"ids": [gid]})
    check(r.status_code == 200 and r.json()["restored"] == [gid] and not r.json()["errors"], r.text[:300])
    check((img / "fox_aaaa1111.png").is_file() and (shots / "shot1.png").is_file() and (img / "fox_aaaa1111.png.json").is_file(),
          "restore puts the files, folder and sidecar back")
    check(S._get("aaaa11112222")["files"]["png"] and S._get("cccc33334444") and S._job_file("aaaa11112222").is_file(),
          "and the job records")
    check(not (T.root() / gid).exists() and c.get("/api/library/trash", headers=H).json()["groups"] == [],
          "the trash is empty again")

    # files from the Files page
    r = c.post("/api/files/delete", headers=H, json={"paths": ["personal/image/owl_bbbb2222.png"]})
    check(r.status_code == 200 and r.json()["removed"] == 1 and r.json()["trash"], r.text[:200])
    owl_gid = r.json()["trash"]
    check(not (img / "owl_bbbb2222.png").exists(), "a deleted file leaves the library")
    # a taken name is restored beside it
    (img / "owl_bbbb2222.png").write_bytes(b"new owl")
    c.post("/api/library/trash/restore", headers=H, json={"ids": [owl_gid]})
    check((img / "owl_bbbb2222_restored.png").is_file() and (img / "owl_bbbb2222.png").read_bytes() == b"new owl",
          "a restore never overwrites a newer file of the same name")

    # delete for good, and empty
    r1 = c.post("/api/files/delete", headers=H, json={"paths": ["personal/image/owl_bbbb2222_restored.png"]}).json()["trash"]
    r2 = c.delete("/api/jobs/aaaa11112222", headers=H).json()["trash"]
    r = c.post("/api/library/trash/empty", headers=H, json={"ids": [r1]}).json()
    check(r["deleted"] == [r1] and r["freed_bytes"] > 0 and not (T.root() / r1).exists(), "delete one item for good")
    left = c.get("/api/library/trash", headers=H).json()["groups"]
    check([g["id"] for g in left] == [r2], "the other stays")
    r = c.post("/api/library/trash/empty", headers=H, json={}).json()
    check(r["deleted"] == [r2] and c.get("/api/library/trash", headers=H).json()["groups"] == [], "empty the whole trash")

# purge: a group past the keep time goes, a fresh one stays
g_old = T.Group("files", "old")
(img / "old.png").write_bytes(b"o")
g_old.move(img / "old.png")
old = g_old.commit()
g_new = T.Group("files", "new")
(img / "new.png").write_bytes(b"n")
g_new.move(img / "new.png")
g_new.commit()
groups = T._load()
for g in groups:
    if g["id"] == old["id"]:
        g["deleted"] = "2026-12-01T00:00:00+00:00"
T._save(groups)
res = T.purge()
check(res["deleted"] == [old["id"]] and [g["label"] for g in T.list_groups()["groups"]] == ["new"],
      f"the purge removes only groups past {T.KEEP_DAYS:g} days ({res})")
check(not g_old.move(tmp / "elsewhere.txt"), "nothing outside the libraries is ever moved")
_ui = open(REPO / "mcp" / "build" / "ui" / "index.html").read()
check('id="ftrash"' in _ui and "/api/library/trash/restore" in _ui and "can't be undone." not in _ui.split("Delete job", 1)[1][:300],
      "the Files page has the trash, and the job delete no longer says it can't be undone")
check("libtrash.py" in open(REPO / "mcp" / "build" / "Dockerfile").read(), "libtrash.py is in the image")
_srv = open(REPO / "mcp" / "build" / "server.py").read()
check("libtrash.purge()" in _srv.split("def work_sweep_loop", 1)[1][:600], "the 6-hourly sweep purges the trash")
print(f"check_557: {ok} checks passed")
