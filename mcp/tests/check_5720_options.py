"""5.72.0: time and filament for the same print in one, two, three and four colours. No slicer and no GPU: the slicer's answer is a stand-in."""
import json
import os
import sys
import tempfile
from pathlib import Path

d = tempfile.mkdtemp()
os.environ.setdefault("STATE_DIR", d + "/st")
os.environ.setdefault("OUTPUT_ROOT", d + "/out")
os.environ["SLICER_URL"], os.environ["PRINT_FILAMENTS"] = "", "white, black, yellow, red"
os.makedirs(os.environ["STATE_DIR"] + "/jobs", exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import numpy as np  # noqa: E402

import server as S  # noqa: E402
import print3d as D  # noqa: E402
import printmix as X  # noqa: E402
import printoptions as O  # noqa: E402
import printsetup as U  # noqa: E402

n = 0


def check(ok, what):
    global n
    n += 1
    if not ok:
        print("FAILED:", what)
        sys.exit(1)


rack = U.filaments("white, black, yellow, red")[0]
short = lambda area, cols=rack: [(p["colors"], p["map"]) for p in O.plans(cols, np.array(area, float))]          # noqa: E731
check(short([1900, 200, 0, 60]) == [(1, [1, 1, 1, 1]), (2, [1, 2, 1, 2]), (3, None)] or short([1900, 200, 0, 60])[-1] == (3, None), short([1900, 200, 0, 60]))
check(short([1900, 0, 0, 0]) == [(1, None)], "a print in one colour has nothing to compare")
mixed = rack + [X.entry(rack, t) for t in ([2, 3, 3], [3, 3, 4], [2, 3, 4])]
got = O.plans(mixed, np.array([5700, 570, 0, 0, 12570, 8490, 2670.]))
check([p["colors"] for p in got] == [1, 2, 3, 4, 5] and got[-1]["mixed"] and got[-1]["map"] is None, got)
for p in got[:-1]:
    used = {p["map"][i] for i in (0, 1, 4, 5, 6)}
    check(len(used) == p["colors"] and max(used) <= 4, f"{p['colors']} colours are {p['colors']} real filaments: {p}")
check(got[1]["map"][0] == 1, "white stays white beside black")
fox = O.plans(rack + [X.entry(rack, t) for t in ([2, 3, 3], [3, 3, 4], [2, 4])], np.array([3080, 420, 0, 0, 8240, 7160, 1080.]))
for q in fox[1:4]:
    check(q["map"][0] != q["map"][1] and q["map"][0] != q["map"][4], f"5.72.1: in {q['colors']} colours the pupils stay off the white and the name off the base: {q['map']}")
check(fox[0]["map"][0] != 2, "one colour is not black when the model is not")

calls = []


def sliced(path, spec, dest):
    """Longer for every colour more, as a slicer would find."""
    title = Path(path).name
    calls.append((title, spec))
    dest.write_bytes(Path(path).read_bytes())
    many = {"1color": 1, "2colors": 2, "3colors": 3, "4colors": 4}.get(next((k for k in ("1color", "2colors", "3colors", "4colors") if k in title), ""), 4)
    return {"ok": True, "printer": "Snapmaker U1", "profile": "0.2mm Standard", "seconds": 1200 * many, "grams": 10.0 * many, "tower_grams": 2.0 * (many - 1), "support_grams": 0.0,
            "changes": 50 * (many - 1), "filaments": [{"filament": i + 1, "hex": "#000000", "grams": 10.0} for i in range(many)], "spots": np.zeros((0, 4))}


D.slice_project, D.SLICER_URL, S._llm_ready = sliced, "http://x", lambda: False
lib = S.library_names("personal")[0]


def run(tool, **kw):
    cap = S.capture_job(tool, library=lib, **kw)
    j = S.create_child("x", cap)
    with S._lock:
        S._jobs[j]["parent"] = None
    S.LOCAL_RUNNERS[cap["workflow"]](None, j)
    return S._get(j)


sign = {"title": "sign", "colors": [{"name": "white", "hex": "#F4F4F0"}, {"name": "black", "hex": "#1A1A1A"}, {"name": "red", "hex": "#D02020"}],
        "parts": [{"id": "plate", "shape": "box", "size": [80, 30, 4], "color": 1}, {"id": "word", "shape": "text", "text": "OPEN", "on": "plate", "face": "top", "height": 12, "style": "raised",
                                                                                     "depth": 1, "color": 2},
                  {"id": "bar", "shape": "box", "size": [70, 3, 5], "at": [0, -12, 0], "color": 4}]}
j = run("create_3d_print", design=sign, filaments=["white", "black", "yellow", "red"], review=False, name="sign")
check(j["status"] == "done", j.get("error"))
opt = j["print3d"].get("options") or []
check(opt, f"options: {j['notes']} {j['print3d'].get('slice')}")
check([o["colors"] for o in opt] == [1, 2, 3] and [o["design"] for o in opt] == [False, False, True], [(o["colors"], o["design"]) for o in opt])
check(opt[0]["seconds"] < opt[1]["seconds"] and opt[0]["filaments"][0]["name"] == "white" and opt[0]["filaments"][0]["grams"] == 10.0, opt[0])
for o in opt[:2]:
    f, pic = S._url_to_path(j["files"][f"{o['key']}_3mf"]), S._url_to_path(j["files"][f"{o['key']}_png"])
    check(Path(f).is_file() and Path(pic).is_file() and Path(f).name == o["files"][0], f"each option has its file and picture: {o['key']}")
check(Path(S._url_to_path(j["files"]["print_3mf"])).name not in {x for o in opt[:2] for x in o["files"]}, "the design's own file stays the main one")
text = "\n".join(j["notes"])
check("1 color: about 20 min, 10 g: white 10 g" in text and "as designed" in text and "waste" in text, text)
check(all("mixes" not in spec for _, spec in calls), "no mixes in the plain ones")
json.dumps(j["print3d"])

calls.clear()
j = run("create_3d_print", design=sign, filaments=["white", "black", "yellow", "red"], review=False, compare=False, name="once")
check(len(calls) == 1 and "options" not in j["print3d"], "compare=false slices once")

real = sliced


def broken(path, spec, dest):
    if "2colors" in Path(path).name:
        raise RuntimeError("no answer")
    return real(path, spec, dest)


D.slice_project = broken
j = run("create_3d_print", design=sign, filaments=["white", "black", "yellow", "red"], review=False, name="half")
check(j["status"] == "done" and [o["colors"] for o in j["print3d"]["options"]] == [1, 3] and any("2 colors: not sliced" in x for x in j["notes"]), "one that fails is named, the print is there")
check(not any("2colors" in v for v in j["files"].values()), "and leaves no file")

D.slice_project = sliced
calls.clear()
big = {**sign, "parts": [{"id": "plate", "shape": "box", "size": [400, 60, 8], "color": 1}, {"id": "bar", "shape": "box", "size": [380, 10, 12], "at": [0, 0, 0], "color": 2}]}
j = run("create_3d_print", design=big, filaments=["white", "black"], review=False, name="long")
o = j["print3d"]["options"][0]
plates = sum("1color" in t for t, _ in calls)
check(j["status"] == "done" and plates >= 2 and len(o["files"]) == plates and o["seconds"] == 1200 * plates, f"pieces are added up: {plates}, {o}")

mixes = {**sign, "colors": mixed, "parts": [{**sign["parts"][0], "color": 1}, {"id": "post", "shape": "box", "size": [20, 10, 20], "color": 5}]}
calls.clear()
p = {"nozzle": 0.4, "layer": 0.12, "material": "PLA", "quality": None}
check(D.slice_spec(p, {"findings": []}, mixed, None)["mixes"] and "mixes" not in D.slice_spec(p, {"findings": []}, X.real(mixed), None, 0.2), "a spec without mixes for plain colours")
print(f"check_5720_options: {n} checks passed")
