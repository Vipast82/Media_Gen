"""5.70.1: the filaments a user names in a chat are remembered for later prints (set_3d_print_filaments).
No network, no GPU. Run: d=$(mktemp -d); STATE_DIR=$d/st OUTPUT_ROOT=$d/out python3 mcp/tests/check_5701_filaments.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
d = tempfile.mkdtemp()
os.environ.setdefault("STATE_DIR", d + "/st"); os.environ.setdefault("OUTPUT_ROOT", d + "/out")
os.makedirs(os.environ["STATE_DIR"] + "/jobs", exist_ok=True)
import server as S  # noqa: E402
import print3d as D, printsetup as U  # noqa: E402

n = 0


def check(ok, what):
    global n
    n += 1
    if not ok:
        raise SystemExit(f"FAILED: {what}")


S._llm_ready = lambda: True
lib = S.library_names("personal")[0]

# 5.70.1: the filaments a user names in a chat are remembered
import livesettings as LS  # noqa: E402
def loaded():
    return [(q["slot"], q["hex"], q.get("material"), q["use"]) for q in sorted([*U.filaments(D.PRINT_FILAMENTS)[0], *filter(None, [U.filaments(D.PRINT_FILAMENTS)[1]])], key=lambda q: q["slot"])]
said = S.set_3d_print_filaments("Red, white, black, and yellow")
check(D.PRINT_FILAMENTS == "Red,white,black,yellow" and "1 Red PLA, 2 white PLA, 3 black PLA, 4 yellow PLA" in said, f"{D.PRINT_FILAMENTS} {said}")
check("Red,white,black,yellow" in LS._file().read_text(), "kept for the next start")
check("1 Red PLA" in D.guide_text() and "remembered" in D.guide_text(), "the guide says what is loaded")
cap = S.capture_job("create_3d_print", library=lib, prompt="a red star")
check([c["name"] for c in cap["params"]["colors"]] == ["Red", "white", "black", "yellow"], f"a print that names none gets them: {cap['params']['colors']}")
cap = S.capture_job("create_3d_print", library=lib, prompt="a red star", filaments="green and white")
check([c["name"] for c in cap["params"]["colors"]] == ["green", "white"] and D.PRINT_FILAMENTS.startswith("Red"), "others for one print leave the remembered ones alone")
S.set_3d_print_filaments(["dissolvable support"], slot=4)
check(loaded()[3][2:] == ("PVA", "support") and len(loaded()) == 4 and loaded()[0][1] == U.colour("red")["hex"], f"{loaded()}")
S.set_3d_print_filaments("blue PETG", slot=2)
check(loaded()[1] == (2, U.colour("blue")["hex"], "PETG", "color") and loaded()[3][2] == "PVA", f"{loaded()}")
for v in (["Snow White #F4F4F0", "matte black PLA", "silk gold PLA", "BVOH"], ["#1F4FC4", "white PETG for supports"], ["red", "support for PLA"], [{"name": "Lava, hot", "hex": "#D02020", "material": "PETG"}, "white"]):
    S.set_3d_print_filaments(v)
    c, s = U.filaments(v)
    want = [(q["slot"], q["hex"], q.get("material"), q["use"]) for q in sorted([*c, *filter(None, [s])], key=lambda q: q["slot"])]
    check(loaded() == want, f"{v}: {D.PRINT_FILAMENTS} -> {loaded()}, not {want}")
before = D.PRINT_FILAMENTS
for bad in (dict(filaments=["red", "white", "black", "yellow", "blue"]), dict(filaments=["blurple"]), dict(filaments=["red"], slot=4), dict(filaments=["red", "blue"], slot=1), dict(filaments=["red"], slot=7), dict(filaments=[], slot=1)):
    try:
        S.set_3d_print_filaments(**bad)
        check(False, f"{bad} was taken")
    except ValueError:
        check(D.PRINT_FILAMENTS == before, "nothing changed")
S.set_3d_print_filaments([])
check(D.PRINT_FILAMENTS == "" and "no filaments are remembered" in D.guide_text(), "forgotten")
print(f"check_5701_filaments: {n} checks passed")
