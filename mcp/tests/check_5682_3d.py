"""5.68.2, without a GPU: a head correction that takes away what the head wears (BS-MATRIARCH's hair curlers on 5.68.1)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_5662_3d as C2  # noqa: E402
import parts3d as P  # noqa: E402

n = 0


def check(ok, msg=""):
    global n
    assert ok, msg
    n += 1


RABBIT = dict(description="a crouched rabbit on four legs, two ears, hair curlers, a small round white tail", expected_legs=4,
              expected_parts={"tails": 1, "ears": 2})
body = {"body": "quadruped", "animal": "rabbit", "items": []}


def tail_from(j, c):
    return next(k for k, v in j["prod"].items() if [v] == c["ref_a_tail"]["images"])


j, c = C2.build("lost0", body, {"turned": [False]}, **RABBIT)
check("ref_a_head_2" not in c and tail_from(j, c) == "ref_a_head", "nothing lost: one correction")
j, c = C2.build("lost1", body, {"turned": [False], "gone": [["the hair curlers"], []]}, **RABBIT)
check("hair curlers" in c["ref_a_head_2"]["prompt"] and c["ref_a_head_2"]["images"] == [j["prod"]["ref_a"]], list(c))
check(tail_from(j, c) == "ref_a_head_2" and c["ref_a_head_2"]["seed"] != c["ref_a_head"]["seed"], "the second one kept them")
j, c = C2.build("lost2", body, {"turned": [False], "gone": [["hair curlers"], ["hair curlers"]]}, **RABBIT)
check(tail_from(j, c) == "ref_a" and any("was not used" in x for x in j["notes"]), "lost twice: the first picture stays")
ask = lambda x: P.lost_parts("a", "b", lambda *a, **k: {"gone": x})  # noqa: E731
check(ask(["the far ear", "second eye", "ears"]) == [] and ask(["Her curlers"]) == ["curlers"], "what is meant to go is not lost")
check(P.lost_parts("a", "b", None) == [], "no vision model")
print(f"check_5682_3d: {n} checks passed")
