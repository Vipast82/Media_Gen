"""Check of review_playthrough's issue finding (pt_issues) with fake word lists in place of Whisper (no GPU, no
network, no server). Run:  python mcp/tests/check_pt_issues.py"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "mcp" / "build"))
import pt_issues as P  # noqa: E402


def words(*parts):
    """parts: (start_time, "sentence", [prob]) -> word list with 0.3 s per word, timings in order."""
    out = []
    for part in parts:
        t, text = part[0], part[1]
        p = part[2] if len(part) > 2 else 0.95
        for w in text.split():
            out.append({"w": w, "s": round(t, 3), "e": round(t + 0.25, 3), "p": p})
            t += 0.3
    return out


def run(*parts, **kw):
    return P.find_issues(P.utterances(words(*parts)), **kw)


def live(issues):
    return [i for i in issues if not i["retracted"]]


# utterances split at pauses and sentence ends
u = P.utterances(words((0, "the door is clipping."), (1.6, "okay moving on"), (10, "next thing")))
assert len(u) == 3, [x["text"] for x in u]
assert u[0]["text"] == "the door is clipping." and abs(u[0]["start"]) < 1e-6

# marker grouping: a bug, then 'I expected' within 4 s on the same point = one issue
iss, mode = run((10, "bug, the door won't open when I walk up."), (13, "I expected it to open automatically."))
assert len(iss) == 1 and "marker words" in mode, (iss, mode)
i = iss[0]
assert i["id"] == "P-001" and i["type"] == "bug", i
assert i["expected"].lower() == "it to open automatically", i["expected"]
assert "door won't open" in i["observed"].lower(), i["observed"]
assert i["start"] == 10 and i["end"] > 13 and i["start_mmss"] == "00:10"
assert i["detected_by"] == "spoken" and i["confidence"] >= 0.8

# utterances within ~4 s without a marker join; a long gap ends the issue
iss, _ = run((5, "bug the health bar is wrong."), (7.5, "it shows full health after the hit."),
             (40, "nice view over here."))
assert len(iss) == 1 and "full health" in iss[0]["said"], iss

# a new (starting) marker splits even when close
iss, _ = run((5, "bug the jump is broken."), (7, "another issue the map icon is missing."))
assert len(iss) == 2, [x["said"] for x in iss]
assert iss[1]["id"] == "P-002"

# retraction: 'scratch that' marks the previous issue retracted (kept in the list, out of the live list)
iss, _ = run((5, "bug the coin counter is wrong."), (8, "oh scratch that, it was right."),
             (30, "issue the shop button does nothing."))
assert len(iss) == 2 and iss[0]["retracted"] and not iss[1]["retracted"], [(x["said"], x["retracted"]) for x in iss]
assert len(live(iss)) == 1
iss, _ = run((5, "bug the coin counter is wrong."), (20, "never mind."))
assert iss[0]["retracted"]

# filler stripped from said only, raw keeps it
iss, _ = run((3, "um so uh bug the door you know clips through the floor."))
assert "um" not in iss[0]["said"].lower().split() and "you know" not in iss[0]["said"].lower(), iss[0]["said"]
assert "uh" in iss[0]["raw"].split() and "you know" in iss[0]["raw"], iss[0]["raw"]

# spoken severity vs guessed
iss, _ = run((3, "bug this is game breaking, the boss never spawns."))
assert iss[0]["severity"] == "blocker" and iss[0]["severity_source"] == "spoken", iss[0]
iss, _ = run((3, "minor bug the shadow flickers on the wall."))
assert iss[0]["severity"] == "minor" and iss[0]["severity_source"] == "spoken"
iss, _ = run((3, "just a nitpick the font is a bit small."))
assert iss[0]["severity"] == "nit" and iss[0]["severity_source"] == "spoken", iss[0]
iss, _ = run((3, "bug the game crashed when I opened the map."))
assert iss[0]["severity"] == "blocker" and iss[0]["severity_source"] == "guessed"
iss, _ = run((3, "suggestion the prompt should be bigger."))
assert iss[0]["type"] == "suggestion" and iss[0]["severity_source"] == "guessed"
assert "bigger" in iss[0]["suggestion"], iss[0]

# fields are never invented: nothing about expectation said -> empty
iss, _ = run((3, "bug the lamp floats above the table."))
assert iss[0]["expected"] == "" and iss[0]["suggestion"] == "", iss[0]
for f in ("expected", "observed", "suggestion"):
    if iss[0][f]:
        assert P._grounded(iss[0][f], iss[0]["said"], 1.0), (f, iss[0][f])
iss, _ = run((3, "I expected the prompt to say press E."), (5, "but it says press F."))
assert iss[0]["type"] == "expectation" and "press e" in iss[0]["expected"].lower(), iss[0]
assert "press f" in iss[0]["observed"].lower(), iss[0]["observed"]

# repeats: the same bug narrated again later becomes one issue with repeats[]
iss, _ = run((10, "bug the door is clipping through the floor."), (95, "bug the door is clipping through the floor again."),
             (200, "issue the music cuts out."))
lv = live(iss)
assert len(lv) == 2 and lv[0]["repeats"] == [95.0], [(x["said"], x["repeats"]) for x in lv]

# 'let me try that again' links the next attempt to the first
iss, _ = run((10, "bug that hit didn't register."), (14.5, "let me try that again."),
             (25, "bug yeah the hit didn't count."))
lv = live(iss)
assert len(lv) == 1 and lv[0]["repeats"] == [25.0], [(x["said"], x["repeats"]) for x in lv]

# mixed audio: a weak-signal sentence without a marker (could be an NPC) is unattributed; marker speech counts
iss, mode = run((5, "you are stuck in the dungeon forever."), (30, "bug the lever doesn't work."), mixed_audio=True)
assert "mixed audio" in mode
lv = live(iss)
assert [x["unattributed"] for x in lv] == [True, False], [(x["said"], x["unattributed"]) for x in lv]
iss, _ = run((5, "you are stuck in the dungeon forever."), mixed_audio=False)
assert iss and not iss[0]["unattributed"] and iss[0]["confidence"] < 0.8

# glossary terms set the area
iss, _ = run((3, "bug the carrot cannon misfires in the warren."), glossary_terms=["Carrot Cannon", "Warren"])
assert iss[0]["area"] == "Carrot Cannon" and iss[0]["area_source"] == "glossary", iss[0]
iss, _ = run((3, "bug the inventory screen doesn't close."))
assert iss[0]["area_source"] == "said" and "inventory" in iss[0]["area"].lower(), iss[0]
iss, _ = run((3, "bug it flickers."))
assert iss[0]["area"] == "" and iss[0]["area_source"] == "guess"

# context_before carries the last ~30 s
iss, _ = run((0, "I pressed E at the gate and walked in."), (5, "bug the gate closed on me."))
assert "pressed E at the gate" in iss[0]["context_before"], iss[0]["context_before"]

# deictic words are noted for the frame window
iss, _ = run((3, "bug this right here is clipping."))
assert iss[0]["deictic"] is True

# notes merge as extra issues
notes = P.parse_notes("01:30 door wont open\n1:02:03 - crash on loading\nnot a note\n[00:05] tiny typo on sign")
assert [n["t"] for n in notes] == [90.0, 3723.0, 5.0], notes
iss, _ = run((10, "bug the door is broken."), notes_items=notes)
assert len(iss) == 4 and sum(1 for x in iss if x["detected_by"] == "notes") == 3
assert [x["id"] for x in iss] == ["P-001", "P-002", "P-003", "P-004"] and iss[0]["start"] == 5.0

# low-confidence stretches
ws = words((0, "bug the thing is"), (1.2, "mumble garble wobble zork", 0.2), (2.4, "broken now", 0.9))
st = P.low_confidence_stretches(ws, 0.5, min_len=0.8)
assert st and st[0]["mmss"] == "00:01", st
assert P.low_confidence_stretches(ws, 0.5, min_len=5.0) == []
iss, _ = P.find_issues(P.utterances(ws), low_conf=0.5)
assert iss and isinstance(iss[0]["low_confidence"], list)
iss2, _ = P.find_issues(P.utterances(words((0, "bug the menu is broken."), (2.0, "blah blah blah blah blah blah blah blah", 0.1))))
assert iss2[0]["low_confidence"] == ["00:02"], iss2[0]["low_confidence"]

# ---- LLM mode
W = words((10, "bug the door won't open when I walk up."), (13, "I expected it to open."),
          (30, "nice music here."), (40, "suggestion the prompt should be bigger."))
U = P.utterances(W)


def llm_good(system, user, n, t):
    assert "[0]" in user and "[3]" in user
    return {"issues": [
        {"utts": [0, 1], "type": "bug", "severity": "major", "severity_spoken": False, "expected": "open",
         "observed": "the door won't open", "suggestion": "", "area": "door", "title": "Door won't open",
         "retracts": False},
        {"utts": [3], "type": "suggestion", "severity": "minor", "severity_spoken": False, "expected": "",
         "observed": "", "suggestion": "the prompt should be bigger", "area": "", "title": "Bigger prompt",
         "retracts": False}]}


iss, mode = P.find_issues(U, llm=llm_good)
assert mode.startswith("issues found by the text model") and len(iss) == 2, (mode, iss)
assert iss[0]["observed"] == "the door won't open" and iss[0]["area"] == "door" and iss[0]["title"] == "Door won't open"
assert iss[1]["suggestion"] == "the prompt should be bigger"


def llm_bad(system, user, n, t):
    return "this is not json"


iss, mode = P.find_issues(U, llm=llm_bad)
assert "couldn't be used" in mode and len(live(iss)) == 2, (mode, [x["said"] for x in iss])


def llm_raises(system, user, n, t):
    raise RuntimeError("connection refused")


iss, mode = P.find_issues(U, llm=llm_raises)
assert "couldn't be used" in mode and "connection refused" in mode


def llm_bad_index(system, user, n, t):
    return {"issues": [{"utts": [7], "type": "bug"}]}


iss, mode = P.find_issues(U, llm=llm_bad_index)
assert "couldn't be used" in mode


def llm_invents(system, user, n, t):
    return {"issues": [{"utts": [0, 1], "type": "bug", "severity": "blocker", "severity_spoken": True,
                        "expected": "the door should slide open with a hiss and a green light",
                        "observed": "the door won't open", "suggestion": "add a door animation with sound",
                        "area": "castle gate", "title": "Castle gate animation is missing", "retracts": False}]}


iss, mode = P.find_issues(U, llm=llm_invents)
i = iss[0]
assert "left out" in mode, mode
assert "hiss" not in i["expected"] and "animation" not in i["suggestion"], i
assert i["observed"] == "the door won't open"
assert i["area"] != "castle gate" and "Castle gate" not in i["title"], i
assert i["severity_source"] == "guessed", i        # 'severity_spoken' claimed but no severity word was said


def llm_empty(system, user, n, t):
    return {"issues": []}


iss, mode = P.find_issues(U, llm=llm_empty)
assert "couldn't be used" in mode and len(live(iss)) >= 1    # rules found issues, so the empty answer is a failure

# LLM retraction only honoured when a retract phrase was said
W2 = words((5, "bug the coin counter is wrong."), (8, "scratch that."))
U2 = P.utterances(W2)
iss, _ = P.find_issues(U2, llm=lambda s, u, n, t: {"issues": [{"utts": [0], "type": "bug"},
                                                              {"utts": [1], "retracts": True}]})
assert iss[0]["retracted"], iss

# rank: worst first, retracted last
iss, _ = run((1, "minor bug the font is small."), (20, "bug the game crashed."), (40, "bug the hud is wrong."),
             (43, "scratch that."))
r = P.rank(iss)
assert r[0]["severity"] == "blocker" and r[-1]["retracted"], [(x["severity"], x["retracted"]) for x in r]

# custom markers replace the defaults
iss, _ = run((3, "flag the bridge sways."), (20, "bug the lamp is off."), markers=["flag"])
assert len(live(iss)) == 1 and "bridge" in iss[0]["said"], [x["said"] for x in iss]

# JSON-serialisable records with the stable keys
iss, _ = run((10, "bug the door won't open."))
keys = {"id", "type", "severity", "severity_source", "title", "start", "end", "start_mmss", "end_mmss", "said", "raw",
        "expected", "observed", "suggestion", "area", "area_source", "detected_by", "confidence", "repeats",
        "retracted", "unattributed", "context_before", "low_confidence", "segment"}
assert keys <= set(iss[0]), keys - set(iss[0])
assert not any(k.startswith("_") for k in iss[0])
json.dumps(iss)
assert P.find_issues([]) == ([], "issues found by marker words (no text model)")
print("ok")
