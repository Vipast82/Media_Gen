"""5.52.0: the quality system. Quality levels (call, console setting, default best), the picture judge (vision
rubric on a contact sheet, a side-by-side look on a close call, sharpness when the judge cannot answer), best of N
for generate_image / edit_image with the runners-up kept as alternates, and best of 2 per character-sheet view."""
import json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
_tmp = Path(tempfile.mkdtemp(prefix="mg552_"))
os.environ.setdefault("STATE_DIR", str(_tmp / "state"))
os.environ.setdefault("OUTPUT_ROOT", str(_tmp / "out"))
os.environ.setdefault("WORKFLOW_DIR", str(Path(__file__).resolve().parent.parent / "workflows"))
import numpy as np
from PIL import Image, ImageFilter
import server as S
import quality as Q
(S.STATE_DIR / "jobs").mkdir(parents=True, exist_ok=True)

ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


# ---- levels
check(Q.resolve_level(None, None) == "best", "no choice anywhere: best")
check(Q.resolve_level(None, "fast") == "fast" and Q.resolve_level("standard", "fast") == "standard",
      "the console setting is used, and a call's own choice wins")
check(Q.resolve_level("nonsense", "nope") == "best", "unknown values fall back to best")
check(Q.candidate_count("generate_image", "best") == 4 and Q.candidate_count("edit_image", "best") == 3
      and Q.candidate_count("generate_image", "standard") == 1 and Q.candidate_count("dub_video", "best") == 1,
      "candidates: 4 images, 3 edits at best; one otherwise and for tools not in the system yet")
check(S.quality_for() == "best", "the server's default level is best")
S.set_prefs({"quality": "fast"})
check(S.quality_for() == "fast" and S.quality_for("best") == "best", "the console setting changes the default")
S.set_prefs({"quality": "best"})
try:
    S.set_prefs({"quality": "ultra"})
    check(False, "an unknown level is refused")
except ValueError:
    check(True, "an unknown level is refused")

# ---- pictures to judge: a crisp one, a blurred copy, a noisy one
_d = _tmp / "pics"
_d.mkdir()
rng = np.random.default_rng(1)
base = Image.fromarray((np.indices((256, 256)).sum(0) % 64 * 4).astype(np.uint8)).convert("RGB")
for x in range(0, 256, 32):
    base.paste((200, 30, 30), (x, x, x + 16, x + 16))
paths = [_d / "crisp.png", _d / "blur.png", _d / "flat.png"]
base.save(paths[0])
base.filter(ImageFilter.GaussianBlur(4)).save(paths[1])
Image.new("RGB", (256, 256), (90, 90, 90)).save(paths[2])
check(Q.sharpness(paths[0]) > Q.sharpness(paths[1]) > Q.sharpness(paths[2]), "sharpness orders crisp > blurred > flat")
sheet = Q.contact_sheet(paths)
check(sheet.width > 2 * 200 and sheet.height > 2 * 200, f"three candidates sit on a 2 x 2 sheet ({sheet.size})")
check(Q.pair_view(paths[0], paths[1]).width > 500, "the close look shows two pictures side by side")

# no judge: sharpness picks
r = Q.judge_pictures(paths, "a red square pattern", ask=None)
check(r["order"][0] == 0 and r["judge"] == "sharpness only", f"without a judge the crispest wins ({r})")

calls = []


def ask_clear(system, content, max_tokens):
    calls.append(system[:30])
    assert any(c.get("type") == "image_url" for c in content), "the judge gets a picture"
    return {"pictures": {"A": {"match": 6, "flaws": ["smear"], "severity": 4, "look": 6},
                         "B": {"match": 9, "flaws": [], "severity": 0, "look": 8},
                         "C": {"match": 2, "flaws": ["empty"], "severity": 8, "look": 2}}, "best": "B", "why": "B is clean"}


r = Q.judge_pictures(paths, "a red square pattern", ask=ask_clear)
check(r["order"][0] == 1 and r["judge"] == "vision rubric" and not r["close_look"],
      f"the rubric beats sharpness: the clean, matching picture wins ({r['order']}, {r['scores']})")
check(r["details"][0]["flaws"] == ["smear"] and r["details"][1]["match"] == 9, "flaws and scores are kept per candidate")
check(len(calls) == 1, "a clear winner needs one judge call")
check("best of 3 (vision rubric): kept take 2" in Q.summary(r, 3), Q.summary(r, 3))

calls.clear()


def ask_close(system, content, max_tokens):
    calls.append(system)
    if "LEFT" in system:          # 5.61.2: asked both ways round; B is right first, then left
        return {"better": "right" if calls.count(system) % 2 else "left", "why": "right hand has five fingers"}
    return {"pictures": {"A": {"match": 8, "flaws": [], "severity": 1, "look": 7},
                         "B": {"match": 8, "flaws": [], "severity": 1, "look": 7},
                         "C": {"match": 1, "flaws": [], "severity": 9, "look": 1}}, "best": "A", "why": "close"}


r = Q.judge_pictures(paths, "x", ask=ask_close)
check(r["close_look"] and len(calls) == 3, "a close call gets the side-by-side look, both ways round")
check(r["order"][0] == 1 and "five fingers" in r["why"], f"the side-by-side verdict decides ({r['order']}, {r['why']})")


def ask_broken(system, content, max_tokens):
    raise RuntimeError("HTTP 500")


r = Q.judge_pictures(paths, "x", ask=ask_broken)
check(r["order"][0] == 0 and "did not answer" in r["why"], "a judge error falls back to sharpness and says so")
r = Q.judge_pictures(paths, "x", ask=lambda *a: {"pictures": {"A": {"match": 1, "severity": 9, "look": 1}}})
check(r["judge"] == "sharpness only" and "1 of 3" in r["why"], "a judge that skips pictures is not trusted")

refs_seen = []


def ask_refs(system, content, max_tokens):
    refs_seen.append(sum(1 for c in content if c.get("type") == "image_url"))
    assert "reference" in system
    return {"pictures": {"A": {"match": 5, "severity": 2, "look": 5}, "B": {"match": 9, "severity": 1, "look": 6}},
            "best": "B"}


r = Q.judge_pictures(paths[:2], "keep the face", ask=ask_refs, refs=[paths[2]], ref_note="the original")
check(refs_seen == [2] and r["order"][0] == 1, "references go in front of the sheet and the system prompt names them")

# ---- best of N in the server, with ComfyUI mocked
out_dir = S.OUTPUT_ROOT / S.COMFY_OUTPUT_SUBDIR / "mcp" / "jbest0000001"
out_dir.mkdir(parents=True, exist_ok=True)
_k = {"n": 0}


def fake_exec(client, jid, tag, graph):
    _k["n"] += 1
    fn = f"c{_k['n']}.png"
    src = paths[[2, 0, 1, 2][(_k["n"] - 1) % 4]]
    out_dir.mkdir(parents=True, exist_ok=True)       # finish_image tidies the folder away
    Image.open(src).save(out_dir / fn)
    return {"outputs": {"9": {"images": [{"filename": fn, "subfolder": "mcp/jbest0000001", "type": "output"}]}}}


S._comfy_exec = fake_exec
S.BUILDERS["fake_wf"] = lambda params, prefix, names: {"seed": params["seed"]}
judged = []


def ask_server(system, content, max_tokens):
    judged.append(1)
    return {"pictures": {"A": {"match": 3, "severity": 6, "look": 3}, "B": {"match": 9, "severity": 0, "look": 9},
                         "C": {"match": 6, "severity": 3, "look": 6}, "D": {"match": 3, "severity": 6, "look": 3}},
            "best": "B", "why": "B is the cleanest"}


S._vision_ask = lambda: ask_server
S._jobs["jbest0000001"] = {"id": "jbest0000001", "tool": "generate_image", "workflow": "fake_wf", "kind": "image",
                           "library": "personal", "name": "best_test", "model": "fake", "created": "2026-12-18T00:00:00+00:00", "status": "running", "params":
                           {"prompt": "red squares", "seed": 100, "quality_level": "best"}}
job = S._get("jbest0000001")
first = fake_exec(None, "jbest0000001", "main", None)
winner, alts, report = S._best_of_images(None, "jbest0000001", job, first)
check(judged and report["candidates"] == 4 and report["judge"] == "vision rubric", f"4 candidates judged ({report})")
check(S._outputs(winner, "images")[0]["filename"] == "c2.png", "the judge's pick (candidate B) is the winner")
check(len(alts) == 3 and report["kept_seed"] == (100 + 7919) % (2 ** 63), "three alternates; the kept seed is recorded")
check([round(x["score"], 1) for x in report["scores"]] == sorted([round(x["score"], 1) for x in report["scores"]], reverse=True),
      "scores are listed best first")
S.finish_image("jbest0000001", winner, alternates=alts, quality_report=report)
j = S._get("jbest0000001")
check((j["status"] == "done" or j.get("phase") == "finish") and list(j["files"])[:4] == ["png", "alt1", "alt2", "alt3"],
      f"the winner is the main file, the runners-up alt1-alt3 ({list(j['files'])})")
check(all(S._url_to_path(u).is_file() for u in j["files"].values()), "every file is in the library")
check(j["quality"]["level"] == "best" and any("best of 4" in n for n in j.get("notes") or []),
      "the job records the level and says what was kept")

# standard level: one take, nothing judged
judged.clear()
S._jobs["jstd00000001"] = {"id": "jstd00000001", "tool": "generate_image", "workflow": "fake_wf", "kind": "image",
                           "library": "personal", "name": "std", "status": "running",
                           "params": {"prompt": "x", "seed": 5, "quality_level": "standard"}}
w, a, rp = S._best_of_images(None, "jstd00000001", S._get("jstd00000001"), first)
check(w is first and a == [] and rp == {"level": "standard", "candidates": 1} and not judged,
      "standard level: one take, no judge")

# a pipeline's own picture (a child job) stays at one take unless the pipeline asked for best
judged.clear()
S._jobs["jchild000001"] = {"id": "jchild000001", "tool": "edit_image", "workflow": "fake_wf", "kind": "image",
                           "library": "personal", "name": "child", "status": "running", "parent": "jbest0000001",
                           "params": {"prompt": "x", "seed": 5, "quality_level": "best", "quality_asked": None}}
w, a, rp = S._best_of_images(None, "jchild000001", S._get("jchild000001"), first)
check(w is first and rp["candidates"] == 1 and rp["level"] == "standard" and not judged,
      "a pipeline's child picture keeps one take")

# edit_image passes its pictures as references
S._jobs["jedit0000001"] = {"id": "jedit0000001", "tool": "edit_image", "workflow": "fake_wf", "kind": "image",
                           "library": "personal", "name": "ed", "status": "running",
                           "params": {"prompt": "make it blue", "seed": 9, "quality_level": "best",
                                      "inputs": {"image0": str(paths[0])}}}
seen = {}


def ask_edit(system, content, max_tokens):
    seen["imgs"] = sum(1 for c in content if c.get("type") == "image_url")
    seen["brief"] = content[-1]["text"]
    return {"pictures": {L: {"match": 5, "severity": 2, "look": 5} for L in "ABC"}, "best": "C"}


S._vision_ask = lambda: ask_edit
w, a, rp = S._best_of_images(None, "jedit0000001", S._get("jedit0000001"), fake_exec(None, "jedit0000001", "m", None))
check(rp["candidates"] == 3 and seen["imgs"] >= 2 and "Edit instruction" in seen["brief"],
      f"an edit makes 3 candidates and the judge sees the original ({rp['candidates']}, {seen})")

# 5.52.1: the judge's own ranking counts (its scores bunch up), OCR only rejects clearly garbled text, and the best
# level skips the separate text retries
r = Q.judge_pictures(paths[:2], "x", ask=lambda *a: {"pictures": {"A": {"match": 9, "severity": 1, "look": 8},
                                                                 "B": {"match": 9, "severity": 1, "look": 8}},
                                                    "ranking": ["B", "A"], "best": "B"})
check(r["order"][0] == 1 and r["scores"][1] - r["scores"][0] >= 1.0, f"equal scores: the ranking decides ({r['scores']})")
check("ranking" in Q.JUDGE_SYSTEM and "6-8" in Q.JUDGE_SYSTEM, "the judge is told to use the whole scale and rank")

import studio as _studio_mod
_ocr = {"c": [0.79, 1.0, 0.3, 0.71]}
_reads = iter([])


def fake_ocr(path):
    return [{"text": Path(path).name}]


_text_by_file = {}


def fake_match(word, found):
    return _text_by_file.get(found, 1.0)


_studio_mod.ocr_lines, _studio_mod.text_match = fake_ocr, fake_match
_fin_was = S.finisher._expected_text
S.finisher._expected_text = lambda job: ["The Rusty Kettle"] if job["params"].get("prompt", "").startswith("sign") else []
_k["n"] = 0
seen_brief = {}


def ask_sign(system, content, max_tokens):
    seen_brief["t"] = content[-1]["text"]
    n_ = len([c for c in content if c.get("type") == "image_url"])
    return {"pictures": {L: {"match": 8, "severity": 1, "look": 7} for L in "ABCD"}, "ranking": list("ABCD"), "best": "A"}


S._vision_ask = lambda: ask_sign
_jsign = {"id": "jsign0000001", "tool": "generate_image", "workflow": "fake_wf", "kind": "image", "library": "personal",
          "name": "sign", "model": "fake", "created": "2026-12-18T00:00:00+00:00", "status": "running",
          "params": {"prompt": "sign that says \"The Rusty Kettle\"", "seed": 777, "quality_level": "best"}}
S._jobs["jsign0000001"] = dict(_jsign)
first_s = fake_exec(None, "jsign0000001", "main", None)          # c1.png
for i, sc in enumerate([0.79, 1.0, 0.3, 0.71], 1):
    _text_by_file[f"c{i}.png"] = sc
check(S._retry_for_text(None, "jsign0000001", S._get("jsign0000001"), first_s, None) is first_s,
      "at best, the separate text retries are skipped")
w, a, rp = S._best_of_images(None, "jsign0000001", S._get("jsign0000001"), first_s)
dropped = [x for x in rp["scores"] if x.get("dropped")]
check(rp["candidates"] == 4 and len(dropped) == 1 and dropped[0]["text"] == 0.3,
      f"only the clearly garbled take (30 %) is left out; 79 % and 71 % stay in ({[x.get('text') for x in rp['scores']]})")
check('spelled exactly: "The Rusty Kettle"' in seen_brief["t"], "the judge is told the exact words")
ns = S._get("jsign0000001").get("notes") or []
check(any("1 take(s) with garbled" in n for n in ns) and not any("reads back only" in n for n in ns),
      f"the note says one garbled take was left out, and nothing about the text failing ({ns})")
S._jobs["jstd00000002"] = dict(_jsign, id="jstd00000002", params=dict(_jsign["params"], quality_level="standard"))
check(S._best_of_count(S._get("jstd00000002")) == 1, "standard: the text retries still run (one candidate)")
S.finisher._expected_text = _fin_was

# the tools resolve and store the level (a real call: the parameter must not hide the server's resolver)
S.set_prefs({"quality": "standard"})
jg = S.capture_job("generate_image", prompt="a fox", library="game")
check(jg["params"]["quality_level"] == "standard" and jg["params"]["quality_asked"] is None,
      f"generate_image stores the console's level ({jg['params'].get('quality_level')})")
jg = S.capture_job("generate_image", prompt="a fox", library="game", quality_level="best")
check(jg["params"]["quality_level"] == "best" and jg["params"]["quality_asked"] == "best", "a call's own level wins")
import base64 as _b64
_uri = "data:image/png;base64," + _b64.b64encode(paths[0].read_bytes()).decode()
je = S.capture_job("edit_image", prompt="make it blue", images=[_uri], library="game")
check(je["params"]["quality_level"] == "standard", "edit_image stores the level too")
jc = S.capture_job("create_character_sheet", image=_uri, library="game", engine="klein")
check(jc["params"]["quality_level"] == "standard" and jc["params"]["quality_asked"] is None,
      "create_character_sheet stores the level too")
S.set_prefs({"quality": "best"})

# the tools take quality_level and store the resolved level
for tool in ("generate_image", "edit_image", "create_character_sheet"):
    t = S.mcp._tool_manager.get_tool(tool)
    check("quality_level" in t.parameters["properties"], f"{tool} takes quality_level")
# a character sheet at best: two takes per view, the judge sees the original and the finished front view
import gameassets as G
_takes = []


def fake_klein(client, jid, key, prompt, refs, seed, **kw):
    _takes.append((key, seed))
    f = _tmp / f"{key}.png"
    Image.open(paths[1] if key.endswith("_c1") else paths[0]).save(f)   # the second take is the blurred one
    return f


G._klein_edit = fake_klein
sheet_refs = []


def ask_sheet(system, content, max_tokens):
    sheet_refs.append(sum(1 for c in content if c.get("type") == "image_url") - 1)
    return {"pictures": {"A": {"match": 4, "severity": 3, "look": 5}, "B": {"match": 9, "severity": 0, "look": 8}},
            "best": "B", "why": "B keeps the outfit"}


S._vision_ask = lambda: ask_sheet
S._jobs["jsheet000001"] = {"id": "jsheet000001", "tool": "create_character_sheet", "workflow": "char_sheet",
                           "kind": "image", "library": "personal", "name": "sheet", "model": "fake",
                           "created": "2026-12-18T00:00:00+00:00", "status": "running",
                           "params": {"inputs": {"image": str(paths[0])}, "views": ["front", "right"], "engine": "klein",
                                      "distance": "medium shot", "seed": 50, "title": None, "quality_level": "best",
                                      "quality_asked": None}}
G.run_char_sheet(None, "jsheet000001")
js = S._get("jsheet000001")
check([k for k, _ in _takes] == ["view_front", "view_front_c1", "view_right", "view_right_c1"],
      f"two takes per view ({_takes})")
check(sheet_refs == [1, 2], f"the front view is judged against the original, later views also against the front ({sheet_refs})")
check([k for k in js["files"] if k.endswith("_alt_png")] == ["front_alt_png", "right_alt_png"],
      f"each view's other take is kept ({list(js['files'])})")
check(any("Best of 2 per view" in n and "take 2 of 2" in n for n in js.get("notes") or []),
      f"the sheet says which take each view kept ({js.get('notes')})")
_ga = open(Path(S.__file__).with_name("gameassets.py")).read()
check("judge_pictures(cands" in _ga and "the character's original picture" in _ga and 'view_{v}_c{k}' in _ga,
      "character-sheet views are judged against the original picture (and the front view)")
check("quality.py" in open(Path(S.__file__).with_name("Dockerfile")).read(), "quality.py is in the image")

print(f"check_552: {ok} checks passed")
