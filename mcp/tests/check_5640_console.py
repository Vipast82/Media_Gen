"""5.64.0 console: the forge skin, results first on the dashboard, quick create, the small sound player, choices that
say what they are. Static checks of the page; the page was also run in Chrome (18 pages, axe-core: no violations,
desktop and 390 px) when this was written."""
import re, shutil, subprocess, sys
from pathlib import Path
html = (Path(__file__).resolve().parents[1] / "build" / "ui" / "index.html").read_text(encoding="utf-8")
n = 0


def check(cond, msg):
    global n
    assert cond, msg
    n += 1


css = html[html.index("<style>"):html.index("</style>")]
js = html[html.index("<script>"):html.rindex("</script>")]
# dashboard: one ledger line and a gallery in place of four number tiles and a half-width list
dash = js[js.index("async function pgDashboard"):js.index("/* ------------------------------------------------------------------ create */")]
check('class="ledger"' in dash and 'class="gallery"' in dash and 'class="tiles"' not in dash, "ledger and gallery on the dashboard")
check("svcbad" in dash and 'aria-label="Services with a problem"' in dash, "a service with a problem is named with what it said")
check(all(w in dash for w in ("finished in 24 h", "failed in 24 h", "waiting (max", "finished, all time")), "the four counts are still there")
# quick create: a form with named controls; no redraw while the cursor is in it; the library is always the user's pick
check('<form class="quick" id="qk" aria-label="Quick create"' in dash and 'aria-label="Describe what to make"' in dash, "quick create form")
check('role="radiogroup" aria-label="What to make"' in dash and 'aria-label="Library to save it in"' in dash, "its choices have names")
check("!typing" in dash and 'closest("#qk")' in dash, "no redraw under the cursor")
quick = re.search(r"const QUICK = \[(.*?)\];", js, re.S).group(1)
check(all(t in quick for t in ('"generate_image", "prompt"', '"generate_video", "prompt"', '"generate_music", "caption"', '"generate_sfx", "prompt"')), "each kind sends its text in the tool's own argument")
check('l.type !== "private"' in dash and "!l.locked" in dash, "quick create never lists a private or locked library")
# the sound player: a button and a slider with names, one sound at a time, stopped on leaving the page
check("function audio(url, label" in js and 'aria-label="Play ${esc(label)}"' in js and 'aria-label="Position in ${esc(label)}"' in js, "player controls have names")
check('window.addEventListener("hashchange", audStop)' in js and "AUD.el.pause(); AUD.src = src" in js, "one sound at a time; none follows to another page")
cards = js[js.index("function fileCard"):js.index("async function pgFiles")]
check("audio(f.url, f.name)" in cards and "<audio" not in cards, "file cards use the player")
check(js.count("<audio ") <= 5, "the browser's own bar is left only where a page drives it (viewer, parody stems)")
# choices: the help's list of options becomes a list, the chosen one lit; text content only (no HTML from a description)
check("function optionHints(text, choices)" in js and 'dl.className = "opts"' in js, "option list")
block = js[js.index("const oh = optionHints"):js.index("ctl[k] = c;")]
check("textContent" in block and "innerHTML" not in block, "descriptions are written as text")
check("aria-describedby" in block, "the list describes its control")
node = shutil.which("node")
if node:
    src = js[js.index("function optionHints"):js.index("function parseHelp")]
    prog = src + r''';
const t = '"klein" (default; FLUX 3 Klein - best prompt following), "krea" (Krea 2 Turbo - looks), "qwen" (Qwen-Image 2.1 Turbo, 8 steps) or "qwen_hq" (35 steps, slower).';
const a = optionHints(t, ["klein", "krea", "qwen", "qwen_hq"]);
const b = optionHints('"1:1" (default), "2:3", "3:2".', ["1:1", "2:3", "3:2"]);
const c = optionHints('how hard it works. "best" (several takes) or "fast" (a draft). Leave empty for the default.', ["fast", "best"]);
console.log(JSON.stringify([a.items.length, a.items[0], a.rest, a.items[3], b, c.rest, c.items, optionHints("the look", ["a", "b"]), optionHints('"x" (one)', null)]));'''
    out = subprocess.run([node, "-e", prog], capture_output=True, text=True, timeout=30)
    import json
    r = json.loads(out.stdout)
    check(r[0] == 4 and r[1] == ["klein", "FLUX 3 Klein - best prompt following"] and r[2] == "" and r[3] == ["qwen_hq", "35 steps, slower"], f"options parsed: {r[:4]}")
    check(r[4] == {"items": [], "rest": ""}, "a bare list of the values the control already shows is dropped")
    check(r[5] == "how hard it works. Leave empty for the default." and r[6] == [["fast", "A draft"], ["best", "Several takes"]], f"the rest of the help is kept: {r[5:7]}")
    check(r[7] is None and r[8] is None, "a help text that lists nothing is left as it is")
# the skin: every colour token of 5.63 still exists (nothing that used one broke), motion is switched off on request
for tok in ("--bg", "--rail", "--panel", "--panel2", "--line", "--line2", "--text", "--muted", "--faint", "--edge", "--molten", "--patina", "--slag", "--steel"):
    check(re.search(r"%s:#" % re.escape(tok), css), f"token {tok}")
skin = css[css.index("5.64.0: the forge skin"):]
check(skin.count("prefers-reduced-motion:reduce") >= 3, "the new motion (page, pill, gallery) is off when reduced motion is asked for")
check("main{animation:none}" in skin.replace(" ", ""), "no page animation with reduced motion")
check(not re.search(r"url\(\s*[\"']?https?:", css), "no outside file in the styles")
check(".meter:has(i:not(.real)){overflow:hidden}" in skin, "the waiting bar still clips its moving light")
# the new tools are reachable from Create
check('"relight_image"' in js and 'relight_image:"Relight a picture"' in js, "relight_image is in a group and has a name")
print(f"check_5640_console: {n} checks passed" + ("" if node else " (node not found: the option parser was not run)"))
