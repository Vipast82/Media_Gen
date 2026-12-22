"""5.63.0 console: what can be checked without a browser. The page loads nothing from outside (the Archivo font is
served from the image), every tool the server registers can be reached from the Create menu (or is on the commented
list of tools that have no form), every server preference has a control with the server's own values and defaults,
the theme's text colours reach 4.5:1 and its field edges 3:1 on all four surfaces, and the reviewed defects that show
in the source stay fixed (the Queue job result sits in the bar that stays in view, seconds are not multiplied twice)."""
import asyncio, os, pathlib, re, sys, tempfile
_t = pathlib.Path(tempfile.mkdtemp()); os.environ.setdefault("STATE_DIR", str(_t / "s")); os.environ.setdefault("OUTPUT_ROOT", str(_t / "o"))
REPO = pathlib.Path(__file__).resolve().parents[2]
BUILD = REPO / "mcp" / "build"
sys.path.insert(0, str(BUILD))
import server as S  # noqa: E402

ok = 0
def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1

html = (BUILD / "ui" / "index.html").read_text(encoding="utf-8")
head, script = html.split("<script>", 1)
webui = (BUILD / "webui.py").read_text(encoding="utf-8")

# ---- 1. nothing is loaded from outside this server
check("fonts.googleapis.com" not in html and "gstatic" not in html, "no Google Fonts request")
static = head.replace("http://www.w3.org/2000/svg", "")            # the favicon's SVG namespace is a name, not a request
check(not re.search(r"https?://", static), "the page's head, style sheet and body name no outside address")
check(not re.search(r"""url\(\s*["']?https?:""", html), "no style rule fetches an outside file")
check(not re.search(r"""<(?:script|link|img|iframe|video|audio|source)\b[^>]*\b(?:src|href)\s*=\s*["']https?:""", html), "no tag loads an outside file")
check(not re.search(r"""\.src\s*=\s*["'`]https?:|import\(\s*["'`]https?:""", script), "the script loads no outside file")
loaded = set(re.findall(r"""\.src\s*=\s*["'`]([^"'`]+)["'`]""", script))
check(loaded == {"/ui/model-viewer.min.js"}, f"the only script added at run time is the vendored 3D viewer ({loaded})")

# ---- 2. the font is self-hosted: the files, the rules that point at them, the route that serves them, the image
FONTS = {"archivo-latin-wdth-normal.woff2": "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD",
         "archivo-latin-ext-wdth-normal.woff2": "U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF"}
faces = re.findall(r"@font-face\{([^}]*)\}", head)
check(len(faces) == 2, f"two @font-face rules ({len(faces)})")
for name, rng in FONTS.items():
    f = BUILD / "ui" / "fonts" / name
    check(f.is_file() and f.read_bytes()[:4] == b"wOF2" and f.stat().st_size > 40000, f"{name} is a WOFF2 file in ui/fonts")
    face = [x for x in faces if f'url("/ui/fonts/{name}")' in x]
    check(len(face) == 1, f"one @font-face rule points at /ui/fonts/{name}")
    rule = face[0].replace(" ", "").replace("\n", "")
    check('font-family:"Archivo"' in rule and "font-display:swap" in rule and 'format("woff2")' in rule, f"{name}: Archivo, swap, woff2")
    check("font-weight:100900" in rule and "font-stretch:62%125%" in rule, f"{name}: the variable weight and width ranges are declared")
    check("unicode-range:" + rng in rule, f"{name}: its unicode-range")
    check(f'"{name}"' in webui, f"webui.py serves {name}")
lic = (BUILD / "ui" / "fonts" / "OFL.txt").read_text(encoding="utf-8", errors="replace")
check("SIL Open Font License" in lic and "Archivo" in lic, "the font's licence travels with it")
check('--font:"Archivo"' in head.replace(" ", ""), "the theme still uses Archivo")
m = re.search(r"UI_FONTS = \(([^)]*)\)", webui)
check(m and sorted(re.findall(r'"([^"]+)"', m.group(1))) == sorted(FONTS), "the font route accepts exactly the two file names")
check('mcp.custom_route("/ui/fonts/{name}", methods=["GET"])(ui_font)' in webui and "name not in UI_FONTS" in webui, "the route refuses any other name")
check("max-age=31536000" in webui.split("async def ui_font", 1)[1][:900], "the fonts are cached for a long time")
docker = (BUILD / "Dockerfile").read_text()
check(re.search(r"^COPY ui/ /app/ui/\s*$", docker, re.M), "the image copies the whole ui folder (with ui/fonts)")

# ---- 3. every registered tool has a place in the Create menu, or is on the commented no-form list
tools = sorted(t.name for t in asyncio.run(S.mcp.list_tools()))
check(len(tools) >= 73, f"the server registers its tools ({len(tools)})")
groups_src = script.split("const GROUPS = [", 1)[1].split("\n];", 1)[0]
grouped = [x for x in re.findall(r'"([^"]+)"', groups_src) if re.fullmatch(r"[a-z0-9_]+", x)]
check(len(grouped) == len(set(grouped)), "no tool is listed twice in the menu")
noform_src = script.split("const NO_FORM = new Set([", 1)[1].split("]);", 1)[0]
no_form = re.findall(r'"([a-z0-9_]+)"', noform_src)
for line in noform_src.strip().splitlines():
    check(re.search(r'"[a-z0-9_]+",\s*//\s*\S', line), f"each no-form tool says where the console does its job: {line.strip()}")
missing = [t for t in tools if t not in grouped and t not in no_form]
check(not missing, f"tools with no entry in the Create menu: {missing}")
check(not [t for t in grouped + no_form if t not in tools], f"the menu names only tools that exist: {[t for t in grouped + no_form if t not in tools]}")
check(not set(grouped) & set(no_form), "a tool is in the menu or on the no-form list, not both")
labels_src = script.split("const TOOL_LABEL = {", 1)[1].split("\n};", 1)[0]
labelled = set(re.findall(r"\b([a-z0-9_]+):\"", labels_src))
check(not [t for t in grouped if t not in labelled], f"every menu entry has a plain label: {[t for t in grouped if t not in labelled]}")
for t in ("create_3d_assembly", "retake_video", "repaint_music", "remove_object_from_video", "segment_image", "list_recordings"):
    check(t in grouped, f"{t} is in the Create menu")
check('["Other", other]' in script, "a tool added later still shows, under Other")

# ---- 4. theme colours
def lum(h):
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)
def ratio(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)
root = head.split(":root{", 1)[1].split("}", 1)[0]
var = dict(re.findall(r"--([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})\b", root))
SURFACES = ("rail", "bg", "panel", "panel2")
check([var[s] for s in SURFACES] == ["#15181d", "#1a1e24", "#21262e", "#272d36"], "the four theme surfaces are unchanged")
for name in ("text", "muted", "faint", "slag-text", "molten", "patina", "steel"):
    worst = min(ratio(var[name], var[s]) for s in SURFACES)
    check(worst >= 4.5, f"--{name} {var[name]} is {worst:.2f}:1 at worst; text needs 4.5:1")
check(min(ratio(var["edge"], var[s]) for s in SURFACES) >= 3.0, "--edge (field borders, the off switch) is 3:1 or more on all four surfaces")
check(ratio(var["muted"], var["faint"]) >= 1.2 and lum(var["faint"]) < lum(var["muted"]) < lum(var["text"]), "faint stays a visible step below muted, muted below text")
check(var["slag"] == "#d6604d" and var["molten"] == "#f0a43a", "the original red (fills) and amber are kept")
check(not re.search(r"(?<![a-z-])color:\s*var\(--slag\)", html), "red text uses --slag-text, never the darker fill red")
check(not re.search(r"(?<![a-z-])color:\s*var\(--ash\)", html), "grey text uses --muted, not the fill grey")
for sel in ("input[type=text],input[type=number],input[type=password],input[type=search],select,textarea{", ".seg{", ".chip{", ".media-val{"):
    rule = head.split("\n" + sel, 1)[1].split("}", 1)[0]
    check("border:1px solid var(--edge)" in rule, f"{sel[:22]} has the 3:1 edge")
check("outline:none" not in head.split("\ninput[type=text]:focus", 1)[1].split("}", 1)[0], "a focused field keeps a visible ring")
check(".media-val:focus-within{" in head, "file fields show focus")

# ---- 5. preferences: a control for every key the server allows, with the server's values and defaults
info_src = script.split("const PREF_INFO = {", 1)[1].split("\n};", 1)[0]
info = dict(re.findall(r"^\s{2}([a-z0-9_]+): \{label: \"[^\"]+\", dflt: \"([^\"]+)\"", info_src, re.M))
check(sorted(info) == sorted(S.PREFS_ALLOWED), f"the console explains exactly the server's preference keys ({sorted(info)})")
src_all = "\n".join(p.read_text(encoding="utf-8") for p in BUILD.glob("*.py"))
for key, dflt in info.items():
    check(dflt in S.PREFS_ALLOWED[key], f"{key}: the console's default {dflt!r} is an allowed value")
    used = set(re.findall(r'pref\("%s",\s*(?:"([^"]+)"|([A-Za-z_.]+))\)' % key, src_all))
    lit = {a for a, b in used if a}
    if key == "quality":
        import quality
        lit.add(quality.DEFAULT_LEVEL)
    check(lit == {dflt}, f"{key}: the server reads it with default {lit}, the console says {dflt!r}")
check('api("/api/prefs")' in script and 'allowed[k].map' in script, "the values offered come from the server's own list")

# ---- 6. reviewed defects that show in the source
actions = script.split('<div class="actions">', 1)[1][:400]
check('id="res"' in actions and actions.index('id="res"') < actions.index('id="go"'), "the Queue job result is inside the bar that stays in view, above the button")
check("navigator.clipboard?.writeText" not in script and "async function copyText" in script, "copying says so only when it worked")
check("ago(u.checked)" in script and "u.checked * 1000" not in script, "the last update check is not read as milliseconds twice")
check("setInterval(" not in script and "const pollDelay" in script, "every poll goes through the timer that backs off")
check(re.search(r"r\.status === 401 && !path\.startsWith\(\"/api/login\"\)\) \{[^}]*state\.session\.ok = false", script, re.S), "a 401 stops the pollers")
check('if (k === "characters") return s.type === "array" ? singersControl(preVal, form)' in script, "a list of singers is sent as a list")
check('<option value="" selected disabled>choose…</option>' in script, "a required choice with no default starts on 'choose…'")
check('role="img" aria-label=' in script.split("function svgEl", 1)[1][:300], "charts have a text alternative")
check(script.count("data-since") == 0 and "clockAttrs" in script, "clocks count from the server's run time")
check('"media_check_job"' in noform_src, "media_check_job is on the no-form list")

print(f"check_5630_console: {ok} checks passed")
