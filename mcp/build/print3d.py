"""Things to print on a multi-colour 3D printer (5.69.0, for a Snapmaker U1: four filaments, 270 mm cube).

create_3d_print: from words and/or a picture. Two ways to the shape, chosen by the language model or by `kind`:
    shape   exact parts (plates, stands, tags, boxes, lettering, traced logos) as a design in JSON, built by printshape.py;
    figure  a character or an object that has to be sculpted: a picture in plain colours, generate_3d_model, then
            printmodel.py makes it solid, gives it a flat foot and sorts its skin into the filaments. Words go on a base as
            real letters, never as painted ones: no image or mesh model spells reliably at this size.
edit_3d_print: a change to an earlier print (its design is changed and built again) or to any 3D file.
check_3d_print: whether a file will print, measured and sliced.

The language model never writes code: it writes a design, which is checked, built, measured against the sizes asked for (printsize.py), and
looked at from ten sides by the vision model and corrected. The slicer service (Snapmaker Orca, slicer/) puts the printer's settings, the filaments
and the supports into the project file and slices it as a test; where supports are missing in the sliced file it is sliced again with others, and the vision
model looks at the result with its supports. Without the service the files still come, and the notes say they were not sliced. Nothing is ever sent
to the printer. What the filaments are (colours, a support that dissolves) is printsetup.py's.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Literal, Optional, Union

import httpx
import numpy as np

import print3mf
import printcheck
import printmodel
import printparts
import printreview as R
import printmix as X
import printoptions as O
import printsetup as U
import printshape as P
import printsize
import printsplit

log = logging.getLogger("media-mcp.print3d")
S = None                                   # the server module, set by register()

SLICER_URL = os.environ.get("SLICER_URL", "").rstrip("/")                 # e.g. http://slicer:8196 (Snapmaker Orca)
PRINT_OWNED = os.environ.get("PRINT_OWNED", "").strip()                   # 5.71.0: every spool the user has, loaded or not
PRINT_FILAMENTS = os.environ.get("PRINT_FILAMENTS", "").strip()           # what is loaded, when a job names none: "white, black, red PETG, PVA"
PRINT_MATERIAL = os.environ.get("PRINT_MATERIAL", "PLA").strip() or "PLA"
PRINTER = "snapmaker_u1"
FIGURE_MM = 100.0                          # the longest side of a figure when no size is given
FIGURE_FACES = 100_000                     # the figure's mesh: print layers show what a game mesh hides
MOST_MM = 800.0                             # the largest side: what is over the printer's size is cut into pieces
LOOKS = 2                                  # how often a design is looked at and corrected


# ================================================================== the slicer service
def slicer_health() -> Optional[dict]:
    if not SLICER_URL:
        return None
    try:
        return httpx.get(f"{SLICER_URL}/health", timeout=5).json()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)[:200] or type(exc).__name__}


def status_line() -> str:
    h = slicer_health()
    if h is None:
        return ("3D printing: ready; the slicer service is not installed (SLICER_URL is empty), so files come without the printer's settings "
                "and without a test slice")
    if not h.get("ok"):
        return f"3D printing: ready; the slicer service does not answer ({h.get('error') or 'not ready'}), so prints are not test-sliced"
    return f"3D printing: ready, with Snapmaker Orca {h.get('version')} for a test slice"


def health(info: dict) -> None:
    h = slicer_health()
    info["slicer"] = "not configured" if h is None else f"ok (Snapmaker Orca {h.get('version')})" if h.get("ok") else \
        f"unreachable: {h.get('error') or 'not ready'}"


_shades: dict = {}


def shades() -> list:
    """Snapmaker's own filament colours as the slicer lists them; [] without the service."""
    if SLICER_URL and _shades.get("url") != SLICER_URL:
        try:
            _shades.update(url=SLICER_URL, list=httpx.get(f"{SLICER_URL}/presets", timeout=30).json().get("colours") or [])
        except Exception as exc:  # noqa: BLE001
            log.info("filament colours not read: %s", exc)
            return []
    return _shades.get("list") or [] if SLICER_URL else []


def nearest_filament(hex_: str, mat: str) -> Optional[str]:
    odd = ("CF", "Wood", "Silk", "Support", "Glow", "Spectrum", "Translucent", "Metal", "Marble")      # not a plain colour
    kind = lambda c: f"{c.get('filament')} {c.get('name')}"                                        # noqa: E731
    rows = [c for c in shades() if P.hex_colour(c.get("hex")) and mat.split()[0] in str(c.get("filament")).split()
            and not any(o.lower() in kind(c).lower() and o.lower() not in mat.lower() for o in odd)]
    if not rows:
        return None
    best = min(rows, key=lambda c: U.contrast(c["hex"], hex_))
    return f"{best['filament']} {best['name']}" + ("" if U.contrast(best["hex"], hex_) < 12 else " (not a close match)")


def slice_project(path: Path, spec: dict, dest: Path) -> dict:
    """The project with the printer's settings written to dest, and the test slice's result."""
    r = httpx.post(f"{SLICER_URL}/slice", content=path.read_bytes(), headers={"X-Spec": json.dumps(spec)},
                   timeout=httpx.Timeout(1500, connect=10))
    if r.status_code != 200:
        raise RuntimeError(str((r.json() if "json" in r.headers.get("content-type", "") else {}).get("error") or f"HTTP {r.status_code}"))
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        res = json.loads(z.read("result.json"))
        dest.write_bytes(z.read("project.3mf"))
        raw = z.read("supports.bin") if "supports.bin" in z.namelist() else b""
    res["spots"] = np.frombuffer(raw, "<i2").reshape(-1, 4) / [10.0, 10.0, 100.0, 1.0] - [*print3mf.CENTRE, 0, 0]
    return res


# ================================================================== the design (language model)
SCHEMA = """The design is one JSON object:
{"title": "...", "colors": [{"name": "white", "hex": "#F4F4F0"}, ...1 to 4], "parts": [...], "measures": [...only when sizes are given],
"notes": "one sentence"}
Units are millimetres. X goes right, Y goes away from the viewer, Z goes up. The front of the object looks towards -Y.
Every shape is centred on X and Y and STANDS ON z=0 of its own; "rotate" [x,y,z] (degrees) turns it, then "at" [x,y,z] moves it.
Parts are worked off in order. Every part has "id", "shape", "op" ("add" or "cut"), "color" (1 = the first color), "at".
Where two parts overlap, the later one wins, so parts that belong together should overlap by 0.5 mm or more, never only touch.
Shapes:
  box       "size":[w,d,h], "round": corner radius seen from above, "chamfer": bevel of the top and bottom edges
  cylinder  "d","h","chamfer"        cone  "d" (bottom),"d2" (top),"h"        tube  "d","hole","h"        sphere  "d"
  wedge     "size":[w,d,h]: a ramp, full height at the back, nothing at the front
  outline   a flat shape seen from above: "outline": rect|oval|heart|star|hexagon|octagon|shield|triangle|tag, "size":[w,h_in_y], "h": thickness, "round"
  polygon   "points":[[x,y],...], "h": your own flat shape
  revolve   "points":[[radius,z],...]: a closed outline turned round the Z axis (vases, knobs, feet, rings)
  path      "points":[[x,y,z],...], "d": a round bar along those places (handles, hooks, wire shapes)
  hole      a screw hole, always a cut: "screw": M2|M2.5|M3|M4|M5|M6|M8|#4|#6|#8|#10|1/4, "h": depth, "fit": free|countersunk|cylinder_head|insert|nut.
            It runs from z=0 up to z=h with the head, insert or nut at the TOP: put it at z = surface - h; rotate [180,0,0] for one from below
  text      real letters ON an earlier part: "text", "on": part id, "face": top|front|back|left|right|bottom, "height": capital letter
            height, "font": bold|sans|heavy|narrow|poster|comic|rounded|serif|mono|tech, "style": raised|inlay|engraved, "depth",
            "offset":[right, up] from the middle of that face, "turn": degrees, "arc": radius to bend along (0 = straight)
  picture   the user's picture traced in the filament colors, like text: "on","face","size":[w,h],"style","depth","offset"
  qr        a QR code ON an earlier part: "text": the address or text (Wi-Fi: "WIFI:T:WPA;S:name;P:password;;"), "on", "face", "size": its width,
            "style": inlay|raised, "offset". Its color must be dark and the part light, with 4/21 of the size free around it. 25 mm or more
  relief    the user's photo as a raised picture, lying with the picture up: "size":[w,h], "thin","thick" (mm), "border", "mode": "relief" (bright is
            high) or "lithophane" (dark is thick, seen with light behind it: white, thin 0.8, thick 3). "stand": true sets it upright on its lower edge, facing the front; put a foot of 25 mm or more under it, overlapping by 1 mm)
  thread    a screw thread: "d" outside, "h", "pitch", "profile": "print" (steep flanks, for jars, caps and knobs) or "metric" (fits a bought screw or
            nut). op add = the screw; op cut = the thread in a nut or lid, with the SAME d and pitch: the room between them is added by itself
  gear      "module","teeth","h","hole". One gear without a hole is drawn to look at, with blunt teeth. Outside = module*(teeth+2); two gears of one module mesh at module*(teeth+teeth)/2 between their middles
  gridfinity  a storage part to that standard: "kind": bin|plate, "units":[x,y] of 42 mm, "high": units of 7 mm, "divide":[x,y] compartments,
            "lip": true|false, "magnets": true|false. Its sizes are fixed. Text can go on its front
  model     the given 3D model, used once: "at","rotate","scale". Its own colors are kept.
Any shape but model, relief and gridfinity can be put ON a side like text: give "on", "face", "offset":[right, up], "turn" INSTEAD of "at" and "rotate". It then stands
on that side, joined to it, facing outward ("h" is how far it stands out; a cut goes that deep in). Always do this for things beside or under lettering.
"op":"cut" removes the shape; "from":["id",...] limits it to some parts.
"repeat" on any shape but text, picture, qr, relief and model: {"count":[nx,ny],"step":[dx,dy]} a grid round its place, or {"count":n,"ring":diameter} a ring.
"""
RULES = """Rules for a print that works:
- It must stand on the plate with a flat, wide foot. Nothing may float: every added part touches or overlaps another.
- Lay flat things (signs, tags, badges, coasters) flat, lettering on top. Upright things need a base.
- Walls and plates at least 1.6 mm thick, better 2.4 to 4. Pins and posts at least 4 mm thick.
- Bold capital letters at least 6 mm high; "raised" 0.8 deep, "inlay" (flush, a second color) 0.8 deep, "engraved" 0.6 deep.
- Text must fit its face with 2 mm or more around it: bold letters are about 0.75 times as wide as they are high.
- What stands beside words (a gear, a star, a logo) goes "on" the same part and "face" as the words, and must not cover them: add up the widths, leave 3 mm between
  and 4 mm to the edges, and choose the offsets from that. Middle the whole group.
- "round" of a box is seen from above. An upright panel with rounded corners is an "outline" rect with "round", rotated [90,0,0].
- Letters need a color that stands out from the part they are on. Engraved letters have no color of their own.
- A key ring hole is 5 mm wide with 3.5 mm of material around it. A tag is 3.2 thick or more.
- Avoid overhangs steeper than 45 degrees: use wedges, chamfers, or turn the part.
- Parts that slide into each other need @GAP@ mm of room on each side; a press fit 0.1. A magnet's pocket is 0.2 mm wider and deeper than it.
- Think of how it lies on the plate: layers are weakest when pulled apart, so hooks, clips and brackets lie on their side.
- Round holes up to 8 mm print fine standing or lying; larger ones in an upright wall need a pointed (teardrop) top or supports.
- Up to 800 mm on a side is fine: what is larger than the printer is cut into pieces with pins afterwards. Never cut it up yourself.
- Never draw supports, a brim, a raft or a prime tower: the slicer makes them, in the support filament when one is loaded.
- Use only as many colors as the design needs, and keep each color to few heights: every height with several colors costs time.
- Spell the user's words exactly as given, in the same capital letters.
Never a real person's or a public figure's likeness. No weapons or weapon parts."""

EXAMPLE = """Example, a name tag "MILO" in blue with white letters:
{"title":"Milo tag","colors":[{"name":"blue","hex":"#1F4FC4"},{"name":"white","hex":"#F4F4F0"}],"parts":[
{"id":"plate","shape":"box","op":"add","color":1,"size":[60,24,3.2],"round":6,"chamfer":0.6,"at":[0,0,0]},
{"id":"hole","shape":"cylinder","op":"cut","color":1,"d":5,"h":10,"at":[-23,0,-2]},
{"id":"name","shape":"text","op":"add","color":2,"text":"MILO","on":"plate","face":"top","height":12,"font":"bold","style":"raised","depth":0.8,"offset":[5,0]}],
"notes":"Letters face up; prints flat without supports."}"""

BRIEF_SYSTEM = """You read what a user wants from a 3D printer and sort it. Two ways to make it:
"shape": exact geometry built from boxes, cylinders, outlines, letters and traced logos. Right for signs, name plates, tags,
  badges, coasters, stands, holders, brackets, boxes, trophies with simple forms, logos, anything technical, flat or with exact sizes.
"figure": a sculpture made from a picture. Right for characters, animals, people, vehicles, food, plants, props, anything organic.
Answer with JSON only: {"way":"shape"|"figure","subject":"for a figure: the object alone in one or two plain sentences, how it looks
and stands, without any words written on it","words":"text the user wants on it, exactly as given, or empty",
"base": true when the user asks for a base, stand or plinth,
"filaments": [ONLY what the user says is loaded or must be used, in their order: {"color":"red" or a hex value,"material":"PLA"|"PETG"|... or null,
  "support":false}; a spool for supports is {"color":null,"material":"PVA" when it dissolves in water, "BVOH", "Support for PLA" or the plastic named,
  "support":true}. The color of the object alone ("a red fox") is not a filament list: leave it empty],
"max_colors": the number of colors the user allows, or null,
"wanted": [the 2 to 8 colors the finished object should have, most important first, named or implied (a camouflage soldier: olive green, tan, dark brown, black, skin,
  gun metal), whatever filaments there are: {"color":"olive green","hex":"#5C5A2A"}],
"dimensions": [EVERY size the user gives: {"name":"what it measures","value":number as written (fractions as text, "3 1/2"),"unit":"mm"|"cm"|"in" or null,
  "of":"width"|"depth"|"height" ONLY for the overall size of the whole object, "longest" for a size without a direction, else "other",
  "kind":"length"|"diameter"|"radius"|"angle"}]}"""

DESIGN_SYSTEM = "You design objects for a 3D printer with four filaments (Snapmaker U1, 270 x 270 x 270 mm).\n" + SCHEMA + RULES + "\n" + printsize.MEASURES + "\n" + EXAMPLE \
    + "\nAnswer with the design as JSON only."
EDIT_SYSTEM = "You change the design of an object for a 3D printer with four filaments (Snapmaker U1, 270 x 270 x 270 mm).\n" + SCHEMA + RULES + "\n" \
    + printsize.MEASURES + """
You get the present design and the change the user wants. Answer with the WHOLE new design as JSON only: keep every part,
size and color the user did not ask to change.
If the user wants the given 3D model itself COLORED or repainted (camouflage, a red coat, natural colors), add "paint": "which part has which
color" beside the design and leave its parts as they are.
If the user wants the form of the given 3D model itself changed (another pose, a hat on its head, thicker arms), which these parts
cannot do well, add "reshape": "the change as an instruction for a picture editor" beside the design."""
LOOK_SYSTEM = """You check the design of a 3D print. You see it from ten sides (front, back, sides, top, bottom), then the user's own picture or drawing
if there is one, its design and what was measured. Say what is really wrong for the user: something asked for that is missing or misspelt, a part in the wrong
place, letters running over an edge or hidden, parts that float, letters that cannot be told from their ground.
Do not ask for more decoration. The pictures have no layer lines and no supports; that is normal.
Lettering that is part of the user's own 3D model is as they want it: never correct its spelling.
Answer with JSON only: {"ok": true} when it does what was asked, else {"ok": false, "problems": ["..."], "design": {the WHOLE
corrected design}}.\n""" + SCHEMA + RULES + "\n" + printsize.MEASURES
FINAL_SYSTEM = """You are the last look at a 3D print before a person starts it. You see:
1. the finished print from ten sides in its filament colors;
2. when there are supports: the same with the supports as the slicer placed them (green, orange where they touch the print);
3. the user's own picture or drawing, if there is one.
You also get what was asked for and what was measured. Look for what is really wrong: something asked for that is missing, a wrong or misspelt
word, parts broken off, holes, a face or limb that is deformed, colors in the wrong place, something that hangs in the air with no
support under it, supports that would be locked inside, a foot too small to stand on. Measured numbers are right: do not doubt them.
Layer lines, plain surfaces and the plain look of a print are normal. Lettering that is part of the user's own 3D model is as they want it: never ask for another
spelling. Answer with JSON only:
{"ok": true|false, "summary": "one plain sentence on what you see", "problems": ["each in one plain sentence, with where it is"],
"supports": "fine"|"more"|"none needed", "change": "one instruction that would repair the print, or empty"}"""


def seen_by() -> str:
    """The model that looked last, as the server names it (behind Foundry-Router: the one that really answered)."""
    q = S.LLM_LAST.get("pictures") or {}
    return q.get("served_by") or q.get("model") or "the vision model"


def can_look() -> bool:
    return bool(S._llm_ready() and S.PROMPT_LLM_VISION)


def _ask(jid: str, system: str, content, tokens: int = 6000, temp: float = 0.3) -> dict:
    return S.with_llm(jid, lambda: S._llm_json(_sys(system), content, tokens, temp, timeout=420))


def _sys(text: str) -> str:
    """A prompt with the room between fitting parts as it is set now."""
    return text.replace("@GAP@", f"{printparts.PRINT_GAP:g}")


def needs(design: dict, cols: list, sup: Optional[dict]) -> set:
    """The slots this print takes filament from; a sculpture is painted with all its colours."""
    if any(q["shape"] == "model" for q in design["parts"]):
        return {q["slot"] for q in [*X.real(cols), *([sup] if sup else [])]}
    return {cols[i - 1]["slot"] for i in _spools(design, cols)} | ({sup["slot"]} if sup else set())


def _spools(design: dict, cols: list) -> set:
    """The real filaments its parts take, those inside a mixed colour included."""
    have = [cols[q["color"] - 1] if q["color"] <= len(cols) else {} for q in design["parts"] if q["op"] == "add" and q.get("style") != "engraved"]
    return {i for c in have for i in (c.get("mix") or [cols.index(c) + 1 if c else 0])}


def used(design: dict) -> int:
    """How many colours its parts have; the list holds all that are loaded."""
    return len(_spools(design, design["colors"]))


def make_design(jid: str, system: str, content, colours: list, has_model: bool, has_picture: bool, trial, most: int = 4) -> tuple:
    """(design, what trial() returned, the raw answer). trial builds it: a DesignError goes back to the model with the
    reason, twice. So does one whose sizes are off; after the third try it is taken and the notes say what is off."""
    said, text, best = "", content, None
    for n in range(3):
        raw = _ask(jid, system, text)
        try:
            d = P.normalise(raw, colours or None, has_model, has_picture)
            if used(d) > most:
                raise P.DesignError(f"it uses {used(d)} colors and only {most} are to be had")
            d, b = tidy(d, trial(d), trial)
            off = [f["what"] for f in b["check"]["findings"] if f["check"] == "dimension" or f["level"] == "fail" and f["check"] != "size"]
            if best is None or len(off) < best[0]:
                best = (len(off), d, b, raw)
            if not off:
                return d, b, raw
            raise P.DesignError("; ".join(off[:8]))
        except P.DesignError as exc:
            said = str(exc)
            log.info("job %s: design %d not buildable: %s", jid, n + 1, said)
            more = (f"\n\nYour design is not right yet: {said}. Your design was:\n{json.dumps(raw)[:9000]}\nAnswer with the whole corrected "
                    "design as JSON only.")
            text = (content + more) if isinstance(content, str) else [*content, {"type": "text", "text": more}]
    if best:
        return best[1], best[2], best[3]
    raise RuntimeError(f"the design could not be built after three tries: {said}")


# ================================================================== an existing model as part of a design
class Figure:
    """A model made solid, standing on z = 0, with the surface its colours come from in the same place."""

    def __init__(self, path: Path, size_mm: Optional[float] = None, axis: str = "auto", foot: bool = True, thick: float = 0.0):
        self.args = {"mm": size_mm, "axis": axis}          # to read it again at the same size for a later change
        self.surface, self.info = printmodel.load(path, size_mm, axis)
        self.solid, self.how = printmodel.solid(self.surface)
        self.painted: list = []                           # 5.72.1: the exact colours it was painted in by plan (paint_it); each goes straight to a filament or a mix
        self.notes, self.stains = [], []                  # stains: patches in a wrong colour the inspection found (printmodel.cover)
        if self.how == "rebuilt":
            self.notes.append("the model's surface was not closed, so a closed skin was built round it; the finest details are softer")
        elif self.how == "holes closed":
            self.notes.append("the model had open holes; they were closed with a flat lid")
        self.surface.sample()
        if foot:
            z0 = self.solid.bounding_box()[2]
            self.solid, before, after, cut = printmodel.flat_bottom(self.solid)
            self.surface.points = self.surface.points - np.array([0, 0, z0 + cut])
            if cut > 0.05:
                self.notes.append(f"{cut:.1f} mm were taken off the bottom so that it stands flat ({before:.0f} mm2 touched the plate, now {after:.0f})")
        if thick:
            self.thicken(thick)

    def thicken(self, want: float, scale: float = 1.0) -> None:
        """Narrow holes that go right through are closed; ears, tails and straps under `want` mm are grown to it, both measured at the size it is
        printed at."""
        try:
            holes, plug = R.find_holes(self.solid, R.SMALL_HOLE / scale)
            if plug is not None:
                self.solid = self.solid + plug
                wide = [q["width"] * scale for q in holes if q["width"] * scale >= 1.0]
                if wide:
                    self.notes.append(f"{len(wide)} hole{'s' if len(wide) != 1 else ''} that went right through the sculpture {'were' if len(wide) != 1 else 'was'} closed "
                                      f"(up to {max(wide):.1f} mm wide)")
        except Exception as exc:  # noqa: BLE001
            log.warning("holes not looked for: %s", exc)
        try:
            self.solid, more = printsplit.thicken(self.solid, want / scale)
        except Exception as exc:  # noqa: BLE001          the sculpture is there without it
            log.warning("thin parts not thickened: %s", exc)
            return
        self.args["thick"] = round(want / scale, 3)
        if more > 0.005:
            self.notes.append(f"parts thinner than {want:g} mm were made thicker so that they do not snap off")

    def wanted(self) -> list:
        """The colours this model should have, [(hex, weight)]."""
        if not self.painted:
            return wanted_of(self.surface)
        pal = X._labs(self.painted)
        near = np.linalg.norm(P._lab(self.surface.rgb[None].astype(np.uint8))[0][:, None] - pal[None], axis=2).argmin(1)
        part = np.bincount(near, minlength=len(pal)) / len(near)
        return [(h, float(w) ** 0.5) for h, w in zip(self.painted, part) if w > 0]

    @property
    def size(self) -> list:
        lo, hi = P._bounds(self.solid)
        return [round(float(x), 1) for x in hi - lo]

    def moved(self, q: dict, by: tuple, turn: Optional[list] = None, then: tuple = (0, 0, 0)) -> printmodel.Surface:
        """The surface where part q of a design, then grounded by `by`, puts the model."""
        pts, nrm = self.surface.points * q["scale"], self.surface.normals
        if any(q["rotate"]):
            # about X, then Y, then Z, as manifold3d turns a solid
            r = printsplit.matrix(q["rotate"])
            pts, nrm = pts @ r.T, nrm @ r.T
        out = printmodel.Surface(self.surface.vertices, self.surface.faces, None)
        pts = pts + np.array(q["at"]) + np.array(by)
        if turn:                                       # the finished thing laid on another side
            r = printsplit.matrix(turn)
            pts, nrm = pts @ r.T + np.array(then), nrm @ r.T
        out.points, out.normals = pts, nrm
        out.rgb, out.label = self.surface.rgb, self.surface.label
        return out


# ================================================================== building, looking, writing
def build_all(design: dict, fig: Optional[Figure], picture: Optional[Path], nozzle: float, layer: float, dims: Optional[list] = None) -> dict:
    """The solids of a normalised design with their measurements, the sizes asked for among them; the colours of a model are
    worked out in finish()."""
    got = P.build(design, fig.solid if fig else None, picture, nozzle)
    got["moved"], got["picture"] = P.ground(got["solids"]), picture
    finds, got["dims"] = printsize.check(dims or [], design, got, fig.solid if fig else None)          # width, depth and height as it is used
    got["used_mm"] = [round(float(x), 1) for x in np.max([P._bounds(s["solid"])[1] for s in got["solids"]], 0) - np.min([P._bounds(s["solid"])[0] for s in got["solids"]], 0)]
    if design.get("turn"):
        for s in got["solids"]:
            s["solid"] = s["solid"].rotate(tuple(design["turn"]))
        got["turn"], got["then"] = design["turn"], P.ground(got["solids"])
    got["check"] = printcheck.check(got["solids"], PRINTER, nozzle, layer)
    if fig:                                            # a model keeps its proportions: only the size that sets its scale can be exact
        finds = []
    got["check"]["findings"] += finds + [printcheck._f("covered", "fail", P.said_covered(c)) for c in got["covered"]]
    return got


def tidy(design: dict, built: dict, build) -> tuple:
    """5.70.2: (design, built) with words that a later part covers and that part put side by side, when that is all it takes."""
    d, b = design, built
    for _ in range(3):
        if not b.get("covered"):
            break
        d = P.side_by_side(d, b["covered"])
        try:
            b = build(d) if d else None
        except P.DesignError:
            b = None
        if b is None:
            return design, built
    if b is built or b["covered"] or _bad(b) >= _bad(built):
        return design, built
    b["notes"].append("the words and what covered them were put side by side")
    return d, b


def coloured(design: dict, built: dict, fig: Optional[Figure], nozzle: float, own_colours: bool = False) -> list:
    """The parts as triangles, the model's with a filament for every triangle. own_colours: the model came as a .3mf
    whose filaments are the design's colours."""
    parts = []
    mq = next((q for q in design["parts"] if q["shape"] == "model"), None)
    for s in built["solids"]:
        if s["model"] and fig and len(design["colors"]) > 1 and (fig.info["coloured"] or fig.surface.label is not None):
            surf = fig.moved(mq, built["moved"], built.get("turn"), built.get("then") or (0, 0, 0))
            if not own_colours:
                surf.label = None
            v, f = printmodel.mesh_of(printmodel.fine(s["solid"]))
            labels, rep = printmodel.paint(v, f, surf, [c["hex"] for c in design["colors"]], nozzle,
                                           [X.price(c) for c in design["colors"]], planned(fig.painted, design["colors"]) if fig.painted else None)
            # 5.72.1: an inspection that called black marks on a paw a stain had the pupils and the nose painted over
            labels, rep["covered"] = printmodel.cover(v, f, labels, fig.stains) if not fig.painted else (labels, 0)
            built["paint"] = rep
            parts.append({"name": s["id"], "color": int(np.bincount(labels).argmax()), "vertices": v, "faces": f, "labels": labels})
        else:
            v, f = printmodel.mesh_of(s["solid"])
            parts.append({"name": s["id"], "color": s["color"], "vertices": v, "faces": f, "labels": None})
    return parts


def planned(hues: list, colours: list) -> list:
    """[(hex, number of the filament or mix it is printed in)]. 5.72.1: the shades that sort a sculpture's shaded colours do not belong here: they made an olive base yellow."""
    lab = X._labs([c["hex"] for c in colours])
    return [(h, int(np.linalg.norm(lab - x, axis=1).argmin()) + 1) for h, x in zip(hues, X._labs(hues))]


def write_glb(parts: list, colours: list, dest: Path, supports: Optional[list] = None) -> None:
    """The print as it will look: one plain material per filament (metres, Y up); supports: printcheck.support_mesh."""
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals
    sc = trimesh.Scene()
    lin = lambda h: [((x / 255) / 12.92 if x / 255 <= 0.04045 else ((x / 255 + 0.055) / 1.055) ** 2.4) for x in P._rgb(h)]     # noqa: E731
    for n, q in enumerate(parts):                      # numbered: the pieces of a large print carry the same names, and a scene keeps one of each
        lab = q["labels"] if q["labels"] is not None else np.full(len(q["faces"]), q["color"])
        for i in sorted(set(lab.tolist())):
            v = np.c_[q["vertices"][:, 0], q["vertices"][:, 2], -q["vertices"][:, 1]] / 1000.0
            m = trimesh.Trimesh(v, q["faces"][lab == i], process=False)
            m.remove_unreferenced_vertices()
            m.unmerge_vertices()                       # flat shading: edges stay crisp
            c = [int(round(255 * x)) for x in lin(colours[i - 1]["hex"])] + [255]
            m.visual = TextureVisuals(material=PBRMaterial(name=f"filament {i} {colours[i - 1]['name']}", baseColorFactor=c, metallicFactor=0.0,
                                                           roughnessFactor=0.75))
            sc.add_geometry(m, node_name=f"{q['name']}_{i}_{n + 1}", geom_name=f"{q['name']}_{i}_{n + 1}")
    for v, f, skin in supports or []:
        m = trimesh.Trimesh(np.c_[v[:, 0], v[:, 2], -v[:, 1]] / 1000.0, f, process=False)
        m.visual = TextureVisuals(material=PBRMaterial(name="support skin" if skin else "support", baseColorFactor=[235, 120, 20, 255] if skin else [60, 170, 90, 255],
                                                       metallicFactor=0.0, roughnessFactor=0.9))
        sc.add_geometry(m, node_name=f"support_{int(skin)}", geom_name=f"support_{int(skin)}")
    sc.export(str(dest))


def view_glb(src: Path, dest: Path) -> None:
    """5.70.2: a .3mf, .stl or .obj as a GLB, so that the console can show it: a .3mf in the colours of its filaments, the others in plain grey."""
    s, info = printmodel.load(src)
    pal = info.get("palette") or ["#C9CDD2"]
    write_glb([{"name": "print", "color": 1, "vertices": s.vertices, "faces": s.faces, "labels": None if s.face_label is None else np.asarray(s.face_label)}],
              [{"name": h, "hex": h} for h in pal], dest)


# ================================================================== which colours (5.71.0)
def mixing(p: dict, cols: list) -> bool:
    """Whether this print may have colours mixed from its filaments."""
    if p.get("mix") == "off" or not X.fits(X.real(cols), p["material"]) or float(p["nozzle"]) > 0.4:
        return False
    h = slicer_health()
    if h is not None and h.get("ok") and not h.get("mixes"):                    # an older slicer service would print them in filament 1
        p["mix_note"] = "colours were not mixed: the slicer service is older than this version (bash deploy.sh slicer)"
        return False
    return True


def wanted_of(surface, most: int = 9) -> list:
    """The colours a model has, [(hex, weight)]: a small one counts more than its share, or the white of an eye is lost."""
    return [(h, w ** 0.5) for h, w in printmodel.choose_palette(surface, most, True)]


def pick(p: dict, cols: list, wanted: list, notes: list) -> list:
    """The real filaments for the colours wanted: those the user named, else the best of all they own, else what is loaded."""
    pool = p.get("owned") or []
    if p.get("filaments_from") == "given" or p.get("said_filaments") or not pool or not wanted:
        return X.real(cols)
    got = X.best(pool, wanted, _most(p), p.get("rack"), p["material"], mixing(p, pool))
    new, sup, load = U.onto(p.get("rack") or [], [{k: v for k, v in q.items() if k != "slot"} for q in got["filaments"]], p.get("support"))
    p.update(support=sup, to_load=load, colors=new, auto_colors=False, filaments_from="owned")
    if load:
        notes.append(f"of the {len(pool)} filaments you own, {', '.join(q['name'] for q in new)} come nearest to its colours" + (
            f" (off by {got['off']:g} on average, {got['loaded_off']:g} with what is loaded; 10 is easily seen)" if got["loaded_off"] is not None else ""))
    return new


def with_mixes(p: dict, cols: list, wanted: Optional[list] = None) -> list:
    """The filaments and the mixes of them: those the wanted colours need, or (None) every clearly different one, for a design to choose from."""
    base = X.real(cols)
    if not base or not mixing(p, base):
        return base
    return base + (X.offer(base) if wanted is None else X.choose(base, wanted))


def settle(design: dict, p: dict) -> dict:
    """The design without the mixes no part uses; when one is left the layers are made thin: the eye blends two layers of 0.1 mm, not two of 0.2."""
    cols = design["colors"]
    if not any(c.get("mix") for c in cols):
        return design
    if not any(q["shape"] == "model" for q in design["parts"]):
        have = {q["color"] for q in design["parts"]}
        stay = [i for i, c in enumerate(cols) if not c.get("mix") or i + 1 in have]
        new = {i + 1: n + 1 for n, i in enumerate(stay)}
        design = {**design, "colors": [cols[i] for i in stay], "parts": [{**q, "color": new[q["color"]]} for q in design["parts"]]}
    if any(c.get("mix") for c in design["colors"]) and not p.get("layer_given"):
        noz = float(p["nozzle"])
        p["layer"] = round(min(float(p["layer"]), {"draft": 0.5, "fine": 0.2}.get(p.get("quality"), 0.3) * noz), 2)
    return design


PAINT_SYSTEM = """You plan how a plain, unpainted 3D model gets its colors. You see it from six sides on one sheet (front, right side, back; left side, top, underside) and get the
user's wish. Answer with JSON only: {"colors": [2 to 8 plain colors, everything the wish names, each once: {"name":"fox orange","hex":"#EC6A1E"}],
"painting": "for a painter, part by part, which of these colors goes where. Say every part you can see, those the wish does not name too (give them a fitting color of the list), and which
part is NOT touched by a color next to it. Every piece of clothing (a scarf, a belt), hair, ears, tips and undersides are parts too: give each ONE color, the same from all
sides. Bumps, tufts and folds have the color of the part they are on. Name colors by their names in the list. Do not say what letters or words are on it.",
"hair": "color of its hair, mane, crest or tuft, or null when it has none",
"clothes": [{"part":"scarf","color":"its color"}, one row for each piece it wears, or an empty list],
"parts": [4 to 12 rows, the parts that are easy to see, one color each, the white of the eyes and the pupils as two rows, front and back of the ears as two rows: {"part":"where and what it is, in a few words","color":"its name in the list"}]}"""
SHEET_SYSTEM = """You see one painted 3D model from six sides on one sheet (front, right side, back; left side, top, underside). For each part you are asked about, look at every side that
shows it and say which color of the list it really has there. Do not guess what it should be: say what you see. Answer with JSON only:
{"parts": [{"part": "as asked", "color": "name from the list, or: differs, when the sides disagree or it is half one and half another, or: not seen"}]}"""


def sheet_faults(jid: str, picture: Path, parts: list, names: list) -> list:
    """[(part, planned colour, seen colour)]: what the painted sheet has otherwise than planned. 5.72.2: a fox's tail came out white with an orange tip instead of the reverse. The
    model is not told what was planned: it would agree. [] too when nobody can look."""
    import mesh3d
    if not parts or not can_look():
        return []
    try:
        ans = _ask(jid, SHEET_SYSTEM, [mesh3d._img_part(picture, 1920), {"type": "text", "text": "The colors: " + ", ".join(names) + "\nThe parts: " + "; ".join(q["part"] for q in parts)}], 1200, 0.0)
    except Exception as exc:  # noqa: BLE001              the sheet is used as it is
        log.info("job %s: painted sheet not looked at: %s", jid, exc)
        return []
    flat = lambda t: re.sub(r"[^a-z0-9]+", " ", str(t or "").lower()).strip()              # noqa: E731
    saw = {flat(q.get("part")): flat(q.get("color")) for q in ans.get("parts") or [] if isinstance(q, dict)}
    out = []
    for q in parts:
        c = saw.get(flat(q["part"]))
        if c in {flat(n) for n in names} | {"differs"} and c != flat(q["color"]):
            out.append((q["part"], q["color"], c))
    return out


def paint_plan(jid: str, how: str, picture: Path) -> tuple:
    """(what the picture editor is told, [(name, hex) of every colour], [{"part", "color"}]): from the user's words, and from a look at the model."""
    import mesh3d
    if S._llm_ready():
        try:
            text = f"The wish: {how}"
            ans = _ask(jid, PAINT_SYSTEM, [mesh3d._img_part(picture, 1600), {"type": "text", "text": text}] if can_look() else text, 1500, 0.1)
            rows = [(str(q.get("name") or "")[:40], P.hex_colour(q.get("hex"))) for q in ans.get("colors") or [] if isinstance(q, dict)]
            # a plain colour by its plain name is ours: one plan had olive green as #808000, which no spool or mix comes near
            rows = [(n, "#" + X.NAMES[n.lower()] if n.lower() in X.NAMES and h.lower() not in how.lower() else h) for n, h in rows if n and h][:8]
            names = {n.lower(): n for n, _ in rows}
            # 5.72.4: asked for in so many words, the hair was still left out: it has a field of its own, and clothes too
            more = [{"part": "hair on the head", "color": ans.get("hair")}, *(ans.get("clothes") if isinstance(ans.get("clothes"), list) else [])]
            parts = []
            for q in [*more, *(ans.get("parts") if isinstance(ans.get("parts"), list) else [])]:
                if isinstance(q, dict) and q.get("part") and str(q.get("color")).lower() in names and not any(str(q["part"]).lower() == x["part"].lower() for x in parts):
                    parts.append({"part": str(q["part"])[:80], "color": names[str(q["color"]).lower()]})
            parts = parts[:14]
            if len(rows) >= 2 and str(ans.get("painting") or "").strip():
                return f"{how.strip().rstrip('.')}. In detail: {str(ans['painting']).strip()[:1500]}" \
                    + (" Each in one colour, from all sides: " + "; ".join(f"{q['part']} {q['color']}" for q in parts) + "." if parts else ""), rows, parts
        except Exception as exc:  # noqa: BLE001          the user's own words are enough to paint
            log.info("job %s: no paint plan: %s", jid, exc)
    said = f" {how.lower()} "
    rows = []
    for name in sorted(X.NAMES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", said):
            rows.append((said.find(name), name, "#" + X.NAMES[name]))
            said = re.sub(rf"\b{re.escape(name)}\b", lambda m: "_" * len(m[0]), said)
    return how, [(n, h) for _, n, h in sorted(rows)], []


def paint_it(client, jid: str, job: dict, fig: Figure, how: str, work: Path, notes: list) -> tuple:
    """(the model in colours as a .glb, the painted sheet): for a file that has none, or to paint it anew (printpaint.py)."""
    import assembly3d
    import printpaint
    import reuse
    from PIL import Image
    p, prod, best = job["params"], dict(job.get("prod") or {}), None
    S._update(jid, progress="drawing the model from six sides to colour it")
    v, f = printmodel.mesh_of(fig.solid)
    im, info = printpaint.sheet(v, f)
    plain = work / "sheet.png"
    Image.fromarray(im).save(plain)
    ref = reuse._as_upload(plain, f"{jid}_sheet.png")
    words, rows, parts = paint_plan(jid, how, plain)
    if len(rows) < 2:
        raise RuntimeError("no colours were understood in what the model should look like; name them by part, for example \"olive green uniform, black boots, tan helmet\"")
    again, seen = "", []
    for n in range(3):
        cj = assembly3d._child(client, jid, prod, f"paint_{n + 1}", "edit_image", "colouring it", prompt=printpaint.prompt(words + again, [n for n, _ in rows]), images=[ref], library=job["library"],
                               name=f"{job['name']}_colours", seed=int(p.get("seed") or 0) + n, enhance_prompt=False, quality_level="standard", aspect_ratio="3:2", megapixels=2.0)
        got = assembly3d._file(cj, "png")
        a = np.asarray(Image.open(got).convert("RGB").resize((im.shape[1], im.shape[0]), Image.LANCZOS))
        same = printpaint.kept(a, info)
        S._update(jid, progress="comparing the painted picture with the colour plan")
        wrong = sheet_faults(jid, Path(got), parts, [n for n, _ in rows]) if same >= 0.85 else []
        seen.append({"kept": round(float(same), 3), "wrong": [list(q) for q in wrong]})
        if best is None or (same >= 0.85, -len(wrong), same) > best[0]:
            best = ((same >= 0.85, -len(wrong), same), a, got, wrong)
        if same > 0.95 and not wrong:
            break
        again = ". Take special care: " + "; ".join(f"{q}: {c}, the same in every view, and only there, what is next to it keeps its own color" for q, c, _ in wrong[:4]) if wrong else ""
    (_, _, same), a, got, wrong = best
    if same < 0.85:
        raise RuntimeError(f"the picture editor changed the model's shape while colouring it (only {100 * same:.0f}% of the outline was kept, three tries); say more simply which part has which colour")
    out = work / "painted.glb"
    did = printpaint.painted(fig.solid, a, info, out, [h for _, h in rows])
    keep = S._dest(job["library"], "3d") / f"{job['name']}_{jid[:8]}_coloured.glb"
    shutil.copyfile(out, keep)
    notes.append(f"it was coloured on a sheet of six sides in {', '.join(n for n, _ in rows)}; {100 * (1 - did['seen']):.0f}% of its surface is not seen from any of them and took the colour beside it"
                 + (f"; its {did['letters']} raised letters or marks were coloured by their shape" if did["letters"] else ""))
    if wrong:
        notes.append("the painted picture still differs from the color plan: " + "; ".join(f"{q} should be {c}, " + ("but its sides differ" if s == "differs" else f"looks {s}") for q, c, s in wrong[:5])
                     + ". Look at it before printing; edit_3d_print with paint, naming these parts, paints it anew")
    return keep, got, [h for _, h in rows], {"parts": [f"{q['part']}: {q['color']}" for q in parts], "sheets": seen}


def write_stl(parts: list, dest: Path) -> None:
    import trimesh
    trimesh.util.concatenate([trimesh.Trimesh(q["vertices"], q["faces"], process=False) for q in parts]).export(str(dest))


def _said(built: dict) -> str:
    c = built["check"]
    rows = [f"size {c['size_mm'][0]:g} x {c['size_mm'][1]:g} x {c['size_mm'][2]:g} mm"] + [f["what"] for f in c["findings"]] + built["warnings"]
    return "; ".join(rows)


def _bad(built: dict) -> int:
    return sum({"fail": 10, "warn": 2}.get(f["level"], 0) for f in built["check"]["findings"]) + 2 * len(built["warnings"])


def look(jid: str, design: dict, built: dict, wish: str, fig, picture, nozzle: float, layer: float, colours: list, work: Path,
         dims: Optional[list] = None, shown: Optional[list] = None, most: int = 4) -> tuple:
    """(design, built, notes): the design looked at from ten sides by the vision model and corrected, at most LOOKS times.
    A correction is taken only when it builds and measures no worse. shown: the user's own pictures, to compare with."""
    import mesh3d
    import mesh_tools
    notes = []
    if not can_look():
        return design, built, notes
    for n in range(LOOKS):
        S._update(jid, progress=f"looking at the design from ten sides (round {n + 1})")
        glb, sheet = work / f"look{n}.glb", work / f"look{n}.png"
        write_glb(coloured(design, built, fig, nozzle), design["colors"], glb)
        if not mesh_tools.angles_sheet(glb, work / f"look{n}", sheet, cell=384, bg="#9aa0a6"):
            return design, built, notes + ["the design could not be drawn, so nobody looked at it before it was written"]
        try:
            ans = S._llm_json(_sys(LOOK_SYSTEM), [mesh3d._img_part(sheet, 1920), *(mesh3d._img_part(Path(x)) for x in shown or []), {"type": "text", "text":
                              f"The user asked for: {wish}\nMeasured: {_said(built)}\nThe design:\n{json.dumps(design)}"}], 6000, 0.2, timeout=420)
        except Exception as exc:  # noqa: BLE001          a look that fails never costs the print
            log.info("job %s: look %d failed: %s", jid, n + 1, exc)
            return design, built, notes + ["the design was not looked at (the vision model gave no answer)"]
        if ans.get("ok") is True or not isinstance(ans.get("design"), dict):
            if ans.get("ok") is not True and ans.get("problems"):
                notes.append("the check of the pictures says: " + "; ".join(str(x) for x in ans["problems"][:3])[:400])
            return design, built, notes
        why = "; ".join(str(x) for x in (ans.get("problems") or [])[:4])[:400]
        try:
            d2 = P.normalise(ans["design"], colours or None, fig is not None, picture is not None)
            if used(d2) > most:
                raise P.DesignError("it uses more colours than there are")
            d2, b2 = tidy(d2, build_all(d2, fig, picture, nozzle, layer, dims), lambda d: build_all(d, fig, picture, nozzle, layer, dims))
        except P.DesignError as exc:
            log.info("job %s: the correction could not be built: %s", jid, exc)
            return design, built, notes + [f"the check of the pictures says: {why}; its correction could not be built"]
        if _bad(b2) > _bad(built):
            return design, built, notes + [f"the check of the pictures says: {why}; its correction measured worse and was not used"]
        design, built = d2, b2
        notes.append(f"corrected after {seen_by()} looked at it: {why}" if why else "corrected after a look")
    return design, built, notes


def _time(sec: float) -> str:
    h, m = divmod(int(round(sec / 60)), 60)
    return f"{h} h {m} min" if h else f"{m} min"


def beside_tower(size: list) -> Optional[tuple]:
    """Where one print stands so that it keeps clear of the prime tower, or None when both do not fit. The tower stands at the back left (from x 15,
    y 220 on the plate); with both brims a wide print must end at y 204 or begin at x 55 (5.70.0: a 250 x 165 mm piece touched it)."""
    w, d = size[0], size[1]
    if w <= 160 or d <= 134:
        return 0.0, 0.0
    if d <= 198:
        return 0.0, round(68.0 - d / 2, 2)
    if w <= 212:
        return round(w / 2 - 80.0, 2), 0.0
    return None


def spots_for(n: int, size: list, tower: bool) -> list:
    """Where n copies stand, from the plate's middle; as many as fit. With several filaments a strip at the back stays free
    for the prime tower."""
    gap, room = 8.0, (262.0, 200.0 if tower else 262.0)
    w, d = size[0] + gap, size[1] + gap
    nx, ny = max(1, int((room[0] + gap) // w)), max(1, int((room[1] + gap) // d))
    n = min(n, nx * ny)
    if n <= 1:
        return [(beside_tower(size) or (0.0, 0.0)) if tower else (0.0, 0.0)]
    cols = min(nx, max(1, int(np.ceil(np.sqrt(n * d / w)))))
    while int(np.ceil(n / cols)) > ny:
        cols += 1
    rows = int(np.ceil(n / cols))
    return [(round((i % cols - (cols - 1) / 2) * w, 2), round((i // cols - (rows - 1) / 2) * d - (31 if tower else 0), 2)) for i in range(n)]


def slice_spec(p: dict, c: dict, cols: list, sup: Optional[dict], layer: Optional[float] = None) -> dict:
    """What the slicer is told, without the supports."""
    brim = p.get("brim") or "auto"
    return {"nozzle": float(p["nozzle"]), "layer": float(layer or p["layer"]), "infill": p.get("infill"), "walls": p.get("walls"), "pattern": p.get("pattern"),
            "ironing": bool(p.get("ironing")), "fuzzy": bool(p.get("fuzzy_skin")),
            "brim": True if brim == "on" else False if brim == "off" else (True if any(f["check"] in ("contact", "slender") for f in c["findings"]) else None),
            "filaments": [{"material": q["material"], "hex": q["hex"]} for q in U.loaded(cols, sup, p["material"], p.get("rack"))],
            **({"mixes": X.rows(U.turns(cols))} if U.turns(cols) else {})}


def compare(jid: str, job: dict, plates: list, cols: list, sup: Optional[dict], work: Path, folder: Path, stem: str, title: str, notes: list) -> tuple:
    """(options for the job, their files): the print in fewer colours, sliced for time and filament. plates: [{"key", "parts", "shift", "check", "plan", "at", "slice"}]."""
    import mesh_tools
    p = job["params"]
    if not (SLICER_URL and p.get("slice", True) and p.get("compare", True) and p.get("kind") not in ("color_chart", "fit_test") and all(q["slice"].get("ok") for q in plates)):
        return [], {}
    mat, base = p["material"], X.real(cols)
    slot = np.array([0] + [q["slot"] for q in cols])
    spools = U.loaded(base, sup, mat, p.get("rack"))
    # mixed colours made the layers thin; without them they need not be
    layer = float(p["layer"]) if p.get("layer_given") or not U.turns(cols) else round(float(p["nozzle"]) * U.QUALITY[p.get("quality") or "standard"], 2)

    def write_one(i: int, parts: list, plan: dict, key: str) -> Path:
        q = plates[i]
        f = folder / f"{stem}_{key}{q['key']}.3mf"
        print3mf.write(f, f"{title}, {O.in_count(plan)}", [{**x, "vertices": x["vertices"] + q["shift"], "color": int(slot[x["color"]]), "labels": None if x["labels"] is None else slot[x["labels"]]}
                                                          for x in parts], spools, spots=q["at"])
        return f

    def slice_one(i: int, f: Path) -> dict:
        q = plates[i]
        res = slice_project(f, {**slice_spec(p, q["check"], base, sup, layer), "supports": q["plan"] if q["plan"].get("on") else False}, work / "option.3mf")
        res.pop("spots", None)
        if res.get("ok"):
            shutil.copyfile(work / "option.3mf", f)
        return res

    def draw(to, key: str) -> Optional[Path]:
        g = work / f"{key}.glb"
        write_glb([{**x, "color": int(to[x["color"]]), "labels": None if x["labels"] is None else to[x["labels"]]} for q in plates for x in q["parts"]], cols, g)
        return mesh_tools.thumbnail(g, work, folder / f"{stem}_{key}.png", bg="#d9dcdf")
    try:
        options, left = O.compare([q["parts"] for q in plates], cols, [q["slice"] for q in plates], slice_one, write_one, draw, lambda s: S._update(jid, progress=s))
    except S.JobCancelled:
        raise
    except Exception as exc:  # noqa: BLE001               the print is there without the comparison
        log.warning("job %s: options not compared: %s", jid, exc)
        notes.append("time and filament for fewer colors could not be worked out")
        return [], {}
    files = {}
    for o in O.named(options, spools):
        for n, f in enumerate(o.pop("_files")):
            files[f"{o['key']}{f'_plate{n + 1}' if n else ''}_3mf"] = S._url(f)
        if pic := o.pop("_picture"):
            files[f"{o['key']}_png"] = S._url(pic)
            S._sidecar(pic, job, part=f"{o['key']}_png")
    notes += O.in_words(options, _time) + [f"not compared: {x}" for x in left]
    return options if len(options) > 1 else [], files


def slice_checked(jid: str, proj: Path, p: dict, built: dict, cols: list, sup: Optional[dict], work: Path, at: tuple, first: int = 0) -> tuple:
    """(slice result, support plan, what printcheck.supported found): sliced, and once more with other supports when
    something still hangs in the air in the sliced file. first=1 starts with the second kind."""
    c, best = built["check"], None
    base = slice_spec(p, c, cols, sup)
    for step in (0, 1):
        if step < first:
            continue
        plan = U.support_plan(p, sup, c["supports"], step)
        S._update(jid, progress="slicing it as a test (Snapmaker Orca)" if step == first else "slicing it again with other supports")
        res = slice_project(proj, {**base, "supports": plan if plan["on"] else False}, work / f"sliced{step}.3mf")
        spots = res.pop("spots") - [at[0], at[1], 0, 0]
        cov = printcheck.supported(built["solids"], c.get("air") or [], spots, float(p["layer"])) if res.get("ok") else {}
        bad = sum(q[3] for q in cov.get("missing", [])) + 10 * len(cov.get("air_missing", []))
        if best is None or (res.get("ok") and (bad < best[0] or not best[1].get("ok"))):
            best = (bad, res, plan, cov, spots, step)
        if not res.get("ok") or not plan["on"] or bad <= 0 or plan["plate_only"]:
            break
    _, res, plan, cov, spots, step = best
    shutil.copyfile(work / f"sliced{step}.3mf", proj)
    return res, {**plan, "step": step}, {**cov, "spots": spots}


def last_look(jid: str, sheet: Path, sheet2: Optional[Path], shown: list, wish: str, facts: str) -> Optional[dict]:
    """The vision model's verdict on the finished print, or None when it gave none."""
    import mesh3d
    S._update(jid, progress="the vision model looks at the finished print")
    try:
        ans = S._llm_json(FINAL_SYSTEM, [mesh3d._img_part(sheet, 1920), *([mesh3d._img_part(sheet2, 1920)] if sheet2 else []),
                                         *(mesh3d._img_part(Path(x)) for x in shown), {"type": "text", "text": f"Asked for: {wish}\nMeasured: {facts}\n"
                                           + ("Picture 2 shows the supports." if sheet2 else "There are no supports.")
                                           + (" The last picture is the user's own." if shown else "")}], 1500, 0.1, timeout=420)
    except Exception as exc:  # noqa: BLE001              a look that fails never costs the print
        log.info("job %s: last look failed: %s", jid, exc)
        return None
    return {"ok": ans.get("ok") is True, "summary": str(ans.get("summary") or "")[:300], "problems": [str(x)[:200] for x in ans.get("problems") or []][:5],
            "supports": str(ans.get("supports") or ""), "change": str(ans.get("change") or "")[:300], "by": seen_by()}


def inspect(jid: str, design: dict, built: dict, fig, work: Path, wish: str, shown: Optional[list], nozzle: float, own_colours: bool = False) -> Optional[dict]:
    """The print from 16 sides and close up before anything is written (printreview.closely), or None when nobody could look."""
    import mesh3d
    if not can_look():
        return None
    try:
        S._update(jid, progress="drawing the print from 16 sides for the inspection")
        glb = work / "inspect.glb"
        write_glb(coloured(design, built, fig, nozzle, own_colours), design["colors"], glb)
        pics = R.pictures(glb, work)
        if fig and fig.args.get("parts"):                # 5.72.3: a white tuft of hair was called a hole in the head
            wish += ". Its colors were planned by part: " + "; ".join(fig.args["parts"]) + ". A part in its planned color is right, however sharp its border: no hole, dent, tear or patch. " \
                    "Its shape is the user's own model and was not changed: hair, tufts, folds and bumps are meant. Report colors that differ from the plan, not the shape"
        out = R.closely(lambda system, content, tokens: S.with_llm(jid, lambda: S._llm_json(system, content, tokens, 0.1, timeout=420)), mesh3d._img_part, pics, wish,
                        R.belongs(design), lambda t: S._update(jid, progress=t), [x for x in shown or [] if x])
        if out:
            out["sheet"] = str(pics["sheet"])
        return out
    except Exception as exc:  # noqa: BLE001              the notes then say that nobody looked
        log.warning("job %s: inspection failed: %s", jid, exc)
        return None


def stains(problems: list, colours: list) -> list:
    """What an inspection said about patches in a wrong colour, for printmodel.cover: "a black patch on the red head", seen from the back."""
    import math
    import mesh_tools
    out: dict = {}
    names = [str(c["name"]).lower().split(" #")[0].split()[-1] for c in colours]
    where = {n: (math.sin(math.radians(az)) * math.sin(math.radians(pol)), -math.cos(math.radians(az)) * math.sin(math.radians(pol)), math.cos(math.radians(pol)))
             for n, az, pol, _ in mesh_tools.REVIEW_VIEWS}
    for q in problems:
        if q["kind"] != "color":
            continue
        said = re.findall(r"[a-z]+", q["what"].lower())
        hit = list(dict.fromkeys(names.index(w) + 1 for w in said if w in names))
        see = where.get(q["view"]) or where.get(q["view"].rsplit("-", 1)[0])
        if hit and see:
            out.setdefault((hit[0], hit[1] if len(hit) > 1 else None), []).append([round(x, 3) for x in see])
    return [{"from": a, "to": b, "seen": s} for (a, b), s in out.items()]


def inspected(jid: str, p: dict, design: dict, built: dict, fig, picture, work: Path, wish: str, shown: Optional[list], colours: list, notes: list,
              own_colours: bool = False) -> tuple:
    """(design, built): inspected, and what is built from parts repaired and inspected again, twice at most. The result is in built["inspection"]."""
    if not p.get("review", True):
        return design, built
    nozzle, layer = float(p["nozzle"]), float(p["layer"])
    seen = inspect(jid, design, built, fig, work, wish, shown, nozzle, own_colours)
    if fig and seen and not own_colours and not fig.painted and len(design["colors"]) > 1 and (spots := stains(seen["problems"], design["colors"])):
        # 5.70.2: the sculpture itself can be painted wrong; a stain gets the colour round it, when a second inspection finds less to say then
        fig.stains = spots
        coloured(design, built, fig, nozzle)
        s2 = inspect(jid, design, built, fig, work, wish, shown, nozzle) if built["paint"]["covered"] else None
        if s2 and len(s2["problems"]) < len(seen["problems"]):
            notes.append("a patch in a wrong color was given the color round it: " + "; ".join(R.in_words([q for q in seen["problems"] if q["kind"] == "color"]))[:300])
            seen, fig.args["stains"] = s2, spots
        else:
            fig.stains = []
    for n in range(LOOKS):
        if not seen or not seen["problems"] or not S._llm_ready() or all(q["shape"] == "model" for q in design["parts"]):
            break
        why = R.in_words(seen["problems"])
        S._update(jid, progress="repairing what the inspection found")
        try:
            text = f"The present design:\n{json.dumps(design)}\nIt was asked for: {wish}\nThe change the user wants: repair these faults and nothing else: " + "; ".join(why)
            if fig:
                text += "\nThe part with shape \"model\" is a given 3D model: keep it as it is."
            raw = _ask(jid, EDIT_SYSTEM, text)
            d2 = P.normalise({**raw, **({"turn": design["turn"]} if design.get("turn") else {})}, colours or design["colors"], fig is not None, picture is not None)
            b2 = build_all(d2, fig, picture, nozzle, layer, p.get("dims_used") or [])
            d2, b2 = tidy(d2, b2, lambda d: build_all(d, fig, picture, nozzle, layer, p.get("dims_used") or []))
        except (P.DesignError, RuntimeError, ValueError) as exc:
            log.info("job %s: repair not possible: %s", jid, exc)
            break
        if _bad(b2) > _bad(built):
            break
        s2 = inspect(jid, d2, b2, fig, work, wish, shown, nozzle, own_colours)
        if not s2 or len(s2["problems"]) >= len(seen["problems"]):
            break
        notes.append("repaired after the inspection: " + "; ".join(why)[:400])
        design, built, seen = d2, b2, s2
    built["inspection"] = seen
    return design, built


def verdict(built: dict, seen: Optional[dict], fails: list, sliced: Optional[bool], review: bool) -> tuple:
    """(True | False | None, sentence): ready to print, not ready with the reasons, or not fully checked."""
    ins = built.get("inspection")
    bad = [str(x) for x in fails] + (R.in_words(ins["problems"]) if ins else [])
    if seen and not seen["ok"]:
        bad += [x for x in seen["problems"] if x not in bad]
    if bad:
        return False, f"NOT READY TO PRINT, {len(bad)} thing{'s' if len(bad) != 1 else ''} to look at first: " + "; ".join(bad[:5])
    left = ([] if sliced else ["it was not sliced"]) + ([] if (ins and ins["views"] == ins["of"]) else
                                                       [f"the vision model judged only {ins['views']} of {ins['of']} pictures"] if ins else
                                                       ["the vision model did not look at it" if review else "the inspection was switched off"])
    if left:
        return None, "NOT FULLY CHECKED: " + " and ".join(left) + ". What was measured is fine"
    return True, f"READY TO PRINT: measured, sliced as a test, and inspected by {seen_by()} from 16 sides and close up; nothing wrong was found"


def _gaps(cov: dict) -> str:
    """What the sliced file leaves without support, or ""."""
    miss, air = cov.get("missing") or [], cov.get("air_missing") or []
    out = []
    if miss:
        x = miss[0]
        out.append(f"{sum(q[3] for q in miss):.0f} mm2 hang without a support under them, the most near x {x[0]:.0f}, y {x[1]:.0f}, z {x[2]:.0f} mm")
    if air:
        out.append(f"{len(air)} small spot{'s' if len(air) != 1 else ''} begin{'' if len(air) != 1 else 's'} in the air without a support, the first at x {air[0][0]:.0f}, "
                   f"y {air[0][1]:.0f}, z {air[0][2]:.0f} mm")
    return "; ".join(out)


def mix_words(cols: list, p: dict, have: Optional[set] = None) -> list:
    """What the notes say about mixed colours."""
    rows = [f"filament {c['slot']} {c['name']} = {X.in_words(c, cols)}" for i, c in enumerate(cols) if c.get("mix") and (have is None or i + 1 in have)]
    return ([f"mixed colours, made by the printer from thin layers in turns ({p['layer']:g} mm): " + "; ".join(rows) + ". The file holds them, nothing else has to be loaded",
             "mixed colours show on upright sides; a flat top shows one filament, and how they really look depends on your spools: kind=\"color_chart\" prints a small chart of them. Thin layers take longer: mix=\"off\" goes without"]
            if rows else []) + ([p["mix_note"]] if p.get("mix_note") else [])


def finish(jid: str, job: dict, design: dict, built: dict, fig, work: Path, notes: list, own_colours: bool = False, extra_files: Optional[dict] = None,
           wish: str = "", shown: Optional[list] = None) -> None:
    """Colours, files, test slice, the last look, notes: the end of all three tools."""
    import mesh_tools
    import studio
    p = job["params"]
    nozzle, layer, mat = float(p["nozzle"]), float(p["layer"]), p["material"]
    cols, sup = U.place(design["colors"], p.get("support"))
    design = {**design, "colors": cols}
    big = any(f["check"] == "size" and f["level"] == "fail" for f in built["check"]["findings"])
    if not big and len(cols) + bool(sup and built["check"]["supports"]) > 1 and beside_tower(built["check"]["size_mm"]) is None:
        big = p.get("split", "auto") == "auto"
        notes.append("with several filaments the prime tower needs a corner of the plate, and this print leaves it none" + ("" if big else ": the slicer may refuse it"))
    if big and p.get("split", "auto") == "auto":
        return finish_pieces(jid, job, design, built, fig, work, notes, sup, own_colours, extra_files, wish, shown)
    S._update(jid, progress="sorting the surface into the filaments" if fig else "writing the files")
    parts = coloured(design, built, fig, nozzle, own_colours)
    folder, stem = S._dest(job["library"], "3d"), f"{job['name']}_{jid[:8]}"
    glb = folder / f"{stem}.glb"
    write_glb(parts, cols, glb)
    png = mesh_tools.thumbnail(glb, work, folder / f"{stem}.png", bg="#d9dcdf")
    sheet = mesh_tools.angles_sheet(glb, work, folder / f"{stem}_angles.png", bg="#9aa0a6")
    thumb = None
    if png:
        from PIL import Image
        buf = io.BytesIO()
        Image.open(png).convert("RGB").resize((512, 512)).save(buf, "PNG")
        thumb = buf.getvalue()
    c = built["check"]
    proj = folder / f"{stem}.3mf"
    slot = np.array([0] + [q["slot"] for q in cols])            # the design counts its colours, the printer its spools
    spools = U.loaded(cols, sup, mat, p.get("rack"))
    want = int(p.get("copies") or 1)
    need = needs(design, cols, sup)
    at = spots_for(want, c["size_mm"], len(need) > 1)
    print3mf.write(proj, design["title"], [{**q, "color": int(slot[q["color"]]), "labels": None if q["labels"] is None else slot[q["labels"]]} for q in parts],
                   spools, spots=at, thumbnail=thumb, mixes=U.turns(cols))
    stl = folder / f"{stem}.stl"
    write_stl(parts, stl)
    finds = list(c["findings"]) + [f for f in printcheck.small_colours(parts, cols, nozzle) if p.get("filaments_from") != "settings" or f["level"] != "info"]
    used = {i for q in parts for i in ([q["color"]] if q["labels"] is None else np.unique(q["labels"]).tolist())}
    finds += [{"check": "filament", "level": lvl, "what": t} for lvl, t in U.problems([q for i, q in enumerate(cols) if i + 1 in used], sup, mat, nozzle)]
    sliced, plan, cov, sup_sheet, sup_glb, seen = None, {}, {}, None, None, None

    def cut_and_draw(first: int = 0) -> None:
        nonlocal sliced, plan, cov, sup_sheet, sup_glb
        sliced, plan, cov = slice_checked(jid, proj, p, built, cols, sup, work, at[0], first)
        half = np.array(c["size_mm"][:2]) / 2 + 12               # the first copy's supports only
        near = cov["spots"][(np.abs(cov["spots"][:, :2]) <= half).all(1)] if len(cov["spots"]) else cov["spots"]
        if len(near):
            sup_glb = folder / f"{stem}_supports.glb"
            write_glb(parts, cols, sup_glb, printcheck.support_mesh(near, 1.0 if len(near) < 400_000 else 1.5))
            sup_sheet = mesh_tools.angles_sheet(sup_glb, work, folder / f"{stem}_supports.png", bg="#9aa0a6")
        else:
            sup_glb = sup_sheet = None
    if SLICER_URL and p.get("slice", True) and not any(f["check"] in ("size", "filament") and f["level"] == "fail" for f in finds):
        try:
            cut_and_draw()
        except Exception as exc:  # noqa: BLE001           the print is there without it
            log.warning("job %s: not sliced: %s", jid, exc)
            sliced = {"ok": False, "error": str(exc)[:300], "service": True}
    if sheet and p.get("review", True) and can_look():
        facts = _said(built) + (f"; {U.support_words(plan, sup)}; " + (_gaps(cov) or "every hanging place has a support under it") if sliced and sliced.get("ok")
                                and c["supports"] else "")
        seen = last_look(jid, sheet, sup_sheet, [x for x in shown or [] if x], wish or design["title"], facts)
        if seen and seen["supports"] == "more" and sliced and sliced.get("ok") and plan.get("step") == 0 and (p.get("supports") or "auto") in ("auto", "everywhere"):
            before = (sliced, plan, cov, sup_sheet, sup_glb)
            try:
                c["supports"] = True
                cut_and_draw(1)
                notes.append("sliced again with more supports because the vision model saw something without one")
                if not sliced.get("ok"):
                    raise RuntimeError(sliced.get("error"))
            except Exception as exc:  # noqa: BLE001
                log.info("job %s: second slice failed: %s", jid, exc)
                sliced, plan, cov, sup_sheet, sup_glb = before
                shutil.copyfile(work / f"sliced{plan['step']}.3mf", proj)
    compared: list = []
    options, option_files = compare(jid, job, [{"key": "", "parts": parts, "shift": np.zeros(3), "check": c, "plan": plan, "at": at, "slice": sliced or {}}], cols, sup, work, folder,
                                    stem, design["title"], compared)
    # what a person needs to know, the most important first
    gaps = _gaps(cov)
    fails = [f["what"] for f in finds if f["level"] == "fail"] + ([gaps] if gaps else []) + ([f"the slicer refused it: {sliced.get('error')}"] if sliced and not sliced.get("ok") and not
                                                                                          sliced.get("service") else []) \
        + (["it does not fit on the plate beside the prime tower"] if sliced and sliced.get("outside") else []) + built["warnings"]
    ready, says = verdict(built, seen, fails, bool(sliced and sliced.get("ok")), p.get("review", True))
    ins = built.get("inspection")
    head = [says, f"{c['size_mm'][0]:g} x {c['size_mm'][1]:g} x {c['size_mm'][2]:g} mm. Load: " + "; ".join(
        f"filament {q['slot']} {q['name']} {q['material']}" + (f" {q['hex']}" if q["name"] != q["hex"] and q["use"] == "color" else "")
        + (f" (nearest from Snapmaker: {near})" if p.get("auto_colors") and q["use"] == "color" and (near := nearest_filament(q["hex"], q["material"])) else "")
        for q in spools if q["slot"] in need), *(p.get("to_load") or []), *mix_words(cols, p, used)]
    warn = [f["what"] for f in finds if f["level"] == "fail"]
    info = [f["what"] for f in finds if f["level"] != "fail" and f["check"] not in ("overhang", "starts_in_air")]
    if sliced and sliced.get("ok"):
        head.append(f"sliced for the {sliced['printer']} at {sliced['profile']}: about {_time(sliced['seconds'])}, {sliced['grams']:g} g of filament "
                    f"({sliced['tower_grams']:g} g of it the prime tower, {sliced['support_grams']:g} g supports), {sliced['changes']} filament changes"
                    + (f", for {len(at)} copies" if len(at) > 1 else ""))
        if plan.get("on"):
            made = sliced.get("support_filaments") or []
            head.append(f"supports: {U.support_words(plan, sup)}. " + (f"Checked in the sliced file: {gaps}" if gaps else
                        "Checked in the sliced file: every hanging place has a support under it" if made else "The slicer found no place that needs one"))
            if sup and made and sup["slot"] not in made:
                warn.append(f"the slicer did not use filament {sup['slot']} ({sup['material']}) for the supports")
            if sup and plan.get("whole") and sliced["changes"] > 150:
                info.append("supports made wholly of the support filament change spools on every layer; support_use=\"interface\" uses it only where they touch "
                            "the print, which is quicker and saves filament, but then the rest has to be broken off")
            if gaps:
                warn.append(gaps)
        elif c["supports"]:
            (warn if gaps else info).append(f"supports are switched off, and {gaps or 'it has overhangs'}")
        elif sup:
            head.append(f"supports: none needed, so filament {sup['slot']} ({sup['material']}) is not used")
        if sliced["grams"] and sliced["tower_grams"] > 0.35 * sliced["grams"]:
            info.append("much of the filament goes into the prime tower because the filaments change on many layers; printing several copies at once "
                        "shares it, and fewer colours or a flat layout avoid it")
        if sliced.get("outside"):
            warn.append("the slicer says it does not fit on the plate beside the prime tower")
        for w in [x for x in [sliced.get("warning"), *(sliced.get("warnings") or [])] if x][:3]:
            info.append(f"the slicer says: {str(w).replace('_', ' ')}")
        if sliced.get("do_not_stick") and not any("do not stick" in x for x in info):
            info.append(f"{'; '.join(sliced['do_not_stick'])} do not stick to each other well: use one kind of plastic")
    elif sliced:
        warn.append(f"it was NOT sliced: {sliced.get('error')}")
    elif not SLICER_URL:
        head.append("not sliced: the slicer service is not installed, so the .3mf holds the parts and their colours but not the printer's settings"
                    + (" or the supports it needs" if c["supports"] else ""))
    if len(at) < want:
        warn.append(f"only {len(at)} of {want} copies fit on the plate")
    rows = built.get("dims") or []
    good = [r for r in rows if r["ok"]]
    if good:
        head.append("sizes measured: " + ", ".join(f"{r['name']} {r['measured']:g} mm" for r in good[:12]))
    if any(r["kind"] == "angle" for r in rows):
        info.append("angles are not measured: compare them with the dimension drawing")
    if ins and ins["problems"]:
        warn.append("the inspection found: " + "; ".join(R.in_words(ins["problems"])))
    if seen:
        head.append(f"looked at by {seen['by']}: {seen['summary'] or ('nothing wrong found' if seen['ok'] else 'see the warning')}")
        if not seen["ok"] and seen["problems"]:
            warn.append("the vision model saw: " + "; ".join(seen["problems"]) + (f". To repair it: edit_3d_print with change=\"{seen['change']}\"" if seen["change"] else ""))
    elif p.get("review", True):
        head.append("NOT looked at by the vision model: " + ("it gave no answer" if can_look() else "no model that sees pictures is set (Settings, Language model)"))
    if built.get("paint") and built["paint"].get("lost"):
        warn.append("a color that was painted on it is nearly gone from the print: " + ", ".join(X.name_of(h) for h in built["paint"]["lost"]))
    if built.get("paint"):
        off = max(built["paint"]["match"])
        if off > 25:
            info.append(f"the model has colours far from the filaments given (up to {off:.0f} on a scale where 10 is easily seen); it was printed in the nearest")
    head.append("open the .3mf in Snapmaker Orca, look at the preview, then print; the .glb shows the colours, the .stl is the bare shape")
    drawing = printsize.sheet(built, rows, cols, design["title"], folder / f"{stem}_sizes.png")
    sixteen = _keep_sheet(ins, folder / f"{stem}_inspection.png")
    rep = folder / f"{stem}_report.json"
    cov.pop("spots", None)
    rep.write_text(json.dumps({"design": design, "filaments": spools, "check": {**c, "findings": finds}, "dimensions": rows, "supports": {"plan": plan, "found": cov},
                               "slice": sliced, "options": options, "look": seen, "inspection": ins, "ready": ready, "paint": built.get("paint"), "warnings": built["warnings"]}, indent=1))
    files = {"print_3mf": S._url(proj), "glb": S._url(glb), "stl": S._url(stl)}
    for key, f in (("preview_png", png), ("angles_png", sheet), ("supports_png", sup_sheet), ("inspection_png", sixteen), ("sizes_png", drawing), ("supports_glb", sup_glb)):
        if f:
            files[key] = S._url(f)
            if key.endswith("_png") and key != "preview_png":
                S._sidecar(f, job, part=key)
    files.update(extra_files or {})
    files.update(option_files)
    files["report_json"] = S._url(rep)
    warn += built["warnings"]
    keep = {"ready": ready, "design": design, "size_mm": c["size_mm"], "colors": cols, "support": sup, "dimensions": rows, **({"options": options} if options else {}), **({"figure": fig.args} if fig else {}),
            **({"slice": sliced} if sliced else {}), **({"look": seen} if seen else {})}
    studio._done(jid, job, files, proj, notes=head + compared + notes + built["notes"] + info, print3d=keep, **({"warning": "; ".join(warn)[:1200]} if warn else {}))


def _keep_sheet(ins: Optional[dict], dest: Path) -> Optional[Path]:
    """The inspected pictures on one sheet, kept with the print."""
    src = (ins or {}).pop("sheet", None)
    if not src or not Path(src).is_file():
        return None
    shutil.copyfile(src, dest)
    return dest


def finish_pieces(jid: str, job: dict, design: dict, built: dict, fig, work: Path, notes: list, sup: Optional[dict], own_colours: bool, extra_files: Optional[dict],
                  wish: str, shown: Optional[list]) -> None:
    """finish() for what is larger than the printer: a project file and a test slice for every piece, one more for the pins, and
    pictures of the whole and of how it goes together."""
    import mesh_tools
    import studio
    p, cols, title = job["params"], design["colors"], design["title"]
    nozzle, layer, mat = float(p["nozzle"]), float(p["layer"]), p["material"]
    spools = U.loaded(cols, sup, mat, p.get("rack"))
    need = needs(design, cols, sup)
    c = built["check"]
    S._update(jid, progress="cutting it into pieces that fit the printer")
    cut = printsplit.split(built["solids"], (262.0, 198.0 if len(need) > 1 else 262.0, 262.0))
    pieces = cut["pieces"]
    folder, stem = S._dest(job["library"], "3d"), f"{job['name']}_{jid[:8]}"
    slot = np.array([0] + [q["slot"] for q in cols])
    files, rows, warn, info = {}, [], [], []
    whole, moved, main = [], [], None
    away = printsplit.apart(pieces, max(14.0, 0.06 * max(c["size_mm"])))
    jobs = [(f"piece {i + 1} of {len(pieces)}, {q['name']}", f"piece{i + 1}", q["solids"], q["plain"], off) for i, (q, off) in enumerate(zip(pieces, away))]
    pins = printsplit.pin_solids(cut["pins"])
    if pins:
        jobs.append((f"{len(cut['pins'])} pins", "pins", pins, pins, None))
    totals = {"seconds": 0.0, "grams": 0.0, "support_grams": 0.0, "tower_grams": 0.0, "changes": 0}
    unsliced, plates = [], []
    for n, (label, key, solids, plain, off) in enumerate(jobs):
        S._update(jid, progress=f"{label}: writing and slicing it ({n + 1} of {len(jobs)})")
        parts = coloured(design, {**built, "solids": solids}, fig, nozzle, own_colours)
        if off is not None:
            whole += parts
            moved += [{**q, "vertices": q["vertices"] + np.array(off)} for q in parts]
        own = [{**s} for s in solids]
        by = np.array(P.ground(own))
        chk = printcheck.check(own, PRINTER, nozzle, layer)
        plain = [{**s, "solid": s["solid"].translate(tuple(by))} for s in plain]
        if plain and chk["supports"]:                 # a pin's hole lying down prints without: only the piece itself counts
            chk.update({k: v for k, v in printcheck.check(plain, PRINTER, nozzle, layer).items() if k in ("supports", "air", "overhang_mm2")})
        proj = folder / f"{stem}_{key}.3mf"
        used = {i for q in parts for i in ([q["color"]] if q["labels"] is None else np.unique(q["labels"]).tolist())}
        at = spots_for(1, chk["size_mm"], len(used) > 1 or bool(sup and chk["supports"]))
        print3mf.write(proj, f"{title}, {label}", [{**q, "vertices": q["vertices"] + by, "color": int(slot[q["color"]]), "labels": None if q["labels"] is None else slot[q["labels"]]}
                                                   for q in parts], spools, spots=at, mixes=U.turns(cols))
        main = main or proj
        files["print_3mf" if n == 0 else f"{key}_3mf"] = S._url(proj)
        warn += [f"{label}: {f['what']}" for f in chk["findings"] if f["level"] == "fail"]
        row = {"piece": label, "size_mm": chk["size_mm"], "file": proj.name}
        rows.append(row)
        if SLICER_URL and p.get("slice", True):
            try:
                res, plan, cov = slice_checked(jid, proj, p, {"solids": plain, "check": chk}, cols, sup, work, at[0])
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: %s not sliced: %s", jid, label, exc)
                res, cov = {"ok": False, "error": str(exc)[:200]}, {}
            row["slice"] = res
            plates.append({"key": f"_{key}", "parts": parts, "shift": by, "check": chk, "plan": plan if res.get("ok") else {}, "at": at, "slice": res})
            if res.get("ok"):
                for k in totals:
                    totals[k] += res.get(k) or 0
                if _gaps(cov):
                    warn.append(f"{label}: {_gaps(cov)}")
                if res.get("outside"):
                    warn.append(f"{label}: the slicer says it does not fit on the plate beside the prime tower")
            else:
                unsliced.append(f"{label}: {res.get('error')}")
    compared: list = []
    options, option_files = compare(jid, job, plates, cols, sup, work, folder, stem, title, compared) if plates else ([], {})
    glb, stl = folder / f"{stem}.glb", folder / f"{stem}.stl"
    write_glb(whole, cols, glb)
    write_stl(whole, stl)
    apart_ = folder / f"{stem}_pieces.glb"
    write_glb(moved, cols, apart_)
    png = mesh_tools.thumbnail(glb, work, folder / f"{stem}.png", bg="#d9dcdf")
    sheet = mesh_tools.angles_sheet(glb, work, folder / f"{stem}_angles.png", bg="#9aa0a6")
    how = mesh_tools.thumbnail(apart_, work, folder / f"{stem}_pieces.png", bg="#d9dcdf")
    seen = None
    if sheet and p.get("review", True) and can_look():
        seen = last_look(jid, sheet, None, [x for x in shown or [] if x], wish or title, _said(built) + f"; it is printed in {len(pieces)} pieces and joined with pins")
    drawing = printsize.sheet(built, built.get("dims") or [], cols, title, folder / f"{stem}_sizes.png")
    ins = built.get("inspection")
    # its size is why it is in pieces, no fault
    fails = warn + [f"the slicer refused {x}" for x in unsliced] + [f["what"] for f in c["findings"] if f["level"] == "fail" and f["check"] != "size"] + built["warnings"]
    ready, says = verdict(built, seen, fails, bool(SLICER_URL and p.get("slice", True) and not unsliced), p.get("review", True))
    head = [says, f"{c['size_mm'][0]:g} x {c['size_mm'][1]:g} x {c['size_mm'][2]:g} mm, more than fits on the plate at once, so it is cut into {len(pieces)} pieces: "
            + "; ".join(f"{i + 1} {q['name']}" for i, q in enumerate(pieces)),
            "Load: " + "; ".join(f"filament {q['slot']} {q['name']} {q['material']}" for q in spools if q["slot"] in need), *(p.get("to_load") or []), *mix_words(cols, p)]
    if cut["pins"]:
        kinds = sorted({(q["d"], q["h"]) for q in cut["pins"]}, reverse=True)
        head.append(f"every joint has holes for pins; the {len(cut['pins'])} pins ({', '.join(f'{d:g} mm thick, {h:g} long' for d, h in kinds)}) have a file of their own. "
                    "Try the pieces together dry, then glue them")
    if cut["glue"]:
        info.append(f"{cut['glue']} joint{'s are' if cut['glue'] != 1 else ' is'} too thin for pins and can only be glued")
    if totals["seconds"]:
        head.append(f"sliced as a test: about {_time(totals['seconds'])} and {totals['grams']:.0f} g of filament for everything ({totals['support_grams']:.0f} g of it supports)")
    warn += [f"NOT sliced: {x}" for x in unsliced]
    if not SLICER_URL:
        head.append("not sliced: the slicer service is not installed")
    good = [r for r in built.get("dims") or [] if r["ok"]]
    if good:
        head.append("sizes measured: " + ", ".join(f"{r['name']} {r['measured']:g} mm" for r in good[:12]))
    if ins and ins["problems"]:
        warn.append("the inspection found: " + "; ".join(R.in_words(ins["problems"])))
    if seen:
        head.append(f"looked at by {seen['by']}: {seen['summary'] or 'see the warning'}")
        if not seen["ok"] and seen["problems"]:
            warn.append("the vision model saw: " + "; ".join(seen["problems"]))
    elif p.get("review", True):
        head.append("NOT looked at by the vision model")
    if int(p.get("copies") or 1) > 1:
        info.append("copies is not used for something in pieces: print its files again")
    head.append("open each .3mf in Snapmaker Orca, look at the preview, then print")
    sixteen = _keep_sheet(ins, folder / f"{stem}_inspection.png")
    rep = folder / f"{stem}_report.json"
    rep.write_text(json.dumps({"ready": ready, "inspection": ins, "design": design, "filaments": spools, "check": c, "dimensions": built.get("dims") or [], "pieces": rows, "cuts": cut["cuts"], "pins": cut["pins"],
                               "look": seen, "warnings": built["warnings"]}, indent=1))
    files.update({"glb": S._url(glb), "stl": S._url(stl), "pieces_glb": S._url(apart_)})
    for key, f in (("preview_png", png), ("pieces_png", how), ("angles_png", sheet), ("inspection_png", sixteen), ("sizes_png", drawing)):
        if f:
            files[key] = S._url(f)
            if key != "preview_png":
                S._sidecar(f, job, part=key)
    files.update(extra_files or {})
    files.update(option_files)
    files["report_json"] = S._url(rep)
    warn += built["warnings"]
    keep = {"ready": ready, "design": design, "size_mm": c["size_mm"], "colors": cols, "support": sup, "dimensions": built.get("dims") or [], "pieces": rows,
            **({"options": options} if options else {}),
            **({"figure": fig.args} if fig else {}), **({"look": seen} if seen else {})}
    studio._done(jid, job, files, main, notes=head + compared + notes + built["notes"] + info, print3d=keep, **({"warning": "; ".join(warn)[:1200]} if warn else {}))


# ================================================================== runners
def _start(jid: str, what: str) -> dict:
    job = S._get(jid)
    S._update(jid, status="running", started=job.get("started") or S.now(), progress=what)
    return job


PICTURE = ("A collectible toy figure of {what}. The whole object is in the frame, seen from the front and slightly from the side, standing by "
           "itself on a plain light grey background, soft even light, no shadow. Smooth solid painted plastic in flat plain colours{cols}, no "
           "gradients, no patterns, no small details. Sturdy shapes: thick limbs, hair and ears as solid pieces, nothing thin, nothing "
           "transparent, nothing floating. No text, no letters, no base.")
REDRAW = ("Redraw the main subject of the picture as a solid plastic toy with the same shape, pose and proportions, the whole object in the frame on "
          "a plain light grey background, soft even light. Flat plain colours{cols}, no gradients, no patterns; thin parts a little thicker, hair "
          "and ears as solid pieces. No text, no letters, no base.")


def _only(cols: list) -> str:
    names = list(dict.fromkeys(c["name"].split(" #")[0] if not c["name"].startswith("#") else c["hex"] for c in cols))
    return "" if not names else f": only {', '.join(names)}" if len(names) > 1 else f": only {names[0]}"


def sculpt(client, jid: str, job: dict, what: str, picture: Optional[str], cols: list, change: Optional[str] = None, again: int = 0) -> tuple:
    """(path of the .glb, path of the picture it was built from): a plain-coloured picture, then generate_3d_model."""
    import assembly3d
    import reuse
    p, prod = job["params"], dict(job.get("prod") or {})
    lib, name, seed = job["library"], job["name"], int(p.get("seed") or 0) + 1000 * again
    # another try is a step of its own: a finished step is remembered by its key
    kid = lambda key, *a, **k: assembly3d._child(client, jid, prod, key + (f"_{again + 1}" if again else ""), *a, library=lib, seed=seed, **k)          # noqa: E731
    if picture:
        pic = Path(picture)
        if change or p.get("simplify", True):
            ref = reuse._as_upload(pic, f"{jid}_ref{pic.suffix.lower()}")
            words = (change.rstrip(". ") + ". Keep everything else as it is: the same shape, colours and view, plain light grey background. No text.") if change \
                else REDRAW.format(cols=_only(cols))
            cj = kid("picture", "edit_image", "drawing the object in plain colours", prompt=words, images=[ref], name=f"{name}_picture",
                     enhance_prompt=False, quality_level="standard")
            pic = assembly3d._file(cj, "png")
    else:
        cj = kid("picture", "generate_image", "drawing the object in plain colours", prompt=PICTURE.format(what=what.rstrip(". "), cols=_only(cols)),
                 name=f"{name}_picture", enhance_prompt=False, quality_level="standard")
        pic = assembly3d._file(cj, "png")
    ref = reuse._as_upload(pic, f"{jid}_plain{pic.suffix.lower()}")
    cj = kid("sculpt", "generate_3d_model", "sculpting it from the picture", image=ref, name=f"{name}_sculpt", route="single", game_faces=FIGURE_FACES,
             game_mesh="decimate", texture=True, texture_size=2048, description=(what or "")[:300] or None)
    return assembly3d._file(cj, "glb"), pic


def base_design(fig: Figure, cols: list, words: str, base: str, title: str) -> dict:
    """A figure as it is, or on a base with the words on its front."""
    w, d, h = fig.size
    parts = []
    if base != "none" or words:
        n = max((len(x) for x in words.split("\n")), default=0)
        lines = words.count("\n") + 1 if words else 0
        cap = max(6.0, min(9.0, 0.09 * h)) if words else 0
        high = max(6.0, 0.07 * h, lines * cap * 1.45 + 4)
        wide = max(w + 6, n * 0.82 * cap + 8)
        round_ = base == "round" and not words
        real = X.real(cols)
        lum = [P._lab(np.array([[P._rgb(c["hex"])]], np.uint8))[0, 0][0] for c in real]
        bc = int(np.argmin(lum))                       # dark letters bleed less into a light base than the other way round, but
        tc = int(np.argmax([U.contrast(c["hex"], cols[bc]["hex"]) for c in real]))       # a dark base looks like a base
        if round_:
            parts.append({"id": "base", "shape": "cylinder", "color": bc + 1, "d": float(np.hypot(w, d)) * 0.8 + 6, "h": high, "chamfer": 0.8})
        else:
            parts.append({"id": "base", "shape": "box", "color": bc + 1, "size": [wide, d + 8, high], "round": 3, "chamfer": 0.8})
        if words:
            parts.append({"id": "words", "shape": "text", "color": tc + 1, "text": words, "on": "base", "face": "front", "height": cap,
                          "font": "bold", "style": "raised" if tc != bc else "engraved", "depth": 0.8 if tc != bc else 0.6})
        parts.append({"id": "figure", "shape": "model", "color": 1, "at": [0, 0, high - 0.6]})
    else:
        parts.append({"id": "figure", "shape": "model", "color": 1})
    return {"title": title, "colors": cols, "parts": parts}


def _brief(jid: str, p: dict, pic: Optional[str], notes: list) -> dict:
    """What the user's words say about the way, the filaments and the sizes, checked against those words."""
    import mesh3d
    wish, words, extra = p.get("prompt") or "", p.get("words") or "", p.get("dimensions") or ""
    said = f"{wish}\n{extra}"
    out = {"way": p["kind"], "subject": wish, "words": words, "base": p["base"], "dims": [], "longest": None, "wanted": []}
    if S._llm_ready():
        text = f"The user asks for: {wish or '(only the picture)'}" + (f"\nSizes: {extra}" if extra else "") + (f"\nWords to put on it: {words}" if words else "")
        ans = _ask(jid, BRIEF_SYSTEM, [mesh3d._img_part(Path(pic)), {"type": "text", "text": text}] if pic else text, 1500, 0.1)
        if out["way"] == "auto":
            out["way"] = "figure" if ans.get("way") == "figure" else "shape"
        out["subject"] = str(ans.get("subject") or wish)[:1500]
        if not words and ans.get("words") and str(ans["words"]).strip().lower() in wish.lower():       # only what the user wrote
            out["words"] = str(ans["words"]).strip()[:120]
        if out["base"] == "auto" and ans.get("base") is True:
            out["base"] = "rect"
        rows = [q for q in ans.get("dimensions") or [] if isinstance(q, dict)]
        out["dims"] = printsize.from_answer([q for q in rows if q.get("of") != "longest"], said, p.get("units") or "mm")
        long_ = printsize.from_answer([q for q in rows if q.get("of") == "longest"], said, p.get("units") or "mm")
        out["longest"] = long_[0]["mm"] if long_ and 5 <= long_[0]["mm"] <= MOST_MM else None
        for i, q in enumerate(ans.get("wanted") or []):
            h = P.hex_colour(q.get("hex")) if isinstance(q, dict) else None
            if h and i < 8:
                out["wanted"].append((h, 1 / (1 + 0.3 * i)))
        if p.get("filaments_from") != "given":
            got = []
            for q in ans.get("filaments") or []:
                try:
                    f = U.filament({"color": q.get("color"), "material": q.get("material"), "use": "support" if q.get("support") else None})
                    if f["use"] == "support" or str(q.get("color") or "").lower().split()[-1] in said.lower():
                        got.append(f)
                except (ValueError, IndexError, AttributeError) as exc:
                    log.info("job %s: filament %s not understood: %s", jid, q, exc)
            try:
                cols, sup = U.filaments(got)
            except ValueError as exc:
                cols, sup = [], None
                notes.append(f"the filaments named in the request were not used: {exc}")
            if cols:                                   # the support that is loaded stays; the colours keep the places they have in the printer
                cols, sup, new = U.onto(p.get("rack") or [], [{k: v for k, v in c.items() if k != "slot"} for c in cols], sup or p.get("support"))
                p["to_load"] = new
                p.update(colors=cols, support=sup, auto_colors=False, said_filaments=True)
            elif sup:
                p["support"] = {k: v for k, v in sup.items() if k != "slot"}
        n = ans.get("max_colors")
        if isinstance(n, int) and 1 <= n <= 4 and re.search(rf"\b(?:{n}|{['one', 'two', 'three', 'four'][n - 1]})\b", said, re.I):
            p["max_colors"] = n
    if out["way"] == "auto":
        out["way"] = "shape"
    if p.get("filaments_from") != "given" and not p.get("support") and U.SOLUBLE.search(said):       # said plainly, whatever the model made of it
        p["support"] = {k: v for k, v in U.filament("BVOH" if re.search(r"(?i)\bbvoh\b", said) else "PVA").items()}
    sup = p.get("support")
    if sup and len(p["colors"]) > 3:
        gone = p["colors"][3:]
        p["colors"] = p["colors"][:3]
        sup["slot"] = gone[0].get("slot") or 4
        notes.append(f"filament {sup['slot']} is the support, so {gone[0]['name']} is not used")
    return out


def _dims(jid: str, p: dict, notes: list, work: Path, *more) -> tuple:
    """(dimensions, what the drawing says besides): the size fields first, then the words, then the drawing."""
    import mesh3d
    read = {"dims": [], "shape": "", "words": ""}
    if p["inputs"].get("drawing"):
        S._update(jid, progress="reading the drawing")
        read = printsize.read_drawing(Path(p["inputs"]["drawing"]), lambda s, c, t: S.with_llm(jid, lambda: S._llm_json(s, c, 4000, t, timeout=420)),
                                      mesh3d._img_part, p.get("units"), work)
        notes.append(f"read from the drawing ({read['unit']}): " + (", ".join(f"{d['name']} {d['mm']:g} mm" for d in read["dims"][:20]) or "no sizes")
                     + (". Please check: " + "; ".join(read["unclear"]) if read["unclear"] else ""))
        if not read["dims"]:
            raise RuntimeError("no size could be read from the drawing; give a sharper picture, or the sizes in words (dimensions)")
    dims = printsize.merge(p.get("dims") or [], *more, read["dims"])
    if p.get("dimensions") and not any(more):
        notes.append(f"no size was understood in {p['dimensions'][:120]!r}" + ("" if S._llm_ready() else ": that needs the prompt LLM") + "; the sizes in it were not checked")
    most = MOST_MM if p.get("split", "auto") == "auto" else 270
    big = [d for d in dims if d["of"] in printsize.OVERALL and d["mm"] > most]
    if big:
        raise RuntimeError(f"{big[0]['name']} is {big[0]['mm']:g} mm; the printer makes 270 x 270 x 270 mm" + (
            f", and larger things are made in pieces up to {MOST_MM:g} mm" if most > 270 else " and split is off, so it cannot be made in pieces"))
    return dims, read


def _most(p: dict) -> int:
    return min(4 - (1 if p.get("support") else 0), int(p.get("max_colors") or 4))


def _asked(p: dict, wish: str, words: str, dims: list, read: Optional[dict] = None) -> str:
    """The whole order in words: for the design, and for every look at it."""
    t = f"The user asks for: {wish or 'a print of the picture'}"
    if words:
        t += f"\nThese words must be on it, spelled exactly so: {words}"
    if read and read.get("shape"):
        t += f"\nWhat the user's drawing shows: {read['shape']}"
    if dims:
        t += "\n" + printsize.text(dims)
    elif p.get("size_mm"):
        t += f"\nSize: {p['size_mm']:g} mm ({'longest side' if (p.get('size_of') or 'auto') == 'auto' else p['size_of']})."
    return t


def run_create(client, jid: str) -> None:
    import mesh3d
    import studio
    job = _start(jid, "planning the print")
    p = job["params"] = json.loads(json.dumps(job["params"]))          # what the words add is kept for this run only
    pic, draw = p["inputs"].get("image"), p["inputs"].get("drawing")
    wish = p.get("prompt") or ""
    nozzle, layer = float(p["nozzle"]), float(p["layer"])
    work = studio._work(jid)
    notes, files = [], {}
    shown = [x for x in (pic, draw) if x]
    try:
        if p.get("design"):
            b = {"way": "design", "words": p.get("words") or "", "dims": [], "base": "none", "subject": "", "longest": None, "wanted": []}
        else:
            b = _brief(jid, p, pic, notes)
        dims, read = _dims(jid, p, notes, work, printsize.from_text(p.get("dimensions") or "", p.get("units") or "mm"), b["dims"])
        words = b["words"] or printsize.lettering(read["words"])
        size = p.get("size_mm") or b["longest"]
        overall = any(d["of"] in printsize.OVERALL for d in dims)
        p["size_mm"] = None if overall else size
        cols = p["colors"]
        picp = Path(pic) if pic else None
        if draw and p["kind"] == "auto" and any(d["of"] == "other" for d in dims):
            b["way"] = "shape"                          # a drawing with inner sizes is a thing to build, not to sculpt
        if b["way"] == "design":
            design = P.normalise(p["design"], None if p["kind"] == "color_chart" or any(c.get("mix") for c in p["design"]["colors"]) else cols or None, False, bool(pic))
            cols = design["colors"] if any(c.get("mix") for c in design["colors"]) else cols
            built, fig = build_all(design, None, picp, nozzle, layer, dims), None
            text = _asked(p, wish or design["title"], words, dims)
        elif b["way"] == "figure":
            text = _asked(p, wish, words, [d for d in dims if d["of"] in printsize.OVERALL])
            fig = None
            # 5.71.0: drawn in every colour the filaments can make together; freely when the best of all owned ones are picked afterwards
            free = bool(p.get("owned")) and p.get("filaments_from") != "given" and not p.get("said_filaments")
            hues = [] if free else with_mixes(p, cols)
            for again in range(2 if p.get("review", True) and can_look() else 1):
                g2, pic2 = sculpt(client, jid, job, b["subject"], pic or draw, hues, again=again)
                S._update(jid, progress="making the model solid")
                f2 = Figure(g2, size or FIGURE_MM, p.get("size_of") or "auto")
                f2.thicken(max(1.2, 3 * nozzle), (printsize.fit(f2.size, dims) if overall else None) or 1.0)
                want2 = wanted_of(f2.surface)
                q2 = {**p}
                more2: list = []
                pal = pick(q2, cols, want2, more2) or [{"name": h, "hex": h} for h in printmodel.choose_palette(f2.surface, _most(p))]
                pal = with_mixes(q2, pal, want2)
                bare = P.normalise({"title": "figure", "colors": pal, "parts": [{"id": "figure", "shape": "model"}]}, None, True, False)
                ins = inspect(jid, bare, build_all(bare, f2, None, nozzle, layer), f2, work, f"{b['subject']} (the figure alone; a base and words come later)", shown, nozzle)
                bad = [q for q in (ins or {}).get("problems", []) if q["kind"] in R.SERIOUS]
                if fig is None or len(bad) < worst:
                    glb, plain, fig, worst, chosen = g2, pic2, f2, len(bad), (pal, q2, more2)
                if not bad:
                    break
                notes.append(("the first sculpture had faults (" if not again else "the second one had some too (") + "; ".join(R.in_words(bad))[:300] + ")"
                             + (", so it was sculpted once more" if not again else ", and the better one was taken"))
            notes += [x for x in fig.notes if x not in notes]
            cols = chosen[0]
            p.update(chosen[1])
            notes += chosen[2]
            base = b["base"]
            design = settle(P.normalise(base_design(fig, cols, words, base if base != "auto" or not words else "rect", (wish or words or job["name"])[:60]),
                                        None, True, False), p)
            built = build_all(design, fig, None, nozzle, layer)
            files = {"sculpt_glb": S._url(glb), "picture_png": S._url(plain)}
            if len(design["parts"]) > 1 and p.get("review", True):         # its base and lettering can still be put right
                design, built, more = look(jid, design, built, text, fig, None, nozzle, layer, design["colors"], work, shown=shown)
                notes += more
        else:
            fig = None
            text = _asked(p, wish, words, dims, read)
            if cols:
                cols = with_mixes(p, pick(p, cols, b["wanted"], notes))
            brief = text + "\n" + U.setup_text(p, cols, p.get("support"))
            if pic:
                brief += "\nThe picture is attached. You can use it as the shape \"picture\" (traced in the filament colors) or only as a guide."
            if draw:
                brief += "\nThe drawing with its sizes is attached: build what it shows, to its sizes."
            content = [*(mesh3d._img_part(Path(x), 1600) for x in shown), {"type": "text", "text": brief}] if shown else brief
            S._update(jid, progress="designing the parts")
            design, built, _ = make_design(jid, DESIGN_SYSTEM, content, cols, False, pic is not None,
                                           lambda d: build_all(d, None, picp, nozzle, layer, dims), _most(p))
            if p.get("review", True):
                design, built, more = look(jid, design, built, brief, None, picp, nozzle, layer, cols, work, dims, shown, _most(p))
                notes += more
        if p.get("infill") is None and any(q["shape"] == "relief" and q["mode"] == "lithophane" for q in design["parts"]):
            p["infill"] = 100                          # a hollow inside would show against the light
            notes.append("printed solid (100% infill), because light has to shine through evenly")
        if p["kind"] == "fit_test":
            notes.append("try the pin in each hole and enter the number of the first one it slides through freely in Settings, 3D printing, Room between fitting parts")
        if any(c.get("mix") for c in design["colors"]):
            design = settle(design, p)
            cols = cols and design["colors"]
            built = build_all(design, fig, picp, nozzle, float(p["layer"]), dims if not fig else None)
        design, built = _to_size(design, built, p, dims, fig, picp, notes)
        p["dims_used"] = dims if not fig else [d for d in dims if d["of"] in printsize.OVERALL]
        design, built = _lay(design, built, p, fig, picp, notes, hint=fig is None)
        design, built = inspected(jid, p, design, built, fig, picp if not fig else None, work, text, shown, cols, notes)
        _words_there(design, words, built)
        finish(jid, job, design, built, fig, work, notes, extra_files=files, wish=text, shown=shown)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _words_there(design: dict, words: str, built: dict) -> None:
    """The user's words are compared letter for letter with what the design writes: a model that misspells is named."""
    squash = lambda t: re.sub(r"\s+", "", t)                                                       # noqa: E731
    have = squash("".join(q["text"] for q in design["parts"] if q["shape"] == "text"))
    if words and squash(words) not in have and squash(words).upper() not in have.upper():
        built["warnings"].append(f"the words asked for ({words!r}) are not on it as given; it says {have!r}" if have else
                                 f"the words asked for ({words!r}) are not on it")


def _to_size(design: dict, built: dict, p: dict, dims: list, fig, picture, notes: list) -> tuple:
    """The print at its size: size_mm scales it as a whole; a sculpture is scaled to fit the sizes given and keeps its
    proportions. A design with sizes of its own is already right."""
    now = built["used_mm"]
    k = None
    if fig and any(d["of"] in printsize.OVERALL for d in dims):
        k = printsize.fit(now, dims)
        if sum(d["of"] in printsize.OVERALL for d in dims) > 1:
            notes.append("a sculpture keeps its proportions, so it was scaled to fit inside the sizes given")
        if any(d["of"] == "other" for d in dims):
            notes.append("sizes of single features cannot be set on a sculpture; only its overall size was used")
    elif p.get("size_mm"):
        k = p["size_mm"] / max({"width": now[0], "depth": now[1], "height": now[2]}.get(p.get("size_of") or "auto", max(now)), 0.1)
    if k is None or abs(k - 1) < 0.004:
        return design, built
    design = P.scaled(design, k)
    if fig:
        dims = [d for d in dims if d["of"] in printsize.OVERALL]
    return design, build_all(design, fig, picture, float(p["nozzle"]), float(p["layer"]), dims)


def _lay(design: dict, built: dict, p: dict, fig, picture, notes: list, hint: bool = True) -> tuple:
    """orient="best": the print laid on the side that needs the fewest supports. Else only said when that would save a lot."""
    want = p.get("orient") == "best"
    if not want and (not hint or design.get("turn") or not built["check"]["supports"]):
        return design, built
    again = lambda d: build_all(d, fig, picture, float(p["nozzle"]), float(p["layer"]), p.get("dims_used") or [])            # noqa: E731
    if design.get("turn"):
        design = {k: v for k, v in design.items() if k != "turn"}
        built = again(design)
    t = printsplit.best_turn(built["solids"])
    a, b = t["before"], t["after"]
    if not any(t["turn"]):
        if want:
            notes.append("no other side needs clearly fewer supports, so it stands as it was")
        return design, built
    if not want:
        if a["support_cm3"] - b["support_cm3"] > 3:
            notes.append(f"laid on another side it would need about {b['support_cm3']:g} instead of {a['support_cm3']:g} cm3 of supports: orient=\"best\" does that")
        return design, built
    design = {**design, "turn": t["turn"]}
    notes.append(f"laid on another side: the room under overhangs goes from {a['support_cm3']:g} to {b['support_cm3']:g} cm3")
    return design, again(design)


DIMS_SYSTEM = """List every size in the user's text. Answer with JSON only: {"dimensions": [{"name":"what it measures","value":number as written (fractions as
text, "3 1/2"),"unit":"mm"|"cm"|"in" or null,"of":"width"|"depth"|"height" ONLY for the overall size of the whole object, else "other",
"kind":"length"|"diameter"|"radius"|"angle"}]}"""


def painted_fig(client, jid: str, job: dict, fig: Figure, how: str, cols: list, work: Path, notes: list) -> tuple:
    """(the Figure in its new colours, the job's files for it)."""
    p = job["params"]
    glb, plain, hues, parts = paint_it(client, jid, job, fig, how, work, notes)
    out = Figure(glb, foot=False)
    out.painted = out.args["painted"] = hues
    out.args.update(parts)
    p["figure"] = out.args
    return out, {"sculpt_glb": S._url(glb), "picture_png": S._url(plain)}


def palette_of(fig: Figure) -> list:
    """The colours of a .3mf, its mixed ones included."""
    pal, mixes = fig.info["palette"], fig.info.get("mixes") or []
    n = len(pal) - len(mixes)
    return [{"name": h, "hex": h} for h in pal[:n]] + [{"name": f"{X.name_of(h)} {h}", "hex": h, "mix": t} for h, t in zip(pal[n:], mixes)]


def run_edit(client, jid: str) -> None:
    import mesh3d
    import studio
    job = _start(jid, "reading the print")
    p = job["params"] = json.loads(json.dumps(job["params"]))
    work = studio._work(jid)
    nozzle, layer = float(p["nozzle"]), float(p["layer"])
    pic = Path(p["inputs"]["image"]) if p["inputs"].get("image") else None
    draw = p["inputs"].get("drawing")
    shown = [str(x) for x in (pic, draw) if x]
    notes, files = [], {}
    try:
        old, model = p.get("old_design"), p["inputs"].get("model")
        cols, change, words = p["colors"], p.get("change") or "", p.get("words") or ""
        t = p.get("dimensions") or ""
        found = printsize.from_answer(_ask(jid, DIMS_SYSTEM, t, 1500, 0.0).get("dimensions"), t, p.get("units") or "mm") if t and S._llm_ready() else []
        dims, read = _dims(jid, p, notes, work, printsize.from_text(t, p.get("units") or "mm"), found)
        fig, own = None, False
        if model:
            S._update(jid, progress="making the model solid")
            fa = p.get("figure") or {}
            fig = Figure(Path(model), fa.get("mm"), fa.get("axis") or "auto", thick=fa.get("thick") or 0.0)
            fig.painted = fa.get("painted") or []
            if fig.painted:
                fig.args.update(painted=fig.painted, parts=fa.get("parts") or [])
            if fa.get("stains") and not cols:            # the same colours: what was covered stays covered
                fig.stains = fig.args["stains"] = fa["stains"]
            notes += fig.notes if not old else []
            if p.get("paint"):
                fig, files = painted_fig(client, jid, job, fig, p["paint"], cols, work, notes)
        if not old:
            pal = fig.info.get("palette")
            own = bool(pal) and not cols
            have = palette_of(fig) if pal else [{"name": h, "hex": h} for h in (printmodel.choose_palette(fig.surface, _most(p)) if fig.info["coloured"] else ["#C8CACC"])]
            if not pal and fig.info["coloured"]:         # 5.71.0: in the user's filaments and what they can be mixed to, not in four colours nobody owns
                want = fig.wanted()
                cols = with_mixes(p, pick(p, cols or p.get("rack_colors") or [], want, notes), want)
            old = P.normalise({"title": job["name"], "colors": cols or have, "parts": [{"id": "figure", "shape": "model", "color": 1}]}, None, True, False)
        elif cols:                                      # new filaments: number for number, a colour that is left out keeps its place
            rest = [{k: v for k, v in c.items() if k != "slot"} for c in X.real(old["colors"])[len(cols):]]
            old = {**old, "colors": X.refresh([*[*cols, *rest][:4], *[c for c in old["colors"] if c.get("mix")]])}
        if fig and (p.get("mix") == "on" or p.get("paint") or cols and p.get("mix") != "off") and p.get("old_design") and fig.info["coloured"] and not own \
                and not any(old["colors"][q["color"] - 1].get("mix") for q in old["parts"]):
            want = fig.wanted()
            old = {**old, "colors": with_mixes(p, pick(p, old["colors"], want, notes) if p.get("paint") else old["colors"], want)}
        elif p.get("mix") == "off" and any(c.get("mix") for c in old["colors"]):
            old = {**old, "colors": X.real(old["colors"]), "parts": [{**q, "color": q["color"] if not (m := old["colors"][q["color"] - 1].get("mix")) else m[0]} for q in old["parts"]]}
        sup = p.get("support")
        if sup and any(c.get("slot") == sup.get("slot") for c in old["colors"]):
            old = {**old, "colors": [{k: v for k, v in c.items() if k != "slot"} for c in old["colors"]]}      # everything is given a slot afresh
        if len(X.real(old["colors"])) > 4 - bool(sup):
            raise RuntimeError(f"the print has {len(X.real(old['colors']))} colours and one of the 4 filaments is the support: name the {4 - bool(sup)} colours to use (filaments)")
        old = {**old, "measures": []}
        if (change or p.get("words")) and not fig and p["filaments_from"] is None and not any(c.get("mix") for c in old["colors"]):          # what a change may use besides
            old["colors"] = with_mixes(p, old["colors"])
        if any(c.get("mix") for c in old["colors"]):
            cols = old["colors"]                         # the list is settled: the model copies numbers, not colours
        design = json.loads(json.dumps(old))
        only_fig = all(q["shape"] == "model" for q in old["parts"])
        sizes = [] if only_fig else dims
        wish = "; ".join(x for x in (change, f"put these words on it, spelled exactly so: {words}" if words else "") if x)
        if not wish and sizes and S._llm_ready():
            wish = "make it match the sizes given" + (" and the drawing" if draw else "")
        trial = lambda d: build_all(d, fig, pic, nozzle, float(p["layer"]), sizes)                 # noqa: E731
        raw, asked = {}, _asked(p, wish, "", sizes, read)
        if wish:
            S._update(jid, progress="working out the change")
            text = f"The present design:\n{json.dumps(old)}\n"
            if fig:
                text += f"The given 3D model at scale 1 is {fig.size[0]:g} x {fig.size[1]:g} x {fig.size[2]:g} mm (width, depth, height) and stands on z=0.\n"
            text += f"The change the user wants: {asked}\n{U.setup_text(p, old['colors'], sup)}"
            if draw:
                text += "\nThe user's drawing with its sizes is attached."
            content = [*(mesh3d._img_part(Path(x), 1600) for x in shown), {"type": "text", "text": text}] if draw else text
            design, built, raw = make_design(jid, EDIT_SYSTEM, content, cols and design["colors"], fig is not None, pic is not None, trial, 4 - bool(sup))
            own = own and [c["hex"] for c in design["colors"]] == [c["hex"] for c in old["colors"]]
            how = str(raw.get("paint") or "").strip()[:600] if isinstance(raw, dict) else ""
            if how and fig and not p.get("paint"):       # "colour it like a soldier": said as a change
                fig, files = painted_fig(client, jid, job, fig, how, cols, work, notes)
                want = fig.wanted()
                design = {**design, "colors": with_mixes(p, pick(p, X.real(cols) or p.get("rack_colors") or [], want, notes) or design["colors"], want)}
                design["parts"] = [{**q, "color": min(q["color"], len(X.real(design["colors"])))} for q in design["parts"]]
                design, own, cols = P.normalise(design, None, True, pic is not None), False, design["colors"]
            design = settle(design, p)
            layer = float(p["layer"])
            built = trial(design)
        else:
            design = settle(P.normalise(design, None, fig is not None, pic is not None), p)
            layer = float(p["layer"])
            built = trial(design)
        again = str(raw.get("reshape") or "").strip() if isinstance(raw, dict) else ""
        if again and fig:
            import mesh_tools
            pic2 = p["inputs"].get("source_picture")
            if not pic2:
                shot = mesh_tools.render(mesh_tools._as_glb(Path(model), work), work / "front", 1, 1024, "#d0d3d6")[0]
                pic2 = str(work / "front.png")
                shutil.copyfile(shot, pic2)
            before = fig.size
            glb, plain = sculpt(client, jid, job, "", pic2, design["colors"], change=again)
            fig, own = Figure(glb, before[2], "height", thick=max(1.2, 3 * nozzle)), False
            files = {"sculpt_glb": S._url(glb), "picture_png": S._url(plain)}
            built = trial(design)
            notes.append(f"the figure itself was sculpted again after a changed picture ({again[:160]}); parts you did not mention can differ a little")
        elif wish and p.get("review", True):
            design, built, more = look(jid, design, built, asked, fig, pic, nozzle, layer, cols and design["colors"], work, sizes, shown, 4 - bool(sup))
            notes += more
        design, built = _to_size(design, built, p, dims, fig, pic, notes)
        p["dims_used"] = sizes
        design, built = _lay(design, built, p, fig, pic, notes, hint=False)
        design, built = inspected(jid, p, design, built, fig, pic, work, asked if wish else design["title"], shown, cols and design["colors"], notes, own)
        _words_there(design, words, built)
        if fig and not files and p["inputs"].get("source_url"):
            files = {"sculpt_glb": p["inputs"]["source_url"]}
            if p["inputs"].get("source_picture"):
                files["picture_png"] = S._url(Path(p["inputs"]["source_picture"]))
        finish(jid, job, design, built, fig, work, notes, own_colours=own, extra_files=files, wish=asked if wish else design["title"], shown=shown)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_check(client, jid: str) -> None:
    import studio
    job = _start(jid, "making the model solid")
    p = job["params"] = json.loads(json.dumps(job["params"]))
    work = studio._work(jid)
    try:
        fig = Figure(Path(p["inputs"]["model"]), p.get("size_mm"), p.get("size_of") or "auto", foot=False)
        z0 = fig.solid.bounding_box()[2]
        fig.surface.points = fig.surface.points - np.array([0, 0, z0])
        fig.solid = fig.solid.translate((0, 0, -z0))
        pal = fig.info.get("palette")
        cols = p["colors"] or (palette_of(fig) if pal else [{"name": h, "hex": h} for h in (printmodel.choose_palette(fig.surface, _most(p)) if fig.info["coloured"] else ["#C8CACC"])])
        if p["colors"] and fig.info["coloured"]:
            cols = with_mixes(p, cols, fig.wanted())
        if len(X.real(cols)) > 4 - bool(p.get("support")):
            raise RuntimeError("the file uses 4 filaments, so there is none left for the support; name the colours to use (filaments)")
        design = settle(P.normalise({"title": job["name"], "colors": cols, "parts": [{"id": "figure", "shape": "model", "color": 1}]}, None, True, False), p)
        notes = list(fig.notes)
        design, built = _to_size(design, build_all(design, fig, None, float(p["nozzle"]), float(p["layer"])), p, p.get("dims") or [], fig, None, notes)
        design, built = _lay(design, built, p, fig, None, notes)
        holes = R.find_holes(fig.solid)[0]
        wide = [q for q in holes if q["width"] >= 1.0]
        if wide:
            built["warnings"].append(f"{len(wide)} narrow hole{'s go' if len(wide) != 1 else ' goes'} right through it, the first at x {wide[0]['at'][0]:g}, y {wide[0]['at'][1]:g}, "
                                     f"z {wide[0]['at'][2]:g} mm ({wide[0]['width']:g} mm wide)")
        design, built = inspected(jid, p, design, built, fig, None, work, f"{job['name']}: the file as it is", None, cols, notes, bool(pal) and not p["colors"])
        if any(f["level"] == "fail" for f in built["check"]["findings"]):
            notes.append("nothing was changed; edit_3d_print with this job's id repairs what is listed")
        finish(jid, job, design, built, fig, work, notes, own_colours=bool(pal) and not p["colors"], wish=f"a check of {job['name']}: will it print well?")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ================================================================== tools
COMMON = """filaments: the spools in the printer, in the order they are loaded, up to 4. Colours as names or hex values, with the plastic when it is not PLA:
    ["white", "matte black", "red PETG", "#1F4FC4"]. One of them can be the support: "dissolvable support" (PVA), "BVOH", "support for PLA" (snaps off)
    or "white PETG for supports" (under PLA). "3 colours and dissolvable support" is ["red", "white", "black", "dissolvable support"]. Left out: what the
    request says, else the remembered ones (set_3d_print_filaments), else colours that suit the object. For this print only: what the user says is LOADED in the
    printer goes to set_3d_print_filaments, once, and is left out here from then on.
mix: colours made from the loaded filaments by thin layers in turns (yellow and black give olive green, red and yellow orange, black and white grey): "auto" (default: where the
    object needs a colour no filament has), "on", or "off" (only plain filaments; quicker). They show on upright sides. When the user's whole collection is remembered
    (set_3d_print_filaments with owned=true) and no filaments are named, the four that suit the object best are picked from it and the notes say what to load.
width, depth, height: the overall size, as 90, "90 mm", "9 cm" or "3 1/2 in". dimensions: any other sizes in words ("hole 5 mm, 12 mm from the left edge,
    wall 3 mm"). drawing: a picture of a technical drawing or a sketch with sizes written on it; every size is read twice and measured on the result.
units: what a bare number means: "mm" (default), "cm" or "in". size_mm with size_of ("height", "width", "depth", "auto" = longest side) scales the whole thing.
supports: "auto" (default: where it hangs over, checked in the sliced file and made again when something is left without), "none", "everywhere" or
    "plate_only". support_style: "auto", "tree" (little to remove) or "normal" (steadier). support_use, with a support filament: "auto", "all" (the whole
    support, so all of it dissolves) or "interface" (only where it touches: quicker, less of it). support_angle: overhangs flatter than this get one (40).
material: the plastic when a filament names none: PLA (default), PLA Matte, PLA Silk, PETG, PETG HF, TPU, ABS or ASA.
nozzle: 0.4 (default), 0.2 (finer lettering, slower), 0.6 or 0.8. quality: "draft", "standard" or "fine" (layer height); layer_mm sets it exactly.
strength: "light", "normal", "strong" or "solid"; infill (percent), walls (lines) and infill_pattern set it exactly. brim: "auto", "on" or "off".
ironing: smooth top faces. fuzzy_skin: a rough, matte outside that hides layers. copies: how many on one plate (they share the prime tower).
split: "auto" (default): what is larger than 270 mm is cut into pieces with pin holes, a file for each and one for the pins, up to 800 mm; "off": refused.
orient: "keep" (default) or "best": lay it on the side that needs the fewest supports (for files that come lying wrongly; a figure's face prints best upright).
compare: also slice the print in 1, 2, 3 and 4 plain colors and give time, grams of every filament and waste for each, with a .3mf and a picture of each (default
    true; a few minutes more for a figure). false when the user has decided.
review: the complete check before the print is handed over (default true): the vision model inspects it from 16 sides and close up for holes, broken, missing or
    floating parts, wrong colours and words; faults are repaired and looked at again. The first note then says READY TO PRINT, NOT READY TO PRINT with
    the reasons, or NOT FULLY CHECKED (no slicer or no vision model).
"""
RESULT = """The job returns: print_3mf (open it in Snapmaker Orca: every part, colour and support is on its filament), glb (the colours to look at), stl, pictures
of all its sides, supports_png (where the supports are), sizes_png (a drawing with the measured sizes), and notes with size, print time, filament used, the vision
model's verdict and anything that may go wrong. Nothing is sent to the printer."""
DOC_CREATE = """Make something to print on a 3D printer in up to 4 colours (made for the Snapmaker U1), from words, a reference picture, a drawing with sizes or all of them.
prompt: what to make, in the user's own words, with everything they said about sizes, filaments and use. words: text that must be on it, spelled exactly.
image: a reference picture, a logo or a photo of an object.
kind: "auto" (default), "shape" (exact parts and lettering: signs, tags, stands, holders, brackets, boxes, logos; under a few minutes) or "figure" (a
    sculpted character, animal or object; drawn, then built like generate_3d_model: about 20-60 minutes) or "fit_test" (a small plate with five holes and a pin,
    to find out how much room parts need on this printer; the answer goes into Settings, 3D printing) or "color_chart" (a small numbered plate with a block for
    each filament and each colour they can be mixed to: how they really look).
Ready-made parts it can use by name: QR codes (a web address or Wi-Fi; read back as a check), a photo as a relief or a lithophane (image), screw threads for jars and
    caps, gears, Gridfinity bins and plates, screw holes, heat-set inserts and nuts.
base: for a figure: "auto", "none", "round" or "rect" (words always get a rect base with the letters on its front).
simplify: redraw a reference picture as a plain-coloured toy first (default true; false uses the picture as it is).
design: optional, a design as an earlier job returned it (print3d.design), built as given without the language model.
""" + COMMON + RESULT + """
Before the first print call get_3d_print_guide: what to ask the user and what makes a print work. To change it afterwards use edit_3d_print with the job_id.
For a game model use generate_3d_model instead."""
DOC_EDIT = """Change something printable: an earlier create_3d_print job (pass its job_id as model) or any 3D file (.3mf, .stl, .glb, .obj).
model: the job_id or file. change: what to change, in plain words ("add a key ring hole", "cut it flat at the back", "make the base round", "write
    MILO on the front", "give the fox a hat"). words: text to add, spelled exactly.
paint: colours for a model that has none, or new ones, in words by part: "woodland camouflage uniform, gun metal rifle, tan boots, light skin". The model is coloured
    on pictures of its six sides and its form stays as it is; then the best filaments and mixes are chosen. 5-10 minutes.
filaments alone recolours it; a size alone resizes it; supports, quality, strength or copies alone set it up afresh. What you leave out ("keep") stays
    as the earlier job had it. image: optional, a logo or picture to put on it.
Exact things (holes, bases, lettering, cuts, size, colours) are done on the solid model. A change to a figure's own form (pose, clothes, face) is
    drawn and sculpted again, which takes 20-60 minutes and can alter other details a little.
""" + COMMON + RESULT
DOC_CHECK = """Whether a 3D file will print on the Snapmaker U1: size, a closed surface, pieces that hang in the air, thin walls, overhangs, how it stands, a test
slice with print time, filament and supports, and a look at it by the vision model. The shape is not changed. model: a job_id or a .3mf, .stl, .glb or .obj file.
""" + COMMON + RESULT
GUIDE = """How to get a good 3D print out of create_3d_print, edit_3d_print and check_3d_print (Snapmaker U1, 270 x 270 x 270 mm, 4 filaments).

ASK THE USER, when they have not said (one short question, not a list; else go on with the defaults):
- which filaments are loaded, colours AND kinds, but only when none are remembered (see RIGHT NOW). One can be a support: dissolvable (PVA or BVOH) or
  snap-off. As soon as they say what is loaded ("I have red, white, black and yellow"), call set_3d_print_filaments: it is remembered for every later
  print and chat. "I swapped the yellow for blue" is slot=4, filaments=["blue"]. Never ask for them again.
- "These are all the filaments I have: ..." is their collection: set_3d_print_filaments with owned=true. Which colours four of them can make, and which four suit an
  object: suggest_3d_print_colors.
- how large it should be, and which sizes have to be exact (it must fit something, hold something, take a screw).
- what it is for: something to look at, or something that carries weight.
PASS ON everything they said: the prompt in their own words, words for lettering, filaments as a list, width / depth / height, dimensions for the other
sizes, drawing for a picture with sizes on it, image for a picture of how it should look.

WHAT WORKS
- Exact things (signs, tags, holders, boxes, brackets) are built from parts: sizes come out within 0.2 mm in the file. A real print adds about 0.1-0.2 mm.
- Characters and organic things are sculpted from a picture. They keep their proportions: give ONE size (usually height).
- Words: real font letters. Capitals 6 mm or higher with a 0.4 mm nozzle, in a colour that stands out. Short words. On a figure they go on its base.
- Walls 1.6 mm or more, 3 mm where it carries weight. Parts that fit into each other: 0.3 mm of room on each side.
- A flat, wide foot. Lay flat things flat.
- QR codes at 25 mm or more, dark on light. Photos as a relief, or as a lithophane in white that is lit from behind. Threads for jars and caps. Gears.
  Gridfinity bins and plates. Say so in the prompt; a photo goes in image.
- Larger than 270 mm: it is cut into pieces with pins, one file for each. Say how large it may be.
- When parts have to fit each other for the first time: kind="fit_test" is a small piece (under an hour) that shows how much room this printer needs.
- Few colours at few heights: each layer with several colours costs changes and prime tower.

TIME AND FILAMENT
- More colours take longer and waste more, and mixed colours most of all: a figure can take twice as long or more. Say so when the user asks for many or mixed colours.
- Every sliced print comes with the measured comparison (notes and print3d.options): one line for each number of colours with the time, the grams of every filament and the
  waste. Show the user all of it as a small table and ask which they want; each option has its own .3mf and picture in the files. Never guess such numbers.

COLOURS
- Four filaments make more than four colours: thin layers of two or three take turns and the eye blends them (Snapmaker calls it Full Spectrum). White, black, yellow and red
  also give orange, olive green, browns, greys, pinks. Blue, purple and a bright green need a blue or cyan spool.
- They show on upright sides 3 mm or higher, not on flat tops, and take 0.1 mm layers, so the print takes longer: mix="off" goes without.
- The colours in the pictures are a forecast. kind="color_chart" prints them small with the user's own spools; do that before a long print.
- A model without colours: edit_3d_print with paint="which part has which colour".

SUPPORTS
- They are placed by themselves and checked in the sliced file. Overhangs up to 45 degrees need none.
- Dissolvable support (PVA with PLA, PETG or TPU; BVOH with PLA or PETG): leaves clean undersides and can be used inside hollows; soak in water. It must be dry.
  It takes one of the 4 places, so 3 colours are left. Not for ABS or ASA.
- Without one: PETG under PLA (or PLA under PETG) comes off cleanly; the model's own plastic leaves marks.

SETTINGS BY PURPOSE
- to look at: quality="fine", PLA Matte. To use: strength="strong", PETG. Outdoors or in a hot car: ASA or PETG, never PLA. Bends: TPU.
- a quick try: quality="draft". Tiny lettering: nozzle=0.2. Several: copies=n shares the prime tower.

AFTER THE JOB: the first note is the verdict. Pass it on word for word; with NOT READY TO PRINT name the reasons and offer to repair them before anything is printed.
Tell the user the size, the table of time and grams by number of colours, filaments to load by number and any warning, show the picture from ten sides, and offer edit_3d_print for changes. They open
the .3mf in Snapmaker Orca, look at the preview and start the print themselves. Never promise that a print will succeed: say what was checked."""


def loaded_text() -> str:
    cols, sup = U.filaments(PRINT_FILAMENTS)
    return ", ".join(f"{q['slot']} {q['name']} {q.get('material') or PRINT_MATERIAL}" + (" (support)" if q["use"] == "support" else "")
                     for q in sorted([*cols, *([sup] if sup else [])], key=lambda q: q["slot"]))


def collection() -> list:
    """Every colour spool the user has, those in the printer included; [] when only the loaded ones are known."""
    if not PRINT_OWNED:
        return []
    got = U.many(PRINT_OWNED)
    have = {(q["hex"], q.get("material") or PRINT_MATERIAL) for q in got}
    return got + [q for q in U.filaments(PRINT_FILAMENTS)[0] if (q["hex"], q.get("material") or PRINT_MATERIAL) not in have]


def remember_owned(filaments) -> str:
    """5.71.0: the user's whole collection; the best four of it are picked for each print."""
    import livesettings
    got = U.many(filaments)
    livesettings.change({"PRINT_OWNED": ", ".join(U.spool_text(q) for q in got)})
    if not got:
        return "The collection is forgotten. Prints use what is loaded."
    return f"Remembered: {len(got)} filaments ({', '.join(q['name'] for q in got)}). From now on each print picks the four of them that suit it best and says what to load.\n\n" + suggest()


def suggest(filaments=None, wanted: Optional[list] = None, model: Optional[str] = None) -> str:
    """Which four to load and what they can make, in words."""
    pool = U.many(filaments) if filaments else collection() or U.filaments(PRINT_FILAMENTS)[0]
    if not pool:
        raise ValueError("no filaments are known: name them (filaments), or remember them first with set_3d_print_filaments")
    try:
        rack = U.filaments(PRINT_FILAMENTS)[0]
    except ValueError:
        rack = []
    want = []
    for w in wanted or []:
        c = U.colour("#" + X.NAMES[str(w).strip().lower()] if str(w).strip().lower() in X.NAMES else w)
        want.append((c["hex"], 1.0, str(w)))
    if model:
        s, info = printmodel.load(Path(model))
        if not info["coloured"]:
            if not want:
                raise ValueError("this model has no colours: say which it should have (wanted), or colour it with edit_3d_print and paint=\"which part has which colour\"")
        else:
            s.sample()
            want += [(h, w, X.name_of(h)) for h, w in wanted_of(s)]
    said = bool(want)
    want = want or [("#" + X.NAMES[n], 1.0, n) for n in X.COMMON]
    if len(pool) > 4:
        got = X.best(pool, [(h, w) for h, w, _ in want], 4, rack, PRINT_MATERIAL)
        four = got["filaments"]
    else:
        four = pool
    names = ", ".join(q["name"] for q in four)
    out = [f"{'Best four for these colours' if said else 'The four that make the most colours'} out of {len(pool)}: {names}." if len(pool) > 4 else f"With {names}:"]
    if len(pool) > 4 and rack:
        cols, _, load = U.onto(rack, [{k: v for k, v in q.items() if k != "slot"} for q in four])
        out.append("Slots: " + ", ".join(f"{q['slot']} {q['name']}" for q in sorted(cols, key=lambda q: q["slot"])) + (". Swap: " + "; ".join(load) if load else ". That is what is loaded now."))
        four = cols
    if not X.fits(four, PRINT_MATERIAL):
        return "\n".join(out + ["They are not of one kind of plastic, so they cannot be mixed."])
    mixes = X.offer(four)
    out.append("They can be mixed to: " + "; ".join(f"{e['name']} {e['hex'] if e['hex'] not in e['name'] else ''}".strip() + f" ({X.in_words(e, four)})" for e in mixes) + ".")
    if said:
        every = [(c["hex"], c["name"]) for c in four] + [(e["hex"], f"{e['name']} ({X.in_words(e, four)})") for e in [X.entry(four, [i + 1 for i in t]) for t, _ in X.recipes(len(four))]]
        labs = X._labs([h for h, _ in every])
        rows = []
        for h, _, n in want:
            d = np.linalg.norm(labs - X._labs([h])[0], axis=1)
            i = int(d.argmin())
            rows.append(f"{n} {h}: {every[i][1]} {every[i][0]}, " + ("close" if d[i] < 12 else "similar" if d[i] < 25 else "NOT close: no filament for it"))
        out.append("For each colour the nearest: " + "; ".join(rows) + ".")
    out.append("The colours are a forecast from Snapmaker's printed samples. create_3d_print with kind=\"color_chart\" prints a small chart of them with these spools.")
    return "\n".join(out)


def remember(filaments, slot: Optional[int] = None) -> str:
    """5.70.1: what the user told a chat about the spools in the printer, kept in the same setting as the Settings page's."""
    import livesettings
    if slot is not None:
        slot = int(S._check_range("slot", slot, 1, 4))
        if not filaments:
            raise ValueError("filaments: name the spool that is in that slot now")
        filaments = U.swap(PRINT_FILAMENTS, slot, filaments)
    cols, sup = U.filaments(filaments)
    rows = sorted([*cols, *([sup] if sup else [])], key=lambda q: q["slot"])
    if [q["slot"] for q in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("filaments: name every loaded spool in order, without an empty place between them")
    said = [t for lvl, t in U.problems(cols, sup, PRINT_MATERIAL, 0.4)] if rows else []
    livesettings.change({"PRINT_FILAMENTS": ", ".join(U.spool_text(q) for q in rows)})
    if not rows:
        return "No filaments are remembered now. Prints get colours that suit the object until the user says what is loaded."
    return "\n".join([f"Remembered for every print from now on, until the user names others: {loaded_text()}.",
                      "Leave filaments out of create_3d_print, edit_3d_print and check_3d_print. Tell the user the list with its slot numbers, so they can "
                      "see that the spools sit in that order.", *(f"Note: {t}" for t in said)])


def guide_text() -> str:
    rows = [GUIDE, "", "RIGHT NOW"]
    try:
        cols, sup = U.filaments(PRINT_FILAMENTS)
        rows.append("- filaments loaded in the printer, remembered: " + ", ".join(f"{q['slot']} {q['name']} {q.get('material') or PRINT_MATERIAL}" + (" (support)" if q["use"] == "support" else "")
                                                                 for q in U.loaded(cols, sup, PRINT_MATERIAL)) if cols or sup else
                    "- no filaments are remembered: ask which are loaded and call set_3d_print_filaments")
        if own := collection():
            rows.append(f"- the user owns {len(own)} filaments: {', '.join(q['name'] for q in own)}. Each print picks the best four when none are named")
    except ValueError as exc:
        rows.append(f"- the remembered filaments cannot be read: {exc}")
    rows.append("- " + status_line())
    rows.append("- the vision model " + ("looks at every print" if can_look() else "is not set, so nobody looks at the prints before they are handed over"))
    return "\n".join(rows)


# the arguments' types: at module level, because the tool server looks them up there
Size = Union[float, str, None]
Of = Literal["auto", "height", "width", "depth"]
Unit, Fill = Optional[Literal["mm", "cm", "in"]], Optional[Literal["grid", "gyroid", "cubic", "honeycomb", "lightning"]]
Sup, Style, Use = Literal["auto", "none", "everywhere", "plate_only"], Literal["auto", "tree", "normal"], Literal["auto", "all", "interface"]
Noz, Qual = Literal[0.2, 0.4, 0.6, 0.8], Literal["draft", "standard", "fine"]
Strong, Brim = Literal["light", "normal", "strong", "solid"], Literal["auto", "on", "off"]
# a change says "keep" for what stays as the earlier job had it
KSup, KStyle, KUse = Literal["keep", "auto", "none", "everywhere", "plate_only"], Literal["keep", "auto", "tree", "normal"], Literal["keep", "auto", "all", "interface"]
Split, KSplit, Lie = Literal["auto", "off"], Literal["keep", "auto", "off"], Literal["keep", "best"]
Mix, KMix = Literal["auto", "on", "off"], Literal["keep", "auto", "on", "off"]
KQual, KStrong, KBrim = Literal["keep", "draft", "standard", "fine"], Literal["keep", "light", "normal", "strong", "solid"], Literal["keep", "auto", "on", "off"]
DEFAULTS = {"supports": "auto", "support_style": "auto", "support_use": "auto", "support_angle": None, "brim": "auto", "ironing": False, "fuzzy_skin": False,
            "copies": 1, "split": "auto", "mix": "auto", "infill": None, "walls": None, "pattern": None, "nozzle": 0.4, "layer": None, "compare": True}


def register(server) -> None:
    global S
    S = server
    S.MEDIA_EXT["print"] = {".3mf", ".stl", ".glb", ".obj"}          # a kind of its own: the game tools cannot read a .3mf
    S.LOCAL_RUNNERS.update({"print3d": run_create, "print3d_light": run_create, "print3d_edit": run_edit, "print3d_edit_light": run_edit,
                            "print3d_check": run_check})
    S.LIGHT_WORKFLOWS.update({"print3d_light", "print3d_edit_light", "print3d_check"})
    S.RUN_TIMEOUTS.update({"print3d": 3 * 3600, "print3d_edit": 3 * 3600})
    S.MODEL_LICENSES.update({"Snapmaker Orca": "AGPL-3.0 (used as a tool; outputs are yours)", "manifold3d": "Apache-2.0"})
    S.HEALTH_EXTRA.append(health)

    def common(a: dict, before: Optional[dict] = None, loaded: bool = True) -> dict:
        """The set-up all three tools share, checked. before: the earlier job's, for what is left out."""
        old = before or {}
        q = {k: a[k] if a.get(k) is not None else old.get(k, v) for k, v in DEFAULTS.items() if k not in ("split", "layer", "pattern", "infill", "walls")}
        noz = q["nozzle"] = float(q["nozzle"])
        if noz not in printcheck.PRINTERS[PRINTER]["nozzles"]:
            raise ValueError("nozzle must be 0.2, 0.4, 0.6 or 0.8")
        if a.get("layer_mm"):
            q["layer"] = round(S._check_range("layer_mm", a["layer_mm"], 0.2 * noz, 0.7 * noz), 2)
        elif a.get("quality") or not old.get("layer") or old.get("nozzle") != noz:
            q["layer"] = round(noz * U.QUALITY[a.get("quality") or "standard"], 2)
        else:
            q["layer"] = old["layer"]
        q["layer_given"] = bool(a.get("layer_mm"))
        q["quality"] = a.get("quality") or old.get("quality")
        if old and not a.get("quality") and not a.get("layer_mm"):              # an earlier job's thin layers stay
            q["layer_given"] = bool(old.get("layer_given"))
        st = U.STRENGTH[a["strength"]] if a.get("strength") else {k: old.get(k) for k in ("infill", "walls", "pattern")}
        q["infill"] = int(S._check_range("infill", a["infill"], 0, 100)) if a.get("infill") is not None else st.get("infill")
        q["walls"] = int(S._check_range("walls", a["walls"], 1, 10)) if a.get("walls") is not None else st.get("walls")
        q["pattern"] = a.get("infill_pattern") or st.get("pattern")
        q["strength"] = a.get("strength") or old.get("strength")
        if q["support_angle"] is not None:
            q["support_angle"] = int(S._check_range("support_angle", q["support_angle"], 5, 80))
        q["copies"] = int(S._check_range("copies", q["copies"], 1, 50))
        q["material"] = U.material(a.get("material") or old.get("material"), PRINT_MATERIAL)
        cols, sup = U.filaments(a.get("filaments"))
        if sup and not cols:                             # "dissolvable support" alone: it goes behind the colours
            sup.pop("slot", None)
        try:
            c2, s2 = U.filaments(PRINT_FILAMENTS)
        except ValueError:                               # an old setting that cannot be read: said where it is used
            c2, s2 = [], None
        q["rack"] = sorted([*c2, *([s2] if s2 else [])], key=lambda x: x["slot"])
        q["filaments_from"] = "given" if cols else None
        q["rack_colors"] = [dict(x) for x in c2]
        try:
            q["owned"] = [] if cols else [x for x in collection() if U.family(x.get("material") or PRINT_MATERIAL) == U.family(q["material"])]
        except ValueError:
            q["owned"] = []
        if cols and not any(isinstance(x, dict) and x.get("slot") for x in a.get("filaments") or []):
            cols, sup, q["to_load"] = U.onto(q["rack"], [{k: v for k, v in c.items() if k != "slot"} for c in cols], sup)
        if not cols and loaded:
            c2, s2 = U.filaments(PRINT_FILAMENTS)
            if sup and len(c2) > 3:
                sup["slot"], c2 = 4, c2[:3]
            cols, sup = c2, sup or s2
            q["filaments_from"] = "settings" if cols else None
        elif not (cols or sup):
            sup = old.get("support")
        elif not sup and before:                         # new colours keep the earlier support filament when there is room
            sup = old.get("support") if len(cols) < 4 else None
            if sup and any(c["slot"] == sup.get("slot") for c in cols):
                sup = {k: v for k, v in sup.items() if k != "slot"}
        q.update(colors=cols, support=sup, auto_colors=not cols)
        for lvl, t in U.problems(cols, sup, q["material"], noz):
            if lvl == "fail":
                raise ValueError(f"filaments: {t}")
        units = a.get("units") or "mm"
        q["units"] = a.get("units")
        dims = [printsize.dim(f"overall {of}", mm, of) for of in printsize.OVERALL if (mm := printsize.length(a.get(of), of, units))]
        q["split"] = a.get("split") or old.get("split") or "auto"
        q["orient"] = a.get("orient") or "keep"
        most = MOST_MM if q["split"] == "auto" else 270
        for d in dims:
            if not 2 <= d["mm"] <= most:
                raise ValueError(f"{d['of']}: {d['mm']:g} mm; the printer makes 2 to 270 mm" + (f", in pieces up to {MOST_MM:g} mm" if most > 270 else " and split is off"))
        q["dims"] = printsize.merge(dims)
        q["dimensions"] = S._check_text("dimensions", a.get("dimensions") or "", 1500, required=False) or ""
        q["size_mm"] = S._check_range("size_mm", a["size_mm"], 5, most) if a.get("size_mm") else None
        q["size_of"] = a.get("size_of") or "auto"
        q["review"] = bool(a.get("review", True))
        return q

    def _words(w) -> str:
        t = S._check_text("words", (w or "").replace("\\n", "\n"), 120, required=False) or ""
        bad = "".join(dict.fromkeys(ch for ch in t if not ch.isspace() and P._font("bold")[1].get(ord(ch)) is None))
        if bad:
            raise ValueError(f"words: the lettering fonts have no {' '.join(bad)}; leave it out or use letters")
        return t.strip()

    def _picture(image, what: str = "image") -> str:
        path = S._media(image, "image", what)
        import bodymotion
        why = bodymotion.likeness_check(path)              # blocks when it cannot look, like every tool that takes a picture of someone
        if why:
            raise ValueError(f"Not made: {why}. Nothing was queued.")
        return path

    def _pictures(image, drawing) -> dict:
        if drawing and not can_look():
            raise ValueError("reading a drawing needs a model that sees pictures (Settings, Language model); or give the sizes in words: width, depth, height, dimensions")
        return {**({"image": _picture(image)} if image else {}), **({"drawing": _picture(drawing, "drawing")} if drawing else {})}

    @S.mcp.tool(description=DOC_CREATE + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE + "\n\n" + S.REMOTE_NOTE)
    def create_3d_print(library: str, prompt: Optional[str] = None, words: Optional[str] = None, image: Optional[str] = None, drawing: Optional[str] = None,
                        filaments: Optional[list[str]] = None, width: Size = None, depth: Size = None, height: Size = None,
                        dimensions: Optional[str] = None, units: Unit = None, size_mm: Optional[float] = None, size_of: Of = "auto",
                        kind: Literal["auto", "shape", "figure", "fit_test", "color_chart"] = "auto", mix: Mix = "auto", base: Literal["auto", "none", "round", "rect"] = "auto",
                        supports: Sup = "auto", support_style: Style = "auto", support_use: Use = "auto", support_angle: Optional[int] = None,
                        material: Optional[str] = None, nozzle: Noz = 0.4, quality: Qual = "standard", layer_mm: Optional[float] = None,
                        strength: Strong = "normal", infill: Optional[int] = None, walls: Optional[int] = None, infill_pattern: Fill = None,
                        brim: Brim = "auto", ironing: bool = False, fuzzy_skin: bool = False, copies: int = 1, split: Split = "auto", orient: Lie = "keep", simplify: bool = True,
                        review: bool = True, compare: bool = True, design: Optional[dict] = None, seed: Optional[int] = None, name: Optional[str] = None) -> str:
        a = {k: v for k, v in locals().items() if not callable(v) and v != "keep"}
        lib = S._check_library(library)
        prompt = S._check_text("prompt", prompt or "", 3000, required=False) or ""
        q = common(a)
        text = _words(words)
        if kind == "fit_test":                           # always the same piece: only the filaments are the user's
            design, prompt, text = printparts.fit_test(), "", ""
            q.update(dims=[], dimensions="", size_mm=None, review=False)
            if q["colors"]:
                q["colors"] = q["colors"][:1]
        if kind == "color_chart":
            if not X.fits(q["colors"], q["material"]):
                raise ValueError("a color chart needs two or more colours of one kind of plastic: name them (filaments), or remember what is loaded (set_3d_print_filaments)")
            design, prompt, text = X.chart(q["colors"]), "", ""
            q.update(dims=[], dimensions="", size_mm=None, review=False, owned=[])
        if not (prompt or image or design or text or drawing):
            raise ValueError("say what to print (prompt), or give a picture (image) or a drawing with sizes (drawing)")
        inputs = _pictures(image, drawing)
        if design is not None:
            design = P.normalise(design, None if kind == "color_chart" else q["colors"] or None, False, bool(image))
        elif not S._llm_ready() and kind != "figure":
            raise ValueError("designing a print needs the prompt LLM (Settings, Language model). A figure works without it: kind=\"figure\".")
        elif kind == "figure" and not (prompt or image or drawing):
            raise ValueError("a figure needs a prompt or a picture")
        light = design is not None or kind == "shape"
        return S.submit(tool="create_3d_print", workflow="print3d_light" if light else "print3d", kind="print3d", library=lib,
                        name=S.slug(name or text or prompt or "print", "print")[:48],
                        params={"prompt": prompt, "words": text, "inputs": inputs, "kind": kind, "base": base, "simplify": bool(simplify),
                                "design": design, "seed": S._seed(seed), **q},
                        model_label="manifold3d + Snapmaker Orca" if light else "FLUX 3 Klein + generate_3d_model + manifold3d + Snapmaker Orca",
                        eta="2-10 minutes" if light else "2-10 minutes for exact shapes, 20-60 minutes for a figure")

    @S.mcp.tool(description=DOC_EDIT + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE + "\n\n" + S.REMOTE_NOTE)
    def edit_3d_print(model: str, library: str, change: Optional[str] = None, words: Optional[str] = None, filaments: Optional[list[str]] = None, mix: KMix = "keep",
                      paint: Optional[str] = None, width: Size = None, depth: Size = None, height: Size = None, dimensions: Optional[str] = None, drawing: Optional[str] = None,
                      units: Unit = None, size_mm: Optional[float] = None, size_of: Of = "auto", image: Optional[str] = None, supports: KSup = "keep",
                      support_style: KStyle = "keep", support_use: KUse = "keep", support_angle: Optional[int] = None, material: Optional[str] = None,
                      nozzle: Optional[Noz] = None, quality: KQual = "keep", layer_mm: Optional[float] = None, strength: KStrong = "keep", infill: Optional[int] = None,
                      walls: Optional[int] = None, infill_pattern: Fill = None, brim: KBrim = "keep", ironing: Optional[bool] = None,
                      fuzzy_skin: Optional[bool] = None, copies: Optional[int] = None, split: KSplit = "keep", orient: Lie = "keep", review: bool = True, compare: bool = True, seed: Optional[int] = None,
                      name: Optional[str] = None) -> str:
        a = {k: v for k, v in locals().items() if not callable(v) and v != "keep"}
        lib = S._check_library(library)
        change = S._check_text("change", change or "", 2000, required=False) or ""
        paint = S._check_text("paint", paint or "", 600, required=False) or ""
        text = _words(words)
        path = S._media(model, "print", "model")
        m = re.fullmatch(r"([0-9a-f]{12})", model.strip())
        src = S._get(m[1]) if m else None
        keep = (src or {}).get("print3d") or {}
        was = {**((src or {}).get("params") or {}), "support": keep.get("support")} if keep else None
        # the console's filaments must not recolour a print that has its own
        q = common(a, was, loaded=False)
        given = [k for k, v in a.items() if v is not None and k not in ("model", "library", "change", "words", "name", "seed", "review", "compare", "units", "size_of") and not (k == "orient" and v == "keep")]
        if not (change or text or given):
            raise ValueError("say what to change: change, words, paint, filaments, a size, or a print setting such as supports or strength")
        if (change or text or drawing) and not S._llm_ready():
            raise ValueError("working out a change needs the prompt LLM (Settings, Language model); filaments, one size and print settings work without it")
        inputs = _pictures(image, drawing)
        old, mm = None, None
        if keep.get("design"):
            old = keep["design"]
            before = (src.get("params") or {}).get("inputs") or {}
            if any(x["shape"] == "picture" for x in old["parts"]) and not image:
                if not Path(str(before.get("image") or "")).is_file():
                    raise ValueError("the picture this print was made with is gone; pass it again as image")
                inputs["image"] = before["image"]
            if any(x["shape"] == "model" for x in old["parts"]):
                url = (src.get("files") or {}).get("sculpt_glb")
                raw = S._url_to_path(url) if url else Path(str(before.get("model") or "")) if before.get("model") else None
                if raw and raw.is_file():
                    inputs["model"], mm = str(raw), keep.get("figure")
                    if url:
                        inputs["source_url"] = url
                    shot = S._url_to_path((src.get("files") or {}).get("picture_png") or "")
                    if shot and shot.is_file():
                        inputs["source_picture"] = str(shot)
                else:                                      # the sculpture is gone: the finished print is taken as a model
                    old = None
        if old is None:
            inputs["model"] = path
        q["auto_colors"] = False
        return S.submit(tool="edit_3d_print", workflow="print3d_edit" if (change or paint) and "model" in inputs else "print3d_edit_light", kind="print3d",
                        library=lib, name=S.slug(name or (src or {}).get("name") or Path(path).stem, "print")[:48],
                        params={"change": change, "paint": paint, "words": text, "inputs": inputs, "old_design": old, "figure": mm, "seed": S._seed(seed), **q},
                        model_label="manifold3d + Snapmaker Orca", eta="5-10 minutes" if paint else "2-10 minutes, 20-60 minutes when a figure is sculpted again")

    @S.mcp.tool(description=DOC_CHECK + "\n" + S.LIBRARY_NOTE + "\nname: optional.\n\n" + S.MEDIA_NOTE)
    def check_3d_print(model: str, library: str, filaments: Optional[list[str]] = None, mix: Mix = "auto", width: Size = None, depth: Size = None, height: Size = None,
                       units: Unit = None, size_mm: Optional[float] = None, size_of: Of = "auto", supports: Sup = "auto", support_style: Style = "auto",
                       support_use: Use = "auto", support_angle: Optional[int] = None, material: Optional[str] = None, nozzle: Noz = 0.4,
                       quality: Qual = "standard", layer_mm: Optional[float] = None, strength: Strong = "normal", infill: Optional[int] = None,
                       walls: Optional[int] = None, infill_pattern: Fill = None, brim: Brim = "auto", ironing: bool = False, fuzzy_skin: bool = False,
                       copies: int = 1, split: Split = "auto", orient: Lie = "keep", review: bool = True, compare: bool = True, name: Optional[str] = None) -> str:
        a = {k: v for k, v in locals().items() if not callable(v) and v != "keep"}
        path = S._media(model, "print", "model")
        q = common(a, loaded=False)
        return S.submit(tool="check_3d_print", workflow="print3d_check", kind="print3d", library=S._check_library(library),
                        name=S.slug(name or Path(path).stem, "print")[:48], params={"inputs": {"model": path}, "seed": 0, **q},
                        model_label="manifold3d + Snapmaker Orca", eta="2-5 minutes")

    @S.mcp.tool(description="What makes a good 3D print and what to ask the user before create_3d_print: filaments and dissolvable supports, sizes and drawings, "
                            "lettering, strength, and what is loaded in the printer right now. Read only, answers at once.")
    def get_3d_print_guide() -> str:
        return guide_text()

    @S.mcp.tool(description="Remember which filaments are loaded in the user's 3D printer. Call it whenever the user says what they have loaded, e.g. \"I have red, "
                            "white, black and yellow\" or \"3 is now dissolvable support\"; do not ask them to open the Settings. It holds for every later print, in "
                            "every chat, until they say something else. filaments: all of them in order, up to 4, colours with the plastic when it is not PLA: "
                            "[\"red\", \"white\", \"black PETG\", \"dissolvable support\"]. owned=true: it is the list of ALL filaments they have (up to 40), not what is in the printer; each "
                            "print then picks the best four. slot (1-4): only that one was swapped, filaments then names just the new "
                            "one. An empty list forgets them. Answers at once and prints nothing.")
    def set_3d_print_filaments(filaments: list[str] | str, slot: int | None = None, owned: bool = False) -> str:
        if owned:
            return remember_owned(filaments)
        return remember(filaments, slot)

    @S.mcp.tool(description="Which colours a set of 3D printing filaments can make, and which four of them to load. The printer mixes colours by laying thin layers of two or three "
                            "filaments in turns. filaments: left out, all the user owns (or what is loaded). wanted: the colours an object should have, e.g. [\"olive green\", "
                            "\"tan\", \"gun metal grey\"]; think them up from the object when the user names one. model: a job_id or 3D file whose colours are to be met. Neither: "
                            "the four that make the most colours. Answers at once, prints nothing.")
    def suggest_3d_print_colors(filaments: Optional[list[str]] = None, wanted: Optional[list[str]] = None, model: Optional[str] = None) -> str:
        return suggest(filaments, wanted, S._media(model, "print", "model") if model else None)

    S.suggest_3d_print_colors = suggest_3d_print_colors

    S.set_3d_print_filaments = set_3d_print_filaments
    S.create_3d_print, S.edit_3d_print, S.check_3d_print = create_3d_print, edit_3d_print, check_3d_print
