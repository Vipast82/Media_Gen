"""Things to print on a multi-colour 3D printer (5.69.0, for a Snapmaker U1: four filaments, 270 mm cube).

create_3d_print: from words and/or a picture. Two ways to the shape, chosen by the language model or by `kind`:
    shape   exact parts (plates, stands, tags, boxes, lettering, traced logos) as a design in JSON, built by printshape.py;
    figure  a character or an object that has to be sculpted: a picture in plain colours, generate_3d_model, then
            printmodel.py makes it solid, gives it a flat foot and sorts its skin into the filaments. Words go on a base as
            real letters, never as painted ones: no image or mesh model spells reliably at this size.
edit_3d_print: a change to an earlier print (its design is changed and built again) or to any 3D file.
check_3d_print: whether a file will print, measured and sliced.

The language model never writes code: it writes a design, which is checked, built, looked at once from ten sides and
corrected. The slicer service (Snapmaker Orca, slicer/) puts the printer's settings into the project file and slices it as
a test; without it the files still come, and the notes say they were not sliced. Nothing is ever sent to the printer.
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
from typing import Literal, Optional

import httpx
import numpy as np

import print3mf
import printcheck
import printmodel
import printshape as P

log = logging.getLogger("media-mcp.print3d")
S = None                                   # the server module, set by register()

SLICER_URL = os.environ.get("SLICER_URL", "").rstrip("/")                 # e.g. http://slicer:8196 (Snapmaker Orca)
PRINT_COLORS = os.environ.get("PRINT_COLORS", "").strip()                 # the filaments that are loaded, when a job names none
PRINT_MATERIAL = os.environ.get("PRINT_MATERIAL", "PLA").strip() or "PLA"
PRINTER = "snapmaker_u1"
FIGURE_MM = 100.0                          # the longest side of a figure when no size is given
FIGURE_FACES = 100_000                     # the figure's mesh: print layers show what a game mesh hides
LOOKS = 2                                  # how often a design is looked at and corrected
MATERIALS = ("PLA", "PLA Matte", "PLA Silk", "PETG", "PETG HF", "TPU", "ABS", "ASA")
NAMED = {                                  # filament colours as people say them; anything else goes by the CSS names
    "black": "#1A1A1A", "white": "#F4F4F0", "red": "#D02020", "blue": "#1F4FC4", "green": "#2E8B3A", "yellow": "#F6CF1C",
    "orange": "#F47A1A", "purple": "#6E3FA3", "pink": "#F08CB0", "grey": "#8C8F92", "gray": "#8C8F92", "brown": "#6B4226",
    "beige": "#E6D3B3", "tan": "#C9A878", "gold": "#C9A227", "silver": "#B8BCC0", "light blue": "#6CB8E6", "dark blue": "#16305E",
    "navy": "#16305E", "light green": "#8CCB6E", "dark green": "#1D4F2B", "cream": "#F3E9D2", "skin": "#E8B998", "bronze": "#8C5A2B",
    "copper": "#B4683A", "light grey": "#C8CACC", "light gray": "#C8CACC", "dark grey": "#4A4D50", "dark gray": "#4A4D50"}


# ================================================================== arguments
def colour(v) -> dict:
    """{"name", "hex", "material"?} from "#D02020", "red", "matte black", "Snow White #F4F4F0" or an object."""
    if isinstance(v, dict):
        got = colour(v.get("hex") or v.get("color") or v.get("name") or "")
        return {**got, "name": str(v.get("name") or got["name"])[:40], **({"material": material(v["material"])} if v.get("material") else {})}
    t = " ".join(str(v or "").split())
    m = re.search(r"#?\b([0-9a-fA-F]{6})\b", t)
    if m:
        name = (t[:m.start()] + t[m.end():]).strip(" ()-,:#")
        return {"name": name[:40] or "#" + m[1].upper(), "hex": "#" + m[1].upper()}
    words = t.lower().split()
    for i in range(len(words)):                       # "matte dark blue" -> "dark blue"
        k = " ".join(words[i:])
        if k in NAMED:
            return {"name": t[:40], "hex": NAMED[k]}
    try:
        from PIL import ImageColor
        return {"name": t[:40], "hex": "#%02X%02X%02X" % ImageColor.getrgb("".join(words))[:3]}
    except ValueError:
        raise ValueError(f"colors: {t!r} is not a colour I know; give its hex value, e.g. \"#D02020\"") from None


def colours_of(v) -> list:
    if isinstance(v, str):
        v = [x for x in re.split(r"[,;\n]", v) if x.strip()]
    got = [colour(x) for x in v or []]
    if len(got) > 4:
        raise ValueError(f"colors: {len(got)} given; the printer holds 4 filaments")
    return got


def material(v: Optional[str]) -> str:
    t = " ".join(str(v or PRINT_MATERIAL).split())
    m = next((x for x in MATERIALS if x.lower() == t.lower()), None)
    if not m:
        raise ValueError(f"material must be one of {', '.join(MATERIALS)}")
    return m


def _contrast(a: str, b: str) -> float:
    la, lb = (P._lab(np.array([[P._rgb(x)]], np.uint8))[0, 0] for x in (a, b))
    return float(np.linalg.norm((la - lb) * np.array([1.4, 1, 1])))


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
    best = min(rows, key=lambda c: _contrast(c["hex"], hex_))
    return f"{best['filament']} {best['name']}" + ("" if _contrast(best["hex"], hex_) < 12 else " (not a close match)")


def slice_project(path: Path, spec: dict, dest: Path) -> dict:
    """The project with the printer's settings written to dest, and the test slice's result."""
    r = httpx.post(f"{SLICER_URL}/slice", content=path.read_bytes(), headers={"X-Spec": json.dumps(spec)},
                   timeout=httpx.Timeout(1500, connect=10))
    if r.status_code != 200:
        raise RuntimeError(str((r.json() if "json" in r.headers.get("content-type", "") else {}).get("error") or f"HTTP {r.status_code}"))
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        res = json.loads(z.read("result.json"))
        dest.write_bytes(z.read("project.3mf"))
    return res


# ================================================================== the design (language model)
SCHEMA = """The design is one JSON object:
{"title": "...", "colors": [{"name": "white", "hex": "#F4F4F0"}, ...1 to 4], "parts": [...], "notes": "one sentence"}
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
  text      real letters ON an earlier part: "text", "on": part id, "face": top|front|back|left|right|bottom, "height": capital letter
            height, "font": bold|sans|heavy|narrow|poster|comic|rounded|serif|mono|tech, "style": raised|inlay|engraved, "depth",
            "offset":[right, up] from the middle of that face, "turn": degrees, "arc": radius to bend along (0 = straight)
  picture   the user's picture traced in the filament colors, like text: "on","face","size":[w,h],"style","depth","offset"
  model     the given 3D model, used once: "at","rotate","scale". Its own colors are kept.
"op":"cut" removes the shape; "from":["id",...] limits it to some parts.
"""
RULES = """Rules for a print that works:
- It must stand on the plate with a flat, wide foot. Nothing may float: every added part touches or overlaps another.
- Lay flat things (signs, tags, badges, coasters) flat, lettering on top. Upright things need a base.
- Walls and plates at least 1.6 mm thick, better 2.4 to 4. Pins and posts at least 4 mm thick.
- Bold capital letters at least 6 mm high; "raised" 0.8 deep, "inlay" (flush, a second color) 0.8 deep, "engraved" 0.6 deep.
- Text must fit its face with 2 mm or more around it: bold letters are about 0.75 times as wide as they are high.
- Letters need a color that stands out from the part they are on. Engraved letters have no color of their own.
- A key ring hole is 5 mm wide with 3.5 mm of material around it. A tag is 3.2 thick or more.
- Avoid overhangs steeper than 45 degrees: use wedges, chamfers, or turn the part.
- Parts that slide into each other need 0.3 mm of room on each side.
- Use only as many colors as the design needs, and keep each color to few heights: every height with several colors costs time.
- Spell the user's words exactly as given, in the same capital letters.
Never a real person's or a public figure's likeness. No weapons or weapon parts."""

EXAMPLE = """Example, a name tag "MILO" in blue with white letters:
{"title":"Milo tag","colors":[{"name":"blue","hex":"#1F4FC4"},{"name":"white","hex":"#F4F4F0"}],"parts":[
{"id":"plate","shape":"box","op":"add","color":1,"size":[60,24,3.2],"round":6,"chamfer":0.6,"at":[0,0,0]},
{"id":"hole","shape":"cylinder","op":"cut","color":1,"d":5,"h":10,"at":[-23,0,-2]},
{"id":"name","shape":"text","op":"add","color":2,"text":"MILO","on":"plate","face":"top","height":12,"font":"bold","style":"raised","depth":0.8,"offset":[5,0]}],
"notes":"Letters face up; prints flat without supports."}"""

ROUTE_SYSTEM = """You decide how an object for a 3D printer is made. Two ways:
"shape": exact geometry built from boxes, cylinders, outlines, letters and traced logos. Right for signs, name plates, tags,
  badges, coasters, stands, holders, boxes, trophies with simple forms, logos, anything technical or flat.
"figure": a sculpture made from a picture. Right for characters, animals, people, vehicles, food, plants, props, anything organic.
Answer with JSON only: {"way":"shape"|"figure","subject":"for a figure: the object alone in one or two plain sentences, how it looks
and stands, without any words written on it","words":"text the user wants on it, exactly as given, or empty",
"size_mm": number the user asked for or null,"base": true when the user asks for a base, stand or plinth}"""

DESIGN_SYSTEM = "You design objects for a 4-colour 3D printer (Snapmaker U1, 270 x 270 x 270 mm).\n" + SCHEMA + RULES + "\n" + EXAMPLE \
    + "\nAnswer with the design as JSON only."
EDIT_SYSTEM = "You change the design of an object for a 4-colour 3D printer (Snapmaker U1, 270 x 270 x 270 mm).\n" + SCHEMA + RULES + """
You get the present design and the change the user wants. Answer with the WHOLE new design as JSON only: keep every part,
size and color the user did not ask to change.
If the user wants the form of the given 3D model itself changed (another pose, a hat on its head, thicker arms), which these parts
cannot do well, add "reshape": "the change as an instruction for a picture editor" beside the design."""
LOOK_SYSTEM = """You check the design of a 3D print. You see it from ten sides (front, back, sides, top, bottom), its design and
what was measured. Say what is really wrong for the user: something asked for that is missing or misspelt, a part in the wrong
place, letters running over an edge or hidden, parts that float, letters that cannot be told from their ground.
Do not ask for more decoration. The pictures have no layer lines and no supports; that is normal.
Answer with JSON only: {"ok": true} when it does what was asked, else {"ok": false, "problems": ["..."], "design": {the WHOLE
corrected design}}.\n""" + SCHEMA + RULES


def _ask(jid: str, system: str, content, tokens: int = 6000, temp: float = 0.3) -> dict:
    return S.with_llm(jid, lambda: S._llm_json(system, content, tokens, temp, timeout=420))


def make_design(jid: str, system: str, content, colours: list, has_model: bool, has_picture: bool, trial) -> tuple:
    """(design, what trial() returned, the raw answer). trial builds it: a DesignError goes back to the model with the
    reason, twice."""
    said, text = "", content
    for n in range(3):
        raw = _ask(jid, system, text)
        try:
            d = P.normalise(raw, colours or None, has_model, has_picture)
            return d, trial(d), raw
        except P.DesignError as exc:
            said = str(exc)
            log.info("job %s: design %d not buildable: %s", jid, n + 1, said)
            more = (f"\n\nYour design could not be built: {said}. Your design was:\n{json.dumps(raw)[:9000]}\nAnswer with the whole corrected "
                    "design as JSON only.")
            text = (content + more) if isinstance(content, str) else [*content, {"type": "text", "text": more}]
    raise RuntimeError(f"the design could not be built after three tries: {said}")


# ================================================================== an existing model as part of a design
class Figure:
    """A model made solid, standing on z = 0, with the surface its colours come from in the same place."""

    def __init__(self, path: Path, size_mm: Optional[float] = None, axis: str = "auto", foot: bool = True):
        self.args = {"mm": size_mm, "axis": axis}          # to read it again at the same size for a later change
        self.surface, self.info = printmodel.load(path, size_mm, axis)
        self.solid, self.how = printmodel.solid(self.surface)
        self.notes = []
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

    @property
    def size(self) -> list:
        lo, hi = P._bounds(self.solid)
        return [round(float(x), 1) for x in hi - lo]

    def moved(self, q: dict, by: tuple) -> printmodel.Surface:
        """The surface where part q of a design, then grounded by `by`, puts the model."""
        pts, nrm = self.surface.points * q["scale"], self.surface.normals
        if any(q["rotate"]):
            # about X, then Y, then Z, as manifold3d turns a solid
            a, b, c = np.radians(q["rotate"])
            rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
            rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
            r = rz @ ry @ rx
            pts, nrm = pts @ r.T, nrm @ r.T
        out = printmodel.Surface(self.surface.vertices, self.surface.faces, None)
        out.points, out.normals = pts + np.array(q["at"]) + np.array(by), nrm
        out.rgb, out.label = self.surface.rgb, self.surface.label
        return out


# ================================================================== building, looking, writing
def build_all(design: dict, fig: Optional[Figure], picture: Optional[Path], nozzle: float, layer: float) -> dict:
    """The solids of a normalised design with their measurements; the colours of a model are worked out in finish()."""
    got = P.build(design, fig.solid if fig else None, picture, nozzle)
    got["moved"] = P.ground(got["solids"])
    got["check"] = printcheck.check(got["solids"], PRINTER, nozzle, layer)
    return got


def coloured(design: dict, built: dict, fig: Optional[Figure], nozzle: float, own_colours: bool = False) -> list:
    """The parts as triangles, the model's with a filament for every triangle. own_colours: the model came as a .3mf
    whose filaments are the design's colours."""
    parts = []
    mq = next((q for q in design["parts"] if q["shape"] == "model"), None)
    for s in built["solids"]:
        if s["model"] and fig and len(design["colors"]) > 1 and (fig.info["coloured"] or fig.surface.label is not None):
            surf = fig.moved(mq, built["moved"])
            if not own_colours:
                surf.label = None
            v, f = printmodel.mesh_of(printmodel.fine(s["solid"]))
            labels, rep = printmodel.paint(v, f, surf, [c["hex"] for c in design["colors"]], nozzle)
            built["paint"] = rep
            parts.append({"name": s["id"], "color": int(np.bincount(labels).argmax()), "vertices": v, "faces": f, "labels": labels})
        else:
            v, f = printmodel.mesh_of(s["solid"])
            parts.append({"name": s["id"], "color": s["color"], "vertices": v, "faces": f, "labels": None})
    return parts


def write_glb(parts: list, colours: list, dest: Path) -> None:
    """The print as it will look: one plain material per filament (metres, Y up)."""
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals
    sc = trimesh.Scene()
    lin = lambda h: [((x / 255) / 12.92 if x / 255 <= 0.04045 else ((x / 255 + 0.055) / 1.055) ** 2.4) for x in P._rgb(h)]     # noqa: E731
    for q in parts:
        lab = q["labels"] if q["labels"] is not None else np.full(len(q["faces"]), q["color"])
        for i in sorted(set(lab.tolist())):
            v = np.c_[q["vertices"][:, 0], q["vertices"][:, 2], -q["vertices"][:, 1]] / 1000.0
            m = trimesh.Trimesh(v, q["faces"][lab == i], process=False)
            m.remove_unreferenced_vertices()
            m.unmerge_vertices()                       # flat shading: edges stay crisp
            c = [int(round(255 * x)) for x in lin(colours[i - 1]["hex"])] + [255]
            m.visual = TextureVisuals(material=PBRMaterial(name=f"filament {i} {colours[i - 1]['name']}", baseColorFactor=c, metallicFactor=0.0,
                                                           roughnessFactor=0.75))
            sc.add_geometry(m, node_name=f"{q['name']}_{i}", geom_name=f"{q['name']}_{i}")
    sc.export(str(dest))


def write_stl(parts: list, dest: Path) -> None:
    import trimesh
    trimesh.util.concatenate([trimesh.Trimesh(q["vertices"], q["faces"], process=False) for q in parts]).export(str(dest))


def _said(built: dict) -> str:
    c = built["check"]
    rows = [f"size {c['size_mm'][0]:g} x {c['size_mm'][1]:g} x {c['size_mm'][2]:g} mm"] + [f["what"] for f in c["findings"]] + built["warnings"]
    return "; ".join(rows)


def _bad(built: dict) -> int:
    return sum({"fail": 10, "warn": 2}.get(f["level"], 0) for f in built["check"]["findings"]) + 2 * len(built["warnings"])


def look(jid: str, design: dict, built: dict, wish: str, fig, picture, nozzle: float, layer: float, colours: list, work: Path) -> tuple:
    """(design, built, notes): the design looked at from ten sides by the vision model and corrected, at most LOOKS times.
    A correction is taken only when it builds and measures no worse."""
    import mesh3d
    import mesh_tools
    notes = []
    for n in range(LOOKS):
        S._update(jid, progress=f"looking at the design from ten sides (round {n + 1})")
        glb, sheet = work / f"look{n}.glb", work / f"look{n}.png"
        write_glb(coloured(design, built, fig, nozzle), design["colors"], glb)
        if not mesh_tools.angles_sheet(glb, work / f"look{n}", sheet, cell=384, bg="#9aa0a6"):
            return design, built, notes + ["the design could not be drawn, so nobody looked at it before it was written"]
        try:
            ans = S._llm_json(LOOK_SYSTEM, [mesh3d._img_part(sheet, 1920), {"type": "text", "text":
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
            b2 = build_all(d2, fig, picture, nozzle, layer)
        except P.DesignError as exc:
            log.info("job %s: the correction could not be built: %s", jid, exc)
            return design, built, notes + [f"the check of the pictures says: {why}; its correction could not be built"]
        if _bad(b2) > _bad(built):
            return design, built, notes + [f"the check of the pictures says: {why}; its correction measured worse and was not used"]
        design, built = d2, b2
        notes.append(f"corrected after a look: {why}" if why else "corrected after a look")
    return design, built, notes


def _time(sec: float) -> str:
    h, m = divmod(int(round(sec / 60)), 60)
    return f"{h} h {m} min" if h else f"{m} min"


def finish(jid: str, job: dict, design: dict, built: dict, fig, work: Path, notes: list, picture: Optional[Path] = None,
           own_colours: bool = False, extra_files: Optional[dict] = None) -> None:
    """Colours, files, test slice, notes: the end of all three tools."""
    import mesh_tools
    import studio
    p = job["params"]
    nozzle, layer, mat = float(p["nozzle"]), float(p["layer"]), p["material"]
    cols = design["colors"]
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
    proj = folder / f"{stem}.3mf"
    print3mf.write(proj, design["title"], parts, cols, thumbnail=thumb)
    stl = folder / f"{stem}.stl"
    write_stl(parts, stl)
    c = built["check"]
    finds = list(c["findings"]) + printcheck.small_colours(parts, cols, nozzle)
    sliced = None
    if SLICER_URL and p.get("slice", True) and not any(f["check"] == "size" for f in finds):
        S._update(jid, progress="slicing it as a test (Snapmaker Orca)")
        contact = next((f for f in finds if f["check"] in ("contact", "slender")), None)
        spec = {"nozzle": nozzle, "layer": layer, "supports": c["supports"], "brim": bool(contact), "infill": p.get("infill"), "walls": p.get("walls"),
                "filaments": [{"material": q.get("material") or mat, "hex": q["hex"]} for q in cols]}
        try:
            sliced = slice_project(proj, spec, work / "project.3mf")
            shutil.copyfile(work / "project.3mf", proj)
        except Exception as exc:  # noqa: BLE001           the print is there without it
            log.warning("job %s: not sliced: %s", jid, exc)
            sliced = {"ok": False, "error": str(exc)[:300], "service": True}
    # what a person needs to know, the most important first
    head = [f"{c['size_mm'][0]:g} x {c['size_mm'][1]:g} x {c['size_mm'][2]:g} mm. Load: " + "; ".join(
        f"filament {i + 1} {q['name']}" + (f" {q['hex']}" if q["name"] != q["hex"] else "")
        + (f" (nearest from Snapmaker: {near})" if p.get("auto_colors") and (near := nearest_filament(q["hex"], q.get("material") or mat)) else "")
        for i, q in enumerate(cols))]
    warn = [f["what"] for f in finds if f["level"] == "fail"]
    info = [f["what"] for f in finds if f["level"] != "fail"]
    if sliced and sliced.get("ok"):
        head.append(f"sliced for the {sliced['printer']} at {sliced['profile']}: about {_time(sliced['seconds'])}, {sliced['grams']:g} g of filament "
                    f"({sliced['tower_grams']:g} g of it the prime tower, {sliced['support_grams']:g} g supports), {sliced['changes']} filament changes")
        if sliced["grams"] and sliced["tower_grams"] > 0.35 * sliced["grams"]:
            info.append("much of the filament goes into the prime tower because the colours change on many layers; printing several copies at once "
                        "shares it, and fewer colours or a flat layout avoid it")
        if sliced.get("outside"):
            warn.append("the slicer says it does not fit on the plate beside the prime tower")
        for w in [x for x in [sliced.get("warning"), *(sliced.get("warnings") or [])] if x][:3]:
            info.append(f"the slicer says: {str(w).replace('_', ' ')}")
        if sliced.get("do_not_stick"):
            info.append(f"{'; '.join(sliced['do_not_stick'])} do not stick to each other well: use one kind of plastic")
    elif sliced:
        warn.append(f"it was NOT sliced: {sliced.get('error')}")
    elif not SLICER_URL:
        head.append("not sliced: the slicer service is not installed, so the .3mf holds the parts and their colours but not the printer's settings")
    if built.get("paint"):
        off = max(built["paint"]["match"])
        if off > 25:
            info.append(f"the model has colours far from the filaments given (up to {off:.0f} on a scale where 10 is easily seen); it was printed in the nearest")
    head.append("open the .3mf in Snapmaker Orca, look at the preview, then print; the .glb shows the colours, the .stl is the bare shape")
    rep = folder / f"{stem}_report.json"
    rep.write_text(json.dumps({"design": design, "check": {**c, "findings": finds}, "slice": sliced, "paint": built.get("paint"),
                               "warnings": built["warnings"]}, indent=1))
    files = {"print_3mf": S._url(proj), "glb": S._url(glb), "stl": S._url(stl)}
    if png:
        files["preview_png"] = S._url(png)
    if sheet:
        files["angles_png"] = S._url(sheet)
    files.update(extra_files or {})
    files["report_json"] = S._url(rep)
    warn += built["warnings"]
    if sheet:
        S._sidecar(sheet, job, part="angles_png")
    keep = {"design": design, "size_mm": c["size_mm"], "colors": cols, **({"figure": fig.args} if fig else {}),
            **({"slice": sliced} if sliced else {})}
    studio._done(jid, job, files, proj, notes=head + notes + built["notes"] + info, print3d=keep, **({"warning": "; ".join(warn)[:900]} if warn else {}))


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
    names = [c["name"] if not c["name"].startswith("#") else c["hex"] for c in cols]
    return "" if not names else f": only {', '.join(names)}" if len(names) > 1 else f": only {names[0]}"


def sculpt(client, jid: str, job: dict, what: str, picture: Optional[str], cols: list, change: Optional[str] = None) -> tuple:
    """(path of the .glb, path of the picture it was built from): a plain-coloured picture, then generate_3d_model."""
    import assembly3d
    import reuse
    p, prod = job["params"], dict(job.get("prod") or {})
    lib, name, seed = job["library"], job["name"], int(p.get("seed") or 0)
    kid = lambda *a, **k: assembly3d._child(client, jid, prod, *a, library=lib, seed=seed, **k)          # noqa: E731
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
        lum = [P._lab(np.array([[P._rgb(c["hex"])]], np.uint8))[0, 0][0] for c in cols]
        bc = int(np.argmin(lum))                       # dark letters bleed less into a light base than the other way round, but
        tc = int(np.argmax([_contrast(c["hex"], cols[bc]["hex"]) for c in cols]))       # a dark base looks like a base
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


def run_create(client, jid: str) -> None:
    import mesh3d
    import studio
    job = _start(jid, "planning the print")
    p = job["params"]
    pic = p["inputs"].get("image")
    cols, words, wish = p["colors"], p.get("words") or "", p.get("prompt") or ""
    nozzle, layer = float(p["nozzle"]), float(p["layer"])
    work = studio._work(jid)
    notes, files = [], {}
    try:
        way, subject, base = p["kind"], wish, p["base"]
        size = p.get("size_mm")
        if way == "auto" and not p.get("design"):
            text = f"The user asks for: {wish or '(only the picture)'}" + (f"\nWords to put on it: {words}" if words else "")
            ans = _ask(jid, ROUTE_SYSTEM, [mesh3d._img_part(Path(pic)), {"type": "text", "text": text}] if pic else text, 700, 0.1)
            way = "figure" if ans.get("way") == "figure" else "shape"
            subject = str(ans.get("subject") or wish)[:1500]
            if not words and ans.get("words") and str(ans["words"]).strip().lower() in wish.lower():       # only what the user wrote
                words = str(ans["words"]).strip()[:120]
            if not size and isinstance(ans.get("size_mm"), (int, float)) and 10 <= ans["size_mm"] <= 270:
                size = float(ans["size_mm"])
            if base == "auto" and ans.get("base") is True:
                base = "rect"
        if p.get("design"):
            design = P.normalise(p["design"], cols or None, False, bool(pic))
            built = build_all(design, None, Path(pic) if pic else None, nozzle, layer)
            fig = None
        elif way == "figure":
            glb, plain = sculpt(client, jid, job, subject, pic, cols)
            job = S._get(jid)
            S._update(jid, progress="making the model solid")
            fig = Figure(glb, size or FIGURE_MM, p.get("size_of") or "auto")
            notes += fig.notes
            if not cols:
                cols = [{"name": h, "hex": h} for h in printmodel.choose_palette(fig.surface, 4)]
            design = P.normalise(base_design(fig, cols, words, base if base != "auto" or not words else "rect", (wish or words or job["name"])[:60]),
                                 None, True, False)
            built = build_all(design, fig, None, nozzle, layer)
            files = {"sculpt_glb": S._url(glb), "picture_png": S._url(plain)}
        else:
            text = f"The user asks for: {wish or 'a print of the picture'}"
            if words:
                text += f"\nThese words must be on it, spelled exactly so: {words}"
            text += ("\nThe filaments that are loaded, in this order: " + ", ".join(f"{c['name']} {c['hex']}" for c in cols) if cols
                     else "\nChoose 1 to 4 colors that suit it.")
            if size:
                text += f"\nSize: {size:g} mm ({p.get('size_of') or 'longest side'})."
            if pic:
                text += "\nThe picture is attached. You can use it as the shape \"picture\" (traced in the filament colors) or only as a guide."
            content = [mesh3d._img_part(Path(pic)), {"type": "text", "text": text}] if pic else text
            picp = Path(pic) if pic else None
            S._update(jid, progress="designing the parts")
            design, built, _ = make_design(jid, DESIGN_SYSTEM, content, cols, False, pic is not None,
                                           lambda d: build_all(d, None, picp, nozzle, layer))
            fig = None
            if p.get("review", True):
                design, built, more = look(jid, design, built, text, None, picp, nozzle, layer, cols, work)
                notes += more
        if size:
            design, built = _resize(design, built, size, p.get("size_of") or "auto", fig, Path(pic) if pic else None, nozzle, layer)
        _words_there(design, words, built)
        finish(jid, job, design, built, fig, work, notes, Path(pic) if pic else None, extra_files=files)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _words_there(design: dict, words: str, built: dict) -> None:
    """The user's words are compared letter for letter with what the design writes: a model that misspells is named."""
    squash = lambda t: re.sub(r"\s+", "", t)                                                       # noqa: E731
    have = squash("".join(q["text"] for q in design["parts"] if q["shape"] == "text"))
    if words and squash(words) not in have and squash(words).upper() not in have.upper():
        built["warnings"].append(f"the words asked for ({words!r}) are not on it as given; it says {have!r}" if have else
                                 f"the words asked for ({words!r}) are not on it")


def _resize(design, built, size, axis, fig, picture, nozzle, layer) -> tuple:
    now = built["check"]["size_mm"]
    k = size / max({"width": now[0], "depth": now[1], "height": now[2]}.get(axis, max(now)), 0.1)
    if abs(k - 1) < 0.02:
        return design, built
    design = P.scaled(design, k)
    return design, build_all(design, fig, picture, nozzle, layer)


def run_edit(client, jid: str) -> None:
    import studio
    job = _start(jid, "reading the print")
    p = job["params"]
    work = studio._work(jid)
    nozzle, layer = float(p["nozzle"]), float(p["layer"])
    pic = Path(p["inputs"]["image"]) if p["inputs"].get("image") else None
    notes, files = [], {}
    try:
        old, model = p.get("old_design"), p["inputs"].get("model")
        cols, change, words = p["colors"], p.get("change") or "", p.get("words") or ""
        fig, own = None, False
        if model:
            S._update(jid, progress="making the model solid")
            fa = p.get("figure") or {}
            fig = Figure(Path(model), fa.get("mm"), fa.get("axis") or "auto")
            notes += fig.notes if not old else []
        if not old:
            pal = fig.info.get("palette")
            own = bool(pal) and not cols
            found = [{"name": h, "hex": h} for h in (pal or (printmodel.choose_palette(fig.surface, 4) if fig.info["coloured"] else ["#C8CACC"]))]
            old = P.normalise({"title": job["name"], "colors": cols or found, "parts": [{"id": "figure", "shape": "model", "color": 1}]}, None, True, False)
        elif cols:                                      # new filaments: number for number, a colour that is left out keeps its place
            old = {**old, "colors": [*cols, *old["colors"][len(cols):]][:4]}
        design = json.loads(json.dumps(old))
        wish = "; ".join(x for x in (change, f"put these words on it, spelled exactly so: {words}" if words else "") if x)
        trial = lambda d: build_all(d, fig, pic, nozzle, layer)                                    # noqa: E731
        raw = {}
        if wish:
            S._update(jid, progress="working out the change")
            text = f"The present design:\n{json.dumps(old)}\n"
            if fig:
                text += f"The given 3D model at scale 1 is {fig.size[0]:g} x {fig.size[1]:g} x {fig.size[2]:g} mm (width, depth, height) and stands on z=0.\n"
            text += f"The change the user wants: {wish}"
            design, built, raw = make_design(jid, EDIT_SYSTEM, text, cols and design["colors"], fig is not None, pic is not None, trial)
            own = own and [c["hex"] for c in design["colors"]] == [c["hex"] for c in old["colors"]]
        else:
            design = P.normalise(design, None, fig is not None, pic is not None)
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
            job = S._get(jid)
            fig, own = Figure(glb, before[2], "height"), False
            files = {"sculpt_glb": S._url(glb), "picture_png": S._url(plain)}
            built = build_all(design, fig, pic, nozzle, layer)
            notes.append(f"the figure itself was sculpted again after a changed picture ({again[:160]}); parts you did not mention can differ a little")
        elif wish and p.get("review", True):
            design, built, more = look(jid, design, built, wish, fig, pic, nozzle, layer, cols and design["colors"], work)
            notes += more
        if p.get("size_mm"):
            design, built = _resize(design, built, p["size_mm"], p.get("size_of") or "auto", fig, pic, nozzle, layer)
        _words_there(design, words, built)
        if fig and not files and p["inputs"].get("source_url"):
            files = {"sculpt_glb": p["inputs"]["source_url"]}
            if p["inputs"].get("source_picture"):
                files["picture_png"] = S._url(Path(p["inputs"]["source_picture"]))
        finish(jid, job, design, built, fig, work, notes, pic, own_colours=own, extra_files=files)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_check(client, jid: str) -> None:
    import studio
    job = _start(jid, "making the model solid")
    p = job["params"]
    work = studio._work(jid)
    try:
        fig = Figure(Path(p["inputs"]["model"]), p.get("size_mm"), p.get("size_of") or "auto", foot=False)
        z0 = fig.solid.bounding_box()[2]
        fig.surface.points = fig.surface.points - np.array([0, 0, z0])
        fig.solid = fig.solid.translate((0, 0, -z0))
        pal = fig.info.get("palette")
        cols = p["colors"] or [{"name": h, "hex": h} for h in (pal or (printmodel.choose_palette(fig.surface, 4) if fig.info["coloured"] else ["#C8CACC"]))]
        design = P.normalise({"title": job["name"], "colors": cols, "parts": [{"id": "figure", "shape": "model", "color": 1}]}, None, True, False)
        built = build_all(design, fig, None, float(p["nozzle"]), float(p["layer"]))
        notes = fig.notes + (["nothing was changed; edit_3d_print with this job's id repairs what is listed"] if any(
            f["level"] == "fail" for f in built["check"]["findings"]) else [])
        finish(jid, job, design, built, fig, work, notes, own_colours=bool(pal) and not p["colors"])
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ================================================================== tools
COMMON = """colors: up to 4 filaments in the order they are loaded, as names or hex values (["white", "matte black", "#D02020"]). Left out:
    the filaments set in the console's Settings, else colours that suit the object (the notes name them).
size_mm: the size in millimetres; size_of: "height", "width", "depth" or "auto" (the longest side).
material: PLA (default), PLA Matte, PLA Silk, PETG, PETG HF, TPU, ABS or ASA. nozzle: 0.4 (default), 0.2 (finer lettering, slower), 0.6 or
    0.8. layer_mm: layer height (default half the nozzle). infill (percent), walls: optional, the printer's profile decides otherwise.
"""
RESULT = """The job returns: print_3mf (open it in Snapmaker Orca: every part and colour is on its filament), glb (the colours to look at), stl, pictures from
ten sides, and notes with the measured size, print time, filament used and anything that may go wrong. Nothing is sent to the printer."""
DOC_CREATE = """Make something to print on a 3D printer in up to 4 colours (made for the Snapmaker U1), from words, a reference picture or both.
prompt: what to make, in the user's own words. words: text that must be on it, spelled exactly (put it here, not only in prompt).
image: a reference picture, a logo or a photo of an object.
kind: "auto" (default), "shape" (exact parts and lettering: signs, tags, stands, holders, boxes, logos; under a few minutes) or "figure" (a
    sculpted character, animal or object; drawn, then built like generate_3d_model: about 20-60 minutes).
base: for a figure: "auto", "none", "round" or "rect" (words always get a rect base with the letters on its front).
simplify: redraw a reference picture as a plain-coloured toy first (default true; false uses the picture as it is).
design: optional, a design as an earlier job returned it (print3d.design), built as given without the language model.
""" + COMMON + RESULT + """
To change it afterwards use edit_3d_print with the job_id. For a game model use generate_3d_model instead."""
DOC_EDIT = """Change something printable: an earlier create_3d_print job (pass its job_id as model) or any 3D file (.3mf, .stl, .glb, .obj).
model: the job_id or file. change: what to change, in plain words ("add a key ring hole", "cut it flat at the back", "make the base round", "write
    MILO on the front", "give the fox a hat"). words: text to add, spelled exactly.
colors alone recolours it; size_mm alone resizes it. image: optional, a logo or picture to put on it.
Exact things (holes, bases, lettering, cuts, size, colours) are done on the solid model. A change to a figure's own form (pose, clothes, face) is
    drawn and sculpted again, which takes 20-60 minutes and can alter other details a little.
""" + COMMON + RESULT
DOC_CHECK = """Whether a 3D file will print on the Snapmaker U1: size, a closed surface, pieces that hang in the air, thin walls, overhangs, how it stands,
and a test slice with print time and filament. Nothing is changed. model: a job_id or a .3mf, .stl, .glb or .obj file.
""" + COMMON + RESULT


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

    def common(colors, material_, nozzle, layer_mm, size_mm, size_of, infill, walls) -> dict:
        noz = float(nozzle)
        if noz not in printcheck.PRINTERS[PRINTER]["nozzles"]:
            raise ValueError("nozzle must be 0.2, 0.4, 0.6 or 0.8")
        cols = colours_of(colors) or colours_of(PRINT_COLORS)
        return {"colors": cols, "auto_colors": not cols, "material": material(material_), "nozzle": noz,
                "layer": round(S._check_range("layer_mm", layer_mm, 0.2 * noz, 0.7 * noz), 2) if layer_mm else round(noz / 2, 2),
                "size_mm": S._check_range("size_mm", size_mm, 5, 270) if size_mm else None, "size_of": size_of,
                "infill": int(S._check_range("infill", infill, 0, 100)) if infill is not None else None,
                "walls": int(S._check_range("walls", walls, 1, 10)) if walls is not None else None}

    def _words(w) -> str:
        t = S._check_text("words", (w or "").replace("\\n", "\n"), 120, required=False) or ""
        bad = "".join(dict.fromkeys(ch for ch in t if not ch.isspace() and P._font("bold")[1].get(ord(ch)) is None))
        if bad:
            raise ValueError(f"words: the lettering fonts have no {' '.join(bad)}; leave it out or use letters")
        return t.strip()

    def _picture(image) -> str:
        path = S._media(image, "image", "image")
        import bodymotion
        why = bodymotion.likeness_check(path)              # blocks when it cannot look, like every tool that takes a picture of someone
        if why:
            raise ValueError(f"Not made: {why}. Nothing was queued.")
        return path

    @S.mcp.tool(description=DOC_CREATE + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE + "\n\n" + S.REMOTE_NOTE)
    def create_3d_print(library: str, prompt: Optional[str] = None, words: Optional[str] = None, image: Optional[str] = None,
                        colors: Optional[list[str]] = None, size_mm: Optional[float] = None,
                        size_of: Literal["auto", "height", "width", "depth"] = "auto", kind: Literal["auto", "shape", "figure"] = "auto",
                        base: Literal["auto", "none", "round", "rect"] = "auto", material: Optional[str] = None,
                        nozzle: Literal[0.2, 0.4, 0.6, 0.8] = 0.4, layer_mm: Optional[float] = None, infill: Optional[int] = None,
                        walls: Optional[int] = None, simplify: bool = True, review: bool = True, design: Optional[dict] = None,
                        seed: Optional[int] = None, name: Optional[str] = None) -> str:
        lib = S._check_library(library)
        prompt = S._check_text("prompt", prompt or "", 3000, required=False) or ""
        q = common(colors, material, nozzle, layer_mm, size_mm, size_of, infill, walls)
        text = _words(words)
        if not (prompt or image or design or text):
            raise ValueError("say what to print (prompt), or give a picture (image)")
        inputs = {"image": _picture(image)} if image else {}
        if design is not None:
            design = P.normalise(design, q["colors"] or None, False, bool(image))
        elif not S._llm_ready() and kind != "figure":
            raise ValueError("designing a print needs the prompt LLM (Settings, Language model). A figure works without it: kind=\"figure\".")
        elif kind == "figure" and not (prompt or image):
            raise ValueError("a figure needs a prompt or a picture")
        light = design is not None or kind == "shape"
        return S.submit(tool="create_3d_print", workflow="print3d_light" if light else "print3d", kind="print3d", library=lib,
                        name=S.slug(name or text or prompt or "print", "print")[:48],
                        params={"prompt": prompt, "words": text, "inputs": inputs, "kind": kind, "base": base, "simplify": bool(simplify),
                                "review": bool(review), "design": design, "seed": S._seed(seed), **q},
                        model_label="manifold3d + Snapmaker Orca" if light else "FLUX 3 Klein + generate_3d_model + manifold3d + Snapmaker Orca",
                        eta="1-6 minutes" if light else "1-6 minutes for exact shapes, 20-60 minutes for a figure")

    @S.mcp.tool(description=DOC_EDIT + "\n" + S.LIBRARY_NOTE + "\nseed, name: optional.\n\n" + S.MEDIA_NOTE + "\n\n" + S.REMOTE_NOTE)
    def edit_3d_print(model: str, library: str, change: Optional[str] = None, words: Optional[str] = None, colors: Optional[list[str]] = None,
                      size_mm: Optional[float] = None, size_of: Literal["auto", "height", "width", "depth"] = "auto", image: Optional[str] = None,
                      material: Optional[str] = None, nozzle: Literal[0.2, 0.4, 0.6, 0.8] = 0.4, layer_mm: Optional[float] = None,
                      infill: Optional[int] = None, walls: Optional[int] = None, review: bool = True, seed: Optional[int] = None,
                      name: Optional[str] = None) -> str:
        lib = S._check_library(library)
        change = S._check_text("change", change or "", 2000, required=False) or ""
        text = _words(words)
        q = common(colors, material, nozzle, layer_mm, size_mm, size_of, infill, walls)
        q["colors"] = colours_of(colors)                   # the console's filaments must not recolour a print that has its own
        path = S._media(model, "print", "model")
        if not (change or text or q["colors"] or size_mm):
            raise ValueError("say what to change: change, words, colors or size_mm")
        if (change or text) and not S._llm_ready():
            raise ValueError("working out a change needs the prompt LLM (Settings, Language model); colors and size_mm work without it")
        inputs = {"image": _picture(image)} if image else {}
        old, mm = None, None
        m = re.fullmatch(r"([0-9a-f]{12})", model.strip())
        src = S._get(m[1]) if m else None
        keep = (src or {}).get("print3d") or {}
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
                    was = S._url_to_path((src.get("files") or {}).get("picture_png") or "")
                    if was and was.is_file():
                        inputs["source_picture"] = str(was)
                else:                                      # the sculpture is gone: the finished print is taken as a model
                    old = None
        if old is None:
            inputs["model"] = path
        q["auto_colors"] = False
        return S.submit(tool="edit_3d_print", workflow="print3d_edit" if change and "model" in inputs else "print3d_edit_light", kind="print3d",
                        library=lib, name=S.slug(name or (src or {}).get("name") or Path(path).stem, "print")[:48],
                        params={"change": change, "words": text, "inputs": inputs, "old_design": old, "figure": mm, "review": bool(review),
                                "seed": S._seed(seed), **q},
                        model_label="manifold3d + Snapmaker Orca", eta="1-6 minutes, 20-60 minutes when a figure is sculpted again")

    @S.mcp.tool(description=DOC_CHECK + "\n" + S.LIBRARY_NOTE + "\nname: optional.\n\n" + S.MEDIA_NOTE)
    def check_3d_print(model: str, library: str, size_mm: Optional[float] = None, size_of: Literal["auto", "height", "width", "depth"] = "auto",
                       colors: Optional[list[str]] = None, material: Optional[str] = None, nozzle: Literal[0.2, 0.4, 0.6, 0.8] = 0.4,
                       layer_mm: Optional[float] = None, infill: Optional[int] = None, walls: Optional[int] = None, name: Optional[str] = None) -> str:
        path = S._media(model, "print", "model")
        q = common(colors, material, nozzle, layer_mm, size_mm, size_of, infill, walls)
        q["colors"] = colours_of(colors)
        return S.submit(tool="check_3d_print", workflow="print3d_check", kind="print3d", library=S._check_library(library),
                        name=S.slug(name or Path(path).stem, "print")[:48], params={"inputs": {"model": path}, "seed": 0, **q},
                        model_label="manifold3d + Snapmaker Orca", eta="under 2 minutes")

    S.create_3d_print, S.edit_3d_print, S.check_3d_print = create_3d_print, edit_3d_print, check_3d_print
