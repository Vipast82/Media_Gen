"""5.69.0: 3MF files that Snapmaker Orca, OrcaSlicer and Bambu Studio open with every colour on its filament.

Written as those slicers write their own projects: one object whose parts each name their filament ("extruder" in
Metadata/model_settings.config), and, for a painted model, a filament per triangle (paint_color). trimesh's own 3MF
export has neither. What was learned by running Snapmaker Orca 2.4.1 (2026-12-28):

- without a <plate> that lists the object its command line crashes;
- "Application" must be "Snapmaker_Orca-<version>", or the project's settings are left out;
- painted triangles: filament 1 = "4", 2 = "8", 3 = "0C", 4 = "1C", and so on: a mixed colour (printmix.py) is filament 5 = "2C" and up.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from typing import Optional
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import numpy as np

import printmix

CENTRE = (135.5, 136.0)                    # the middle of the U1's plate
APP = "Snapmaker_Orca-2.4.1"
CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
PAINT = {1: "4", 2: "8", **{i: "%XC" % (i - 3) for i in range(3, 18)}}
TYPES = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
         '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
         '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
         '<Default Extension="png" ContentType="image/png"/></Types>')
RELS = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        '</Relationships>')
MAX_BYTES = 600 * 1024 * 1024              # unpacked: a 3MF is a zip, and zips can be bombs


def _mesh_xml(oid: int, v: np.ndarray, f: np.ndarray, labels: Optional[np.ndarray]) -> str:
    out = [f'<object id="{oid}" type="model"><mesh><vertices>']
    out += ['<vertex x="%.5f" y="%.5f" z="%.5f"/>' % tuple(p) for p in v]
    out.append("</vertices><triangles>")
    if labels is None:
        out += ['<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(t) for t in f]
    else:
        out += ['<triangle v1="%d" v2="%d" v3="%d" paint_color="%s"/>' % (*t, PAINT[int(c)]) for t, c in zip(f, labels)]
    out.append("</triangles></mesh></object>\n")
    return "".join(out)


def write(path: Path, title: str, parts: list, colours: list, spots: Optional[list] = None, settings: Optional[dict] = None,
          thumbnail: Optional[bytes] = None, mixes: Optional[list] = None) -> None:
    """parts: [{"name", "color" (the filament's slot, 1-4), "vertices", "faces", "labels" (a filament per triangle) or None}], standing on
    z = 0 round the origin. settings: a slicer's whole project (the slicer service adds it); without it the file still
    carries the parts, their filaments and the filaments' colours. spots: where each copy stands, from the plate's middle."""
    n = len(parts)
    t = escape(title or "print", {'"': "&quot;"})
    x = ['<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="%s" '
         'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021">\n<metadata name="Application">%s</metadata>\n'
         '<metadata name="BambuStudio:3mfVersion">1</metadata>\n<metadata name="Title">%s</metadata>\n<resources>\n' % (CORE, APP, t)]
    for i, q in enumerate(parts):
        x.append(_mesh_xml(i + 1, q["vertices"], q["faces"], q.get("labels")))
    x.append(f'<object id="{n + 1}" type="model"><components>'
             + "".join(f'<component objectid="{i + 1}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>' for i in range(n))
             + "</components></object>\n</resources>\n")
    spots = spots or [(0, 0)]
    x.append("<build>" + "".join(f'<item objectid="{n + 1}" transform="1 0 0 0 1 0 0 0 1 {CENTRE[0] + a:g} {CENTRE[1] + b:g} 0" printable="1"/>'
                                 for a, b in spots) + "</build>\n</model>\n")
    c = [f'<?xml version="1.0" encoding="UTF-8"?>\n<config>\n<object id="{n + 1}">\n<metadata key="name" value="{t}"/>\n'
         f'<metadata key="extruder" value="{parts[0]["color"]}"/>\n']
    for i, q in enumerate(parts):
        c.append(f'<part id="{i + 1}" subtype="normal_part"><metadata key="name" value="{escape(q["name"], {chr(34): "&quot;"})}"/>'
                 '<metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>'
                 f'<metadata key="extruder" value="{q["color"]}"/></part>\n')
    c.append(f'</object>\n<plate><metadata key="plater_id" value="1"/><metadata key="plater_name" value=""/>'
             '<metadata key="locked" value="false"/>' + "".join(
                 f'<model_instance><metadata key="object_id" value="{n + 1}"/><metadata key="instance_id" value="{i}"/>'
                 f'<metadata key="identify_id" value="{i + 1}"/></model_instance>' for i in range(len(spots))) + "</plate>\n</config>\n")
    if settings is None:
        settings = {"name": "project_settings", "from": "project", "version": APP.split("-")[1],
                    "filament_colour": [q["hex"] for q in colours], "filament_type": [str(q.get("material") or "PLA").replace("Support For ", "").split()[0] for q in colours]}
        if mixes:
            settings["mixed_filament_definitions"] = printmix.rows(mixes)
    tmp = Path(str(path) + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        z.writestr("[Content_Types].xml", TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", "".join(x))
        z.writestr("Metadata/model_settings.config", "".join(c))
        z.writestr("Metadata/project_settings.config", json.dumps(settings, indent=1))
        if thumbnail:
            z.writestr("Metadata/plate_1.png", thumbnail)
    tmp.replace(path)


# ================================================================== reading
def _paint_state(code: str) -> int:
    """The filament of a painted triangle; one that is split into smaller ones gets the commonest of its pieces, 0 =
    not painted. The string is read from its end, a hex digit at a time: the low two bits say how it is split, the high
    two the filament, 3 = the next digit + 3."""
    digits = [int(c, 16) for c in reversed(code)]
    at = 0
    votes: dict = {}

    def walk(share: float):
        nonlocal at
        d = digits[at]
        at += 1
        if d & 3:
            for _ in range((d & 3) + 1):
                walk(share / ((d & 3) + 1))
            return
        s = d >> 2
        if s == 3:
            s = digits[at] + 3
            at += 1
            if s == 18:
                s = digits[at] + 18
                at += 1
        votes[s] = votes.get(s, 0) + share
    try:
        walk(1.0)
    except (IndexError, RecursionError):
        return 0
    return max(votes, key=votes.get) if votes else 0


def _matrix(text: Optional[str]) -> np.ndarray:
    m = np.eye(4)
    if text:
        v = [float(q) for q in text.split()]
        if len(v) == 12:
            m[:4, :3] = np.array(v).reshape(4, 3)
    return m


def read(path: Path) -> dict:
    """{"vertices" (mm), "faces", "labels" (1..n per triangle), "colors" [hex], "parts" [names]} of a 3MF, its painted
    colours and its parts' filaments included. Whatever names more filaments than four is folded onto the nearest."""
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{Path(path).name} is not a 3MF file") from exc
    if sum(i.file_size for i in z.infolist()) > MAX_BYTES:
        raise ValueError(f"{Path(path).name} is too large to open")
    names = {i.filename.lstrip("/"): i.filename for i in z.infolist()}

    def xml(name: str):
        raw = z.read(names[name])
        if re.search(rb"<!(DOCTYPE|ENTITY)", raw[:4096]):
            raise ValueError("this 3MF holds a document type definition; it was not read")
        return ET.parse(io.BytesIO(raw)).getroot()
    models: dict = {}
    root_name = "3D/3dmodel.model" if "3D/3dmodel.model" in names else next((n for n in names if n.lower().endswith(".model")), None)
    if not root_name:
        raise ValueError(f"{Path(path).name} holds no 3D model")

    def model(name: str) -> dict:
        if name not in models:
            r = xml(name)
            models[name] = {"root": r, "objects": {o.get("id"): o for o in r.iter(f"{{{CORE}}}object")}}
        return models[name]
    ext: dict = {}                                    # (object id, part id) -> filament; (object id, None) -> the object's
    labels_of: dict = {}
    if "Metadata/model_settings.config" in names:
        for o in xml("Metadata/model_settings.config").iter("object"):
            oid = o.get("id")
            for m in o.findall("metadata"):
                if m.get("key") == "extruder" and (m.get("value") or "").isdigit():
                    ext[(oid, None)] = int(m.get("value"))
            for p in o.findall("part"):
                for m in p.findall("metadata"):
                    if m.get("key") == "extruder" and (m.get("value") or "").isdigit():
                        ext[(oid, p.get("id"))] = int(m.get("value"))
                    if m.get("key") == "name":
                        labels_of[(oid, p.get("id"))] = m.get("value")
                if p.get("subtype") not in (None, "normal_part"):
                    ext[(oid, p.get("id"))] = -1      # a modifier or a support blocker: not printed
    colors, mixes = [], []
    if "Metadata/project_settings.config" in names:
        try:
            conf = json.loads(z.read(names["Metadata/project_settings.config"]))
            colors = [c[:7].upper() for c in conf.get("filament_colour") or [] if re.match(r"#[0-9A-Fa-f]{6}", str(c))]
            mixes = [t for t in printmix.turns_of(conf.get("mixed_filament_definitions")) if max(t) <= len(colors) and len(set(t)) in (2, 3)]
        except (ValueError, AttributeError):
            colors = []
    unit = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}
    root = model(root_name)["root"]
    scale = unit.get(root.get("unit") or "millimeter", 1.0)
    V, F, L, parts = [], [], [], []
    off = 0

    def add(file: str, oid: str, T: np.ndarray, top: str, part: Optional[str], depth: int = 0):
        nonlocal off
        o = model(file)["objects"].get(oid)
        if o is None or depth > 8:
            return
        mesh = o.find(f"{{{CORE}}}mesh")
        if mesh is not None:
            e = ext.get((top, part or oid), 0) or ext.get((top, None), 0) or 1
            if e < 0:
                return
            v = np.array([(float(q.get("x")), float(q.get("y")), float(q.get("z"))) for q in mesh.iter(f"{{{CORE}}}vertex")])
            tris = list(mesh.iter(f"{{{CORE}}}triangle"))
            if not len(v) or not tris:
                return
            f = np.array([(int(q.get("v1")), int(q.get("v2")), int(q.get("v3"))) for q in tris])
            memo: dict = {}
            lab = np.empty(len(f), int)
            for i, q in enumerate(tris):
                c = q.get("paint_color") or q.get("{http://schemas.slic3r.org/3mf/2017/06}mmu_segmentation")
                if c:
                    if c not in memo:
                        memo[c] = _paint_state(c)
                    lab[i] = memo[c] or e
                else:
                    lab[i] = e
            v = (np.c_[v, np.ones(len(v))] @ T)[:, :3]
            if np.linalg.det(T[:3, :3]) < 0:
                f = f[:, ::-1]
            V.append(v)
            F.append(f + off)
            L.append(lab)
            parts.append(labels_of.get((top, part or oid)) or f"part {len(parts) + 1}")
            off += len(v)
            return
        for c in o.iter(f"{{{CORE}}}component"):
            sub = (c.get(f"{{{PROD}}}path") or file).lstrip("/")
            if sub in names:
                add(sub, c.get("objectid"), _matrix(c.get("transform")) @ T, top, part or c.get("objectid"), depth + 1)
    items = list(root.iter(f"{{{CORE}}}item"))
    for it in items:
        sub = (it.get(f"{{{PROD}}}path") or root_name).lstrip("/")
        add(sub if sub in names else root_name, it.get("objectid"), _matrix(it.get("transform")), it.get("objectid"), None)
    if not V:
        raise ValueError(f"{Path(path).name} holds no triangles")
    lab = np.concatenate(L)
    used = sorted(set(lab.tolist()))
    dflt = ["#FFFFFF", "#D02020", "#2050D0", "#202020"]
    pal = [colors[u - 1] if u <= len(colors) else dflt[(u - 1) % 4] for u in used]
    remap = {u: i + 1 for i, u in enumerate(used)}
    more: list = []
    real = [u for u in used if u <= len(colors)]
    mixed = [u for u in used if len(colors) < u <= len(colors) + len(mixes)]
    need = sorted(set(real) | {i for u in mixed for i in mixes[u - len(colors) - 1]})
    if mixed and len(real) + len(mixed) == len(used) and len(need) <= 4 and len(mixed) <= printmix.MOST:       # 5.71.0: mixed colours stay mixed
        more = [[need.index(i) + 1 for i in mixes[u - len(colors) - 1]] for u in mixed]
        pal = [colors[u - 1] for u in need]
        pal += [printmix.blend([pal[i - 1] for i in t]) for t in more]
        remap = {**{u: need.index(u) + 1 for u in real}, **{u: len(need) + 1 + i for i, u in enumerate(mixed)}}
    elif len(used) > 4:                               # keep the four that cover most, the rest go to the nearest
        import printshape as P
        cnt = sorted(used, key=lambda u: -(lab == u).sum())
        keep = sorted(cnt[:4])
        lk = {u: P._lab(np.array([[P._rgb(pal[used.index(u)])]], np.uint8))[0, 0] for u in used}
        remap = {u: 1 + min(range(4), key=lambda i: float(np.linalg.norm(lk[u] - lk[keep[i]]))) for u in used}
        pal = [pal[used.index(u)] for u in keep]
    return {"vertices": np.concatenate(V) * scale, "faces": np.concatenate(F),
            "labels": np.vectorize(remap.get)(lab).astype(int), "colors": pal, "mixes": more, "parts": parts, "filaments": len(used)}
