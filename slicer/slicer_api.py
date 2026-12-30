"""
Tiny HTTP API round Snapmaker Orca's command line (media-gen 5.69.0). Standard library only; one job at a time.

GET  /health    -> {"ok", "version", "printers"}
GET  /presets   -> what can be asked for: per nozzle the layer profiles and filament profiles, Snapmaker's own filament
                   colours, and which materials stick to each other
POST /slice     body: a .3mf as print3mf.py writes it; header X-Spec: JSON {"nozzle", "layer", "filaments": [{"material",
                "hex"}], "supports": false | {"type", "angle", "plate_only", "small", "slot", "whole"}, "brim", "infill",
                "pattern", "walls", "ironing", "fuzzy", "mixes": Orca's rows for colours mixed from the filaments (printmix.py)} -> a zip: project.3mf (the same model with the printer's whole set-up
                in it), result.json ({"ok", "error", "seconds", "grams", "filaments", "changes", "layers", ...}) and
                supports.bin: where the slicer put supports, 4 int16 per spot (x and y in 0.1 mm, top of the layer in 0.01
                mm, 1 = the skin that touches the print)

Snapmaker Orca's traps (all met on 2026-12-28): profiles must be flattened by hand, "wipe_tower_filament" crashes the
loader, one profile folder file starts with a byte-order mark, a project must hold a plate, a model that pokes out of
the plate crashes instead of failing, and the default plate is a "Cool Plate" the U1 does not have.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from array import array
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.etree import ElementTree as ET

ORCA = Path(os.environ.get("ORCA_DIR", "/opt/orca"))
VERSION = os.environ.get("ORCA_VERSION", "2.4.1")
PORT = int(os.environ.get("PORT", "8196"))
PROFILES = ORCA / "resources" / "profiles" / "Snapmaker"
PRINTER = "Snapmaker U1"
PLATE = "Textured PEI Plate"
MAX_BODY = 300 * 1024 * 1024
SLICE_SECONDS = int(os.environ.get("SLICE_SECONDS", "900"))
_lock = threading.Lock()
_cache: dict = {}
_templates: dict = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ the printer's profiles
def profiles(kind: str) -> dict:
    if kind not in _cache:
        d = {}
        for f in sorted((PROFILES / kind).glob("*.json")):
            try:
                j = json.loads(f.read_text(encoding="utf-8-sig"))
            except ValueError:
                continue
            if isinstance(j, dict) and j.get("type") == kind:
                d[j.get("name") or f.stem] = j
        _cache[kind] = d
    return _cache[kind]


def flat(kind: str, name: str, depth: int = 0) -> dict:
    """A profile with everything it inherits: the command line does not look its parents up."""
    j = dict(profiles(kind)[name])
    up = j.pop("inherits", None)
    out = flat(kind, up, depth + 1) if up and depth < 12 else {}
    out.update(j)
    return out


def machine(nozzle: float) -> str:
    return f"{PRINTER} ({nozzle:g} nozzle)"


def fits(kind: str, nozzle: float) -> dict:
    """{short name: full name} of the profiles made for this nozzle."""
    m, out = machine(nozzle), {}
    for n, j in profiles(kind).items():
        if str(j.get("instantiation")) == "true" and m in (flat(kind, n).get("compatible_printers") or []):
            out[n.split("@")[0].strip()] = n
    return out


def filament(material: str, nozzle: float) -> str:
    """The profile for "PLA", "PLA Matte", "Snapmaker PETG HF"...: the exact name, else the generic one, else
    Snapmaker's, else the plain material's."""
    have = {k.lower(): v for k, v in fits("filament", nozzle).items()}
    want = " ".join(str(material or "PLA").split()).lower()
    for k in (want, f"generic {want}", f"snapmaker {want}", f"generic {want.split()[0]}", f"snapmaker {want.split()[0]}"):
        if k in have:
            return have[k]
    raise ValueError(f"no {material} profile for a {nozzle:g} mm nozzle on the {PRINTER}")


def process(nozzle: float, layer, mixes: bool = False) -> str:
    """The Standard profile with this layer height (or the nearest there is); Snapmaker's "Color Mixing" one is for mixed colours only."""
    best = None
    for short, full in fits("process", nozzle).items():
        h = re.match(r"([\d.]+)\s*mm\s+(.*)", short)
        if not h:
            continue
        if ("Mixing" in h[2]) != mixes and "Mixing" in h[2]:
            continue
        rank = (round(abs(float(h[1]) - float(layer or 0.5 * nozzle)), 3), 0 if "Mixing" in h[2] else 1 if h[2] == "Standard" else 2, h[2])
        if best is None or rank < best[0]:
            best = (rank, full)
    if best is None:
        raise ValueError(f"no profile for a {nozzle:g} mm nozzle")
    return best[1]


def presets() -> dict:
    out = {"printer": PRINTER, "nozzles": {}}
    for n in (0.2, 0.4, 0.6, 0.8):
        if machine(n) in profiles("machine"):
            out["nozzles"][f"{n:g}"] = {"layers": sorted(fits("process", n)), "filaments": sorted(fits("filament", n))}
    try:
        c = json.loads((PROFILES / "filament" / "filaments_colours.json").read_text(encoding="utf-8-sig"))
        out["colours"] = [{"filament": f["filament_name"].split("@")[0].strip(), "name": q["color_name"].get("en"), "hex": q["filament_color"][0]}
                          for f in c["filaments"] if f.get("enabled") for q in f["filament_color"]
                          if q.get("enabled") and len(q.get("filament_color") or []) == 1]
    except (OSError, KeyError, ValueError, TypeError) as exc:
        log("filament colours not read:", exc)
    out["sticks_to"] = sticks_to()
    return out


def sticks_to() -> dict:
    try:
        return json.loads((PROFILES / "filament" / "filament_compatibility.json").read_text(encoding="utf-8-sig"))["compatibility"]
    except (OSError, KeyError, ValueError):
        return {}


# ------------------------------------------------------------------ running it
def orca(args: list, cwd: Path, seconds: int) -> tuple:
    env = dict(os.environ, HOME=str(cwd), LC_ALL="C")
    p = subprocess.Popen(["xvfb-run", "-a", str(ORCA / "AppRun"), "--debug", "2", *args], cwd=str(cwd), env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        out, _ = p.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        return None, "it took too long"
    return p.returncode, out.decode("utf-8", "replace")[-4000:]


CUBE = "\n".join(["solid c"] + [
    "facet normal 0 0 0\nouter loop\n" + "\n".join("vertex %d %d %d" % tuple(10 * int(c) for c in p) for p in t.split()) + "\nendloop\nendfacet"
    for t in ("000 010 110", "000 110 100", "001 101 111", "001 111 011", "000 100 101", "000 101 001",
              "010 011 111", "010 111 110", "000 001 011", "000 011 010", "100 110 111", "100 111 101")] + ["endsolid c"])


def template(nozzle: float, proc: str, fils: list) -> dict:
    """The complete settings of a project for this printer, layer profile and filaments, as the program itself merges
    them: it slices a small cube with the flattened profiles and its project file is read back."""
    key = (nozzle, proc, tuple(fils))
    if key in _templates:
        return dict(_templates[key])
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        files = []
        for i, (kind, name) in enumerate([("process", proc), ("machine", machine(nozzle))] + [("filament", f) for f in fils]):
            j = flat(kind, name)
            j.update({"from": "system", "name": name})
            j.pop("wipe_tower_filament", None)                 # crashes the loader; its default (0) is what the profile says
            j[{"process": "print_settings_id", "machine": "printer_settings_id"}.get(kind, "filament_settings_id")] = \
                [name] if kind == "filament" else name
            (d / f"{i}.json").write_text(json.dumps(j))
            files.append(f"{i}.json")
        (d / "cube.stl").write_text(CUBE)
        code, out = orca(["--load-settings", ";".join(files[:2]), "--load-filaments", ";".join(files[2:]), "--arrange", "1", "--slice", "0",
                          "--outputdir", str(d), "--export-3mf", "out.3mf", "cube.stl"], d, 180)
        if code != 0 or not (d / "out.3mf").is_file():
            raise RuntimeError(f"the profiles could not be read (exit {code}): {out[-300:]}")
        with zipfile.ZipFile(d / "out.3mf") as z:
            s = json.loads(z.read("Metadata/project_settings.config"))
    _templates[key] = s
    return dict(s)


TYPES = ("tree(auto)", "normal(auto)")


def supports(put, q: dict, n: int) -> None:
    """The support settings. With a filament of its own the support touches the print without a gap: the slicer's own
    advice for support material is no gap, a closed interlaced skin and support layers as high as the print's."""
    kind = q.get("type") or TYPES[0]
    if kind not in TYPES:
        raise ValueError(f"supports: type must be one of {', '.join(TYPES)}")
    put("support_type", kind)
    put("support_threshold_angle", str(max(1, min(89, int(q.get("angle") or 40)))))
    put("support_on_build_plate_only", "1" if q.get("plate_only") else "0")
    if q.get("small"):
        put("support_remove_small_overhang", "0")
    slot = int(q.get("slot") or 0)
    if slot:
        if not 1 <= slot <= n:
            raise ValueError(f"supports: there is no filament {slot}")
        put("support_interface_filament", str(slot))
        put("support_filament", str(slot) if q.get("whole") else "0")
        for key, v in (("support_top_z_distance", "0"), ("support_bottom_z_distance", "0"), ("support_interface_spacing", "0"),
                       ("support_interface_pattern", "rectilinear_interlaced"), ("support_interface_top_layers", "3"),
                       ("independent_support_layer_height", "0")):
            put(key, v)


CODES = {None: "it took too long", 139: "the slicer crashed", 134: "the slicer crashed"}


def slice_it(body: bytes, spec: dict) -> bytes:
    nozzle = float(spec.get("nozzle") or 0.4)
    if machine(nozzle) not in profiles("machine"):
        raise ValueError(f"the {PRINTER} has no {nozzle:g} mm nozzle")
    fil = (spec.get("filaments") or [])[:4]
    if not fil:
        raise ValueError("filaments: name at least one")
    names = [filament(f.get("material"), nozzle) for f in fil]
    mixes = str(spec.get("mixes") or "")
    if mixes and not re.fullmatch(r"[0-9a-z,;]+", mixes):
        raise ValueError("mixes: not a setting of Snapmaker Orca")
    proc = process(nozzle, spec.get("layer"), bool(mixes))
    s = template(nozzle, proc, names)
    changed = []

    def put(key, value):
        if str(s.get(key)) != str(value):
            changed.append(key)
        s[key] = value
    s["filament_colour"] = [str(f.get("hex") or "#FFFFFF") for f in fil]
    s["curr_bed_type"] = PLATE
    if mixes:
        put("mixed_filament_definitions", mixes)
    sup = spec.get("supports")
    if sup is not None:
        put("enable_support", "1" if sup else "0")
    if isinstance(sup, dict):
        supports(put, sup, len(fil))
    if spec.get("brim") is not None:
        put("brim_type", "outer_only" if spec["brim"] else "no_brim")
    if spec.get("infill") is not None:
        put("sparse_infill_density", f"{int(spec['infill'])}%")
    if spec.get("walls") is not None:
        put("wall_loops", str(int(spec["walls"])))
    if spec.get("pattern"):
        put("sparse_infill_pattern", str(spec["pattern"]))
    if spec.get("ironing"):
        put("ironing_type", "top")
    if spec.get("fuzzy"):
        put("fuzzy_skin", "external")
    if isinstance(s.get("different_settings_to_system"), list) and s["different_settings_to_system"]:
        s["different_settings_to_system"] = [";".join(changed)] + list(s["different_settings_to_system"][1:])
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        with zipfile.ZipFile(io.BytesIO(body)) as src, zipfile.ZipFile(d / "project.3mf", "w", zipfile.ZIP_DEFLATED, compresslevel=5) as dst:
            for i in src.infolist():
                if i.filename != "Metadata/project_settings.config":
                    dst.writestr(i.filename, src.read(i))
            dst.writestr("Metadata/project_settings.config", json.dumps(s, indent=1, ensure_ascii=False))
        (d / "out").mkdir()
        t0 = time.time()
        code, out = orca(["--allow-newer-file", "--slice", "0", "--outputdir", str(d / "out"), "--export-3mf", "sliced.3mf",
                          "project.3mf"], d, SLICE_SECONDS)
        res = {"ok": code == 0, "exit": code, "took": round(time.time() - t0, 1), "slicer": f"Snapmaker Orca {VERSION}", "printer": machine(nozzle),
               "profile": proc.split("@")[0].strip(), "filament_profiles": [n.split("@")[0].strip() for n in names]}
        why = ""
        try:
            r = json.loads((d / "out" / "result.json").read_text())
            why = r.get("error_string") or ""
            res["warning"] = "; ".join(q["warning_message"] for q in r.get("sliced_plates") or [] if q.get("warning_message")) or None
        except (OSError, ValueError):
            pass
        if code != 0:
            res["error"] = why or CODES.get(code) or f"exit {code}"
            log("slice failed:", code, why, out[-600:])
        else:
            try:
                spots = array("h")
                res.update(report(d / "out", spots))
            except Exception as exc:  # noqa: BLE001
                res.update(ok=False, error=f"the sliced file could not be read: {exc}")
        types = [flat("filament", n).get("filament_type", ["PLA"])[0] for n in names]
        st = sticks_to()
        bad = sorted({f"{a} and {b}" for i, a in enumerate(types) for b in types[i + 1:]
                      if a != b and a in st and b in st and b not in st[a] and a not in st[b]})
        if bad:
            res["do_not_stick"] = bad
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            z.write(d / "project.3mf", "project.3mf")
            z.writestr("result.json", json.dumps(res))
            if code == 0 and spots:
                if sys.byteorder == "big":
                    spots.byteswap()
                z.writestr("supports.bin", spots.tobytes(), zipfile.ZIP_DEFLATED)
        return buf.getvalue()


SUPPORT = ("Support", "Support interface", "Support transition")
MAX_SPOTS = 3_000_000


def report(out: Path, spots: array) -> dict:
    """Time, grams per filament, tool changes, layers, and how much of the plastic goes into the prime tower and the
    supports (summed from the G-code: the slicer's own totals do not tell them apart). spots is filled with the places
    where support is laid, one for every square millimetre and layer."""
    with zipfile.ZipFile(out / "sliced.3mf") as z:
        plate = ET.fromstring(z.read("Metadata/slice_info.config")).find("plate")
    meta = {m.get("key"): m.get("value") for m in plate.findall("metadata")}
    fil = [{"filament": int(f.get("id")), "hex": f.get("color"), "grams": round(float(f.get("used_g") or 0), 2),
            "metres": round(float(f.get("used_m") or 0), 2)} for f in plate.findall("filament")]
    # a PLA plate at the profile's own 65 C trips this on every print: it says nothing about the design
    warn = [w.get("msg") for w in plate.findall("warning") if w.get("msg") != "bed_temperature_too_high_than_filament"]
    g = next(out.glob("*.gcode"))
    by, kind, absolute, last, changes, layers, tool = {}, "", False, 0.0, 0, 0, None
    x = y = z = 0.0
    seen: set = set()
    by_tool: dict = {}
    with g.open(errors="replace") as fh:
        for ln in fh:
            if ln.startswith("G0 ") or ln.startswith("G1 ") or ln.startswith("G2 ") or ln.startswith("G3 "):
                x0, y0 = x, y
                for w in ln.split(";", 1)[0].split()[1:]:
                    if w[0] in "XYZ":
                        try:
                            v = float(w[1:])
                        except ValueError:
                            continue
                        if w[0] == "X":
                            x = v
                        elif w[0] == "Y":
                            y = v
                        else:
                            z = v
                if kind in SUPPORT and " E" in ln and " E-" not in ln and (x != x0 or y != y0):
                    top = kind == "Support interface"
                    n = max(1, int(max(abs(x - x0), abs(y - y0))))
                    for i in range(n + 1):
                        c = (int(x0 + (x - x0) * i / n), int(y0 + (y - y0) * i / n), int(round(z * 100)), top)
                        if c not in seen and len(seen) < MAX_SPOTS:
                            seen.add(c)
                            spots.extend((c[0] * 10 + 5, c[1] * 10 + 5, c[2], int(top)))
            if ln.startswith("G1 ") or ln.startswith("G2 ") or ln.startswith("G3 "):
                i = ln.find(" E")
                if i > 0:
                    try:
                        e = float(ln[i + 2:].split(None, 1)[0].rstrip(";"))
                    except (ValueError, IndexError):
                        continue
                    by[kind] = by.get(kind, 0.0) + (e - last if absolute else e)
                    if kind in SUPPORT:
                        by_tool[tool] = by_tool.get(tool, 0.0) + (e - last if absolute else e)
                    last = e
            elif ln.startswith(";TYPE:"):
                kind = ln[6:].strip()
            elif re.match(r"T[0-3]\s*$", ln):
                changes += tool is not None and ln.strip() != tool
                tool = ln.strip()
            elif ln.startswith("M82"):
                absolute = True
            elif ln.startswith("M83"):
                absolute = False
            elif ln.startswith("; total layer number:"):
                layers = int(ln.split(":")[1])
    total = sum(max(v, 0) for v in by.values()) or 1.0
    grams = sum(f["grams"] for f in fil)
    share = lambda *k: round(grams * sum(max(by.get(x, 0), 0) for x in k) / total, 2)           # noqa: E731
    return {"seconds": int(float(meta.get("prediction") or 0)), "grams": round(grams, 2), "filaments": fil, "changes": changes, "layers": layers,
            "tower_grams": share("Prime tower"), "support_grams": share(*SUPPORT),
            "support_filaments": sorted(int(t[1]) + 1 for t, v in by_tool.items() if t and v > 1),
            "outside": meta.get("outside") == "true", "warnings": warn}


# ------------------------------------------------------------------ HTTP
class H(BaseHTTPRequestHandler):
    def _send(self, code: int, body, kind: str = "application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            return self._send(200, {"ok": (ORCA / "AppRun").is_file(), "version": VERSION, "printers": [PRINTER], "mixes": True, "busy": _lock.locked()})
        if self.path == "/presets":
            return self._send(200, presets())
        self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/slice":
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_BODY:
            return self._send(413, {"error": "the file is empty or too large"})
        body = self.rfile.read(n)
        try:
            spec = json.loads(self.headers.get("X-Spec") or "{}")
            with _lock:
                out = slice_it(body, spec)
            self._send(200, out, "application/zip")
        except (ValueError, KeyError, zipfile.BadZipFile) as exc:
            self._send(400, {"error": str(exc)[:400]})
        except Exception as exc:  # noqa: BLE001
            log("failed:", repr(exc))
            self._send(500, {"error": str(exc)[:400]})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    log(f"slicer API on {PORT}, Snapmaker Orca {VERSION}, {len(profiles('process'))} layer profiles")
    shutil.which("xvfb-run") or log("xvfb-run is missing")
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
