"""3D model tools (v5.24): check, preview, convert and rig GLB/FBX/OBJ/STL models.

check_3d_model    CPU lane: triangles, parts, open and non-manifold edges, size, textures, skin and bone counts, a Roblox
                  verdict (20,000 triangles per mesh, 1024 px maps, 4 bone influences) and a 3D-print verdict, plus a
                  thumbnail.
preview_3d_model  CPU lane: a turntable MP4 and a thumbnail, drawn by headless Chromium with <model-viewer> (Apache-2.0,
                  vendored) on software WebGL, so the GPU stays free.
convert_3d_model  CPU lane: OBJ (zipped with its material and textures) and STL with trimesh; FBX, and GLB from FBX,
                  with Blender in the rig service.
rig_3d_model      GPU lane: the rig service (UniRig + Blender) adds a skeleton and skin weights and writes a rigged GLB and
                  a Roblox-ready FBX."""
from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import struct
import time
import zipfile
from pathlib import Path
from typing import Literal, Optional

import httpx

S = None
log = logging.getLogger("media-mcp")
RIG_URL = os.environ.get("RIG_URL", "").rstrip("/")                 # e.g. http://rig:8198 (UniRig + Blender)
RIG_DIR = Path(os.environ.get("RIG_DIR", "/rig"))                     # folder shared with the rig container
VIEWER_JS = Path(__file__).with_name("vendor") / "model-viewer.min.js"
ROBLOX_TRIS = 20000
ROBLOX_MAP = 1024
ROBLOX_INFLUENCES = 4
STUDS_PER_METRE = 1 / 0.28           # Roblox: 1 stud is 0.28 m


def _studio():
    import studio
    return studio


# ================================================================== reading a model
def _glb_json(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if data[:4] != b"glTF":
        return {}, b""
    length, ctype = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20:20 + length]) if ctype == 0x4E4F534A else {}
    rest = data[20 + length:]
    binary = b""
    if len(rest) >= 8:
        blen, btype = struct.unpack_from("<II", rest, 0)
        if btype == 0x004E4942:
            binary = rest[8:8 + blen]
    return gltf, binary


def _glb_extras(path: Path) -> dict:
    """What trimesh doesn't read from a GLB: skins, joints, bone influences, animations, texture sizes."""
    gltf, binary = _glb_json(path)
    if not gltf:
        return {}
    prims = [p for m in gltf.get("meshes", []) for p in m.get("primitives", [])]
    influences = 0
    for p in prims:
        a = p.get("attributes", {})
        sets = sum(1 for k in a if k.startswith("JOINTS_"))
        influences = max(influences, 4 * sets)
    textures = []
    try:
        from PIL import Image
        for i, img in enumerate(gltf.get("images", [])):
            bv = gltf["bufferViews"][img["bufferView"]] if "bufferView" in img else None
            if bv is None:
                continue
            raw = binary[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
            with Image.open(io.BytesIO(raw)) as im:
                textures.append({"n": i, "width": im.width, "height": im.height, "mime": img.get("mimeType")})
    except Exception as exc:  # noqa: BLE001
        log.warning("texture sizes of %s not read: %s", path.name, exc)
    return {"skins": len(gltf.get("skins", [])),
            "joints": max((len(s.get("joints", [])) for s in gltf.get("skins", [])), default=0),
            "max_influences": influences, "animations": len(gltf.get("animations", [])),
            "primitives": len(prims), "textures": textures, "materials": len(gltf.get("materials", []))}


def analyse(path: str) -> dict:
    import numpy as np
    import trimesh
    from trimesh import graph
    p = Path(path)
    try:
        scene = trimesh.load(str(p), force="scene")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"{p.name} could not be read as a 3D model ({str(exc)[:160]}); is the file complete?") from exc
    meshes = [m for m in scene.dump() if isinstance(m, trimesh.Trimesh) and len(m.faces)]
    if not meshes:
        raise ValueError("model: no triangles found in that file")
    per_mesh = [{"name": str(m.metadata.get("name") or f"mesh{i + 1}"), "triangles": int(len(m.faces))}
                for i, m in enumerate(meshes)]
    full = trimesh.util.concatenate(meshes)
    topo = full.copy()
    topo.merge_vertices(merge_tex=True, merge_norm=True)       # UV seams and hard edges split vertices; not holes
    counts = np.unique(topo.edges_sorted, axis=0, return_counts=True)[1]
    parts = graph.connected_components(topo.face_adjacency, nodes=np.arange(len(topo.faces)), engine="scipy")
    ext = [float(x) for x in full.extents]
    out = {"file": p.name, "format": p.suffix.lower().lstrip("."), "bytes": p.stat().st_size,
           "meshes": per_mesh, "triangles": int(len(full.faces)), "vertices": int(len(topo.vertices)),
           "size": [round(x, 4) for x in ext], "parts": len(parts),
           "open_edges": int((counts == 1).sum()), "non_manifold_edges": int((counts > 2).sum()),
           "watertight": bool(topo.is_watertight), "consistent_winding": bool(topo.is_winding_consistent)}
    if out["watertight"]:
        try:
            out["volume"] = round(float(abs(topo.volume)), 6)
        except Exception:  # noqa: BLE001
            pass
    if p.suffix.lower() == ".glb":
        out.update(_glb_extras(p))
    return out


def verdicts(a: dict, print_size_mm: Optional[float]) -> tuple[list[str], list[str]]:
    game, prn = [], []
    big = [m for m in a["meshes"] if m["triangles"] > ROBLOX_TRIS]
    game.append(("too many triangles for Roblox: " + ", ".join(f"{m['name']} {m['triangles']:,}" for m in big[:4]) +
                 f" (limit {ROBLOX_TRIS:,} per mesh; lower game_faces or decimate)") if big else
                f"triangles OK for Roblox ({a['triangles']:,} in {len(a['meshes'])} mesh(es); limit {ROBLOX_TRIS:,} per mesh)")
    tex = a.get("textures") or []
    if tex:
        over = [t for t in tex if max(t["width"], t["height"]) > ROBLOX_MAP]
        game.append(f"{len(tex)} texture(s), largest {max(max(t['width'], t['height']) for t in tex)} px"
                    + (f"; Roblox uses maps at up to {ROBLOX_MAP} px, so larger ones are scaled down" if over else ""))
    elif a.get("format") == "glb":
        game.append("no textures (plain colours only)")
    if a.get("skins"):
        game.append(f"rigged: {a['joints']} bones" + (f"; up to {a['max_influences']} bone influences per vertex, more "
                                                       f"than Roblox's {ROBLOX_INFLUENCES} (rig_3d_model limits it)"
                                                       if a["max_influences"] > ROBLOX_INFLUENCES else "")
                    + (f"; {a['animations']} animation(s) included" if a.get("animations") else ""))
    else:
        game.append("not rigged (no skeleton): rig_3d_model adds one")
    h = max(a["size"]) if a["size"] else 0
    if h:
        game.append(f"size {a['size'][0]:.2f} x {a['size'][1]:.2f} x {a['size'][2]:.2f} units; at 1 unit = 1 m that is "
                    f"about {h * STUDS_PER_METRE:.1f} studs tall in Roblox"
                    + (f" (if the units are centimetres, about {h / 100 * STUDS_PER_METRE:.1f} studs)" if h > 20 else "")
                    + "; scale it in the 3D Importer")
    if a["watertight"] and a["consistent_winding"] and a["non_manifold_edges"] == 0:
        prn.append("printable shell: closed (watertight), consistent normals, no non-manifold edges")
    else:
        bits = []
        if a["open_edges"]:
            bits.append(f"{a['open_edges']:,} open edges (holes)")
        if a["non_manifold_edges"]:
            bits.append(f"{a['non_manifold_edges']:,} non-manifold edges")
        if not a["consistent_winding"]:
            bits.append("mixed face directions")
        prn.append("NOT ready to print: " + ", ".join(bits or ["not closed"]) +
                   ". Repair it in a slicer or Blender (3D-Print toolbox) first")
    if a["parts"] > 1:
        prn.append(f"{a['parts']} separate parts (each prints as its own piece unless they overlap)")
    if print_size_mm and h:
        k = print_size_mm / h
        prn.append(f"scaled to {print_size_mm:g} mm tall: {a['size'][0] * k:.1f} x {a['size'][1] * k:.1f} x "
                   f"{a['size'][2] * k:.1f} mm" + (f", volume about {a['volume'] * k ** 3 / 1000:.1f} cm³"
                                                   if a.get("volume") else ""))
    return game, prn


# ================================================================== preview (headless Chromium + model-viewer)
PAGE = """<!doctype html><html><head><meta charset="utf-8"><script type="module" src="model-viewer.min.js"></script>
<style>html,body{margin:0;background:%(bg)s}model-viewer{width:%(w)dpx;height:%(h)dpx;background:%(bg)s;--poster-color:transparent}</style>
</head><body><model-viewer id="mv" src="%(src)s" camera-orbit="0deg 72deg auto" min-camera-orbit="auto 0deg auto" max-camera-orbit="auto 180deg auto" interaction-prompt="none" shadow-intensity="1"
exposure="1" environment-image="neutral" disable-zoom></model-viewer>
<script>document.getElementById("mv").addEventListener("error", e => { window.__mvError = ((e.detail && e.detail.type) || "error")
  + ": " + String((e.detail && e.detail.sourceError) || ""); });</script></body></html>"""
PREVIEW_BASE = "http://preview.media-gen/"      # pages are served from memory: Chromium won't fetch() file:// URLs
MIME = {".html": "text/html", ".js": "text/javascript", ".glb": "model/gltf-binary", ".gltf": "model/gltf+json",
        ".bin": "application/octet-stream", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def _z_to_y_up(scene, back: bool = False):
    """STL is Z-up (3D printing); glTF and OBJ are Y-up. Turn a model a quarter turn about X between the two."""
    import math
    import trimesh
    scene.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2 * (1 if back else -1), [1, 0, 0]))
    return scene


def _as_glb(path: Path, work: Path) -> Path:
    """model-viewer draws glTF only: OBJ and STL are converted with trimesh, FBX needs the rig service."""
    ext = path.suffix.lower()
    if ext == ".glb":
        return path
    if ext in (".obj", ".stl"):
        import trimesh
        out = work / "preview_src.glb"
        work.mkdir(parents=True, exist_ok=True)
        scene = trimesh.load(str(path), force="scene")
        (_z_to_y_up(scene) if ext == ".stl" else scene).export(str(out))
        return out
    if ext == ".fbx":
        if not RIG_URL:
            raise RuntimeError("an FBX needs the rig service (Blender) to be read; RIG_URL is not set")
        cj = f"conv{int(time.time() * 1000) % 10 ** 9}"
        try:
            res = rig_run(None, cj, {"kind": "convert", "base": "converted", "formats": ["glb"]}, path)
            out = work / "preview_src.glb"
            work.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(res["local"]["glb"], out)
        finally:
            rig_cleanup(cj)
        return out
    raise RuntimeError(f"can't preview a {ext} file")


def render(model: Path, work: Path, frames: int, size: int, bg: str, elevation: float = 72.0,
           progress=None, orbits: Optional[list] = None, shadow: float = 1.0, bare: bool = False) -> list[Path]:
    """PNG frames of one turntable turn (frames=1: a single three-quarter view), or one frame per (azimuth, polar)
    pair in `orbits` (degrees; polar 0 = straight down from above, 90 = level, 180 = from below). An orbit may carry a
    third item, the camera target ("x y z" in metres, model-viewer's camera-target; None = the model's centre)."""
    from playwright.sync_api import sync_playwright
    if not VIEWER_JS.is_file():
        raise RuntimeError(f"model-viewer is missing ({VIEWER_JS})")
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(VIEWER_JS, work / "model-viewer.min.js")
    src = work / ("model" + model.suffix.lower())
    if model.resolve() != src.resolve():
        shutil.copyfile(model, src)
    html = (PAGE % {"bg": bg, "w": size, "h": size, "src": src.name}).replace('shadow-intensity="1"',
                                                                             f'shadow-intensity="{shadow:g}"')
    if bare:                                     # no loading bar line across the first frames (review crops)
        html = html.replace("disable-zoom></model-viewer>", 'disable-zoom><div slot="progress-bar"></div></model-viewer>')
    (work / "view.html").write_text(html)
    out: list[Path] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                           "--ignore-gpu-blocklist", "--disable-dev-shm-usage"])
        try:
            page = browser.new_page(viewport={"width": size, "height": size})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)[:200]))

            def serve(route):
                name = route.request.url[len(PREVIEW_BASE):].split("?")[0].split("#")[0]
                f = (work / name).resolve()
                if work.resolve() in f.parents and f.is_file():
                    route.fulfill(status=200, body=f.read_bytes(),
                                  content_type=MIME.get(f.suffix.lower(), "application/octet-stream"))
                else:
                    route.fulfill(status=404, body=b"")
            page.route(PREVIEW_BASE + "**", serve)
            page.goto(PREVIEW_BASE + "view.html")
            page.wait_for_function("() => { const m = document.getElementById('mv'); "
                                   "return (m && m.loaded) || window.__mvError; }", timeout=120000)
            failed = page.evaluate("() => window.__mvError || null")
            if failed:
                raise RuntimeError(f"the 3D viewer could not load the model ({failed[:200]})"
                                   + (f"; page error: {errors[0]}" if errors else ""))
            start = 30.0 if frames == 1 else 0.0
            shots = orbits or [(start + 360.0 * i / frames, elevation) for i in range(frames)]
            frames = len(shots)
            for i, shot in enumerate(shots):
                deg, elev = shot[0], shot[1]
                target = shot[2] if len(shot) > 2 and shot[2] else "auto auto auto"
                page.evaluate("""async ([d, e, t]) => { const m = document.getElementById('mv');
                    m.cameraTarget = t; m.cameraOrbit = `${d}deg ${e}deg auto`; m.jumpCameraToGoal();
                    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); }""",
                              [deg, elev, target])
                f = work / f"frame{i:04d}.png"
                page.screenshot(path=str(f))
                out.append(f)
                if progress and frames > 1 and i % 12 == 0:
                    progress(f"drawing the turntable: frame {i + 1} of {frames}")
        finally:
            browser.close()
    return out


ANGLES = [("front", 0, 80), ("front-left", 45, 80), ("left", 90, 80), ("back-left", 135, 80), ("back", 180, 80),
          ("back-right", 225, 80), ("right", 270, 80), ("front-right", 315, 80), ("top", 0, 0.5), ("bottom", 0, 179.5)]


def angles_sheet(model: Path, work: Path, dest: Path, cell: int = 320, bg: str = "#c0c2c6") -> Optional[Path]:
    """One labelled picture of the model from 10 angles: 8 turns every 45 degrees (the model's front faces the first
    camera; its left side the third), straight down and straight up. Never fails the job."""
    try:
        from PIL import Image, ImageDraw
        shots = render(_as_glb(model, work), work / "angles", 0, cell, bg,
                       orbits=[(a, e) for _, a, e in ANGLES])
        label_h = max(18, cell // 14)
        sheet = Image.new("RGB", (cell * 5, (cell + label_h) * 2), "white")
        d = ImageDraw.Draw(sheet)
        for i, ((name, _, _), f) in enumerate(zip(ANGLES, shots)):
            x, y = (i % 5) * cell, (i // 5) * (cell + label_h)
            d.text((x + 6, y + 3), name, fill=(40, 40, 40))
            sheet.paste(Image.open(f).convert("RGB").resize((cell, cell)), (x, y + label_h))
        sheet.save(dest)
        return dest
    except Exception as exc:  # noqa: BLE001
        log.warning("10-angle sheet of %s failed: %s", model.name, exc)
        return None


# review views for the model check (brief MG-06): 8 level turns, 4 low views looking up at the belly and legs, top,
# bottom, and 2 views from ground level along the sides. (name, azimuth, polar, aim): aim "ground" puts the camera
# target at the model's feet, so a level camera looks along the ground under the body.
REVIEW_VIEWS = [("front", 0, 85, None), ("front-left", 45, 85, None), ("left", 90, 85, None),
                ("back-left", 135, 85, None), ("back", 180, 85, None), ("back-right", 225, 85, None),
                ("right", 270, 85, None), ("front-right", 315, 85, None),
                ("low-front-left", 45, 112, None), ("low-front-right", 315, 112, None),
                ("low-back-left", 135, 112, None), ("low-back-right", 225, 112, None),
                ("top", 0, 0.5, None), ("bottom", 0, 179.5, None),
                ("ground-left", 90, 90, "ground"), ("ground-right", 270, 90, "ground")]
REVIEW_BG = "#c0c2c6"


def _bounds(model: Path) -> Optional[tuple]:
    try:
        import trimesh
        b = trimesh.load(str(model), force="scene").bounds
        return [float(v) for v in b[0]], [float(v) for v in b[1]]
    except Exception as exc:  # noqa: BLE001
        log.info("model bounds unread (%s): ground views aim at the centre", exc)
        return None


def _tight(img, bg: str, size: int, margin: float = 0.06):
    """The model cut out of a render with a small margin (the background colour decides what is model), squared and
    scaled to size x size: the model fills about 85-90 % of the tile whatever the view."""
    import numpy as np
    from PIL import Image
    rgb = img.convert("RGB")
    a = np.asarray(rgb).astype(np.int16)
    H, W = a.shape[:2]
    c = np.array([int(bg[i:i + 2], 16) for i in (1, 3, 5)], np.int16)
    m = np.abs(a - c).sum(2) > 24
    m[:3, :] = m[-3:, :] = False                     # the viewer's focus outline on the first frames
    m[:, :3] = m[:, -3:] = False
    cols, rows = np.nonzero(m.sum(0) > 2)[0], np.nonzero(m.sum(1) > 2)[0]      # stray pixels don't widen the box
    if len(cols) < 4 or len(rows) < 4:
        return rgb.resize((size, size), Image.LANCZOS)
    x0, x1, y0, y1 = int(cols.min()), int(cols.max()) + 1, int(rows.min()), int(rows.max()) + 1
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * margin))
    left, top = (x0 + x1) // 2 - side // 2, (y0 + y1) // 2 - side // 2
    canvas = Image.new("RGB", (side, side), bg)
    box = (max(0, left), max(0, top), min(W, left + side), min(H, top + side))
    canvas.paste(rgb.crop(box), (box[0] - left, box[1] - top))
    return canvas.resize((size, size), Image.LANCZOS)


def review_renders(model: Path, work: Path, dest_dir: Path, size: int = 768, render_size: int = 1280,
                   bg: str = REVIEW_BG, views: Optional[list] = None) -> dict:
    """The model from 16 views (REVIEW_VIEWS) for the model check: each tile size x size px (default 768), framed
    tight on the model, no ground shadow. Returns {"tiles": [(name, path)], "sheet": path, "seconds": s}; the sheet
    is a labelled 4 x 4 contact sheet at half size. Raises on a render failure (the caller decides)."""
    from PIL import Image, ImageDraw
    t0 = time.time()
    views = views or REVIEW_VIEWS
    glb = _as_glb(model, work)
    bd = _bounds(glb)
    orbits = []
    for _name, az, pol, aim in views:
        tgt = None
        if aim == "ground" and bd:
            lo, hi = bd
            cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
            tgt = f"{cx:.4f}m {lo[1] + 0.06 * (hi[1] - lo[1]):.4f}m {cz:.4f}m"
        orbits.append((az, pol, tgt))
    frames = render(glb, work / "review", 0, render_size, bg, orbits=orbits, shadow=0.0, bare=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    tiles = []
    for (name, *_), f in zip(views, frames):
        out = dest_dir / f"{name}.png"
        _tight(Image.open(f), bg, size).save(out)
        tiles.append((name, out))
    cell, label = size // 2, 22
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cell * cols, (cell + label) * rows), "white")
    d = ImageDraw.Draw(sheet)
    for i, (name, f) in enumerate(tiles):
        x, y = (i % cols) * cell, (i // cols) * (cell + label)
        d.text((x + 6, y + 4), name, fill=(30, 30, 30))
        sheet.paste(Image.open(f).resize((cell, cell)), (x, y + label))
    sheet_path = dest_dir / "review_sheet.png"
    sheet.save(sheet_path)
    return {"tiles": tiles, "sheet": sheet_path, "seconds": round(time.time() - t0, 1)}


def thumbnail(model: Path, work: Path, dest: Path, size: int = 768, bg: str = "#2b3038") -> Optional[Path]:
    try:
        f = render(_as_glb(model, work), work / "thumb", 1, size, bg)[0]
        shutil.copyfile(f, dest)
        return dest
    except Exception as exc:  # noqa: BLE001        a thumbnail must never fail the job
        log.warning("3D thumbnail of %s failed: %s", model.name, exc)
        return None


# ================================================================== rig service client
def rig_run(client, jid: str, spec: dict, src: Path) -> dict:
    """Run one rig-service job (same protocol as the singer). Copies the input in, returns the result with absolute
    local paths in result["local"]."""
    if not RIG_URL:
        raise RuntimeError("the rig service is not installed on the media server (RIG_URL is not set)")
    work = RIG_DIR / "work" / jid
    work.mkdir(parents=True, exist_ok=True)
    name = "input" + src.suffix.lower()
    shutil.copyfile(src, work / name)
    spec = dict(spec, input=name)
    rc = httpx.Client(base_url=RIG_URL, timeout=60)
    try:
        return _rig_loop(rc, client, jid, spec, work)
    except httpx.TransportError as exc:
        raise RuntimeError(f"the rig service stopped answering ({type(exc).__name__}); is the media-rig container "
                           "running?") from exc
    finally:
        rc.close()


def _rig_loop(rc, client, jid: str, spec: dict, work: Path) -> dict:
    st = rc.get(f"/status/{jid}")
    known = st.status_code == 200 and st.json().get("state") not in ("failed", "cancelled")
    if not known:
        while True:
            if client is not None and spec["kind"] == "rig":
                S._comfy_free(client)               # UniRig needs most of the card
            r = rc.post("/jobs", json={"id": jid, **spec})
            if r.status_code != 409:
                break
            if S._get(jid) and S._get(jid).get("status") == "cancelled":
                raise S.JobCancelled()
            if S._get(jid):
                S._update(jid, progress="waiting for the rig service to finish another job")
            time.sleep(8)
        if r.status_code not in (200, 202):
            raise RuntimeError(f"rig service refused the job: HTTP {r.status_code} {r.text[:300]}")
    deadline = time.time() + 3 * 3600
    while True:
        job = S._get(jid)
        if job and job.get("status") == "cancelled":
            rc.post(f"/cancel/{jid}")
            time.sleep(2)
            if client is not None and spec["kind"] == "rig":
                S._wait_vram(client, timeout=60)        # UniRig's process may still hold the card for a moment
            rig_cleanup(jid)
            raise S.JobCancelled()
        st = rc.get(f"/status/{jid}")
        if st.status_code != 200:
            raise RuntimeError("the rig service lost this job (was it restarted?)")
        s = st.json()
        if s.get("state") == "done":
            res = s.get("result") or {}
            res["local"] = {k: str(work / v) for k, v in (res.get("files") or {}).items()}
            return res
        if s.get("state") in ("failed", "cancelled"):
            why = s.get("error") or s.get("state")
            tail = _log_tail(work / "job.log")
            rig_cleanup(jid)
            raise RuntimeError("rig service: " + why + (f". Last log lines: {tail}" if tail else ""))
        if job and s.get("progress"):
            S._update(jid, progress=str(s["progress"])[:300])
        if time.time() > deadline:
            rc.post(f"/cancel/{jid}")
            raise RuntimeError("the rig job took longer than 3 hours")
        time.sleep(3)


def _log_tail(path: Path, n: int = 4) -> str:
    """The last few meaningful lines of a rig job's log (errors), for the job's error message."""
    try:
        lines = [ln.strip() for ln in path.read_text(errors="replace").splitlines()[-200:]]
    except OSError:
        return ""
    lines = [ln for ln in lines if ln and not ln.startswith(("File ", "^", "~")) and "%|" not in ln]
    return " | ".join(ln[:200] for ln in lines[-n:])


_HEALTH: dict = {"at": 0.0, "v": None}


def rig_health() -> Optional[dict]:
    """The rig service's /health (cached 30 s); None when it isn't installed or doesn't answer."""
    if not RIG_URL:
        return None
    if time.time() - _HEALTH["at"] < 30:
        return _HEALTH["v"]
    try:
        v = httpx.get(f"{RIG_URL}/health", timeout=5).json()
    except Exception:  # noqa: BLE001
        v = {"ok": False}
    _HEALTH.update(at=time.time(), v=v)
    return v


def status_line() -> str:
    """For media_status: what the 3D tools can do on this server right now."""
    h = rig_health()
    if h is None:
        return ("3D tools: check_3d_model, preview_3d_model and convert_3d_model (OBJ, STL, GLB) are ready; rigging and "
                "FBX are not installed (no rig service), so rig_3d_model is refused")
    if not h.get("ok"):
        return ("3D tools: check, preview and OBJ/STL conversion are ready; the rig service (rig_3d_model, FBX) is not "
                "answering right now")
    models = h.get("models") or {}
    got = all(models.values()) if models else False
    return (f"3D tools: all ready, including rig_3d_model (UniRig {str(h.get('unirig', '?'))[:7]}, Blender "
            f"{h.get('blender', '?')}) and FBX" + ("" if got else "; the rigging models download on the first rig job "
                                                  "(about 2 GB, a few extra minutes)")
            + (f"; busy with job {h['busy']}" if h.get("busy") else ""))


def rig_cleanup(jid: str) -> None:
    try:
        httpx.delete(f"{RIG_URL}/job/{jid}", timeout=20)
    except Exception:  # noqa: BLE001
        pass
    shutil.rmtree(RIG_DIR / "work" / jid, ignore_errors=True)


# ================================================================== job runners
def _base(job: dict, jid: str) -> str:
    return f"{job['name']}_{jid[:8]}"


def _records(job: dict, files: dict, **extra) -> None:
    """A job record (<stem>.json) beside every output, so the Files page links each one to its job. A .json output
    (a report) is its own record's neighbour, never overwritten."""
    seen = set()
    for key, url in files.items():
        path = S._url_to_path(url)
        if not path or path.suffix.lower() == ".json" or path.stem in seen:
            continue
        seen.add(path.stem)
        S._sidecar(path, job, part=key, **extra)


def run_check(client, jid: str) -> None:
    st = _studio()
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=S.now(), progress="reading the model")
    src = Path(p["inputs"]["model"])
    work = st._work(jid)
    try:
        if src.suffix.lower() == ".fbx":
            S._update(jid, progress="reading the FBX with Blender (rig service)")
            a = analyse(str(_as_glb(src, work)))
            a.update(file=src.name, format="fbx", bytes=src.stat().st_size)
        else:
            a = analyse(str(src))
        game, prn = verdicts(a, p.get("print_size_mm"))
        folder = S._dest(job["library"], "3d")
        base = _base(job, jid)
        files = {}
        S._update(jid, progress="drawing a thumbnail")
        png = folder / f"{base}.png"
        th = thumbnail(src, work, png)
        if th:
            files["preview_png"] = S._url(th)
        rep = folder / f"{base}_report.json"
        rep.write_text(json.dumps({"analysis": a, "game": game, "print": prn}, indent=1))
        files["report_json"] = S._url(rep)
        notes = ([f"{a['file']}: {a['triangles']:,} triangles, {a['vertices']:,} vertices, {a['parts']} part(s)"] +
                 ["Game / Roblox: " + "; ".join(game)] + ["3D printing: " + "; ".join(prn)])
        extra = {}
        if p.get("review") and src.suffix.lower() == ".glb":
            extra = _review_existing(jid, job, p["review"], src, work, folder, base, files, notes)
        _records(job, files)
        st._done(jid, job, files, png, notes=notes, model_check=a, **extra)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _review_existing(jid: str, job: dict, rv: dict, glb: Path, work: Path, folder: Path, base: str, files: dict,
                     notes: list) -> dict:
    """check_3d_model(review=true): generate_3d_model's after-build checks on a model as it is - legs, surface, and the
    16-view vision review against the drawing. Adds notes and files; -> extra job fields (qa, warning)."""
    import mesh3d
    out: dict = {}
    if rv.get("of_job"):
        notes.append(f"re-checked job {rv['of_job']} (built on Media_Gen {rv.get('of_version') or 'before 5.33.0'}) "
                     f"with the {S.SERVER_VERSION} checks; nothing was rebuilt")
    fake = {"params": {"description": rv.get("description"), "expected_legs": rv.get("expected_legs"),
                       "other_ground_contacts": rv.get("other_ground_contacts")}}
    S._update(jid, progress="tracing the legs and measuring the surface")
    chk = mesh3d.build_checks(fake, glb)
    if chk.get("note"):
        notes.append(chk["note"])
    warn = list(chk.get("problems") or [])
    rp = {"description": rv.get("description"), "expected_legs": chk.get("want"),
          "expected_parts": rv.get("expected_parts"), "other_ground_contacts": rv.get("other_ground_contacts"),
          "qa_votes": rv.get("qa_votes")}
    note, qwarn, res = mesh3d.review_model(jid, rp, glb, rv.get("drawing"), work, folder, base, files, {})
    if note:
        notes.append(note)
    elif not rv.get("drawing"):
        notes.append("no drawing to compare with (pass drawing=): the vision review was skipped; review_png has the "
                     "16 views")
    elif not str(S.vision_status() if hasattr(S, "vision_status") else "").startswith("ok"):
        notes.append("the vision model is not available: the vision review was skipped; review_png has the 16 views")
    if qwarn:
        warn.append(qwarn)
    if res is not None:
        out["qa"] = res
    if warn:
        out["warning"] = "; ".join(warn)
    return out


def run_preview(client, jid: str) -> None:
    st = _studio()
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=S.now(), progress="loading the model")
    src = Path(p["inputs"]["model"])
    work = st._work(jid)
    try:
        model = _as_glb(src, work)
        fps = 24
        frames = max(24, int(round(float(p["seconds"]) * fps)))
        shots = render(model, work / "frames", frames, int(p["size"]), p["background"], float(p["elevation"]),
                       lambda m: S._update(jid, progress=m))
        if st._cancelled(jid):
            raise S.JobCancelled()
        folder = S._dest(job["library"], "3d")
        base = _base(job, jid)
        mp4 = folder / f"{base}_turntable.mp4"
        S._update(jid, progress="encoding the video")
        S._ffmpeg_ok("-y", "-framerate", str(fps), "-i", str(work / "frames" / "frame%04d.png"), "-c:v", "libx264",
                     "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart", str(mp4),
                     what="turntable video")
        png = folder / f"{base}_preview.png"
        shutil.copyfile(shots[len(shots) // 12], png)          # a three-quarter view (30 degrees round)
        files = {"mp4": S._url(mp4), "preview_png": S._url(png)}
        S._update(jid, progress="drawing the 10-angle sheet")
        ang = angles_sheet(model, work, folder / f"{base}_angles.png")
        if ang:
            files["angles_png"] = S._url(ang)
        _records(job, files)
        st._done(jid, job, files, mp4, notes=[f"one turn in {p['seconds']:g} s at {p['size']}x{p['size']}, {fps} fps",
                                              "angles_png: the model from 10 angles (8 turns every 45 degrees, top, "
                                              "bottom); look at every angle before judging it"])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_convert(client, jid: str) -> None:
    st = _studio()
    job = S._get(jid)
    p = job["params"]
    S._update(jid, status="running", started=S.now(), progress="converting")
    src = Path(p["inputs"]["model"])
    folder = S._dest(job["library"], "3d")
    base = _base(job, jid)
    files, notes = {}, []
    work = st._work(jid)
    try:
        fmts = list(p["formats"])
        src_ext = src.suffix.lower()
        if p.get("remesh") == "quad":
            # Blender (rig service): QuadriFlow all-quad remesh + new UVs + colour/normal bake; its GLB is then the
            # source for any OBJ/STL
            want = ["glb"] + (["fbx"] if "fbx" in fmts else [])
            S._update(jid, progress="quad remesh and texture bake with Blender (rig service)")
            try:
                res = rig_run(None, jid, {"kind": "convert", "base": base, "formats": want, "remesh": "quad",
                                          "target_faces": max(100, int(p.get("remesh_triangles") or 10000) // 2),
                                          "bake_size": int(p.get("bake_size") or 1024)}, src)
                for fmt, path in sorted(res["local"].items(), key=lambda kv: kv[0] != "glb"):
                    out = folder / Path(path).name
                    shutil.copyfile(path, out)
                    files[fmt] = S._url(out)
                    if fmt == "glb":
                        src = out
                notes += res.get("notes") or []
            finally:
                rig_cleanup(jid)
        elif src_ext == ".fbx" or "fbx" in fmts:
            # Blender (rig service): FBX out, and an FBX in becomes a GLB that trimesh then reads for OBJ/STL
            want = [f for f in fmts if f == "fbx"] + (["glb"] if src_ext == ".fbx" else [])
            S._update(jid, progress="converting with Blender (rig service)")
            try:
                res = rig_run(None, jid, {"kind": "convert", "base": base, "formats": want}, src)
                for fmt, path in res["local"].items():
                    if fmt == "glb" and "glb" not in fmts:
                        work.mkdir(parents=True, exist_ok=True)
                        src = work / "from_fbx.glb"
                        shutil.copyfile(path, src)
                        continue
                    out = folder / Path(path).name
                    shutil.copyfile(path, out)
                    files[fmt] = S._url(out)
                    if fmt == "glb":
                        src = out
            finally:
                rig_cleanup(jid)
        local = [f for f in fmts if f not in files and f != "fbx"]
        if local:
            import trimesh
            from_stl = src.suffix.lower() == ".stl"

            def load():
                sc = trimesh.load(str(src), force="scene")
                return _z_to_y_up(sc) if from_stl else sc
            for fmt in local:
                S._update(jid, progress=f"writing the {fmt.upper()}")
                if fmt == "stl":
                    mesh = trimesh.util.concatenate([m for m in trimesh.load(str(src), force="scene").dump()
                                                     if isinstance(m, trimesh.Trimesh)])
                    if not from_stl:
                        mesh.apply_transform(trimesh.transformations.rotation_matrix(1.5707963267948966, [1, 0, 0]))
                        notes.append("the STL stands Z-up, as slicers expect (glTF and OBJ are Y-up)")
                    scale = float(p.get("stl_scale") or 1.0)
                    if scale != 1.0:
                        mesh.apply_scale(scale)
                        notes.append(f"STL scaled by {scale:g}")
                    out = folder / f"{base}.stl"
                    mesh.export(str(out))
                    files["stl"] = S._url(out)
                elif fmt == "obj":
                    out = folder / f"{base}_obj.zip"
                    obj_text, extra = trimesh.exchange.obj.export_obj(load(), include_texture=True, return_texture=True,
                                                                      mtl_name=f"{base}.mtl")
                    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
                        z.writestr(f"{base}.obj", obj_text)
                        for fname, data in (extra or {}).items():
                            z.writestr(fname, data)
                    files["obj_zip"] = S._url(out)
                    notes.append("the OBJ is zipped with its material (.mtl) and textures")
                elif fmt == "glb":
                    out = folder / f"{base}.glb"
                    load().export(str(out))
                    files["glb"] = S._url(out)
        if "fbx" in files:
            notes.append("FBX for Roblox Studio's 3D Importer, Blender or Unity; textures are embedded")
        _records(job, files)
        main = next(Path(S._url_to_path(u)) for u in files.values())
        st._done(jid, job, files, main, notes=notes)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_vehicle(client, jid: str) -> None:
    """build_vehicle: the rig service's Blender separates the wheels (procedural ones in cut arches), names the parts
    for Roblox and writes CarSetup.lua."""
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now(), progress="sending the model to the rig service")
    src = Path(p["inputs"]["model"])
    base = _base(job, jid)
    spec = {"kind": "vehicle", "base": base, "formats": p["formats"], **(p.get("vehicle") or {})}
    res = rig_run(None, jid, spec, src)
    folder = S._dest(job["library"], "3d")
    files = {}
    for key, path in sorted(res["local"].items(), key=lambda kv: kv[0] != "vehicle_glb"):    # the .glb first
        out = folder / Path(path).name
        shutil.copyfile(path, out)
        files[{"vehicle_glb": "glb", "vehicle_fbx": "fbx", "car_setup_lua": "lua"}.get(key, key)] = S._url(out)
    report = folder / f"{base}_vehicle_report.json"
    report.write_text(json.dumps({k: v for k, v in res.items() if k != "local"}, indent=1, default=str))
    files["vehicle_json"] = S._url(report)
    st = _studio()
    work = st._work(jid)
    try:
        glb = res["local"].get("vehicle_glb")
        if glb:
            S._update(jid, progress="drawing a thumbnail")
            th = thumbnail(Path(glb), work, folder / f"{base}_vehicle.png")
            if th:
                files["preview_png"] = S._url(th)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    rig_cleanup(jid)
    notes = list(res.get("notes") or [])
    notes.append("Parts: Body, Wheel_FL, Wheel_FR, Wheel_RL, Wheel_RR (front-left etc.; each wheel's pivot is its hub, "
                 "its axle across the car). For Roblox: import the .glb (or .fbx) with the 3D Importer in studs, keep "
                 "it as one Model, put the .lua file in it as a Script, and press Play: the script builds the "
                 "suspension, steering and drive with constraints, adds a VehicleSeat if there is none, and drives "
                 "the car from the seat. Tune it with the Model's attributes (MaxSpeed, Torque, SteerAngle, Drive, "
                 "SuspensionTravel, SpringStiffness, Friction; InvertDrive / InvertSteer if it goes the wrong way). "
                 "Set the Body's CollisionFidelity to Box or Hull in Studio. First version: check it on a test drive.")
    _records(job, files)
    S._update(jid, status="done", finished=S.now(), progress=None, files=files, notes=notes)


def run_rig(client, jid: str) -> None:
    job = S._get(jid)
    p = job["params"]
    if job["status"] != "running":
        S._update(jid, status="running", started=S.now(), progress="sending the model to the rig service")
    src = Path(p["inputs"]["model"])
    base = _base(job, jid)
    r15 = p.get("skeleton") == "r15"
    res = rig_run(client, jid, {"kind": "rig", "base": base, "seed": p["seed"], "formats": p["formats"],
                                "faces_target": 50000, "skeleton": p.get("skeleton") or "auto"}, src)
    folder = S._dest(job["library"], "3d")
    files = {}
    for key, path in sorted(res["local"].items(), key=lambda kv: kv[0] != "rigged_glb"):   # the .glb first: tools
        out = folder / Path(path).name                                                     # passed this job_id read it
        shutil.copyfile(path, out)
        files[key] = S._url(out)
    rep = res.get("report") or {}
    report = folder / f"{base}_rig.json"
    report.write_text(json.dumps(res, indent=1, default=str))
    files["rig_json"] = S._url(report)
    st = _studio()
    work = st._work(jid)
    try:
        glb = res["local"].get("rigged_glb")
        if glb:
            S._update(jid, progress="drawing a thumbnail")
            th = thumbnail(Path(glb), work, folder / f"{base}_rigged.png")
            if th:
                files["preview_png"] = S._url(th)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    rig_cleanup(jid)
    bones = rep.get("bones", 0)
    infl = max((m.get("max_influences", 0) for m in rep.get("meshes", [])), default=0)
    if r15:
        parts = (res.get("r15") or {}).get("parts") or {}
        notes = [f"skeleton: Roblox R15 ({bones} bones: Root, HumanoidRootNode and the 15 body parts), read from "
                 f"UniRig's skeleton (seed {res.get('seed')}); the model is cut into {len(parts)} body-part meshes "
                 f"(<Part>_Geo), {rep.get('triangles', 0):,} triangles in all; at most {infl} bone influence"
                 f"{'' if infl == 1 else 's'} per vertex; hips at the origin"] + list(res.get("notes") or [])
        notes.append("For Roblox: import the rigged .fbx with the 3D Importer as an R15 rig (Rig Type R15 / "
                     "Rig General if it asks); Roblox's R15 animations and the Animation Editor's R15 tools then "
                     "work on it. Check that the body-part names and the facing direction came through, and scale it "
                     "in the importer if needed (it is about one unit tall). If a limb went to the wrong body part, run "
                     f"again with another seed. preview_3d_model or check_3d_model with job_id '{jid}' reads the .glb.")
    else:
        notes = [f"skeleton: {bones} bones (UniRig, seed {res.get('seed')}); at most {infl} bone influence"
                 f"{'' if infl == 1 else 's'} per vertex; {rep.get('triangles', 0):,} triangles"] + list(res.get("notes") or [])
        notes.append("For Roblox: import the rigged .fbx with the 3D Importer (it arrives as a single-mesh custom rig with "
                     "Bone instances; animate it in the Animation Editor). If a limb or the tail has no bone, run again "
                     "with another seed. For a humanoid that should play Roblox's own R15 animations, run again with "
                     "skeleton=\"r15\". The .glb is the same rig for Blender, Unity or the web; preview_3d_model or "
                     f"check_3d_model with job_id '{jid}' reads it.")
    _records(job, files, rig=rep)
    S._update(jid, status="done", finished=S.now(), files=files, progress=None, notes=notes, rig=rep)


# ================================================================== tools
DOC_CHECK = """Check a 3D model before using it in the game or printing it: triangle count per mesh, parts, holes (open
edges) and non-manifold edges, size, textures, skeleton and bone influences, with a verdict for Roblox (20,000 triangles
per mesh, maps up to 1024 px, at most 4 bone influences) and for 3D printing (closed, consistent and manifold), plus a
thumbnail. Runs on the CPU.
model: a .glb (best), .fbx, .obj or .stl: a generate_3d_model job_id, an upload:, a /files/ link or a URL.
print_size_mm: optional height to print at; the report gives the printed size and volume.
review: true also runs the checks generate_3d_model runs after a build, on this model as it is (no rebuild): legs
traced from the ground, the surface, and the 16-view review by the vision model against the drawing (heads, faces,
tails, legs, raised paws, horns, wings, ears, worn and held items, what came out different). With a generate_3d_model
job_id as model, its description, counts and drawings are used unless given here. drawing: the concept sheet or views
picture to compare with (an image ref). description, expected_legs, expected_parts, other_ground_contacts, qa_votes:
as in generate_3d_model."""

DOC_PREVIEW = """Turntable video and thumbnail of a 3D model, drawn on the CPU (the GPU stays free). Use it to show a model
in chat, in a video (edit_video) or on a page.
model: a .glb, .obj, .stl or .fbx (FBX needs the rig service): a job_id, an upload:, a /files/ link or a URL.
seconds: length of one full turn, 2-20 (default 6). size: 256-1080 px square (default 720).
elevation: camera angle from straight above, 30-100 degrees (default 72). background: hex colour (default "#2b3038")."""

DOC_CONVERT = """Convert a 3D model to other formats: "fbx" (Roblox Studio, Unity, Blender; needs the rig service),
"obj" (zipped with its material and textures), "stl" (3D printing; colours and textures are dropped) and "glb".
model: a .glb, .fbx, .obj or .stl: a job_id, an upload:, a /files/ link or a URL.
formats: one or more of "fbx", "obj", "stl", "glb". stl_scale: multiply the STL's size (for example 1000 turns metres
into millimetres for a slicer).
remesh: "none" (default) or "quad": rebuild the model as a clean all-quad mesh with even edge flow (Blender
  QuadriFlow, in the rig service), new UVs, and the original's colours and surface detail baked onto it as a colour map
  and a normal map. For models that will be edited, sculpted or animated by hand in Blender/Maya, or that deform badly
  because generated meshes are uneven triangle soup. The silhouette stays; very thin parts (whiskers, straps thinner
  than about 1/200 of the model's size) can merge or vanish, and a skeleton is removed (rig the remeshed model again).
  Takes about 1-3 minutes; the remeshed .glb is always returned.
remesh_triangles: the remeshed model's size in triangles (default 10000, i.e. about 5000 quads; Roblox's MeshPart limit
  is 20000). bake_size: the baked maps' size in pixels, 512-4096 (default 1024)."""

DOC_VEHICLE = """Turn a 3D model of a car (or kart, truck, buggy) into a Roblox-ready vehicle with separate wheels (Blender
in the rig service, about a minute, no GPU). The 3D models build one fused mesh, so this step:
- scales the car to `length` studs and stands it on the ground (front = the drawing's front view);
- finds the axles from the side profile: the wheels' ground contacts on a model built with wheels, or the empty
  wheel arches on a body built without them (best: generate_3d_model with fix_views={"all": "remove the four wheels;
  leave empty, dark wheel arches"} first);
- cuts a clean arch for each wheel (this also removes wheels fused into the body);
- adds four procedural wheels (tyre, rim with spokes, hub), each its own part with its pivot at the hub:
  Body, Wheel_FL, Wheel_FR, Wheel_RL, Wheel_RR;
- writes CarSetup.lua: a Roblox Script that, placed in the imported Model, builds springs, steering and drive with
  constraints and drives the car from a VehicleSeat (tunable with Model attributes).
Gives the vehicle .glb and .fbx, the .lua, a thumbnail and a JSON report (wheel positions and sizes).
model: the car (a generate_3d_model job_id, an upload:, a /files/ link or a URL; .glb, .fbx, .obj).
length: the car's length in studs (default 16; a Roblox character is about 5 studs tall).
front_axle, rear_axle: where the axles are, as a fraction of the length from the front (0) to the back (1), when the
  notes say the wheels were guessed or a wheel is in the wrong place. wheel_radius: as a fraction of the length
  (about 0.06-0.12). wheel_width: as a fraction of the length (default from the radius).
cut_arches: true (default). symmetrize: "off" (default), "left" or "right": copy that half of the body onto the
  other side (lettering on the other side comes out mirrored). flip: true when the front came out at the back.
rim_color, tyre_color: "#rrggbb". spokes: 0-12 (default 5)."""

DOC_RIG = """Add a skeleton and skin weights to a 3D model so it can be animated (UniRig, MIT licence, on the GPU), then
make it game-ready with Blender: at most 4 bone influences per vertex, frozen transforms and the root at the origin
(Roblox's rules). Gives a rigged .fbx for Roblox Studio's 3D Importer and a rigged .glb, plus a thumbnail and a report.
Works on characters, animals and objects with parts (best on a single character in a neutral pose). Takes a few minutes.
model: the model to rig: a generate_3d_model job_id (uses its game .glb), an upload:, a /files/ link or a URL
  (.glb, .fbx, .obj or .stl).
seed: a different seed gives a different skeleton; try another when a limb or tail has no bone.
formats: "fbx" and/or "glb" (default both).
skeleton: "auto" (default): UniRig's own skeleton, any shape (animals, objects, tails), a custom rig in Roblox.
  "r15": Roblox's standard R15 humanoid skeleton (Root, HumanoidRootNode, LowerTorso, UpperTorso, Head, upper/lower
  arms, hands, upper/lower legs, feet), so Roblox's own R15 animations and the Animation Editor's R15 tools work on it.
  Only when the user or the chat asks for R15 or Roblox's standard animations, and only for humanoids (two legs, two
  arms, a head; a tail, cape, ears or a held staff are fine and move with the body part they grow from). The model is
  also cut into the 15 R15 body-part meshes (<Part>_Geo) with the hips at the origin, as Studio's 3D Importer expects
  for an R15 rig. A model UniRig doesn't see as a humanoid is refused with the reason (try another seed)."""


def register(server) -> None:
    global S
    S = server
    S.LIGHT_WORKFLOWS.update({"model_check", "model_preview", "model_convert"})
    S.LOCAL_RUNNERS.update({"model_check": run_check, "model_preview": run_preview, "model_convert": run_convert,
                            "rig3d": run_rig, "vehicle3d": run_vehicle})
    S.MODEL_LICENSES.update({"UniRig": "MIT (code and weights)", "Blender": "GPL (used as a tool; outputs are yours)",
                             "model-viewer": "Apache-2.0", "trimesh": "MIT"})
    S.RUN_TIMEOUTS["rig3d"] = 3 * 3600
    S.RUN_TIMEOUTS["vehicle3d"] = 3600
    S.LIGHT_WORKFLOWS.add("vehicle3d")
    mcp = S.mcp

    def model_ref(model: str) -> str:
        return S._media(model, "model", "model")

    def _stem(path: str) -> str:            # "fox_3d_1a2b3c4d_detail" -> "fox_3d": the job-id tail isn't repeated
        return re.sub(r"_[0-9a-f]{8}(?:_[a-z]+)*$", "", Path(path).stem) or "model"

    @mcp.tool(description=DOC_CHECK + "\n" + S.LIBRARY_NOTE + "\nname: optional.")
    def check_3d_model(model: str, library: str, print_size_mm: Optional[float] = None, name: Optional[str] = None,
                       review: bool = False, drawing: Optional[str] = None, description: Optional[str] = None,
                       expected_legs: Optional[int] = None, expected_parts: Optional[dict] = None,
                       other_ground_contacts: Optional[int] = None, qa_votes: bool = False) -> str:
        path = model_ref(model)
        rv = None
        if review:
            src = S._get(model.strip()[:12]) if re.fullmatch(r"[0-9a-f]{12}(#\d+)?", model.strip()) else None
            sp = dict((src or {}).get("params") or {})
            par = S._get(src["parent"]) if src and src.get("parent") else None
            pp = dict((par or {}).get("params") or {})
            draw = None
            if drawing:
                draw = S._media(drawing, "image", "drawing")
            else:
                for j in (src, par):
                    u = ((j or {}).get("files") or {}).get("views_png")
                    if isinstance(u, str) and S._url_to_path(u) and Path(S._url_to_path(u)).is_file():
                        draw = str(S._url_to_path(u))
                        break
                if not draw:
                    for q in (sp, pp):
                        if q.get("views_png") and Path(q["views_png"]).is_file():
                            draw = q["views_png"]
                            break
            if expected_parts is not None and not isinstance(expected_parts, dict):
                raise ValueError('expected_parts must be an object, e.g. {"tails": 1, "horns": 2}')
            rv = {"drawing": draw,
                  "description": description if description is not None else (sp.get("description") or pp.get("description")),
                  "expected_legs": expected_legs if expected_legs is not None else
                  (sp.get("expected_legs") if sp.get("expected_legs") is not None else pp.get("expected_legs")),
                  "expected_parts": expected_parts if expected_parts is not None else
                  (sp.get("expected_parts") or pp.get("expected_parts")),
                  "other_ground_contacts": other_ground_contacts if other_ground_contacts is not None else
                  (sp.get("other_ground_contacts") if sp.get("other_ground_contacts") is not None
                   else pp.get("other_ground_contacts")),
                  "qa_votes": bool(qa_votes), "of_job": src["id"] if src else None,
                  "of_version": (src or {}).get("version")}
        if Path(path).suffix.lower() == ".fbx" and not RIG_URL:
            raise ValueError("model: reading an FBX needs the rig service (Blender), which is not installed on the media "
                             "server. Use the .glb, .obj or .stl. Nothing was queued.")
        if print_size_mm is not None:
            print_size_mm = float(S._check_range("print_size_mm", print_size_mm, 5, 2000))
        return S.submit(tool="check_3d_model", workflow="model_check", kind="model3d_check",
                        library=S._check_library(library), name=S.slug(name or _stem(path) + "_check", "check"),
                        params={"inputs": {"model": path}, "print_size_mm": print_size_mm, "seed": 0,
                                **({"review": rv} if rv else {})},
                        model_label="trimesh + model-viewer" + (" + the 3D checks and vision review" if rv else ""),
                        eta="about 2-4 minutes on the CPU and the vision model" if rv else
                        "about 10-40 seconds on the CPU")

    @mcp.tool(description=DOC_PREVIEW + "\n" + S.LIBRARY_NOTE + "\nname: optional.")
    def preview_3d_model(model: str, library: str, seconds: float = 6, size: int = 720, elevation: float = 72,
                         background: str = "#2b3038", name: Optional[str] = None) -> str:
        path = model_ref(model)
        if Path(path).suffix.lower() == ".fbx" and not RIG_URL:
            raise ValueError("model: an FBX needs the rig service, which is not installed on the media server. "
                             "Use the .glb, .obj or .stl. Nothing was queued.")
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", background or ""):
            raise ValueError('background must be a hex colour like "#2b3038"')
        params = {"inputs": {"model": path}, "seconds": float(S._check_range("seconds", seconds, 2, 20)),
                  "size": int(S._check_range("size", size, 256, 1080)) // 2 * 2,
                  "elevation": float(S._check_range("elevation", elevation, 30, 100)), "background": background,
                  "seed": 0}
        secs = int(params["seconds"] * 24 * (params["size"] / 720) ** 2 * 0.5) + 15
        return S.submit(tool="preview_3d_model", workflow="model_preview", kind="video",
                        library=S._check_library(library), name=S.slug(name or _stem(path), "model"), params=params,
                        model_label="model-viewer (Chromium, software WebGL)", eta=f"about {secs} seconds on the CPU")

    @mcp.tool(description=DOC_CONVERT + "\n" + S.LIBRARY_NOTE + "\nname: optional.")
    def convert_3d_model(model: str, library: str, formats: Optional[list[Literal["fbx", "obj", "stl", "glb"]]] = None,
                         stl_scale: float = 1.0, remesh: Literal["none", "quad"] = "none",
                         remesh_triangles: int = 10000, bake_size: int = 1024, name: Optional[str] = None) -> str:
        path = model_ref(model)
        if remesh not in ("none", "quad"):
            raise ValueError('remesh must be "none" or "quad"')
        quad = remesh == "quad"
        fmts = list(dict.fromkeys(str(f).lower().lstrip(".") for f in (formats or (["glb"] if quad else []))))
        if not fmts or any(f not in ("fbx", "obj", "stl", "glb") for f in fmts):
            raise ValueError('formats must list one or more of "fbx", "obj", "stl", "glb"')
        src_ext = Path(path).suffix.lower().lstrip(".")
        if quad:
            fmts = list(dict.fromkeys(["glb"] + fmts))
            S._check_range("remesh_triangles", remesh_triangles, 500, 200000)
            S._check_range("bake_size", bake_size, 512, 4096)
            if not RIG_URL or not (rig_health() or {}).get("ok"):
                _HEALTH["at"] = 0.0
                raise ValueError("The quad remesh uses Blender in the rig service, which is not "
                                 + ("installed on the media server (add the rig container and RIG_URL)" if not RIG_URL
                                    else "answering right now; check that the media-rig container is running")
                                 + ". Nothing was queued.")
        else:
            fmts = [f for f in fmts if f != src_ext] or fmts
        if ("fbx" in fmts or src_ext == "fbx") and not RIG_URL:
            raise ValueError("FBX conversion uses Blender in the rig service, which is not installed on the media server "
                             "(add the rig container and RIG_URL). OBJ, STL and GLB work without it. Nothing was queued.")
        if ("fbx" in fmts or src_ext == "fbx") and not (rig_health() or {}).get("ok"):
            _HEALTH["at"] = 0.0
            raise ValueError("FBX conversion uses Blender in the rig service, which is not answering right now; check that "
                             "the media-rig container is running. OBJ, STL and GLB work without it. Nothing was queued.")
        return S.submit(tool="convert_3d_model", workflow="model_convert", kind="model3d_files",
                        library=S._check_library(library),
                        name=S.slug(name or _stem(path) + ("_quad" if quad else ""), "model"),
                        params={"inputs": {"model": path}, "formats": fmts,
                                "stl_scale": float(S._check_range("stl_scale", stl_scale, 0.001, 10000)), "seed": 0,
                                "remesh": remesh, "remesh_triangles": int(remesh_triangles), "bake_size": int(bake_size)},
                        model_label=("Blender QuadriFlow + bake" if quad else "trimesh"
                                     + (" + Blender" if "fbx" in fmts or src_ext == "fbx" else "")),
                        eta="about 1-3 minutes" if quad else "about 10-60 seconds")

    @mcp.tool(description=DOC_VEHICLE + "\n" + S.LIBRARY_NOTE + "\nname: optional.")
    def build_vehicle(model: str, library: str, length: float = 16.0, front_axle: Optional[float] = None,
                      rear_axle: Optional[float] = None, wheel_radius: Optional[float] = None,
                      wheel_width: Optional[float] = None, cut_arches: bool = True,
                      symmetrize: Literal["off", "left", "right"] = "off", flip: bool = False,
                      rim_color: str = "#c8c8c8", tyre_color: str = "#1e1e1e", spokes: int = 5,
                      formats: Optional[list[Literal["glb", "fbx"]]] = None, name: Optional[str] = None) -> str:
        if not RIG_URL:
            raise ValueError("build_vehicle uses Blender in the rig service, which is not installed on the media server "
                             "(no RIG_URL). Nothing was queued.")
        if not (rig_health() or {}).get("ok"):
            _HEALTH["at"] = 0.0
            raise ValueError("The rig service (Blender) is not answering right now; check that the media-rig container "
                             "is running. Nothing was queued.")
        path = model_ref(model)
        fmts = list(dict.fromkeys(str(f).lower() for f in (formats or ["glb", "fbx"])))
        if any(f not in ("glb", "fbx") for f in fmts):
            raise ValueError('formats must be "glb" and/or "fbx"')
        if "glb" not in fmts:
            fmts.insert(0, "glb")
        for k, v in (("front_axle", front_axle), ("rear_axle", rear_axle)):
            if v is not None:
                S._check_range(k, v, 0.0, 1.0)
        if front_axle is not None and rear_axle is not None and front_axle >= rear_axle:
            raise ValueError("front_axle must be smaller than rear_axle (fractions of the length from the front)")
        if wheel_radius is not None:
            S._check_range("wheel_radius", wheel_radius, 0.02, 0.3)
        if wheel_width is not None:
            S._check_range("wheel_width", wheel_width, 0.01, 0.3)
        S._check_range("length", length, 2, 400)
        S._check_range("spokes", spokes, 0, 12)
        if symmetrize not in ("off", "left", "right"):
            raise ValueError('symmetrize must be "off", "left" or "right"')
        for k, c in (("rim_color", rim_color), ("tyre_color", tyre_color)):
            if not re.fullmatch(r"#?[0-9a-fA-F]{6}", str(c or "")):
                raise ValueError(f'{k} must be a colour like "#c8c8c8"')
        veh = {"length": float(length), "cut_arches": bool(cut_arches), "symmetrize": symmetrize, "flip": bool(flip),
               "rim_color": rim_color, "tyre_color": tyre_color, "spokes": int(spokes)}
        for k, v in (("front_axle", front_axle), ("rear_axle", rear_axle), ("wheel_radius", wheel_radius),
                     ("wheel_width", wheel_width)):
            if v is not None:
                veh[k] = float(v)
        return S.submit(tool="build_vehicle", workflow="vehicle3d", kind="model3d_files",
                        library=S._check_library(library), name=S.slug(name or _stem(path), "vehicle"),
                        params={"inputs": {"model": path}, "formats": fmts, "vehicle": veh, "seed": 0},
                        model_label="Blender (rig service)", eta="about 1-2 minutes")

    @mcp.tool(description=DOC_RIG + "\n" + S.LIBRARY_NOTE + "\nname: optional.")
    def rig_3d_model(model: str, library: str, seed: Optional[int] = None,
                     formats: Optional[list[Literal["fbx", "glb"]]] = None,
                     skeleton: Literal["auto", "r15"] = "auto", name: Optional[str] = None) -> str:
        if not RIG_URL:
            raise ValueError("Rigging is not installed on the media server: the rig service (UniRig + Blender) is not set "
                             "up (no RIG_URL). Tell the user to add the media-rig container from the media-gen install "
                             "notes. Nothing was queued.")
        h = rig_health()
        if not (h or {}).get("ok"):
            _HEALTH["at"] = 0.0                     # ask again next time
            raise ValueError("The rig service (UniRig + Blender) is not answering right now; check that the media-rig "
                             "container is running. Nothing was queued.")
        path = model_ref(model)
        fmts = list(dict.fromkeys(str(f).lower() for f in (formats or ["fbx", "glb"])))
        if any(f not in ("fbx", "glb") for f in fmts):
            raise ValueError('formats must be "fbx" and/or "glb"')
        if skeleton not in ("auto", "r15"):
            raise ValueError('skeleton must be "auto" or "r15"')
        params = {"inputs": {"model": path}, "seed": S._seed(seed), "formats": fmts, "skeleton": skeleton}
        return S.submit(tool="rig_3d_model", workflow="rig3d", kind="model3d_rig", library=S._check_library(library),
                        name=S.slug(name or _stem(path) + ("_r15" if skeleton == "r15" else "_rig"), "rig"), params=params,
                        model_label="UniRig + Blender" + (" (R15)" if skeleton == "r15" else ""),
                        eta="about 2-6 minutes" + ("" if all(((h or {}).get("models") or {"x": False}).values())
                                                   else " (this first job also downloads the rigging models, about 2 GB)"))
