"""Placement check and fix (placefit.assemble_checked, 5.41.0) on synthetic characters and pictures (no GPU).

Pictures A (props on) and B (props off) are drawn from the synthetic body and props: the props where the "picture"
has them, which is not where the rules put them.
- biped, front view: the hat drawn 25 % bigger and shifted; the sack drawn in the LEFT hand though planned for the
  right. After the check: the hat within 3 % of the body's height and 12 % of its size of the drawing, the sack moved
  to hand_left (with a note), both at 95 % or better, the hat touching the head
- quadruped, side view: a canteen planned on the far flank (flank_right) but drawn on the near side: moved to
  flank_left and fitted
- the vision model (stub), for an item with no outline in the picture (A = B): "move up, some" (match 60) on the
  first look, 95 on the second: moved up 5 % of the body's height once, then accepted; 2 tries
- the vision model scoring a measured-right item 20: the outline it was fitted to is dropped (outline_dropped) and the
  item goes back to the rule placement
- no pictures: the same as attach.assemble, with a note that the placement was not checked

Run: python3 mcp/tests/check_placefit.py"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "build"))
sys.path.insert(0, str(HERE))
import attach as A  # noqa: E402
import placefit as F  # noqa: E402
import texproject as T  # noqa: E402
from check_attach import make_biped, make_props, make_quad  # noqa: E402

BODY_RGB, WHITE = (150, 105, 70), (255, 255, 255)


def draw(body_mesh, props: list, view: str, out: Path, s: float = 700.0) -> Path:
    """An orthographic picture: the body brown, each (mesh, M, colour) prop in its colour, on white."""
    right, down, toward = T._basis(view)
    Vs, Fs, cols = [body_mesh.vertices], [body_mesh.faces], [np.tile(BODY_RGB, (len(body_mesh.faces), 1))]
    off = len(body_mesh.vertices)
    for mesh, M, col in props:
        Vs.append(A._apply(M, mesh.vertices))
        Fs.append(mesh.faces + off)
        cols.append(np.tile(col, (len(mesh.faces), 1)))
        off += len(mesh.vertices)
    V, Fc, C = np.vstack(Vs), np.vstack(Fs), np.vstack(cols)
    xy = np.stack([V @ right, V @ down], axis=1)
    bxy = np.stack([body_mesh.vertices @ right, body_mesh.vertices @ down], axis=1)
    lo, hi = bxy.min(axis=0), bxy.max(axis=0)        # framed on the body: A and B line up, as Klein's edit keeps them
    t = np.array([512.0, 512.0]) - s * (lo + hi) / 2
    ids = T._render(xy * s + t, -(V @ toward), Fc, 1024)[0]
    img = np.full((1024, 1024, 3), WHITE, np.uint8)
    img[ids >= 0] = C[ids[ids >= 0]]
    Image.fromarray(img).save(out)
    return out


def rule_matrix(body, plan, part):
    B, pts, fail, info = A._analyse(body, plan)
    P = A.Prop(part["glb"])
    return A._place(B, P, dict(part), pts, info, [])["matrix"], P


def shifted(M, P, move, scale):
    return A._move(F._scaled(P, M, scale), move)


def main() -> None:
    t0 = time.time()
    ok = True
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        props = make_props(d)
        # ------------------------------------------------------------------ biped, front view
        body, m = make_biped(d / "biped.glb")
        H = float(np.ptp(m.vertices[:, 1]))
        hat = {"glb": props["fedora"], "name": "fedora", "attach": "head_top", "kind": "hat"}
        sack = {"glb": props["sack"], "name": "sack", "attach": "hand_right", "kind": "held", "rel_height": 0.25}
        Mh, Ph = rule_matrix(body, "biped", hat)
        true_h = shifted(Mh, Ph, [0.04 * H, 0.03 * H, 0.0], 1.25)
        Ms, Ps = rule_matrix(body, "biped", dict(sack, attach="hand_left"))
        draw(m, [(Ph.mesh, true_h, (20, 20, 20)), (Ps.mesh, Ms, (200, 40, 40))], "front", d / "a.png")
        draw(m, [], "front", d / "b.png")
        res = F.assemble_checked(body, [hat, sack], d / "out.glb", "biped", a_png=d / "a.png", b_png=d / "b.png",
                                 view="front")
        P = {r["name"]: r for r in res["placed"]}
        ch = res["checked"]
        want_c = F._centre(Ph, true_h)
        got_c = np.array(P["fedora"]["centre"])
        if np.linalg.norm((want_c - got_c)[:2]) > 0.03 * H:
            ok = False
            print("FAIL hat not where the picture has it:", want_c, got_c)
        f = P["fedora"]["scale"] / float(np.cbrt(abs(np.linalg.det(true_h[:3, :3]))))
        if abs(f - 1) > 0.12:
            ok = False
            print("FAIL hat size off the picture's:", f)
        if not P["fedora"]["touching"]:
            ok = False
            print("FAIL hat floats:", P["fedora"]["gap"])
        if P["sack"]["attach"] != "hand_left" or not any("sack: moved from hand_right to hand_left" in n
                                                          for n in res["notes"]):
            ok = False
            print("FAIL sack not moved to the hand the picture shows:", P["sack"]["attach"], res["notes"])
        for nm in ("fedora", "sack"):
            if not ch.get(nm) or (ch[nm]["acc"] or 0) < F.ACCEPT:
                ok = False
                print("FAIL accuracy under 95 %:", nm, ch.get(nm))
        # ------------------------------------------------------------------ quadruped, side view
        qbody, qm = make_quad(d / "quad.glb")
        can = {"glb": props["canteen"], "name": "canteen", "attach": "flank_right", "kind": "worn_side"}
        Mc, Pc = rule_matrix(qbody, "quadruped", dict(can, attach="flank_left"))
        Hq = float(np.ptp(qm.vertices[:, 1]))
        true_c = A._move(Mc, [0.0, 0.04 * Hq, 0.05 * Hq])
        draw(qm, [(Pc.mesh, true_c, (230, 200, 30))], "left", d / "qa.png")
        draw(qm, [], "left", d / "qb.png")
        res = F.assemble_checked(qbody, [can], d / "qout.glb", "quadruped", a_png=d / "qa.png", b_png=d / "qb.png",
                                 view="left")
        r = res["placed"][0]
        if r["attach"] != "flank_left" or (res["checked"]["canteen"]["acc"] or 0) < F.ACCEPT:
            ok = False
            print("FAIL canteen not moved to the near flank and fitted:", r["attach"], res["checked"])
        if np.linalg.norm((F._centre(Pc, true_c) - np.array(r["centre"]))[1:]) > 0.03 * Hq:
            ok = False
            print("FAIL canteen not where the picture has it:", F._centre(Pc, true_c), r["centre"])
        # ------------------------------------------------------------------ the vision model (stubs)
        draw(m, [], "front", d / "same.png")
        looks = []

        def render(glb, png, view):
            Image.new("RGB", (64, 64), "white").save(png)
            return png

        def llm_up(system, content, max_tokens, temperature):
            looks.append(1)
            if len(looks) == 1:
                return {"items": [{"name": "fedora", "match": 60, "move": [["up", "some"]], "size": "same",
                                   "turn": "same"}]}
            return {"items": [{"name": "fedora", "match": 95, "move": [], "size": "same", "turn": "same"}]}
        res = F.assemble_checked(body, [hat], d / "v.glb", "biped", a_png=d / "same.png", b_png=d / "same.png",
                                 view="front", llm=llm_up, render=render)
        c = res["checked"]["fedora"]
        dy = res["placed"][0]["centre"][1] - F._centre(Ph, Mh)[1]
        if c["tries"] != 2 or c["vision"] != 95 or not (0.03 * H < dy < 0.07 * H):
            ok = False
            print("FAIL vision correction not applied once then accepted:", c, dy / H)

        def llm_bad(system, content, max_tokens, temperature):
            return {"items": [{"name": "fedora", "match": 20, "move": [], "size": "same", "turn": "same"}]}
        res = F.assemble_checked(body, [hat], d / "x.glb", "biped", a_png=d / "a.png", b_png=d / "b.png",
                                 view="front", llm=llm_bad, render=render, tries=3)
        c = res["checked"]["fedora"]
        back = np.linalg.norm(np.array(res["placed"][0]["centre"]) - F._centre(Ph, Mh))
        if not c.get("outline_dropped") or back > 1e-3:
            ok = False
            print("FAIL a measured item the vision model scores 20 kept its outline:", c, back)
        # ------------------------------------------------------------------ no pictures
        res = F.assemble_checked(body, [hat], d / "n.glb", "biped")
        if not any("not checked" in n for n in res["notes"]) or res["checked"]:
            ok = False
            print("FAIL without pictures:", res["notes"], res["checked"])
        if not Path(d / "n.glb").is_file():
            ok = False
            print("FAIL no output GLB")
    print(f"placefit {'ok' if ok else 'FAILED'} ({time.time() - t0:.0f}s)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
