"""Surface quality of a built model (MG-08): crumpled, shard-like surfaces on thin layered shapes (feathers, fur, cloth).

surface_quality(glb) measures three things on the mesh, scaled by the model's height so they don't depend on its size:
- roughness: the share of edge length where neighbouring faces fold by more than 60 degrees. A smooth or gently
  faceted model stays under about 0.17; a crumpled one (feathers rebuilt as jagged shards) is near 0.4.
- thin_sheet_share: the share of the surface with a back-facing surface within 0.8 % of the height behind it (two
  sides of a sheet nearly touching). Cloth and ears give a few percent; a model rebuilt as loose sheets 0.25 and up.
- fragment_share: the share of the surface in small loose pieces (each under 0.2 % of the area).

ok is False when the surface is crumpled (roughness), with the thin-sheet share named when it is high too: retry with
a higher shape resolution or the other refiner. A high thin-sheet share alone is only reported: neat feather or cloth
plates are thin sheets too. Calibrated on batches 1 and 2 (5.31.0); see the thresholds below.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

ROUGH_ANGLE = 60.0      # degrees: a fold this sharp between neighbouring faces counts as rough
ROUGH_MAX = 0.32        # roughness above this is a crumpled surface (batches 1-2 on 5.31.0: fine <= 0.17, the
                        # goose's tidy feather plates 0.30 (passed review); crumpled: hawk 0.35, vulture and tortoise
                        # shell 0.38-0.39)
THIN_GAP = 0.008        # share of the height: a back-facing surface this close behind is a thin sheet
THIN_MAX = 0.15         # thin-sheet share above this, together with a crumpled surface, is a model rebuilt as loose
                        # shards; alone it is only reported (the goose's feathers are 47 % thin sheets and fine)
FRAG_PIECE = 0.002      # a loose piece under this share of the surface area is a fragment
SAMPLES = 4000          # faces sampled (area-weighted) for the thin-sheet test


def surface_quality(glb) -> Optional[dict]:
    """-> {roughness, thin_sheet_share, fragment_share, ok, note}, or None when the model can't be read."""
    import trimesh
    from scipy.spatial import cKDTree
    from texproject import _geometry
    try:
        pos, faces = _geometry(glb)
        m = trimesh.Trimesh(pos, faces, process=True)
    except Exception:  # noqa: BLE001
        return None
    if len(m.faces) < 10 or m.area <= 0:
        return None
    h = float(m.extents[1]) or float(max(m.extents))
    ang = m.face_adjacency_angles
    ev = m.vertices[m.face_adjacency_edges]
    el = np.linalg.norm(ev[:, 0] - ev[:, 1], axis=1)
    rough = float((el * (ang > np.radians(ROUGH_ANGLE))).sum() / max(el.sum(), 1e-12))
    C, N, A = m.triangles_center, m.face_normals, m.area_faces
    rng = np.random.default_rng(0)
    idx = rng.choice(len(C), min(SAMPLES, len(C)), replace=False, p=A / A.sum())
    near = cKDTree(C).query_ball_point(C[idx], THIN_GAP * h)
    thin = float(np.mean([any(N[j] @ N[i] < -0.7 and (C[j] - C[i]) @ N[i] < 0 for j in js)
                          for i, js in zip(idx, near)]))
    lab = trimesh.graph.connected_component_labels(m.face_adjacency, len(m.faces))
    piece = np.bincount(lab, A)
    frag = float(piece[piece < FRAG_PIECE * m.area].sum() / m.area)
    problems = []
    if rough > ROUGH_MAX:
        problems.append(f"crumpled surface (roughness {rough:.2f}, fine is under {ROUGH_MAX})")
    if thin > THIN_MAX and problems:
        problems.append(f"built as thin loose sheets ({thin:.0%} of the surface, fine is under {THIN_MAX:.0%})")
    note = (f"surface: roughness {rough:.2f}, thin sheets {thin:.0%}, loose fragments {frag:.0%}"
            + (" - " + "; ".join(problems) if problems else ""))
    return {"roughness": round(rough, 3), "thin_sheet_share": round(thin, 3), "fragment_share": round(frag, 3),
            "ok": not problems, "problems": problems, "note": note}
