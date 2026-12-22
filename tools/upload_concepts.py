"""Upload concept sheets to Media_Gen and list their upload: references (Python 3.9+, standard library only).

The media server can't see the workstation's folders, so a sheet has to be uploaded once; the upload: reference it
gets back works in every tool (generate_3d_model's sheet=, edit_image, ...). The same file always gets the same
reference, so running this again is harmless.

    python upload_concepts.py C:\\Roblox\\AnimalUprising\\assets\\source --server http://SERVER:8190
    python upload_concepts.py ... --server http://SERVER:8190 --only characters,npcs,enemies,bosses
    python upload_concepts.py ... --server http://SERVER:8190 --queue --library game        # also queue one 3D model per sheet (slow: about
                                                                # 10-25 minutes of GPU time each, one at a time)

Writes concept_uploads.csv next to this script: folder, asset, file, upload reference (and job_id with --queue).
--server is media-gen's address as your PC reaches it (the one its console opens at)."""
from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
import urllib.request
from pathlib import Path

TYPES = ("characters", "npcs", "enemies", "bosses", "props", "environment")


def upload(server: str, path: Path, name: str) -> str:
    body = json.dumps({"files": [{"name": name, "type": "image/png",
                                  "data": base64.b64encode(path.read_bytes()).decode()}]}).encode()
    req = urllib.request.Request(f"{server}/upload", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    if not out.get("uploads"):
        raise RuntimeError("; ".join(out.get("errors") or ["no upload returned"]))
    return out["uploads"][0]["ref"]


def queue(server: str, ref: str, library: str, name: str, token: str = "") -> str:
    body = json.dumps({"args": {"sheet": ref, "library": library, "name": name}}).encode()
    headers = {"Content-Type": "application/json", "X-MG": "1"}
    if token:                 # 5.63.0: with MCP_TOKEN set on the server (and no GUI_PASSWORD) the console API asks for it
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"{server}/api/tools/generate_3d_model", data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    return out.get("text") or out.get("error") or ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="the assets\\source folder")
    ap.add_argument("--server", required=True, help="media-gen's address, e.g. http://SERVER:8190")
    ap.add_argument("--only", default=",".join(TYPES), help="folders to include, comma separated")
    ap.add_argument("--queue", action="store_true", help="also queue generate_3d_model for each sheet")
    ap.add_argument("--library", default="game")
    ap.add_argument("--token", default="", help="the server's MCP_TOKEN, if it has one (needed for --queue)")
    a = ap.parse_args()
    src = Path(a.source)
    rows = []
    for kind in [k.strip() for k in a.only.split(",") if k.strip()]:
        for f in sorted((src / kind).glob("*/concept*.png")) + sorted((src / kind).glob("*/ref/concept*.png")):
            asset = f.parent.name if f.parent.name != "ref" else f.parent.parent.name
            name = f"{asset}_{f.stem}.png"
            try:
                ref = upload(a.server, f, name)
            except Exception as exc:  # noqa: BLE001
                print(f"FAILED {f}: {exc}", file=sys.stderr)
                continue
            row = {"folder": kind, "asset": asset, "file": str(f), "ref": ref}
            if a.queue:
                reply = queue(a.server, ref, a.library, f"{asset}_{f.stem}", a.token)
                ids = [w for w in reply.replace("\n", " ").split() if len(w) == 12 and all(c in "0123456789abcdef" for c in w)]
                row["job_id"] = " ".join(ids) or reply.splitlines()[0][:200]
            rows.append(row)
            print(f"{kind:12} {asset:20} {ref}" + (f"  {row.get('job_id', '')}" if a.queue else ""))
    out = Path(__file__).with_name("concept_uploads.csv")
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["folder", "asset", "file", "ref"] + (["job_id"] if a.queue else []))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} sheets; references in {out}")


if __name__ == "__main__":
    main()
