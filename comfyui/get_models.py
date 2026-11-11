#!/usr/bin/env python3
"""
get_models.py - download the models a ComfyUI workflow template needs, server-side.

Reads the template JSON files that ship with ComfyUI (the comfyui_workflow_templates
packages), finds templates whose file name contains ALL the given keywords, collects
the model list embedded in them (name, url, directory), and downloads each file into
/data/ComfyUI/models/<directory>/<name>.

Usage (inside the container):
  python /data/get_models.py ace xl turbo          # list matching templates + models (dry run)
  python /data/get_models.py ace xl turbo --go     # download missing models
  python /data/get_models.py --list audio          # list template file names containing "audio"

Gated Hugging Face files: set HF_TOKEN in the environment.
"""
import glob
import json
import os
import site
import sys
import time

import requests

MODELS_ROOT = os.environ.get("COMFY_MODELS", "/data/ComfyUI/models")


def template_files():
    files = []
    for sp in site.getsitepackages():
        for pkg in glob.glob(os.path.join(sp, "comfyui_workflow_templates*")):
            files += glob.glob(os.path.join(pkg, "**", "*.json"), recursive=True)
    return sorted(set(files))


def collect_models(obj, out):
    """Walk the whole workflow JSON and pick up every {name,url,directory} entry."""
    if isinstance(obj, dict):
        if {"name", "url", "directory"} <= obj.keys() and isinstance(obj.get("url"), str):
            out[(obj["directory"], obj["name"])] = obj["url"]
        for v in obj.values():
            collect_models(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_models(v, out)


def download(url, dest):
    headers = {}
    token = os.environ.get("HF_TOKEN")
    if token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {token}"
    tmp = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as r:
        if r.status_code in (401, 403):
            raise RuntimeError(f"HTTP {r.status_code}: gated or private. Accept the license on "
                               f"Hugging Face and set HF_TOKEN, then rerun.")
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done, last = 0, 0.0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                f.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last > 5:
                    pct = f"{done * 100 / total:5.1f}%" if total else ""
                    print(f"    {done / 1e9:7.2f} GB {pct}", flush=True)
                    last = now
    os.replace(tmp, dest)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    go = "--go" in sys.argv
    files = template_files()
    if not files:
        sys.exit("No ComfyUI template JSON files found in site-packages.")

    if "--list" in sys.argv:
        kws = [a.lower() for a in args]
        for f in files:
            if all(k in os.path.basename(f).lower() for k in kws):
                print(os.path.basename(f))
        return

    if not args:
        sys.exit(__doc__)

    kws = [a.lower() for a in args]
    matches = [f for f in files if all(k in os.path.basename(f).lower() for k in kws)]
    if not matches:
        sys.exit(f"No template file name contains all of: {kws}. Try --list with fewer keywords.")

    models = {}
    print("Matching templates:")
    for f in matches:
        print("  " + os.path.basename(f))
        try:
            with open(f, encoding="utf-8") as fh:
                collect_models(json.load(fh), models)
        except (json.JSONDecodeError, UnicodeDecodeError):
            print("    (not a workflow file, skipped)")

    if not models:
        sys.exit("No embedded model list found in those templates.")

    print("\nModels:")
    for (directory, name), url in sorted(models.items()):
        dest = os.path.join(MODELS_ROOT, directory, name)
        state = "present" if os.path.exists(dest) else "MISSING"
        print(f"  [{state}] {directory}/{name}\n           {url}")

    if not go:
        print("\nDry run. Add --go to download the MISSING files.")
        return

    failed = 0
    for (directory, name), url in sorted(models.items()):
        dest = os.path.join(MODELS_ROOT, directory, name)
        if os.path.exists(dest):
            continue
        print(f"\nDownloading {directory}/{name}")
        try:
            download(url, dest)
            print("    done")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"    FAILED: {e}")
    print("\nAll downloads finished." if not failed else f"\n{failed} download(s) failed.")


if __name__ == "__main__":
    main()
