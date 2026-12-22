"""5.62.5: the link step in the ComfyUI entrypoint and the add-on installer: moves an old folder once, survives a new
container, and is safe to run twice."""
import os, re, subprocess, tempfile, pathlib
root = pathlib.Path(__file__).resolve().parents[2] / "comfyui"
for name in ("entrypoint.sh", "addons/install.sh"):
    src = (root / name).read_text()
    block = re.search(r"for d in \.ce:comfy-env.*?\ndone\n", src, re.S).group(0)
    t = pathlib.Path(tempfile.mkdtemp()); data = t / "data"; data.mkdir()
    block = block.replace('"/data/', f'"{data}/')
    def run(home):
        home.mkdir(exist_ok=True)
        subprocess.run(["bash", "-euo", "pipefail", "-c", block], check=True, env={**os.environ, "HOME": str(home), "DATA": str(data)})
    c1 = t / "c1"; (c1 / ".ce").mkdir(parents=True); (c1 / ".ce" / "env").write_text("x")
    run(c1); run(c1)
    assert (data / "comfy-env" / "env").read_text() == "x" and (c1 / ".ce").is_symlink(), name
    c2 = t / "c2"; run(c2)                                  # a rebuilt container finds it again
    assert (c2 / ".ce" / "env").read_text() == "x" and (c2 / ".pixi").is_symlink(), name
print("5.62.5 environment link checks ok")
