"""5.68.0: a new install (compose.yaml, .env.example, install.sh, install.ps1, the ComfyUI entrypoint). No Docker, no GPU:
stand-in commands play docker and nvidia-smi, and the entrypoint's download step runs on a small local repository."""
import os, re, shutil, stat, subprocess, sys, tempfile
from pathlib import Path

R = Path(__file__).resolve().parents[2]
T = Path(tempfile.mkdtemp())
read = lambda p: (R / p).read_text(encoding="utf-8")
sh, ps, compose, envx, entry = (read(p) for p in ("install.sh", "install.ps1", "compose.yaml", ".env.example", "comfyui/entrypoint.sh"))

# every name compose.yaml takes from .env is explained in .env.example, apart from two for tests and special cases
used = set(re.findall(r"\$\{([A-Z_]+)", compose))
known = set(re.findall(r"^([A-Z_]+)=", envx, re.M))
assert used - known == {"TORCH_INDEX", "COMFY_ARGS"}, used - known
assert known - used == {"COMPOSE_PROFILES"}, known - used
# both installers set only names that exist, and the same ones
s1, s2 = set(re.findall(r"set_env ([A-Z_]+)", sh)), set(re.findall(r"Set-Setting '([A-Z_]+)'", ps)) | {"LEVO_URL", "SINGER_URL", "RIG_URL", "PUPPET_URL", "SLICER_URL"}
assert s1 - {"MODELS_DIR"} == s2 and s1 <= known, (s1 ^ s2, s1 - known)
# nothing without a login is open to the network by default
assert "BIND_ADDRESS=127.0.0.1\n" in envx and "- 127.0.0.1:${COMFYUI_PORT:-8188}:8188" in compose
assert compose.count("    ports:") == 2
assert not re.search(r"^(PROMPT_LLM_KEY|GUI_PASSWORD|MCP_TOKEN)=.", envx, re.M)
# PowerShell 5.1 reads a file without a byte order mark in the local code page: ASCII only; none of version 7's operators
assert ps.isascii() and not re.search(r"\?\?|&&|\|\|", ps)
assert read(".gitattributes").count("eol=lf") == 1
assert b"\r" not in (R / "comfyui/entrypoint.sh").read_bytes()
# the add-on wheels, the pinned PyTorch and both compose files agree
wheel = next((R / "comfyui/addons/wheels").glob("cudavoxelize*")).name
ver = re.search(r"torch(\d+\.\d+)", wheel).group(1)
for text in (compose, read("compose/media-gen.example.yaml")):
    assert re.search(r"TORCH_PACKAGES: torch==" + re.escape(ver) + r"\.\d+ ", text), "torch pin and wheels differ"

# ---- entrypoint: ComfyUI goes into a folder that already holds the mounts, and an interrupted try starts over
G = {**os.environ, "GIT_CONFIG_GLOBAL": str(T / "gitconfig"), "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
     "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
repo, data = T / "repo", T / "data"
(repo / "models/checkpoints").mkdir(parents=True)
(repo / "main.py").write_text("x"); (repo / "models/checkpoints/put_here").write_text("")
for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "a"]):
    subprocess.run(["git", "-C", str(repo), *c], check=True, env=G)
a, b = entry.index("# 1. ComfyUI source"), entry.index("# 1b. the GPU")
step = f'set -euo pipefail\nDATA="{data}"; APP="$DATA/ComfyUI"; COMFYUI_REPO="{repo}"; COMFYUI_REF=""\n' + entry[a:b]
(data / "ComfyUI/models/mine").mkdir(parents=True); (data / "ComfyUI/input").mkdir()
(data / "ComfyUI/models/mine/big.safetensors").write_text("weights")
for _ in range(2):
    subprocess.run(["bash", "-c", step], check=True, env=G, capture_output=True)
    assert (data / "ComfyUI/main.py").is_file() and (data / "ComfyUI/.git").is_dir()
    assert (data / "ComfyUI/models/checkpoints/put_here").is_file()
    assert (data / "ComfyUI/models/mine/big.safetensors").read_text() == "weights"
assert not list(data.glob(".comfyui-clone.*"))
assert not subprocess.run(["git", "-C", str(data / "ComfyUI"), "diff", "--name-only"], env=G, capture_output=True, text=True).stdout

# ---- install.sh against stand-ins
B = T / "bin"; B.mkdir(); F = T / "app"; F.mkdir()
for f in ("install.sh", ".env.example", "compose.yaml"):
    shutil.copy(R / f, F / f)
def tool(name, body):
    (B / name).write_text("#!/usr/bin/env bash\n" + body); (B / name).chmod(0o755)
tool("docker", f'''echo "$*" >> "{T}/calls"
case "$*" in *MemTotal*) echo 68719476736;; *DockerRootDir*) echo /;; *Server.Version*) echo 29;; *RestartCount*) echo 0;; esac
[[ "$*" == *"--gpus all"* && -n "${{NO_TOOLKIT:-}}" ]] && {{ echo "unknown or invalid runtime name: nvidia" >&2; exit 125; }}
exit 0''')
tool("curl", "exit 0")
tool("ip", "echo '1.1.1.1 via 192.0.2.1 dev eth0 src 192.0.2.20 uid 0'")
tool("nvidia-smi", 'printf "%b" "$CARDS"')
ONE = "0, NVIDIA GeForce RTX 4060 Ti, 16380, 591.44, 8.9\\n"
TWO = "0, NVIDIA GeForce GT 1030, 2048, 591.44, 6.1\\n1, NVIDIA GeForce RTX 5080, 16303, 591.44, 12.0\\n"

def run(*args, cards=ONE, fresh=True, **env):
    if fresh and (F / ".env").exists():
        (F / ".env").unlink()
    (T / "calls").write_text("")
    r = subprocess.run(["bash", str(F / "install.sh"), *args], capture_output=True, text=True,
                       env={**os.environ, "PATH": f"{B}:{os.environ['PATH']}", "CARDS": cards, **env})
    e = dict(l.split("=", 1) for l in (F / ".env").read_text().splitlines() if re.match(r"[A-Z_]+=", l)) if (F / ".env").exists() else {}
    return r.returncode, r.stdout + r.stderr, e, (T / "calls").read_text()

rc, out, e, calls = run("--check")
assert rc == 0 and not e and "compose up" not in calls, out
rc, out, e, calls = run()
assert rc == 0 and "== Ready" in out and "compose up -d --build" in calls, out
assert (e["GPU_ID"], e["LEVO_CUDA_ARCH"], e["BIND_ADDRESS"], e["COMPOSE_PROFILES"]) == ("0", "89", "127.0.0.1", ""), e
assert stat.S_IMODE((F / ".env").stat().st_mode) == 0o600
rc, out, e, _ = run("puppet", "singer", cards=TWO)                    # the bigger card; puppet brings rig along
assert rc == 0 and e["GPU_ID"] == "1" and e["LEVO_CUDA_ARCH"] == "120" and "RTX 50" in out, (out, e)
assert e["COMPOSE_PROFILES"] == "rig,puppet,singer" and e["PUPPET_URL"] == "http://puppet:8199" and e["LEVO_URL"] == "", e
text = (F / ".env").read_text().replace("PROMPT_LLM_KEY=", "PROMPT_LLM_KEY=" + "a&b\\1c")      # made up; apart, so that the package scan for real keys stays strict
(F / ".env").write_text(text)
rc, out, e, _ = run("levo", "rig", cards=TWO, fresh=False)              # again: nothing doubled, own lines kept
assert e["COMPOSE_PROFILES"] == "rig,puppet,singer,levo" and e["PROMPT_LLM_KEY"] == "a&b\\1c", e
rc, out, e, _ = run("--lan", fresh=False)
assert rc == 0 and e["BIND_ADDRESS"] == "0.0.0.0" and len(e["GUI_PASSWORD"]) == 24 and len(e["MCP_TOKEN"]) == 24, (out, e)
assert e["PUBLIC_BASE_URL"] == "http://192.0.2.20:8190" and e["ALLOWED_HOSTS"].endswith(",192.0.2.20:*"), e
pw = e["GUI_PASSWORD"]
rc, out, e, _ = run("--lan", fresh=False)
assert e["GUI_PASSWORD"] == pw and pw in out                             # a second run keeps the password
rc, out, e, _ = run("--models", str(T / "big disk"))
assert rc == 0 and e["MODELS_DIR"] == str(T / "big disk"), (out, e)
# what stops it, each before anything is written or started
for args, env, words in ((("--nope",), {}, "unknown option"), ((), {"cards": "0, NVIDIA GeForce RTX 3090, 24576, 560.10, 8.6\\n"}, "580 or newer"),
                         ((), {"cards": "0, NVIDIA GeForce GTX 1080 Ti, 11264, 580.10, 6.1\\n"}, "too old"),
                         ((), {"NO_TOOLKIT": "1"}, "Container Toolkit")):
    rc, out, e, calls = run(*args, **env)
    assert rc == 1 and words in out and not e and "compose up" not in calls, (args, env, out)
shutil.rmtree(T)
print("install checks passed")
