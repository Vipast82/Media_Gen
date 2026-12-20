"""5.61.4: ComfyUI must be on the EXPECT_GPU card. After the move to the X299 board the cards enumerated in a new
order and CUDA_VISIBLE_DEVICES '0' put ComfyUI on a 2080 Ti beside Strata."""
import os, subprocess, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
tmp = Path(tempfile.mkdtemp(prefix="mg5614_"))
os.environ.update(STATE_DIR=str(tmp / "state"), OUTPUT_ROOT=str(tmp / "out"), WORKFLOW_DIR=str(REPO / "mcp" / "workflows"),
                  EXPECT_GPU="4060")
(tmp / "state" / "jobs").mkdir(parents=True)
(tmp / "out").mkdir()
sys.path.insert(0, str(REPO / "mcp" / "build"))
import server as S  # noqa: E402

ok = 0


def check(c, msg):
    global ok
    assert c, msg
    ok += 1


def stats(name):
    return {"system": {"ram_free": 60e9, "ram_total": 128e9},
            "devices": [{"name": name, "vram_total": 16e9, "torch_vram_total": 1e9, "vram_free": 15e9,
                         "torch_vram_free": 1e9}]}


wrong = stats("cuda:0 NVIDIA GeForce RTX 2080 Ti : cudaMallocAsync")
right = stats("cuda:0 NVIDIA GeForce RTX 4060 Ti : cudaMallocAsync")
check(S.wrong_gpu(wrong) == "NVIDIA GeForce RTX 2080 Ti", S.wrong_gpu(wrong))
check(S.wrong_gpu(right) is None, "the 4060 Ti passes")
check(S.wrong_gpu({}) is None, "no stats: no verdict")


class FakeClient:
    def __init__(self, st):
        self.st = st

    def get(self, url, timeout=None):
        return type("R", (), {"json": lambda _self: self.st, "status_code": 200})()


S._jobs["j1"] = {"id": "j1", "status": "running", "notes": []}
try:
    S._ram_guard(FakeClient(wrong), "j1")
    check(False, "a job must not start on the wrong card")
except RuntimeError as exc:
    check("wrong graphics card" in str(exc) and "UUID" in str(exc), str(exc))
S._ram_guard(FakeClient(right), "j1")
check(True, "the right card: the job goes ahead")
S.EXPECT_GPU = ""
check(S.wrong_gpu(wrong) is None, "EXPECT_GPU empty: no check")
S.EXPECT_GPU = "4060"

# the ComfyUI entrypoint guard checks the CUDA_VISIBLE_DEVICES card, not nvidia-smi's first card
src = (REPO / "comfyui" / "entrypoint.sh").read_text()
a = src.index('CUDA_PICK="${CUDA_VISIBLE_DEVICES%%,*}"')
b = src.index("    exit 1\nfi", a) + len("    exit 1\nfi")
guard = src[a:b] + "\necho STARTS\n"
fake = tmp / "bin"
fake.mkdir()
(fake / "nvidia-smi").write_text("""#!/bin/bash
cards=("0|NVIDIA GeForce RTX 2080 Ti|GPU-aaaa" "1|NVIDIA GeForce RTX 2080 Ti|GPU-bbbb" "2|NVIDIA GeForce RTX 4060 Ti|GPU-cccc")
sel=""; q=""
while [ $# -gt 0 ]; do case "$1" in -i) sel="$2"; shift;; --query-gpu=*) q="${1#--query-gpu=}";; esac; shift; done
for c in "${cards[@]}"; do IFS='|' read -r i n u <<<"$c"
  if [ -z "$sel" ] || [ "$sel" = "$i" ] || [ "$sel" = "$u" ]; then
    if [ "$q" = "name" ]; then echo "$n"; else echo "$i, $n, $u"; fi; fi; done
""")
(fake / "nvidia-smi").chmod(0o755)


def boot(cvd):
    env = dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}", EXPECT_GPU="4060", CUDA_VISIBLE_DEVICES=cvd)
    return subprocess.run(["bash", "-c", guard], capture_output=True, text=True, env=env).stdout


check("STARTS" in boot("2") and "STARTS" in boot("GPU-cccc"), "the 4060 Ti by index or UUID starts")
check("STARTS" not in boot("0") and "GPU-cccc" in boot("0"), "a 2080 Ti is refused, and the cards are listed")
check("STARTS" not in boot(""), "no CUDA_VISIBLE_DEVICES and a 2080 Ti first: refused")

print(f"check_5614: {ok} checks passed")
