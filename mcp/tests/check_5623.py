"""5.62.3: NumPy huge-page requests off in the images; the health note on host memory compaction."""
import os, sys, tempfile, pathlib
_t = pathlib.Path(tempfile.mkdtemp()); os.environ.update(STATE_DIR=str(_t / "s"), OUTPUT_ROOT=str(_t / "o"))
here = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(here, "..", "build"))
import server as S  # noqa: E402
vm = "compact_stall 1199398\ncompact_fail 1181001\nthp_fault_fallback 2227019\n"
dm = "always defer defer+madvise [madvise] never\n"
n = S.compaction_note(vm, dm, env="")
assert n.startswith("slow:") and "98%" in n and "NUMPY_MADVISE_HUGEPAGE=0" in n, n
assert "are off" in S.compaction_note(vm, dm, env="0")
# defer+madvise still compacts directly for madvised regions (NumPy's); only defer / never do not
assert S.compaction_note(vm, "always defer [defer+madvise] madvise never", env="").startswith("slow:")
assert S.compaction_note(vm, "always [defer] defer+madvise madvise never", env="").startswith("ok")
assert S.compaction_note("compact_stall 0\ncompact_fail 0\n", dm, env="").startswith("ok (no compaction")
assert "NUMPY_MADVISE_HUGEPAGE=0" in open(os.path.join(here, "..", "build", "Dockerfile")).read()
assert 'NUMPY_MADVISE_HUGEPAGE="${NUMPY_MADVISE_HUGEPAGE:-0}"' in open(os.path.join(here, "..", "..", "comfyui", "entrypoint.sh")).read()
print("5.62.3 compaction checks ok")
