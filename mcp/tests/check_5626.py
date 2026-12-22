"""5.62.6: warm_load.py with real torch and safetensors: the wrapped load gives the same weights, only what the module
takes is warmed, cold memory is recognised, and nothing it does can break a load."""
import importlib.util, logging, os, sys, tempfile, pathlib, time, types
import torch, safetensors, safetensors.torch
os.environ["MEDIAGEN_WARM_MIN_GB"] = "0.001"
p = pathlib.Path(__file__).resolve().parents[2] / "comfyui" / "addons" / "ComfyUI-MediaGen" / "warm_load.py"
spec = importlib.util.spec_from_file_location("warm_load", p); W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W)
logging.basicConfig(level=logging.INFO, format="  %(message)s")

# ---- ranges and split
x = torch.arange(3 * 5000, dtype=torch.float32)
a, b, c = x[:5000], x[5000:10000], x[10000:]
r = W.tensor_ranges([c, a, b, x[::2], torch.empty(4, device="meta"), "no", torch.zeros(0)])
assert r == [(x.data_ptr(), 60000)], r                         # merged, strided view and meta left out
for parts in (1, 3, 4, 7):
    cut = W.split([(4096 * 10, 100000), (4096 * 1000, 7), (4096 * 2000, 50001)], parts)
    flat = [seg for part in cut for seg in part]
    assert sum(n for _, n in flat) == 150008 and len(cut) <= parts + 1
    covered = sorted(flat)
    merged = []
    for s, n in covered:
        if merged and s == merged[-1][0] + merged[-1][1]:
            merged[-1] = (merged[-1][0], merged[-1][1] + n)
        else:
            merged.append((s, n))
    assert merged == [(40960, 100000), (4096000, 7), (8192000, 50001)], merged
assert W.warm([(x.data_ptr(), 60000)]) >= 0 and not W.is_cold([(x.data_ptr(), 60000)])
print("  ranges, split ok")

# ---- a real file, loaded the way ComfyUI does without dynamic VRAM
tmp = pathlib.Path(tempfile.mkdtemp()); f = tmp / "m.safetensors"
g = torch.Generator().manual_seed(1)
want = {"a.weight": torch.randn(4096, 4096, generator=g), "a.bias": torch.randn(4096, generator=g),
        "b.weight": torch.randn(4096, 4096, generator=g), "b.bias": torch.randn(4096, generator=g),
        "other.x.weight": torch.randn(4096, 4096, generator=g)}
safetensors.torch.save_file(want, str(f))
def drop():
    fd = os.open(f, os.O_RDONLY); os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
def lazy():
    with safetensors.safe_open(str(f), framework="pt", device="cpu") as h:
        return {k: h.get_tensor(k) for k in h.keys()}
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.a = torch.nn.Linear(4096, 4096); self.b = torch.nn.Linear(4096, 4096)
mine = lambda sd: {k: v for k, v in sd.items() if not k.startswith("other")}

drop(); sd = lazy()
used = W.tensor_ranges(mine(sd).values()); rest = W.tensor_ranges([sd["other.x.weight"]])
cold = W.is_cold(used)
print(f"  after dropping the page cache the file reads as cold: {cold}")
calls = []
real_warm = W.warm
W.warm = lambda ranges, threads=W.THREADS: (calls.append(sum(n for _, n in ranges)), real_warm(ranges, threads))[1]
forced = W.sample_seconds
W.sample_seconds = lambda ranges: 1.0
assert W.install() and W.install()                              # twice: still one wrapper
assert not hasattr(torch.nn.Module.load_state_dict._mediagen_original, "_mediagen_warm")
net = Net(); t = time.time(); res = net.load_state_dict(sd, strict=False); dt = time.time() - t
assert list(res.unexpected_keys) == ["other.x.weight"] and not res.missing_keys
size = sum(v.numel() * 4 for k, v in want.items() if not k.startswith("other"))
assert calls == [size], (calls, size)                           # exactly what the module takes, once
for k in ("a.weight", "a.bias", "b.weight", "b.bias"):
    assert torch.equal(net.state_dict()[k], want[k]), k
W.sample_seconds = forced
assert not W.is_cold(used), "what was warmed is in memory now"
print(f"  hooked load ok ({size / 1e6:.0f} MB warmed, {dt:.2f} s); the unused tensor reads as cold: {W.is_cold(rest)}")

# ---- already in memory: nothing is warmed
calls.clear(); Net().load_state_dict(lazy(), strict=False); assert calls == [], calls
# ---- small loads, non-CPU tensors, odd inputs
W.sample_seconds = lambda ranges: 1.0
torch.nn.Linear(4, 4).load_state_dict({"weight": torch.zeros(4, 4), "bias": torch.zeros(4)}); assert calls == []
assert W.warm_state_dict(Net(), {"a.weight": torch.empty(4096, 4096, device="meta")}) == 0.0
assert W.warm_state_dict(Net(), None) == 0.0
# ---- dynamic VRAM on: left alone
mm = types.ModuleType("comfy.memory_management"); mm.aimdo_enabled = True
sys.modules["comfy"] = types.ModuleType("comfy"); sys.modules["comfy.memory_management"] = mm
drop(); assert W.warm_state_dict(Net(), lazy()) == 0.0 and calls == []
mm.aimdo_enabled = False
# ---- a failure while warming never breaks the load
def boom(*a, **k): raise OSError("disk went away")
W.warm = boom
net2 = Net(); net2.load_state_dict(lazy(), strict=False)
assert torch.equal(net2.a.weight, want["a.weight"])
W.warm = real_warm; W.sample_seconds = forced
# ---- the add-on's own start-up installs it, also when loaded as a plain file
torch.nn.Module.load_state_dict = torch.nn.Module.load_state_dict._mediagen_original
src = (p.parent / "__init__.py").read_text()
assert "_warm_loads()" in src and "warm_load.install()" in src
print("5.62.6 warm-load checks ok")
