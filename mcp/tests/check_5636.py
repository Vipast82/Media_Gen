"""5.63.6: keep_small.py. Small results stay in ComfyUI's cache when RAM is short. The stand-in cache below does what
ComfyUI 0.49's RAMPressureCache.ram_release does (checked against the 0.49 source when this was written): entries of
at least min_entry_size are dropped, biggest first, until enough RAM is free."""
import collections, importlib.util, pathlib, sys

p = pathlib.Path(__file__).resolve().parents[2] / "comfyui" / "addons" / "ComfyUI-MediaGen" / "keep_small.py"
spec = importlib.util.spec_from_file_location("keep_small", p); K = importlib.util.module_from_spec(spec); spec.loader.exec_module(K)
GB, MB = 2 ** 30, 2 ** 20
_ptr = [0]


class Storage:
    def __init__(self, n):
        _ptr[0] += 1
        self.n, self.p = n, _ptr[0]
    def nbytes(self): return self.n
    def data_ptr(self): return self.p


class Tensor:
    def __init__(self, nbytes, device="cpu", storage=None):
        self._st = storage or Storage(nbytes)
        self.device = type("D", (), {"type": device})()
        self.nbytes = nbytes
    def untyped_storage(self): return self._st


class Nested:                       # comfy.nested_tensor.NestedTensor: an audio+video latent
    def __init__(self, ts):
        self.tensors, self.is_nested = list(ts), True


class Model: pass


# what counts as small
assert K.small_plain(None) and K.small_plain([[48.0], ["text"], [True, None]])
assert K.small_plain([[{"samples": Tensor(6 * MB), "noise_mask": Tensor(64 * 1024), "batch_index": [0, 1]}]])
assert K.small_plain([[{"samples": Nested([Tensor(6 * MB), Tensor(MB)])}]])                 # LTX audio+video latent
assert K.small_plain([[[Tensor(18 * MB), {"pooled_output": Tensor(4096), "guide": (1, 2.0)}]]])   # a conditioning
assert K.small_plain([[Tensor(900 * MB, "cuda")]])                                           # on the card: no RAM
assert not K.small_plain([[Tensor(300 * MB)]]) and not K.small_plain([[Tensor(200 * MB), Tensor(100 * MB)]])
st = Storage(200 * MB)
assert K.small_plain([[Tensor(200 * MB, storage=st), Tensor(200 * MB, storage=st)]])         # two views, one storage
assert not K.small_plain([[Model()]]) and not K.small_plain([[[Tensor(MB), {"control": Model()}]]])
assert K.small_plain([[Tensor(300 * MB)]], limit=512 * MB)
deep = [[0]]
for _ in range(50):
    deep = [deep]
assert K.small_plain(deep) and not K.small_plain(list(range(K.MAX_ITEMS + 5)))

Entry = collections.namedtuple("CacheEntry", "ui outputs")
avail = [5 * GB]
calls = []


class Cache:
    def __init__(self):
        self.cache = {"clip": Entry(None, [[Model()]]), "model": Entry(None, [[Model()]]),
                      "cond": Entry(None, [[[Tensor(18 * MB), {}]]]), "latent1": Entry(None, [[{"samples": Tensor(6 * MB)}]]),
                      "frames": Entry(None, [[Tensor(1300 * MB)]]), "fps": Entry(None, [[48.0]])}

    def ram_release(self, target, free_active=False, min_entry_size=0):
        calls.append((free_active, min_entry_size))
        if avail[0] >= target or not free_active:
            return 0
        freed = 0
        for key in list(self.cache):
            if avail[0] >= target:
                break
            size = sum(t.nbytes for t in _tensors(self.cache[key].outputs))
            if size < min_entry_size:
                continue
            del self.cache[key]
            freed += size
        return freed


def _tensors(o):
    if isinstance(o, Tensor):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _tensors(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _tensors(v)


# as ComfyUI does it: everything goes
c = Cache(); c.ram_release(14 * GB, free_active=True)
assert c.cache == {}
# wrapped: the models and the large tensor go, the small results stay
wrapped = K.wrap(Cache.ram_release, lambda: avail[0])
assert wrapped._mediagen
c = Cache(); wrapped(c, 14 * GB, free_active=True)
assert set(c.cache) == {"cond", "latent1", "fps"}, sorted(c.cache)
# ComfyUI's other two calls are passed on untouched
calls.clear()
c = Cache(); wrapped(c, 14 * GB, free_active=True, min_entry_size=512 * MB)
assert calls == [(True, 512 * MB)] and set(c.cache) == set(Cache().cache) - {"frames"}
c = Cache(); wrapped(c, 14 * GB)
assert len(c.cache) == 6
# enough RAM: nothing is touched
avail[0] = 20 * GB
c = Cache(); assert wrapped(c, 14 * GB, free_active=True) == 0 and len(c.cache) == 6
avail[0] = 5 * GB


# a cache that cannot be looked through: ComfyUI's own behaviour, nothing lost
class Odd(Cache):
    def __init__(self):
        super().__init__()
        self.cache = {"a": Entry(None, [[Tensor(MB)]]), "bad": type("E", (), {"outputs": property(lambda s: 1 / 0)})()}


def clear_all(self, target, free_active=False, min_entry_size=0):
    n = len(self.cache)
    self.cache.clear()
    return n


o = Odd()
assert K.wrap(clear_all, lambda: avail[0])(o, 14 * GB, free_active=True) == 2 and o.cache == {}   # no error, none kept
# ComfyUI's call fails: the small results are put back all the same
def boom(self, target, free_active=False, min_entry_size=0):
    raise RuntimeError("x")


c = Cache()
try:
    K.wrap(boom, lambda: avail[0])(c, 14 * GB, free_active=True)
except RuntimeError:
    pass
assert {"cond", "latent1", "fps"} <= set(c.cache) and len(c.cache) == 6
# the add-on installs it, and without ComfyUI it says so instead of failing
src = (p.parent / "__init__.py").read_text()
assert "_keep_small_results()" in src and "keep_small.install()" in src
assert K.install() is False
print("check_5636: all passed")
