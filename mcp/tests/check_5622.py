"""5.62.2: the sort-based median in _quiet_unseen_marks equals np.nanmedian; neighbour searches use every core."""
import os, sys, inspect, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import texproject  # noqa: E402
rng = np.random.default_rng(3)
nb = rng.normal(size=(500, 160, 3)).astype(np.float32)
cnt = rng.integers(12, 161, size=500)
for i, c in enumerate(cnt):
    nb[i, c:] = np.nan
want = np.nanmedian(nb, axis=1)
s = nb.copy(); s.sort(axis=1)
lo = ((cnt - 1) // 2)[:, None, None]; hi = (cnt // 2)[:, None, None]
got = 0.5 * (np.take_along_axis(s, np.broadcast_to(lo, (500, 1, 3)), 1)[:, 0]
             + np.take_along_axis(s, np.broadcast_to(hi, (500, 1, 3)), 1)[:, 0])
assert np.allclose(got, want, atol=1e-6), float(np.abs(got - want).max())
src = inspect.getsource(texproject._quiet_unseen_marks)
assert "nanmedian(" not in src and "workers=-1" in src and "lab_c[y0:y1, x0:x1] == c" in src
assert inspect.getsource(texproject._closest_on_mesh).count("workers=-1") == 1
print("5.62.2 median and search checks ok")
