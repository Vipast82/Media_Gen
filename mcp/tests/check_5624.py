"""5.62.4: adaptive ComfyUI / judge polling; quicker retry when the singer is busy."""
import os, sys, inspect, tempfile, pathlib
_t = pathlib.Path(tempfile.mkdtemp()); os.environ.update(STATE_DIR=str(_t / "s"), OUTPUT_ROOT=str(_t / "o"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import server as S  # noqa: E402
assert S._poll_gap(0) == 0.25 and S._poll_gap(10) == 0.5 and S._poll_gap(60) == 1.0 and S._poll_gap(600) == 2.0
assert "time.sleep(_poll_gap(time.time() - started))" in inspect.getsource(S._wait)
src = inspect.getsource(S._singer_score)
assert "_poll_gap(time.time() - t_judge)" in src and "time.sleep(1)" in src and "time.sleep(5)" not in src
print("5.62.4 polling checks ok")
