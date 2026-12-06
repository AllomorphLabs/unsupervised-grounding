"""Look inside a running Python 3.14+ process without stopping it (diagnosis): its threads' stacks,
or the exact engine's decode loop's live variables (shapes, devices, the sentence and batch it
is on). Uses ``sys.remote_exec`` (PEP 768), so it needs the same Python as the target. Written
when the main pair's run looked stalled (the GPU's own utilisation reading on this laptop showed
0% while it ran).

    python scripts/diagnostics/remote_stack.py PID OUT.txt [stack|decode]
"""

import sys
import tempfile
import time
from pathlib import Path

pid, out = int(sys.argv[1]), Path(sys.argv[2]).resolve()
what = sys.argv[3] if len(sys.argv) > 3 else "stack"
STACK = f"""
import faulthandler
with open(r"{out}", "w") as fh:
    faulthandler.dump_traceback(file=fh, all_threads=True)
"""
DECODE = f'''
import sys, time
lines = []
for tid, fr in sys._current_frames().items():
    f = fr
    while f is not None:
        if f.f_code.co_name == "decode" and "exact" in f.f_code.co_filename:
            L = f.f_locals
            def d(x):
                try:
                    return f"{{tuple(x.shape)}} {{x.device}} {{x.dtype}}"
                except Exception:
                    return repr(x)[:80]
            for k in ("Tm", "Be", "B", "e0", "t", "fused"):
                if k in L:
                    lines.append(f"{{k}} = {{d(L[k])}}")
            for k in ("counts", "stats", "event_acc", "samples", "ll_out", "ll_eps"):
                lines.append(f"{{k}} given: {{L.get(k) is not None}}")
        f = f.f_back
lines.append(time.strftime("%H:%M:%S"))
open(r"{out}", "w").write("\n".join(lines))
'''
out.unlink(missing_ok=True)
with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
    fh.write(STACK if what == "stack" else DECODE)
sys.remote_exec(pid, fh.name)
for _ in range(60):
    if out.exists() and out.stat().st_size:
        break
    time.sleep(0.5)
print(
    out.read_text()
    if out.exists()
    else "no answer (is it the same Python, and running Python code?)"
)
