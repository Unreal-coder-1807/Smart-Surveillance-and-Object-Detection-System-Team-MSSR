"""App smoke test: run app.py headlessly (Streamlit AppTest) in a subprocess, press
Process with YOLO on and off, and require the process to EXIT. A hang at exit
(e.g. the OpenCL/torch deadlock) fails this test instead of freezing the demo.

Run:  python -m pytest tests/test_app.py -v
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = r"""
import json, sys
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(sys.argv[1], default_timeout=150).run()
out = {"initial_exc": [e.value for e in at.exception]}
for yolo in (True, False):
    at.sidebar.checkbox[1].set_value(yolo)  # "YOLO object detection"
    at.sidebar.button[0].click().run()
    out[str(yolo)] = {
        "exc": [e.value for e in at.exception],
        "err": [e.value for e in at.error],
        "metrics": {m.label: m.value for m in at.metric},
    }
print("RESULT " + json.dumps(out), flush=True)
"""


def test_app_runs_and_exits():
    proc = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(ROOT / "app.py")],
        cwd=ROOT, capture_output=True, text=True, timeout=240,
    )  # TimeoutExpired here means the app hung (often at interpreter exit)
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = next(l for l in proc.stdout.splitlines() if l.startswith("RESULT "))
    import json

    out = json.loads(line[len("RESULT "):])
    assert out["initial_exc"] == []
    on, off = out["True"], out["False"]
    for run in (on, off):
        assert run["exc"] == [] and run["err"] == [], run
    assert int(on["metrics"]["Objects"]) >= 2
    assert int(on["metrics"]["Faces"]) >= 1
    assert on["metrics"]["HOG source"] == "Person ROI"
    assert off["metrics"]["Objects"] == "0"
    assert off["metrics"]["HOG source"] == "Full frame"
