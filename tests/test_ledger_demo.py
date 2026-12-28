"""The Ledger demo end to end: a live rerun of the recorded model call is
identical to the recording, and the fork with the corrected tool result
changes the outcome. Needs the ledger group: uv run --group ledger pytest."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("ledger")


def test_ledger_fork_demo(tmp_path):
    demo = Path(__file__).parent.parent / "examples" / "ledger_fork.py"
    r = subprocess.run([sys.executable, str(demo)], capture_output=True, text=True, timeout=600,
                       env={"LEDGER_DB": str(tmp_path / "runs.db"), "PATH": "/usr/bin:/bin",
                            "HOME": str(Path.home())})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "nothing changed: identical to the recording" in r.stdout
    assert "Outcome: denied -> refunded" in r.stdout
