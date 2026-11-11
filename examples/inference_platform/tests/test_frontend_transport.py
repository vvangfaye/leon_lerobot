"""Execute the actual browser transport helpers against deterministic fake clocks."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest


def test_browser_transport_behaviors() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for browser transport behavior tests")
    script = Path(__file__).with_name("frontend_transport.cjs")
    result = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    executed = re.search(r"^# tests (\d+)$", result.stdout, re.MULTILINE)
    assert executed is not None and int(executed.group(1)) >= 6, result.stdout
