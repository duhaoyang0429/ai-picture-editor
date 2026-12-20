"""独立进程导入回归：pytest 预先导入了 app.main，会掩盖 worker 的循环导入。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]

ENTRYPOINTS = [
    "import app.main",
    "from app.worker import WorkerSettings",
    "import app.agent",
    "import app.services.goal_agent",
    "import app.services.exports",
    "from app.services.exports import pack_deliverables",
]


def test_entrypoints_import_in_fresh_processes():
    failures = []
    for statement in ENTRYPOINTS:
        result = subprocess.run(
            [sys.executable, "-c", statement],
            cwd=str(BACKEND),
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            failures.append(f"{statement}\n{result.stderr[-1500:]}")
    assert not failures, "\n\n".join(failures)
