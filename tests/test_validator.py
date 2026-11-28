"""Unit tests for the isolated GitSandbox and 3-state deterministic validator."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from src.validator import (
    load_guardrails_config,
    validate_task,
    write_validation_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_REPO = PROJECT_ROOT / "sample_repo"

VALID_POWER_PATCH = """diff --git a/app/calc.py b/app/calc.py
--- a/app/calc.py
+++ b/app/calc.py
@@ -26,3 +26,8 @@ def divide(a: float, b: float) -> float:
     if b == 0:
         raise ValueError("Cannot divide by zero")
     return a / b
+
+
+def power(base: float, exponent: float) -> float:
+    \"\"\"Raise base to exponent.\"\"\"
+    return base ** exponent
"""

VALID_POWER_TEST = """\"\"\"Verification test for task_001.\"\"\"

from app.calc import power


def test_power() -> None:
    assert power(2, 3) == 8
    assert power(5, 0) == 1
"""

TRIVIAL_PASSING_TEST = """\"\"\"Broken/trivial test that passes without the patch.\"\"\"

from app.calc import add


def test_trivial_always_passes() -> None:
    assert add(1, 1) == 2
"""


def _git_output(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_guardrails_config_loaded() -> None:
    cfg = load_guardrails_config()
    assert cfg["scope"]["max_changed_files"] > 0
    assert cfg["scope"]["max_diff_lines"] > 0
    assert cfg["execution"]["test_timeout_seconds"] > 0
    assert len(cfg["anti_leak"]["forbidden_leak_patterns"]) > 0
    assert cfg["models"]["default_generator_model"] == "gemini/gemini-4-hydrogen"
    assert cfg["models"]["default_evaluator_model"] == "gemini/gemini-4-hydrogen"


def test_valid_synthetic_patch_and_test(tmp_path: Path) -> None:
    head_before = _git_output(SAMPLE_REPO, "rev-parse", "HEAD")

    report = validate_task(
        repo_path=SAMPLE_REPO,
        task_id="task_001",
        patch_diff=VALID_POWER_PATCH,
        test_content=VALID_POWER_TEST,
    )

    assert report.task_id == "task_001"
    assert report.valid is True
    assert report.baseline_pass is True
    assert report.patched_pass is True
    assert report.unpatched_fail is True
    assert report.duration_sec > 0
    assert report.base_commit == head_before
    assert report.rejection_reason is None

    assert report.states["baseline"].exit_code == 0
    assert report.states["baseline"].passed_gate is True
    assert report.states["patched"].exit_code == 0
    assert report.states["patched"].passed_gate is True
    assert report.states["unpatched"].exit_code != 0
    assert report.states["unpatched"].passed_gate is True

    # Verify JSON serialization matches the blueprint validation_report.json schema
    report_file = write_validation_report(report, tmp_path / "validation_report.json")
    payload = json.loads(report_file.read_text(encoding="utf-8"))
    for key in (
        "task_id",
        "valid",
        "baseline_pass",
        "patched_pass",
        "unpatched_fail",
        "duration_sec",
    ):
        assert key in payload

    # Verify original sample_repo was not mutated and no orphan worktrees remain
    assert _git_output(SAMPLE_REPO, "rev-parse", "HEAD") == head_before
    assert _git_output(SAMPLE_REPO, "status", "--porcelain") == ""
    worktrees = _git_output(SAMPLE_REPO, "worktree", "list", "--porcelain")
    assert worktrees.count("worktree ") == 1


def test_trivial_test_rejected_at_unpatched_state() -> None:
    report = validate_task(
        repo_path=SAMPLE_REPO,
        task_id="task_002",
        patch_diff=VALID_POWER_PATCH,
        test_content=TRIVIAL_PASSING_TEST,
    )

    assert report.task_id == "task_002"
    assert report.valid is False
    assert report.baseline_pass is True
    assert report.patched_pass is True
    assert report.unpatched_fail is False
    assert report.states["unpatched"].exit_code == 0
    assert report.states["unpatched"].passed_gate is False
    assert report.rejection_reason is not None
    assert "State 3" in report.rejection_reason


def test_failing_patched_test_rejected_at_state_2() -> None:
    broken_patch = VALID_POWER_PATCH.replace("base ** exponent", "base * exponent")
    report = validate_task(
        repo_path=SAMPLE_REPO,
        task_id="task_003",
        patch_diff=broken_patch,
        test_content=VALID_POWER_TEST,
    )

    assert report.valid is False
    assert report.baseline_pass is True
    assert report.patched_pass is False
    assert report.unpatched_fail is False
    assert report.states["patched"].exit_code != 0
    assert report.states["patched"].passed_gate is False
    assert report.rejection_reason is not None
    assert "State 2" in report.rejection_reason
