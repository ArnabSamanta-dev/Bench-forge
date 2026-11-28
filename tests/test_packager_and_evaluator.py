"""Unit tests for packager, blind evaluator, and Typer CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from factory import app
from src.evaluator import evaluate_task
from src.generator import GeneratedTaskArtifacts
from src.packager import (
    TaskSummaryEntry,
    build_summary_report,
    load_packaged_task,
    package_task,
    write_summary_report,
)
from src.planner import TaskPlan
from src.validator import validate_task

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

VALID_INSTRUCTION = (
    "# Power Function\n\n"
    "Add a public `power(base, exponent)` function in the calculator module "
    "that returns `base` raised to `exponent`.\n"
)


def test_package_load_and_blind_evaluate(tmp_path: Path) -> None:
    val_report = validate_task(
        repo_path=SAMPLE_REPO,
        task_id="task_901",
        patch_diff=VALID_POWER_PATCH,
        test_content=VALID_POWER_TEST,
        test_rel_path="tests/test_task_901.py",
    )
    assert val_report.valid is True

    plan = TaskPlan(
        task_id="task_901",
        title="Add power function",
        category="feature",
        target_files=["app/calc.py"],
        target_symbols=["divide"],
        test_file="tests/test_task_901.py",
        rationale="Test packaging",
        objective="Add power",
        variation_tags=["feature", "python"],
    )
    artifacts = GeneratedTaskArtifacts(
        task_id="task_901",
        instruction_md=VALID_INSTRUCTION,
        patch_diff=VALID_POWER_PATCH,
        test_file_path="tests/test_task_901.py",
        test_content=VALID_POWER_TEST,
        model_used="gemini/gemini-4-hydrogen",
        attempts=1,
        patch_check_passed=True,
    )

    pkg_dir = package_task(
        output_dir=tmp_path,
        repo_name="sample_repo",
        repo_path=SAMPLE_REPO,
        base_commit=val_report.base_commit,
        test_command="pytest -q",
        plan=plan,
        artifacts=artifacts,
        validation_report=val_report,
    )
    assert (pkg_dir / "task.toml").is_file()
    assert (pkg_dir / "instruction.md").is_file()
    assert (pkg_dir / "solution" / "patch.diff").is_file()
    assert (pkg_dir / "tests" / "test_task_901.py").is_file()
    assert (pkg_dir / "validation_report.json").is_file()

    summary = build_summary_report(
        repo_name="sample_repo",
        repo_path=SAMPLE_REPO,
        base_commit=val_report.base_commit,
        model_used="gemini/gemini-4-hydrogen",
        entries=[
            TaskSummaryEntry(
                task_id="task_901",
                category="feature",
                status="ACCEPTED",
                guardrails_passed=True,
                valid=True,
                baseline_pass=True,
                patched_pass=True,
                unpatched_fail=True,
                duration_sec=val_report.duration_sec,
                package_dir=str(pkg_dir),
            )
        ],
    )
    summary_path = write_summary_report(summary, output_dir=tmp_path)
    assert json.loads(summary_path.read_text(encoding="utf-8"))["accepted_count"] == 1

    loaded = load_packaged_task("task_901", output_dir=tmp_path)

    # Confirm blind evaluator withholds solution/patch.diff and tests/test_task_901.py
    seen_prompts: list[str] = []

    def fake_eval_completion(**kwargs):
        seen_prompts.append(kwargs["messages"][1]["content"])
        return json.dumps({"patch_diff": VALID_POWER_PATCH})

    eval_res = evaluate_task(
        loaded,
        model="gemini/gemini-4-hydrogen",
        completion_fn=fake_eval_completion,
    )
    assert eval_res.status == "PASSED"
    assert eval_res.passed is True
    assert eval_res.patch_applied is True
    assert eval_res.exit_code == 0
    assert "test_power" not in seen_prompts[0]
    assert "base ** exponent" not in seen_prompts[0]

    # Confirm CLI validate command works against packaged task
    runner = CliRunner()
    cli_res = runner.invoke(
        app, ["validate", "--task-id", "task_901", "--output", str(tmp_path)]
    )
    assert cli_res.exit_code == 0
    assert "VALID" in cli_res.stdout
