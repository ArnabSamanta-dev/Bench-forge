"""Deterministic 3-state quality gate validator for generated coding tasks."""

from __future__ import annotations

import shlex
import time
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.sandbox import CommandResult, GitSandbox

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "guardrails.toml"


class StateCheckResult(BaseModel):
    """Execution receipt for a single state in the 3-state validation protocol."""

    state: Literal["baseline", "patched", "unpatched"]
    required_outcome: Literal["pass", "fail"]
    passed_gate: bool
    exit_code: int
    timed_out: bool = False
    duration_sec: float
    command: str
    stdout: str = ""
    stderr: str = ""


class ValidationReport(BaseModel):
    """Machine-readable receipt matching the blueprint validation_report.json schema."""

    task_id: str
    valid: bool
    baseline_pass: bool
    patched_pass: bool
    unpatched_fail: bool
    duration_sec: float
    base_commit: str
    rejection_reason: str | None = None
    states: dict[str, StateCheckResult] = Field(default_factory=dict)


def load_guardrails_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load guardrails configuration from TOML."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def _is_pytest_command(command: str) -> bool:
    parts = shlex.split(command)
    if not parts:
        return False
    if parts[0] in ("pytest", "py.test"):
        return True
    return len(parts) >= 3 and parts[0] in ("python", "python3") and parts[1] == "-m" and parts[2] == "pytest"


def _build_unpatched_command(test_command: str, test_rel_path: str) -> str:
    if _is_pytest_command(test_command) or "vitest" in test_command:
        return f"{test_command} {test_rel_path}"
    return test_command


def _did_unpatched_genuinely_fail(command: str, result: CommandResult) -> bool:
    if result.timed_out or result.exit_code == 0:
        return False
    if _is_pytest_command(command):
        # Pytest exit codes: 1 = test failure, 2 = collection/import error (e.g. missing symbol).
        # Reject usage/internal/no-tests-collected codes (3, 4, 5).
        return result.exit_code not in (3, 4, 5)
    return True


def _to_state_result(
    state: Literal["baseline", "patched", "unpatched"],
    required_outcome: Literal["pass", "fail"],
    passed_gate: bool,
    cmd_res: CommandResult,
) -> StateCheckResult:
    return StateCheckResult(
        state=state,
        required_outcome=required_outcome,
        passed_gate=passed_gate,
        exit_code=cmd_res.exit_code,
        timed_out=cmd_res.timed_out,
        duration_sec=cmd_res.duration_sec,
        command=cmd_res.command,
        stdout=cmd_res.stdout,
        stderr=cmd_res.stderr,
    )


def validate_task(
    repo_path: str | Path,
    task_id: str,
    patch_diff: str,
    test_content: str,
    test_rel_path: str | Path | None = None,
    base_commit: str | None = None,
    test_command: str | None = None,
    timeout_sec: int | None = None,
    config_path: str | Path | None = None,
) -> ValidationReport:
    """Run the strict 3-state validation protocol inside an isolated GitSandbox."""
    cfg = load_guardrails_config(config_path)
    exec_cfg = cfg.get("execution", {})
    effective_cmd = test_command or exec_cfg.get("default_test_command", "pytest -q")
    effective_timeout = (
        timeout_sec
        if timeout_sec is not None
        else int(exec_cfg.get("test_timeout_seconds", 60))
    )
    rel_test = Path(test_rel_path or f"tests/test_{task_id}.py").as_posix()

    total_start = time.monotonic()
    baseline_pass = False
    patched_pass = False
    unpatched_fail = False
    rejection_reason: str | None = None
    states: dict[str, StateCheckResult] = {}

    with GitSandbox(repo_path=repo_path, base_commit=base_commit) as sandbox:
        pinned_commit = sandbox.base_commit

        # State 1: Baseline Check (Original repo at base commit + existing tests -> PASS)
        res_baseline = sandbox.run_command(effective_cmd, timeout_sec=effective_timeout)
        baseline_pass = res_baseline.exit_code == 0 and not res_baseline.timed_out
        states["baseline"] = _to_state_result(
            "baseline", "pass", baseline_pass, res_baseline
        )
        if not baseline_pass:
            rejection_reason = (
                f"State 1 (Baseline) failed: exit_code={res_baseline.exit_code}, "
                f"timed_out={res_baseline.timed_out}"
            )
            return ValidationReport(
                task_id=task_id,
                valid=False,
                baseline_pass=False,
                patched_pass=False,
                unpatched_fail=False,
                duration_sec=round(time.monotonic() - total_start, 4),
                base_commit=pinned_commit,
                rejection_reason=rejection_reason,
                states=states,
            )

        # State 2: Patched Check (Base commit + solution/patch.diff + all tests -> PASS)
        patch_res = sandbox.apply_patch(patch_diff)
        if patch_res.exit_code != 0:
            states["patched"] = _to_state_result("patched", "pass", False, patch_res)
            rejection_reason = (
                f"State 2 (Patched) failed to apply patch.diff: "
                f"exit_code={patch_res.exit_code}"
            )
            return ValidationReport(
                task_id=task_id,
                valid=False,
                baseline_pass=True,
                patched_pass=False,
                unpatched_fail=False,
                duration_sec=round(time.monotonic() - total_start, 4),
                base_commit=pinned_commit,
                rejection_reason=rejection_reason,
                states=states,
            )

        sandbox.write_file(rel_test, test_content)
        patched_cmd = _build_unpatched_command(effective_cmd, rel_test)
        res_patched = sandbox.run_command(patched_cmd, timeout_sec=effective_timeout)
        patched_pass = res_patched.exit_code == 0 and not res_patched.timed_out
        states["patched"] = _to_state_result(
            "patched", "pass", patched_pass, res_patched
        )
        if not patched_pass:
            rejection_reason = (
                f"State 2 (Patched) test run failed: exit_code={res_patched.exit_code}, "
                f"timed_out={res_patched.timed_out}"
            )
            return ValidationReport(
                task_id=task_id,
                valid=False,
                baseline_pass=True,
                patched_pass=False,
                unpatched_fail=False,
                duration_sec=round(time.monotonic() - total_start, 4),
                base_commit=pinned_commit,
                rejection_reason=rejection_reason,
                states=states,
            )

        # State 3: Unpatched Check (Original repo reverted + new task test -> FAIL)
        sandbox.reset()
        sandbox.write_file(rel_test, test_content)
        unpatched_cmd = _build_unpatched_command(effective_cmd, rel_test)
        res_unpatched = sandbox.run_command(unpatched_cmd, timeout_sec=effective_timeout)
        unpatched_fail = _did_unpatched_genuinely_fail(unpatched_cmd, res_unpatched)
        states["unpatched"] = _to_state_result(
            "unpatched", "fail", unpatched_fail, res_unpatched
        )
        if not unpatched_fail:
            if res_unpatched.timed_out:
                rejection_reason = "State 3 (Unpatched) timed out."
            elif res_unpatched.exit_code == 0:
                rejection_reason = (
                    "State 3 (Unpatched) passed unexpectedly: new test does not "
                    "detect the missing behavior."
                )
            elif res_unpatched.exit_code == 5 and _is_pytest_command(unpatched_cmd):
                rejection_reason = "State 3 (Unpatched) collected zero tests (exit_code=5)."
            else:
                rejection_reason = (
                    f"State 3 (Unpatched) invalid failure mode: "
                    f"exit_code={res_unpatched.exit_code}"
                )

    valid = baseline_pass and patched_pass and unpatched_fail
    return ValidationReport(
        task_id=task_id,
        valid=valid,
        baseline_pass=baseline_pass,
        patched_pass=patched_pass,
        unpatched_fail=unpatched_fail,
        duration_sec=round(time.monotonic() - total_start, 4),
        base_commit=pinned_commit,
        rejection_reason=rejection_reason,
        states=states,
    )


def write_validation_report(
    report: ValidationReport, output_path: str | Path
) -> Path:
    """Persist a ValidationReport as formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
