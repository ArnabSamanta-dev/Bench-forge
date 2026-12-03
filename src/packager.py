"""Task bundle packager and run-level summary scorecard writer."""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from collections import Counter
from pathlib import Path
from typing import Literal

import tomli_w
from pydantic import BaseModel, Field

from src.generator import GeneratedTaskArtifacts
from src.planner import TaskCategory, TaskPlan
from src.validator import ValidationReport, write_validation_report


class PackagerError(RuntimeError):
    """Raised when loading or packaging a task bundle fails."""


class TaskManifest(BaseModel):
    """Schema matching output/task_XXX/task.toml from the blueprint."""

    task_id: str
    repo_name: str
    repo_path: str
    base_commit: str  # always the full 40-character SHA
    task_type: TaskCategory
    target_files: list[str]
    test_command: str
    test_file: str
    variation_tags: list[str] = Field(default_factory=list)


class LoadedTaskPackage(BaseModel):
    """In-memory representation of a packaged task under output/task_XXX/."""

    package_dir: Path
    manifest: TaskManifest
    instruction_md: str
    patch_diff: str
    test_content: str
    test_rel_path: str
    validation_report: ValidationReport | None = None


class TaskSummaryEntry(BaseModel):
    """Per-task entry inside summary_report.json."""

    task_id: str
    category: str
    status: Literal["ACCEPTED", "REJECTED"]
    guardrails_passed: bool
    valid: bool
    baseline_pass: bool = False
    patched_pass: bool = False
    unpatched_fail: bool = False
    attempts: int = 1
    duration_sec: float = 0.0
    rejection_stage: str | None = None
    rejection_reasons: list[str] = Field(default_factory=list)
    package_dir: str | None = None


class SummaryReport(BaseModel):
    """Run-level scorecard written to output/summary_report.json."""

    repo_name: str
    repo_path: str
    base_commit: str
    model_used: str
    total_generated: int
    accepted_count: int
    rejected_count: int
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    tasks: list[TaskSummaryEntry] = Field(default_factory=list)


def _resolve_full_commit(repo_path: str | Path, commit: str) -> str:
    """Expand *commit* to a full 40-character SHA using git rev-parse."""
    if len(commit) == 40 and all(c in "0123456789abcdefABCDEF" for c in commit):
        return commit.lower()
    try:
        result = subprocess.run(
            ["git", "rev-parse", commit],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return commit


def _write_harbor_files(
    task_dir: Path,
    manifest: TaskManifest,
    artifacts: GeneratedTaskArtifacts,
) -> None:
    """Write Harbor-compatible task files.

    Layout:
      environment/Dockerfile        – container definition
      environment/repo/             – clean git snapshot at base_commit
      solution/solve.sh             – oracle solution applier
      tests/test.sh                 – verifier script (writes reward to /logs/verifier/reward.txt)
      tests/<test_file.py>          – pytest verification test (already written by package_task)
      tests/fail_to_pass.json       – grading test IDs (FAIL -> PASS)
      tests/pass_to_pass.json       – regression test IDs (PASS -> PASS)
    """
    import shutil

    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)

    # Stage a clean git snapshot of the target repo at base_commit inside environment/repo
    env_repo_dir = env_dir / "repo"
    if env_repo_dir.exists():
        shutil.rmtree(env_repo_dir, ignore_errors=True)
    clone_res = subprocess.run(
        ["git", "clone", "--no-hardlinks", manifest.repo_path, str(env_repo_dir)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if clone_res.returncode == 0:
        subprocess.run(
            ["git", "checkout", manifest.base_commit],
            cwd=str(env_repo_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
    else:
        # Fallback if repo_path is not a standard git remote
        shutil.copytree(manifest.repo_path, env_repo_dir, dirs_exist_ok=True)

    # -- Dockerfile --------------------------------------------------------
    is_node_repo = (env_repo_dir / "package.json").is_file() or any(
        k in manifest.test_command for k in ("vitest", "npm ", "pnpm ", "yarn ")
    )
    is_cmake_repo = (env_repo_dir / "CMakeLists.txt").is_file() or any(
        k in manifest.test_command for k in ("ctest", "cmake")
    )

    if manifest.repo_name == "click":
        dockerfile_content = (
            "# syntax=docker/dockerfile:1\n"
            "FROM click-base:8.5.0\n"
            "\n"
            "WORKDIR /repo\n"
            "\n"
            "# Copy the repository snapshot at the pinned base commit\n"
            "COPY repo/ /repo/\n"
            "\n"
            "# Install editable package using BuildKit pip cache\n"
            "RUN --mount=type=cache,target=/root/.cache/pip \\\n"
            "    if [ -f pyproject.toml ] || [ -f setup.py ]; then pip install --no-deps -e .; fi\n"
        )
    elif is_node_repo:
        dockerfile_content = (
            "# syntax=docker/dockerfile:1\n"
            "FROM node:20-slim\n"
            "\n"
            "WORKDIR /repo\n"
            "\n"
            "# Install git (needed for git apply in solve.sh)\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends git \\\n"
            "    && rm -rf /var/lib/apt/lists/*\n"
            "\n"
            "# Copy the repository snapshot at the pinned base commit\n"
            "COPY repo/ /repo/\n"
            "\n"
            "# Mark repo as safe and configure a minimal git identity\n"
            "RUN git config --global user.email 'harbor@example.com' \\\n"
            " && git config --global user.name 'Harbor' \\\n"
            " && git config --global --add safe.directory /repo\n"
            "\n"
            "# Install Node/TypeScript dependencies\n"
            "RUN if [ -f pnpm-lock.yaml ]; then corepack enable && (pnpm install --frozen-lockfile || pnpm install); \\\n"
            "    elif [ -f package-lock.json ]; then npm ci || npm install; \\\n"
            "    elif [ -f package.json ]; then npm install; fi\n"
        )
    elif is_cmake_repo:
        dockerfile_content = (
            "# syntax=docker/dockerfile:1\n"
            "FROM gcc:13\n"
            "\n"
            "WORKDIR /repo\n"
            "\n"
            "# Install cmake and git\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends cmake git \\\n"
            "    && rm -rf /var/lib/apt/lists/*\n"
            "\n"
            "# Copy the repository snapshot at the pinned base commit\n"
            "COPY repo/ /repo/\n"
            "\n"
            "# Mark repo as safe and configure a minimal git identity\n"
            "RUN git config --global user.email 'harbor@example.com' \\\n"
            " && git config --global user.name 'Harbor' \\\n"
            " && git config --global --add safe.directory /repo\n"
            "\n"
            "# Configure and build CMake project\n"
            "RUN cmake -B build && cmake --build build -j$(nproc)\n"
        )
    else:
        dockerfile_content = (
            "# syntax=docker/dockerfile:1\n"
            "FROM python:3.12-slim\n"
            "\n"
            "WORKDIR /repo\n"
            "\n"
            "# Install git (needed for git apply in solve.sh)\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends git \\\n"
            "    && rm -rf /var/lib/apt/lists/*\n"
            "\n"
            "# Copy the repository snapshot at the pinned base commit\n"
            "COPY repo/ /repo/\n"
            "\n"
            "# Mark repo as safe and configure a minimal git identity\n"
            "RUN git config --global user.email 'harbor@example.com' \\\n"
            " && git config --global user.name 'Harbor' \\\n"
            " && git config --global --add safe.directory /repo\n"
            "\n"
            "# Install the package itself (if pyproject.toml/setup.py exists) plus pytest with BuildKit cache\n"
            "RUN --mount=type=cache,target=/root/.cache/pip \\\n"
            "    if [ -f pyproject.toml ] || [ -f setup.py ]; then pip install -e .; fi \\\n"
            " && pip install pytest\n"
        )
    (env_dir / "Dockerfile").write_text(dockerfile_content, encoding="utf-8", newline="\n")

    # -- solve.sh (oracle) -------------------------------------------------
    solve_sh = (
        "#!/usr/bin/env bash\n"
        "# Oracle: apply the reference solution patch inside the container.\n"
        "set -euo pipefail\n"
        "\n"
        "cd /repo\n"
        "git apply --whitespace=nowarn /solution/patch.diff\n"
    )
    (task_dir / "solution" / "solve.sh").write_text(solve_sh, encoding="utf-8", newline="\n")

    # -- test.sh (verifier) ------------------------------------------------
    verify_test_filename = Path(artifacts.test_file_path).name
    target_test_rel = Path(artifacts.test_file_path).as_posix()
    target_test_dir = Path(target_test_rel).parent.as_posix()
    if target_test_dir == ".":
        target_test_dir = "tests"
        target_test_rel = f"tests/{verify_test_filename}"

    if is_node_repo:
        run_test_line = (
            f"if npx vitest run {target_test_rel}; then"
            if "vitest" in manifest.test_command
            else f"if {manifest.test_command}; then"
        )
    elif is_cmake_repo:
        run_test_line = "if cmake -B build && cmake --build build -j$(nproc) && ctest --test-dir build --output-on-failure; then"
    else:
        run_test_line = f"if python -m pytest {target_test_rel} -v --tb=short; then"

    test_sh = (
        "#!/usr/bin/env bash\n"
        "# Verifier: run task tests and write reward to /logs/verifier/reward.txt\n"
        "set -uo pipefail\n"
        "\n"
        "mkdir -p /logs/verifier\n"
        "\n"
        "cd /repo\n"
        "\n"
        "# Harbor copies task tests to /tests/; stage into repo test path\n"
        f"mkdir -p {target_test_dir}\n"
        f"cp /tests/{verify_test_filename} {target_test_rel}\n"
        "\n"
        "# Run the task-specific test suite\n"
        f"{run_test_line}\n"
        "  printf '1.0' > /logs/verifier/reward.txt\n"
        "else\n"
        "  printf '0.0' > /logs/verifier/reward.txt\n"
        "fi\n"
    )
    tests_dir = task_dir / "tests"
    (tests_dir / "test.sh").write_text(test_sh, encoding="utf-8", newline="\n")

    # -- fail_to_pass.json -------------------------------------------------
    test_stem = Path(artifacts.test_file_path).stem
    test_fn_names = re.findall(r"\bdef\s+(test_[A-Za-z0-9_]+)\b", artifacts.test_content)
    if not test_fn_names and is_node_repo:
        test_fn_names = re.findall(r"""\b(?:it|test)\(\s*['"]([^'"]+)['"]""", artifacts.test_content)
    if not test_fn_names and is_cmake_repo:
        test_fn_names = [
            f"{m[0]}::{m[1]}"
            for m in re.findall(r"\b(?:JSONTEST_FIXTURE|TEST|TEST_F)\(\s*([A-Za-z0-9_]+)\s*,\s*([A-Za-z0-9_]+)\s*\)", artifacts.test_content)
        ]
    fail_to_pass = [
        {"test_id": test_stem + "::" + fn, "test_file": artifacts.test_file_path}
        for fn in test_fn_names
    ]

    # -- pass_to_pass.json (sample from existing repo tests) ---------------
    existing_test_ids: list[dict[str, str]] = []
    repo_tests_dir = Path(manifest.repo_path) / "tests"
    if repo_tests_dir.is_dir():
        for test_file in sorted(repo_tests_dir.glob("test_*.py"))[:3]:
            source = test_file.read_text(encoding="utf-8", errors="replace")
            rel_path = "tests/" + test_file.name
            stem = test_file.stem
            for fn in re.findall(r"\bdef\s+(test_[A-Za-z0-9_]+)\b", source)[:5]:
                existing_test_ids.append({"test_id": stem + "::" + fn, "test_file": rel_path})

    (tests_dir / "fail_to_pass.json").write_text(
        json.dumps(fail_to_pass, indent=2) + "\n", encoding="utf-8"
    )
    (tests_dir / "pass_to_pass.json").write_text(
        json.dumps(existing_test_ids, indent=2) + "\n", encoding="utf-8"
    )


def _write_harbor_task_toml(
    task_dir: Path,
    manifest: TaskManifest,
) -> None:
    """Write a Harbor-compatible task.toml with schema_version and proper sections.

    The file contains both:
    - Harbor's required fields (schema_version, [metadata], [environment], [verifier])
    - Our custom fields (task_id, repo_name, base_commit, etc.) under [metadata]
    """
    # Use forward slashes for repo_path to avoid TOML backslash escape issues on Windows
    repo_path_safe = manifest.repo_path.replace("\\", "/")
    test_file_safe = manifest.test_file.replace("\\", "/")

    task_toml_content = (
        'schema_version = "1.4"\n'
        "\n"
        "[metadata]\n"
        f'task_id = "{manifest.task_id}"\n'
        f'repo_name = "{manifest.repo_name}"\n'
        f'repo_path = "{repo_path_safe}"\n'
        f'base_commit = "{manifest.base_commit}"\n'
        f'task_type = "{manifest.task_type}"\n'
        f"target_files = {json.dumps(manifest.target_files)}\n"
        f'test_command = "{manifest.test_command}"\n'
        f'test_file = "{test_file_safe}"\n'
        f"variation_tags = {json.dumps(manifest.variation_tags)}\n"
        "\n"
        "[environment]\n"
        "build_timeout_sec = 600.0\n"
        "\n"
        "[verifier]\n"
        "timeout_sec = 300.0\n"
    )
    (task_dir / "task.toml").write_text(task_toml_content, encoding="utf-8")


def package_task(
    output_dir: str | Path,
    repo_name: str,
    repo_path: str | Path,
    base_commit: str,
    test_command: str,
    plan: TaskPlan,
    artifacts: GeneratedTaskArtifacts,
    validation_report: ValidationReport,
) -> Path:
    """Persist a validated task bundle into output/<task_id>/ with Harbor-ready files."""
    if not validation_report.valid:
        raise PackagerError(
            f"Refusing to package invalid task '{plan.task_id}': "
            f"{validation_report.rejection_reason}"
        )

    # Ensure base_commit is the full 40-character SHA
    full_commit = _resolve_full_commit(repo_path, base_commit)

    task_dir = Path(output_dir) / plan.task_id
    solution_dir = task_dir / "solution"
    tests_dir = task_dir / "tests"
    solution_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    test_filename = Path(artifacts.test_file_path).name
    manifest = TaskManifest(
        task_id=plan.task_id,
        repo_name=repo_name,
        repo_path=str(Path(repo_path).resolve()),
        base_commit=full_commit,
        task_type=plan.category,
        target_files=plan.target_files,
        test_command=test_command,
        test_file=artifacts.test_file_path,
        variation_tags=plan.variation_tags,
    )

    # Write Harbor-compatible task.toml
    _write_harbor_task_toml(task_dir, manifest)

    (task_dir / "instruction.md").write_text(
        artifacts.instruction_md,
        encoding="utf-8",
    )
    (solution_dir / "patch.diff").write_text(
        artifacts.patch_diff,
        encoding="utf-8",
    )
    (tests_dir / test_filename).write_text(
        artifacts.test_content,
        encoding="utf-8",
    )
    write_validation_report(validation_report, task_dir / "validation_report.json")
    _write_harbor_files(task_dir, manifest, artifacts)
    return task_dir


def load_packaged_task(
    task_id: str, output_dir: str | Path = "output"
) -> LoadedTaskPackage:
    """Load an existing packaged task directory from output/<task_id>/."""
    task_dir = Path(output_dir) / task_id
    manifest_path = task_dir / "task.toml"
    instr_path = task_dir / "instruction.md"
    patch_path = task_dir / "solution" / "patch.diff"

    if not task_dir.is_dir() or not manifest_path.is_file():
        raise PackagerError(f"Packaged task '{task_id}' not found at {task_dir}")
    if not instr_path.is_file() or not patch_path.is_file():
        raise PackagerError(f"Incomplete task package at {task_dir}")

    with manifest_path.open("rb") as f:
        raw = tomllib.load(f)

    # Support both flat format (legacy) and [metadata]-nested Harbor format
    meta = dict(raw.get("metadata", raw))
    # Restore OS-native path separators when reading back (task.toml uses forward slashes)
    import os as _os
    if "repo_path" in meta:
        meta["repo_path"] = _os.path.normpath(meta["repo_path"])
    manifest = TaskManifest.model_validate(meta)

    test_filename = Path(manifest.test_file).name
    test_path = task_dir / "tests" / test_filename
    if not test_path.is_file():
        candidates = list((task_dir / "tests").glob("test_*.py"))
        if not candidates:
            raise PackagerError(f"No verification test file found in {task_dir / 'tests'}")
        test_path = candidates[0]

    val_path = task_dir / "validation_report.json"
    validation_report = None
    if val_path.is_file():
        validation_report = ValidationReport.model_validate_json(
            val_path.read_text(encoding="utf-8")
        )

    return LoadedTaskPackage(
        package_dir=task_dir,
        manifest=manifest,
        instruction_md=instr_path.read_text(encoding="utf-8"),
        patch_diff=patch_path.read_text(encoding="utf-8"),
        test_content=test_path.read_text(encoding="utf-8"),
        test_rel_path=manifest.test_file,
        validation_report=validation_report,
    )


def build_summary_report(
    repo_name: str,
    repo_path: str | Path,
    base_commit: str,
    model_used: str,
    entries: list[TaskSummaryEntry],
) -> SummaryReport:
    """Aggregate per-task results into a run-level SummaryReport."""
    accepted = sum(1 for e in entries if e.status == "ACCEPTED")
    rejected = len(entries) - accepted
    reason_counts: Counter[str] = Counter()
    for entry in entries:
        for reason in entry.rejection_reasons:
            reason_counts[reason] += 1

    return SummaryReport(
        repo_name=repo_name,
        repo_path=str(Path(repo_path).resolve()),
        base_commit=base_commit,
        model_used=model_used,
        total_generated=len(entries),
        accepted_count=accepted,
        rejected_count=rejected,
        rejection_reasons=dict(reason_counts),
        tasks=entries,
    )


def write_summary_report(
    summary: SummaryReport, output_dir: str | Path = "output"
) -> Path:
    """Write output/summary_report.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "summary_report.json"
    path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
