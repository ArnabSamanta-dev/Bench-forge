"""Offline FastAPI TestClient unit tests for web_ui.py."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

import web_ui
from src.generator import GeneratedTaskArtifacts
from src.guardrails import GuardrailResult, ScopeMetrics
from src.ingest import FileContext, RepoMap
from src.planner import TaskPlan
from src.validator import StateCheckResult, ValidationReport


def _setup_workspace(tmp_path: Path) -> Path:
    """Create a self-contained temporary workspace with a repo and packaged task bundle."""
    (tmp_path / "repos" / "demo" / ".git").mkdir(parents=True)
    bundle_dir = tmp_path / "output_demo"
    tdir = bundle_dir / "task_001"
    (tdir / "solution").mkdir(parents=True)
    (tdir / "tests").mkdir(parents=True)

    (tdir / "task.toml").write_text(
        'schema_version = "1.4"\n'
        "[metadata]\n"
        'task_id = "task_001"\n'
        'repo_name = "demo"\n'
        f'repo_path = "{(tmp_path / "repos" / "demo").as_posix()}"\n'
        'base_commit = "1234567890abcdef1234567890abcdef12345678"\n'
        'task_type = "feature"\n'
        'target_files = ["app/calc.py"]\n'
        'test_command = "pytest -q"\n'
        'test_file = "tests/test_task_001.py"\n'
        'variation_tags = ["feature", "python"]\n',
        encoding="utf-8",
    )
    (tdir / "instruction.md").write_text("# Demo Task\n\nAdd `power(a, b)`.\n", encoding="utf-8")
    (tdir / "solution" / "patch.diff").write_text(
        "diff --git a/app/calc.py b/app/calc.py\n--- a/app/calc.py\n+++ b/app/calc.py\n@@ -1 +1,2 @@\n+def power(a, b): return a ** b\n",
        encoding="utf-8",
    )
    (tdir / "solution" / "solve.sh").write_text("#!/usr/bin/env bash\ngit apply /solution/patch.diff\n", encoding="utf-8")
    (tdir / "tests" / "test.sh").write_text("#!/usr/bin/env bash\npytest\n", encoding="utf-8")
    (tdir / "tests" / "test_task_001.py").write_text("def test_power():\n    assert True\n", encoding="utf-8")
    (tdir / "tests" / "fail_to_pass.json").write_text(
        json.dumps([{"test_id": "test_task_001::test_power", "test_file": "tests/test_task_001.py"}]),
        encoding="utf-8",
    )
    (tdir / "tests" / "pass_to_pass.json").write_text("[]\n", encoding="utf-8")

    val = ValidationReport(
        task_id="task_001",
        base_commit="1234567890abcdef1234567890abcdef12345678",
        valid=True,
        baseline_pass=True,
        patched_pass=True,
        unpatched_fail=True,
        duration_sec=1.5,
        states={
            "baseline": StateCheckResult(state="baseline", required_outcome="pass", exit_code=0, duration_sec=0.5, passed_gate=True, command="pytest -q"),
            "patched": StateCheckResult(state="patched", required_outcome="pass", exit_code=0, duration_sec=0.5, passed_gate=True, command="pytest -q"),
            "unpatched": StateCheckResult(state="unpatched", required_outcome="fail", exit_code=1, duration_sec=0.5, passed_gate=True, command="pytest -q"),
        },
    )
    (tdir / "validation_report.json").write_text(val.model_dump_json(indent=2), encoding="utf-8")

    (bundle_dir / "summary_report.json").write_text(
        json.dumps(
            {
                "repo_name": "demo",
                "repo_path": str(tmp_path / "repos" / "demo"),
                "base_commit": "1234567890abcdef1234567890abcdef12345678",
                "model_used": "gemini/gemini-3.6-flash",
                "total_generated": 1,
                "accepted_count": 1,
                "rejected_count": 0,
                "tasks": [
                    {
                        "task_id": "task_001",
                        "category": "feature",
                        "status": "ACCEPTED",
                        "guardrails_passed": True,
                        "valid": True,
                        "baseline_pass": True,
                        "patched_pass": True,
                        "unpatched_fail": True,
                        "duration_sec": 1.5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Mock Harbor nop/oracle result files on disk
    nop_dir = tmp_path / "jobs_nop" / "2026-11-27__20-00-00"
    nop_dir.mkdir(parents=True)
    (nop_dir / "result.json").write_text(
        json.dumps({"stats": {"evals": {"nop__output_demo": {"metrics": [{"mean": 0.0}]}}}}),
        encoding="utf-8",
    )
    ora_dir = tmp_path / "jobs_oracle" / "2026-11-27__20-01-00"
    ora_dir.mkdir(parents=True)
    (ora_dir / "result.json").write_text(
        json.dumps({"stats": {"evals": {"oracle__output_demo": {"metrics": [{"mean": 1.0}]}}}}),
        encoding="utf-8",
    )
    return tmp_path


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] != "running":
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_web_ui_state_and_artifact_inspector(tmp_path: Path, monkeypatch) -> None:
    ws = _setup_workspace(tmp_path)
    monkeypatch.setattr(web_ui, "BASE_DIR", ws)
    client = TestClient(web_ui.app)

    # Index serves static/index.html
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "Coding Task Factory" in root_resp.text

    # /api/state returns repos, bundles, presets, and nop/oracle refs
    state_resp = client.get("/api/state")
    assert state_resp.status_code == 200
    state = state_resp.json()
    assert state["repos"] == ["repos/demo"]
    assert state["bundles"] == ["output_demo"]
    assert state["bundle_summaries"]["output_demo"]["accepted_count"] == 1
    assert state["bundle_summaries"]["output_demo"]["nop_mean"] == 0.0
    assert state["bundle_summaries"]["output_demo"]["oracle_mean"] == 1.0
    assert "terminus-2" in state["harbor_agents"]

    # /api/bundle/{bundle}/task/{task_id} returns full artifact details
    art_resp = client.get("/api/bundle/output_demo/task/task_001")
    assert art_resp.status_code == 200
    art = art_resp.json()
    assert art["task_id"] == "task_001"
    assert "Demo Task" in art["instruction_md"]
    assert "git apply" in art["solve_sh"]
    assert "+def power" in art["patch_diff"]
    assert len(art["fail_to_pass"]) == 1


def test_web_ui_clone_generate_and_eval_batch(tmp_path: Path, monkeypatch) -> None:
    ws = _setup_workspace(tmp_path)
    monkeypatch.setattr(web_ui, "BASE_DIR", ws)
    client = TestClient(web_ui.app)

    # 1. Mock POST /api/clone
    monkeypatch.setattr(
        web_ui.factory,
        "clone_github_repo",
        lambda url, repos_dir: (repos_dir / "cloned_repo"),
    )
    (ws / "repos" / "cloned_repo").mkdir(parents=True)
    clone_resp = client.post("/api/clone", json={"url": "https://github.com/org/cloned_repo"})
    assert clone_resp.status_code == 200
    assert clone_resp.json()["repo"] == "repos/cloned_repo"

    # 2. Mock POST /api/generate background pipeline
    fake_repo_map = RepoMap(
        repo_name="demo",
        repo_path=str(ws / "repos" / "demo"),
        base_commit="1234567890abcdef1234567890abcdef12345678",
        is_clean=True,
        test_framework="pytest",
        test_command="pytest -q",
        test_directories=["tests"],
        test_files=["tests/test_demo.py"],
        source_files=["app/calc.py"],
        files=[FileContext(path="app/calc.py", language="python", line_count=10, source_preview="")],
    )
    fake_plan = TaskPlan(
        task_id="task_001",
        title="Add feature",
        category="feature",
        target_files=["app/calc.py"],
        target_symbols=["add"],
        test_file="tests/test_task_001.py",
        rationale="r",
        objective="o",
    )
    fake_artifacts = GeneratedTaskArtifacts(
        task_id="task_001",
        instruction_md="# Feature\n",
        patch_diff="diff --git a/a.py b/a.py\n",
        test_file_path="tests/test_task_001.py",
        test_content="def test_x(): pass\n",
        model_used="gemini/gemini-3.6-flash",
        attempts=1,
        patch_check_passed=True,
    )
    fake_guard = GuardrailResult(
        passed=True,
        violations=[],
        metrics=ScopeMetrics(changed_file_count=1, added_lines=1, removed_lines=0, total_diff_lines=1),
    )
    fake_val = ValidationReport(
        task_id="task_001",
        base_commit="1234567890abcdef1234567890abcdef12345678",
        valid=True,
        baseline_pass=True,
        patched_pass=True,
        unpatched_fail=True,
        duration_sec=0.5,
    )

    monkeypatch.setattr(web_ui, "ingest_repo", lambda p: fake_repo_map)
    monkeypatch.setattr(web_ui, "plan_tasks", lambda rm, count: [fake_plan])
    monkeypatch.setattr(web_ui, "generate_task", lambda rm, p, model=None: fake_artifacts)
    monkeypatch.setattr(web_ui, "check_guardrails", lambda **kw: fake_guard)
    monkeypatch.setattr(web_ui, "validate_task", lambda **kw: fake_val)
    monkeypatch.setattr(web_ui, "package_task", lambda **kw: ws / "output_demo_gen" / "task_001")

    gen_resp = client.post(
        "/api/generate",
        json={"repo": "repos/demo", "count": 1, "model": "gemini/gemini-3.6-flash", "output": "output_demo_gen"},
    )
    assert gen_resp.status_code == 200
    gen_job = _wait_for_job(client, gen_resp.json()["job_id"])
    assert gen_job["status"] == "completed"
    assert gen_job["result"] == {"output": "output_demo_gen", "accepted": 1, "total": 1}

    # 3. Mock POST /api/eval-batch background job
    monkeypatch.setattr(
        web_ui.factory,
        "run_eval_batch",
        lambda **kw: {
            "output_dir": str(ws / "output_demo"),
            "solver": kw["solver"],
            "agent": kw.get("agent"),
            "model": kw["model"],
            "total_tasks": 1,
            "passed_count": 1,
            "pass_at_1": 1.0,
            "results": [{"task_id": "task_001", "status": "PASSED", "passed": True, "reward": 1.0, "duration_sec": 0.4, "error": None}],
        },
    )
    eval_resp = client.post(
        "/api/eval-batch",
        json={"output": "output_demo", "solver": "blind-llm", "model": "gemini/gemini-3.6-flash"},
    )
    assert eval_resp.status_code == 200
    eval_job = _wait_for_job(client, eval_resp.json()["job_id"])
    assert eval_job["status"] == "completed"
    assert eval_job["result"]["pass_at_1"] == 1.0
