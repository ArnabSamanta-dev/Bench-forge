"""Unit tests for repository ingestion, task planning, generator retry, and guardrails."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from src.generator import generate_task
from src.guardrails import check_guardrails
from src.ingest import ingest_repo
from src.planner import plan_tasks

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

VALID_INSTRUCTION = (
    "# Power Function\n\n"
    "Implement a public `power(base, exponent)` function in the calculator module "
    "that returns `base` raised to `exponent`.\n"
)

VALID_TEST = """\"\"\"Verification test for task_001.\"\"\"

from app.calc import power


def test_power() -> None:
    assert power(2, 3) == 8
    assert power(5, 0) == 1
"""


def test_ingest_sample_repo() -> None:
    expected_head = subprocess.run(
        ["git", "-C", str(SAMPLE_REPO), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    repo_map = ingest_repo(SAMPLE_REPO)
    assert repo_map.repo_name == "sample_repo"
    assert repo_map.base_commit == expected_head
    assert repo_map.is_clean is True
    assert repo_map.test_framework == "pytest"
    assert repo_map.test_command == "pytest -q"
    assert "app/calc.py" in repo_map.source_files
    assert "tests/test_calc.py" in repo_map.test_files

    # Ignored artifacts like __pycache__ / .pytest_cache must not appear
    all_paths = [f.path for f in repo_map.files]
    assert not any("__pycache__" in p or ".pytest_cache" in p for p in all_paths)

    calc_ctx = next(f for f in repo_map.files if f.path == "app/calc.py")
    assert calc_ctx.language == "python"
    symbol_names = [s.name for s in calc_ctx.symbols]
    assert symbol_names == ["add", "subtract", "multiply", "divide"]
    divide_sym = next(s for s in calc_ctx.symbols if s.name == "divide")
    assert divide_sym.docstring is not None
    assert "quotient" in divide_sym.docstring
    assert "def divide" in divide_sym.signature

    test_ctx = next(f for f in repo_map.files if f.path == "tests/test_calc.py")
    assert any("pytest" in imp for imp in test_ctx.imports)


def test_planner_generates_diverse_categories() -> None:
    repo_map = ingest_repo(SAMPLE_REPO)
    plans = plan_tasks(repo_map, count=3)
    assert len(plans) == 3
    # planner now generates only feature/edge_case tasks (no bugfix)
    assert all(p.category in ("feature", "edge_case") for p in plans)
    assert "bugfix" not in [p.category for p in plans]
    assert all(p.target_files == ["app/calc.py"] for p in plans)
    # Each task targets a distinct symbol (or category+symbol pair for small repos)
    targeted = [tuple(p.target_symbols) for p in plans]
    assert len(targeted) == 3


def test_guardrails_accepts_valid_task() -> None:
    res = check_guardrails(
        repo_path=SAMPLE_REPO,
        patch_diff=VALID_POWER_PATCH,
        instruction_md=VALID_INSTRUCTION,
        test_rel_path="tests/test_task_001.py",
        test_content=VALID_TEST,
    )
    assert res.passed is True
    assert res.violations == []
    assert res.metrics.changed_file_count == 1
    assert res.metrics.added_lines == 5
    assert res.metrics.removed_lines == 0
    assert res.metrics.total_diff_lines == 5


def test_guardrails_rejects_out_of_scope_diff() -> None:
    # Exceeds max_changed_files = 3 (4 files) and max_diff_lines = 250
    hunks = []
    for idx in range(4):
        added = "\n".join(f"+line_{i} = {i}" for i in range(70))
        hunks.append(
            f"diff --git a/app/file_{idx}.py b/app/file_{idx}.py\n"
            f"new file mode 100644\n"
            f"--- /dev/null\n"
            f"+++ b/app/file_{idx}.py\n"
            f"@@ -0,0 +1,70 @@\n"
            f"{added}\n"
        )
    huge_patch = "".join(hunks)

    res = check_guardrails(
        repo_path=SAMPLE_REPO,
        patch_diff=huge_patch,
        instruction_md=VALID_INSTRUCTION,
        test_rel_path="tests/test_task_001.py",
    )
    assert res.passed is False
    rules = {v.rule for v in res.violations}
    assert "scope.max_changed_files" in rules
    assert "scope.max_diff_lines" in rules


def test_guardrails_rejects_bad_patch_apply() -> None:
    bad_patch = VALID_POWER_PATCH.replace(
        "raise ValueError(\"Cannot divide by zero\")",
        "raise RuntimeError(\"nonexistent context line\")",
    )
    res = check_guardrails(
        repo_path=SAMPLE_REPO,
        patch_diff=bad_patch,
        instruction_md=VALID_INSTRUCTION,
        test_rel_path="tests/test_task_001.py",
    )
    assert res.passed is False
    assert any(v.rule == "patch.apply_check" for v in res.violations)


def test_guardrails_rejects_leaked_identifiers_and_patterns() -> None:
    patch_with_helper = (
        VALID_POWER_PATCH
        + "\n\ndef _internal_power_helper(x: float) -> float:\n"
        "    return x\n"
    )
    # Build clean valid patch with private helper so patch check succeeds
    patch_with_private = """diff --git a/app/calc.py b/app/calc.py
--- a/app/calc.py
+++ b/app/calc.py
@@ -26,3 +26,11 @@ def divide(a: float, b: float) -> float:
     if b == 0:
         raise ValueError("Cannot divide by zero")
     return a / b
+
+
+def _internal_power_helper(base: float, exponent: float) -> float:
+    return base ** exponent
+
+
+def power(base: float, exponent: float) -> float:
+    return _internal_power_helper(base, exponent)
"""
    leaked_instruction = (
        "Edit app/calc.py:28 (line 28) using _internal_power_helper.\n"
        "Make sure assert power(2, 3) == 8 passes in test_task_001 (test_power).\n"
    )

    res = check_guardrails(
        repo_path=SAMPLE_REPO,
        patch_diff=patch_with_private,
        instruction_md=leaked_instruction,
        test_rel_path="tests/test_task_001.py",
        test_content=VALID_TEST,
    )
    assert res.passed is False
    rules = {v.rule for v in res.violations}
    assert "anti_leak.pattern" in rules
    assert "anti_leak.line_hint" in rules
    assert "anti_leak.identifier" in rules
    assert "anti_leak.test_leak" in rules


def test_generator_single_retry_on_patch_check_failure() -> None:
    repo_map = ingest_repo(SAMPLE_REPO)
    plan = plan_tasks(repo_map, count=1)[0]

    broken_patch = VALID_POWER_PATCH.replace(
        "raise ValueError(\"Cannot divide by zero\")",
        "raise ValueError(\"WRONG CONTEXT\")",
    )
    calls: list[dict] = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return json.dumps(
                {
                    "instruction_md": VALID_INSTRUCTION,
                    "patch_diff": broken_patch,
                    "test_content": VALID_TEST,
                }
            )
        return json.dumps(
            {
                "instruction_md": VALID_INSTRUCTION,
                "patch_diff": VALID_POWER_PATCH,
                "test_content": VALID_TEST,
            }
        )

    artifacts = generate_task(repo_map, plan, completion_fn=fake_completion)
    assert len(calls) == 2
    assert calls[0]["model"] == "gemini/gemini-4-hydrogen"
    assert "git apply --check" in calls[1]["messages"][-1]["content"]
    assert artifacts.attempts == 2
    assert artifacts.patch_check_passed is True
    assert artifacts.model_used == "gemini/gemini-4-hydrogen"


def test_generator_fallback_on_429_resource_exhausted() -> None:
    repo_map = ingest_repo(SAMPLE_REPO)
    plan = plan_tasks(repo_map, count=1)[0]
    calls: list[str] = []

    def fake_completion(**kwargs):
        model = kwargs["model"]
        calls.append(model)
        if model == "gemini/gemini-4-hydrogen":
            raise RuntimeError(
                'litellm.RateLimitError: 429 RESOURCE_EXHAUSTED: quota exceeded'
            )
        return json.dumps(
            {
                "instruction_md": VALID_INSTRUCTION,
                "patch_diff": VALID_POWER_PATCH,
                "test_content": VALID_TEST,
            }
        )

    artifacts = generate_task(repo_map, plan, completion_fn=fake_completion)
    assert calls[0] == "gemini/gemini-4-hydrogen"
    assert calls[1] == "gemini/gemini-flash-latest"
    assert artifacts.model_used == "gemini/gemini-flash-latest"
    assert artifacts.patch_check_passed is True


def test_default_completion_exponential_backoff_with_jitter(monkeypatch) -> None:
    from src import generator

    sleep_calls: list[float] = []
    attempts = {"count": 0}

    def fake_litellm_completion(**kwargs):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("503 UNAVAILABLE: transient error")
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(generator.litellm, "completion", fake_litellm_completion)
    monkeypatch.setattr(generator.time, "sleep", lambda d: sleep_calls.append(d))
    monkeypatch.setattr(generator.random, "uniform", lambda a, b: 0.25)

    res = generator._default_completion(model="gemini/gemini-4-hydrogen", messages=[])
    assert res["choices"][0]["message"]["content"] == "ok"
    assert attempts["count"] == 3
    # Attempt 0: 1.0 * 2^0 + 0.25 = 1.25; Attempt 1: 1.0 * 2^1 + 0.25 = 2.25
    assert sleep_calls == [1.25, 2.25]


def test_recount_unified_diff_fixes_hunk_lengths() -> None:
    from unidiff import PatchSet
    from src.generator import _recount_unified_diff

    # Deliberately wrong hunk counts (-26,99 +26,99)
    bad_diff = (
        "diff --git a/app/calc.py b/app/calc.py\n"
        "--- a/app/calc.py\n"
        "+++ b/app/calc.py\n"
        "@@ -26,99 +26,99 @@ def divide(a: float, b: float) -> float:\n"
        "     return a / b\n"
        "+\n"
        "+def cube(x: float) -> float:\n"
        "+    return x ** 3\n"
    )
    fixed = _recount_unified_diff(bad_diff)
    assert "@@ -26,1 +26,4 @@" in fixed
    ps = PatchSet(fixed)
    assert len(ps) == 1


def test_repo_scanner_and_interactive_selector(tmp_path: Path, monkeypatch) -> None:
    import factory

    repos_dir = tmp_path / "repos"
    (repos_dir / "alpha" / ".git").mkdir(parents=True)
    (repos_dir / "beta" / ".git").mkdir(parents=True)

    found = factory.scan_repos(repos_dir)
    assert [p.name for p in found] == ["alpha", "beta"]

    # Pick existing repo #2
    monkeypatch.setattr(factory.IntPrompt, "ask", lambda *a, **kw: 2)
    chosen = factory.select_repo_interactive(repos_dir)
    assert chosen.name == "beta"

    # Pick [0] to clone a new GitHub URL (mocked git clone + ingest_repo)
    monkeypatch.setattr(factory.IntPrompt, "ask", lambda *a, **kw: 0)
    monkeypatch.setattr(
        factory.Prompt,
        "ask",
        lambda *a, **kw: "https://github.com/example/newrepo.git",
    )
    cloned_calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cloned_calls.append(cmd)
        Path(cmd[-1]).mkdir(parents=True, exist_ok=True)
        return type("Res", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(factory.subprocess, "run", fake_run)
    monkeypatch.setattr(factory, "ingest_repo", lambda p: None)

    cloned = factory.select_repo_interactive(repos_dir)
    assert cloned == repos_dir / "newrepo"
    assert cloned_calls[0][:3] == ["git", "clone", "https://github.com/example/newrepo.git"]


def test_agent_and_model_selector_presets_and_custom(monkeypatch) -> None:
    import factory

    agents, models = factory.get_preset_options()
    assert "terminus-2" in agents
    assert "gemini/gemini-3.6-flash" in models

    # Harbor solver: select agent #2 ("claude-code") and custom model [0]
    int_answers = iter([2, 0])
    monkeypatch.setattr(factory.IntPrompt, "ask", lambda *a, **kw: next(int_answers))
    monkeypatch.setattr(factory.Prompt, "ask", lambda *a, **kw: "custom/my-model")

    agent, model = factory.select_agent_and_model("harbor")
    assert agent == "claude-code"
    assert model == "custom/my-model"

    # blind-llm solver: select preset model #1, no agent
    monkeypatch.setattr(factory.IntPrompt, "ask", lambda *a, **kw: 1)
    agent2, model2 = factory.select_agent_and_model("blind-llm")
    assert agent2 is None
    assert model2 == models[0]


def test_eval_batch_blind_llm_and_harbor_aggregation(tmp_path: Path, monkeypatch) -> None:
    import factory
    from src.evaluator import EvaluationResult

    bundle_dir = tmp_path / "output_demo"
    for tid in ("task_001", "task_002"):
        tdir = bundle_dir / tid
        (tdir / "solution").mkdir(parents=True)
        (tdir / "tests").mkdir(parents=True)
        (tdir / "task.toml").write_text(
            'schema_version = "1.4"\n[metadata]\n'
            f'task_id = "{tid}"\nrepo_name = "sample"\nrepo_path = "{SAMPLE_REPO.as_posix()}"\n'
            'base_commit = "0000000000000000000000000000000000000000"\n'
            'task_type = "feature"\ntarget_files = ["app/calc.py"]\n'
            'test_command = "pytest -q"\ntest_file = "tests/test_x.py"\n',
            encoding="utf-8",
        )
        (tdir / "instruction.md").write_text("# Task\n", encoding="utf-8")
        (tdir / "solution" / "patch.diff").write_text("", encoding="utf-8")
        (tdir / "tests" / "test_x.py").write_text("def test_x(): pass\n", encoding="utf-8")

    # 1. blind-llm aggregation (1 pass, 1 fail -> Pass@1 = 0.5)
    def fake_eval(pkg, model: str):
        passed = pkg.manifest.task_id == "task_001"
        return EvaluationResult(
            task_id=pkg.manifest.task_id,
            model=model,
            status="PASSED" if passed else "FAILED",
            passed=passed,
            patch_applied=True,
            exit_code=0 if passed else 1,
            duration_sec=1.25,
        )

    report = factory.run_eval_batch(
        output_dir=bundle_dir,
        solver="blind-llm",
        model="gemini/gemini-3.6-flash",
        eval_fn=fake_eval,
    )
    assert report["total_tasks"] == 2
    assert report["passed_count"] == 1
    assert report["pass_at_1"] == 0.5
    saved = json.loads((bundle_dir / "batch_eval_report.json").read_text(encoding="utf-8"))
    assert saved["pass_at_1"] == 0.5

    # 2. harbor aggregation (mocked subprocess + synthetic reward.txt files)
    jobs_dir = tmp_path / "jobs_eval"
    job_run = jobs_dir / "2026-11-27__18-35-00"
    for tid, reward in (("task_001", "1.0"), ("task_002", "1.0")):
        vdir = job_run / f"{tid}__abc" / "verifier"
        vdir.mkdir(parents=True)
        (vdir / "reward.txt").write_text(reward, encoding="utf-8")

    monkeypatch.setattr(
        factory.subprocess,
        "run",
        lambda cmd, **kw: type("Res", (), {"returncode": 0})(),
    )
    harbor_report = factory.run_eval_batch(
        output_dir=bundle_dir,
        solver="harbor",
        agent="terminus-2",
        model="gemini/gemini-3.6-flash",
        jobs_dir=jobs_dir,
    )
    assert harbor_report["solver"] == "harbor"
    assert harbor_report["agent"] == "terminus-2"
    assert harbor_report["passed_count"] == 2
    assert harbor_report["pass_at_1"] == 1.0
