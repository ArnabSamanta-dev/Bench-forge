"""Blind single-task AI evaluator using an isolated GitSandbox."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Literal

import litellm
from dotenv import load_dotenv
from pydantic import BaseModel

litellm.suppress_debug_info = True
litellm.drop_params = True

from src.ingest import ingest_repo
from src.packager import LoadedTaskPackage
from src.sandbox import GitSandbox
from src.validator import load_guardrails_config


class EvaluatorError(RuntimeError):
    """Raised when blind evaluation encounters an unrecoverable input error."""


class EvaluationResult(BaseModel):
    """Structured blind evaluation outcome."""

    task_id: str
    model: str
    status: Literal["PASSED", "FAILED"]
    passed: bool
    patch_applied: bool
    exit_code: int
    timed_out: bool = False
    duration_sec: float
    generated_patch: str = ""
    stdout: str = ""
    stderr: str = ""
    error: str | None = None


CompletionFn = Callable[..., Any]


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = re.match(r"^```[A-Za-z0-9_-]*\n(.*?)\n```$", stripped, re.DOTALL)
    if match:
        return match.group(1)
    return stripped


def _extract_patch_from_response(raw_text: str) -> str:
    cleaned = _strip_code_fence(raw_text)
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict) and isinstance(data.get("patch_diff"), str):
            patch = _strip_code_fence(data["patch_diff"])
            return patch if patch.endswith("\n") else patch + "\n"
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                if isinstance(data, dict) and isinstance(data.get("patch_diff"), str):
                    patch = _strip_code_fence(data["patch_diff"])
                    return patch if patch.endswith("\n") else patch + "\n"
            except json.JSONDecodeError:
                pass

    # Fallback if the model returned a raw unified diff directly
    if "diff --git" in cleaned or ("--- a/" in cleaned and "+++ b/" in cleaned):
        return cleaned if cleaned.endswith("\n") else cleaned + "\n"
    raise EvaluatorError("Evaluator model response did not contain a valid patch_diff.")


def _collect_blind_repo_context(sandbox_root: Path) -> str:
    """Collect source files from the clean base-commit sandbox (zero solution/test leaks)."""
    repo_map = ingest_repo(sandbox_root, require_clean=False)
    sections: list[str] = []
    for rel_path in repo_map.source_files:
        file_path = sandbox_root / rel_path
        if not file_path.is_file():
            continue
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
        numbered = "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines, start=1))
        sections.append(f"### {rel_path}\n```\n{numbered}\n```")
    return "\n\n".join(sections)


def _default_completion(**kwargs: Any) -> Any:
    """Invoke litellm.completion with low thinking effort, store=False, and backoff on transient errors."""
    kwargs.setdefault("timeout", 120)
    kwargs.setdefault("reasoning_effort", "low")
    kwargs.setdefault("store", False)
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            return litellm.completion(**kwargs)
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if ("503" in msg or "429" in msg or "UNAVAILABLE" in msg or "Timeout" in msg) and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            raise
    assert last_exc is not None
    raise last_exc


def evaluate_task(
    package: LoadedTaskPackage,
    model: str | None = None,
    config_path: str | Path | None = None,
    completion_fn: CompletionFn | None = None,
) -> EvaluationResult:
    """Blindly evaluate a target LLM on a packaged task using ONLY instruction.md + base repo."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=env_path if env_path.exists() else None)

    cfg = load_guardrails_config(config_path)
    selected_model = model or cfg.get("models", {}).get(
        "default_evaluator_model", "gemini/gemini-4-hydrogen"
    )
    timeout_sec = int(cfg.get("execution", {}).get("test_timeout_seconds", 60))
    call_completion = completion_fn or _default_completion

    manifest = package.manifest
    start = time.monotonic()

    with GitSandbox(
        repo_path=manifest.repo_path,
        base_commit=manifest.base_commit,
    ) as sandbox:
        assert sandbox.path is not None
        repo_context = _collect_blind_repo_context(sandbox.path)

        system_prompt = (
            "You are a software engineer solving a coding task.\n"
            "You are given ONLY the problem specification and the repository's source files.\n"
            "Return a strict JSON object with one key:\n"
            '- "patch_diff": A valid unified git diff (starting with "diff --git a/... b/...") '
            "that cleanly implements the required behavior against the provided files.\n"
            "Return ONLY valid JSON."
        )
        user_prompt = (
            f"## Problem Specification (instruction.md)\n"
            f"{package.instruction_md}\n"
            f"## Repository Source Files (1-based line numbers for accurate diff hunks)\n"
            f"{repo_context}\n"
        )

        try:
            response = call_completion(
                model=selected_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
            raw_content = (
                response
                if isinstance(response, str)
                else response["choices"][0]["message"]["content"]
                if isinstance(response, dict)
                else response.choices[0].message.content
            )
            if not raw_content:
                raise EvaluatorError("Target model returned empty content.")
            model_patch = _extract_patch_from_response(raw_content)
        except Exception as exc:
            return EvaluationResult(
                task_id=manifest.task_id,
                model=selected_model,
                status="FAILED",
                passed=False,
                patch_applied=False,
                exit_code=-1,
                duration_sec=round(time.monotonic() - start, 4),
                error=f"Model inference/parsing failed: {exc}",
            )

        apply_res = sandbox.apply_patch(model_patch)
        if apply_res.exit_code != 0:
            return EvaluationResult(
                task_id=manifest.task_id,
                model=selected_model,
                status="FAILED",
                passed=False,
                patch_applied=False,
                exit_code=apply_res.exit_code,
                duration_sec=round(time.monotonic() - start, 4),
                generated_patch=model_patch,
                stdout=apply_res.stdout,
                stderr=apply_res.stderr,
                error="Generated patch failed to apply cleanly.",
            )

        # Inject the hidden grading test only AFTER the model's patch is applied
        sandbox.write_file(package.test_rel_path, package.test_content)
        test_res = sandbox.run_command(manifest.test_command, timeout_sec=timeout_sec)
        passed = test_res.exit_code == 0 and not test_res.timed_out

        return EvaluationResult(
            task_id=manifest.task_id,
            model=selected_model,
            status="PASSED" if passed else "FAILED",
            passed=passed,
            patch_applied=True,
            exit_code=test_res.exit_code,
            timed_out=test_res.timed_out,
            duration_sec=round(time.monotonic() - start, 4),
            generated_patch=model_patch,
            stdout=test_res.stdout,
            stderr=test_res.stderr,
            error="Test execution timed out." if test_res.timed_out else None,
        )


def write_eval_report(result: EvaluationResult, output_path: str | Path) -> Path:
    """Persist EvaluationResult JSON to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
