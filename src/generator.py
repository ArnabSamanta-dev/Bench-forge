"""LLM-based task artifact generator using LiteLLM with single-retry patch repair."""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any, Callable

import litellm
from dotenv import load_dotenv
from pydantic import BaseModel

litellm.suppress_debug_info = True
litellm.drop_params = True

from src.ingest import RepoMap
from src.planner import TaskPlan
from src.sandbox import GitSandbox
from src.validator import load_guardrails_config


class GeneratorError(RuntimeError):
    """Raised when LLM task synthesis or structured parsing fails."""


class _LLMTaskPayload(BaseModel):
    """Expected JSON payload returned by the generator model."""

    instruction_md: str
    patch_diff: str
    test_content: str


class GeneratedTaskArtifacts(BaseModel):
    """Generated task artifacts ready for guardrails and 3-state validation."""

    task_id: str
    instruction_md: str
    patch_diff: str
    test_file_path: str
    test_content: str
    model_used: str
    attempts: int
    patch_check_passed: bool
    patch_check_error: str | None = None


CompletionFn = Callable[..., Any]


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = re.match(r"^```[A-Za-z0-9_-]*\n(.*?)\n```$", stripped, re.DOTALL)
    if match:
        return match.group(1)
    return stripped


def _extract_message_content(response: Any) -> str:
    if isinstance(response, str):
        return response
    content = (
        response["choices"][0]["message"]["content"]
        if isinstance(response, dict)
        else response.choices[0].message.content
    )
    if not content:
        raise GeneratorError("Generator model returned empty response content.")
    return content


def _recount_unified_diff(patch_text: str) -> str:
    """Recount hunk line lengths in a unified diff so minor LLM line-count slips parse cleanly."""
    lines = patch_text.replace("\r\n", "\n").splitlines()
    out: list[str] = []
    hunk_re = re.compile(r"^@@\s+-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@(.*)$")
    i = 0
    while i < len(lines):
        line = lines[i]
        m = hunk_re.match(line)
        if not m:
            out.append(line)
            i += 1
            continue
        old_start, new_start, suffix = m.group(1), m.group(2), m.group(3)
        i += 1
        body: list[str] = []
        old_len = 0
        new_len = 0
        while i < len(lines):
            cur = lines[i]
            if cur.startswith("diff --git ") or cur.startswith("--- ") or hunk_re.match(cur):
                break
            if cur.startswith("+"):
                new_len += 1
                body.append(cur)
            elif cur.startswith("-"):
                old_len += 1
                body.append(cur)
            elif cur.startswith("\\"):
                body.append(cur)
            else:
                # Context line (preserve leading space; normalize bare empty line to ' ')
                body.append(cur if cur.startswith(" ") else f" {cur}")
                old_len += 1
                new_len += 1
            i += 1
        out.append(f"@@ -{old_start},{old_len} +{new_start},{new_len} @@{suffix}")
        out.extend(body)
    result = "\n".join(out)
    if result and not result.endswith("\n"):
        result += "\n"
    return result


def _parse_payload(raw_text: str) -> _LLMTaskPayload:
    cleaned = _strip_code_fence(raw_text)
    try:
        data = json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise GeneratorError("Generator response did not contain valid JSON.")
        data = json.loads(match.group(0), strict=False)

    payload = _LLMTaskPayload.model_validate(data)
    patch = _recount_unified_diff(_strip_code_fence(payload.patch_diff))
    return _LLMTaskPayload(
        instruction_md=payload.instruction_md.strip() + "\n",
        patch_diff=patch,
        test_content=_strip_code_fence(payload.test_content).rstrip() + "\n",
    )


def _format_numbered_file(repo_path: Path, rel_path: str) -> str:
    target = repo_path / rel_path
    if not target.is_file():
        return f"### {rel_path} (missing)\n"
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    numbered = "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines, start=1))
    return f"### {rel_path}\n```python\n{numbered}\n```\n"


def _build_messages(repo_map: RepoMap, plan: TaskPlan) -> list[dict[str, str]]:
    repo_root = Path(repo_map.repo_path)
    target_sections = "\n".join(
        _format_numbered_file(repo_root, rel) for rel in plan.target_files
    )
    test_refs = "\n".join(
        f"### {fc.path}\n```\n{fc.source_preview[:1500]}\n```"
        for fc in [f for f in repo_map.files if f.is_test][:5]
    )

    system_prompt = (
        "You are an expert software engineering benchmark task author.\n"
        "Generate a self-contained coding benchmark task as strict JSON with keys:\n"
        '- "instruction_md": Purely behavioral problem specification in Markdown. '
        "Describe required behavior, inputs, outputs, and edge cases cleanly. "
        "NEVER include code diffs, line numbers, file-line hints, internal helper names, "
        "hidden test filenames, or test assertions (no 'assert ', 'pytest.raises', 'def test_', 'diff --git', '@@ ').\n"
        '- "patch_diff": A valid unified git diff (starting with "diff --git a/... b/...") '
        "that applies cleanly to the exact target files at the pinned base commit. "
        "Do NOT modify test files inside patch_diff.\n"
        '- "test_content": A standalone pytest module that tests the new behavior, '
        "MUST FAIL on the unpatched base commit (e.g. calling the new parameter/function or "
        "asserting the new behavior that does not yet exist), and MUST PASS after patch_diff is applied.\n"
        "Return ONLY valid JSON with properly escaped strings."
    )

    user_prompt = (
        f"Repository: {repo_map.repo_name}\n"
        f"Base Commit: {repo_map.base_commit}\n"
        f"Test Command: {repo_map.test_command}\n"
        f"Task ID: {plan.task_id}\n"
        f"Category: {plan.category}\n"
        f"Title: {plan.title}\n"
        f"Objective: {plan.objective}\n"
        f"Target Files: {', '.join(plan.target_files)}\n"
        f"Target Symbols: {', '.join(plan.target_symbols) or 'module-level'}\n"
        f"Hidden Verification Test Path: {plan.test_file}\n\n"
        f"## Exact Target File Contents (1-based line numbers for accurate diff hunks)\n"
        f"{target_sections}\n"
        f"## Existing Test Style Reference\n"
        f"{test_refs}\n"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _is_transient_error(exc: Exception) -> bool:
    """Return True if *exc* looks like a transient 429, 5xx, connection, or timeout error."""
    msg = str(exc)
    return any(
        token in msg
        for token in (
            "429",
            "500",
            "502",
            "503",
            "504",
            "RESOURCE_EXHAUSTED",
            "UNAVAILABLE",
            "RateLimitError",
            "ServiceUnavailableError",
            "InternalServerError",
            "APIConnectionError",
            "ConnectionError",
            "Server disconnected",
            "10054",
            "forcibly closed",
            "RemoteProtocolError",
            "ReadTimeout",
            "ConnectTimeout",
            "Timeout",
        )
    )


def _is_rate_limit_or_exhausted(exc: Exception) -> bool:
    """Return True if *exc* indicates 429 / RESOURCE_EXHAUSTED quota or rate limit."""
    msg = str(exc)
    return any(
        token in msg
        for token in ("429", "RESOURCE_EXHAUSTED", "RateLimitError")
    )


def _default_completion(**kwargs: Any) -> Any:
    """Invoke litellm.completion with low thinking effort, store=False, and exponential backoff + jitter."""
    kwargs.setdefault("timeout", 45)
    kwargs.setdefault("reasoning_effort", "low")
    kwargs.setdefault("store", False)
    max_attempts = 3
    base_delay = 1.0
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return litellm.completion(**kwargs)
        except Exception as exc:
            last_exc = exc
            if _is_transient_error(exc) and attempt < max_attempts - 1:
                delay = base_delay * (2 ** attempt) + random.uniform(0.0, 0.5 * (attempt + 1))
                time.sleep(delay)
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _resolve_fallback_models(
    cfg: dict[str, Any], primary_model: str
) -> list[str]:
    """Build ordered list of [primary_model, ...fallbacks] without duplicates."""
    models_cfg = cfg.get("models", {})
    raw_fallbacks = models_cfg.get("fallback_generator_models")
    if isinstance(raw_fallbacks, str):
        fallbacks = [raw_fallbacks]
    elif isinstance(raw_fallbacks, list):
        fallbacks = [str(m) for m in raw_fallbacks]
    else:
        single = models_cfg.get("fallback_generator_model")
        fallbacks = [str(single)] if single else ["gemini/gemini-3.6-flash", "gemini/gemini-3.5-flash"]

    ordered: list[str] = [primary_model]
    for fb in fallbacks:
        if fb and fb not in ordered:
            ordered.append(fb)
    return ordered


def _call_with_fallback(
    call_completion: CompletionFn,
    candidate_models: list[str],
    messages: list[dict[str, str]],
) -> tuple[str, str]:
    """Call *call_completion* across *candidate_models*, falling back on 429 RESOURCE_EXHAUSTED."""
    last_exc: Exception | None = None
    for idx, candidate in enumerate(candidate_models):
        try:
            resp = call_completion(
                model=candidate,
                messages=messages,
                response_format={"type": "json_object"},
            )
            return _extract_message_content(resp), candidate
        except Exception as exc:
            last_exc = exc
            has_next = idx < len(candidate_models) - 1
            if has_next and (_is_rate_limit_or_exhausted(exc) or _is_transient_error(exc)):
                continue
            raise
    assert last_exc is not None
    raise last_exc


def generate_task(
    repo_map: RepoMap,
    plan: TaskPlan,
    model: str | None = None,
    config_path: str | Path | None = None,
    completion_fn: CompletionFn | None = None,
) -> GeneratedTaskArtifacts:
    """Synthesize instruction.md, patch.diff, and verification test with 1 targeted retry."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=env_path if env_path.exists() else None)
    cfg = load_guardrails_config(config_path)
    selected_model = model or cfg.get("models", {}).get(
        "default_generator_model", "gemini/gemini-4-hydrogen"
    )
    candidate_models = _resolve_fallback_models(cfg, selected_model)
    call_completion = completion_fn or _default_completion
    messages = _build_messages(repo_map, plan)

    raw_first, active_model = _call_with_fallback(
        call_completion, candidate_models, messages
    )
    try:
        payload = _parse_payload(raw_first)
    except (GeneratorError, json.JSONDecodeError) as parse_exc:
        # Single JSON-repair retry so malformed quotes/newlines don't immediately reject at 0.00s
        repair_messages = [
            *messages,
            {"role": "assistant", "content": raw_first},
            {
                "role": "user",
                "content": (
                    f"Your previous response could not be parsed as valid JSON ({parse_exc}). "
                    "Return ONLY a single valid JSON object with keys instruction_md, patch_diff, test_content, "
                    "with all newlines and quotes properly JSON-escaped."
                ),
            },
        ]
        raw_first, active_model = _call_with_fallback(
            call_completion, candidate_models, repair_messages
        )
        payload = _parse_payload(raw_first)

    with GitSandbox(repo_map.repo_path, base_commit=repo_map.base_commit) as sandbox:
        check_res = sandbox.check_patch(payload.patch_diff)
        if check_res.exit_code == 0:
            return GeneratedTaskArtifacts(
                task_id=plan.task_id,
                instruction_md=payload.instruction_md,
                patch_diff=payload.patch_diff,
                test_file_path=plan.test_file,
                test_content=payload.test_content,
                model_used=active_model,
                attempts=1,
                patch_check_passed=True,
            )

        # Single targeted retry when git apply --check fails
        err_msg = check_res.stderr.strip() or check_res.stdout.strip()
        retry_messages = [
            *messages,
            {"role": "assistant", "content": raw_first},
            {
                "role": "user",
                "content": (
                    "Your generated patch_diff failed `git apply --check` on the base commit.\n"
                    f"Error:\n{err_msg}\n\n"
                    "Fix ONLY the unified diff hunk headers, line counts, and context lines so "
                    "`git apply --check` succeeds cleanly against the exact file contents above. "
                    "Return the full updated JSON object with keys instruction_md, patch_diff, test_content."
                ),
            },
        ]
        # Prefer the model that succeeded on the first call, with remaining fallbacks
        retry_models = [active_model] + [m for m in candidate_models if m != active_model]
        raw_retry, retry_model = _call_with_fallback(
            call_completion, retry_models, retry_messages
        )
        retry_payload = _parse_payload(raw_retry)
        retry_check = sandbox.check_patch(retry_payload.patch_diff)

        return GeneratedTaskArtifacts(
            task_id=plan.task_id,
            instruction_md=retry_payload.instruction_md,
            patch_diff=retry_payload.patch_diff,
            test_file_path=plan.test_file,
            test_content=retry_payload.test_content,
            model_used=retry_model,
            attempts=2,
            patch_check_passed=(retry_check.exit_code == 0),
            patch_check_error=(
                None
                if retry_check.exit_code == 0
                else (retry_check.stderr.strip() or retry_check.stdout.strip())
            ),
        )
