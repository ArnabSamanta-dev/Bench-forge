"""Static scope, patch applicability, and anti-leakage guardrails."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field
from unidiff import PatchSet
from unidiff.errors import UnidiffParseError

from src.ingest import _is_test_path
from src.sandbox import GitSandbox
from src.validator import load_guardrails_config

LINE_HINT_PATTERNS = [
    re.compile(r"\bline\s+\d+\b", re.IGNORECASE),
    re.compile(r"\blines\s+\d+\s*[-–]\s*\d+\b", re.IGNORECASE),
    re.compile(r"[\w/\\.-]+\.(?:py|js|ts|tsx|jsx|go|rs|java):\d+\b", re.IGNORECASE),
]


class ScopeMetrics(BaseModel):
    """Diff scope measurements computed from unidiff.PatchSet."""

    changed_files: list[str] = Field(default_factory=list)
    changed_file_count: int = 0
    added_lines: int = 0
    removed_lines: int = 0
    total_diff_lines: int = 0
    test_files_touched: list[str] = Field(default_factory=list)


class GuardrailViolation(BaseModel):
    """Single deterministic guardrail failure."""

    rule: str
    message: str
    detail: str | None = None


class GuardrailResult(BaseModel):
    """Aggregate result of static guardrails before 3-state execution."""

    passed: bool
    violations: list[GuardrailViolation] = Field(default_factory=list)
    metrics: ScopeMetrics = Field(default_factory=ScopeMetrics)


def _extract_added_private_identifiers(patch_set: PatchSet) -> set[str]:
    found: set[str] = set()
    def_re = re.compile(r"\b(?:def|class)\s+(_[A-Za-z0-9_]+)\b")
    for patched_file in patch_set:
        for hunk in patched_file:
            for line in hunk:
                if line.is_added:
                    for match in def_re.findall(line.value):
                        if not (match.startswith("__") and match.endswith("__")):
                            found.add(match)
    return found


def _extract_test_names(test_content: str | None) -> set[str]:
    if not test_content:
        return set()
    return set(re.findall(r"\bdef\s+(test_[A-Za-z0-9_]+)\b", test_content))


def check_guardrails(
    repo_path: str | Path,
    patch_diff: str,
    instruction_md: str,
    test_rel_path: str | Path | None = None,
    test_content: str | None = None,
    base_commit: str | None = None,
    forbidden_identifiers: list[str] | None = None,
    config_path: str | Path | None = None,
) -> GuardrailResult:
    """Validate scope limits, patch applicability, and anti-leak rules."""
    cfg = load_guardrails_config(config_path)
    scope_cfg = cfg.get("scope", {})
    anti_leak_cfg = cfg.get("anti_leak", {})

    max_changed_files = int(scope_cfg.get("max_changed_files", 3))
    max_diff_lines = int(scope_cfg.get("max_diff_lines", 250))
    max_test_files = int(scope_cfg.get("max_test_files", 1))
    forbidden_patterns: list[str] = list(
        anti_leak_cfg.get("forbidden_leak_patterns", [])
    )

    violations: list[GuardrailViolation] = []
    metrics = ScopeMetrics()
    patch_set: PatchSet | None = None

    # 1. Parse diff & check scope guardrails
    if not patch_diff or not patch_diff.strip():
        violations.append(
            GuardrailViolation(
                rule="patch.empty",
                message="Generated patch_diff is empty.",
            )
        )
    else:
        try:
            normalized = patch_diff if patch_diff.endswith("\n") else patch_diff + "\n"
            patch_set = PatchSet(normalized)
        except UnidiffParseError as exc:
            violations.append(
                GuardrailViolation(
                    rule="patch.parse_error",
                    message="Failed to parse unified diff.",
                    detail=str(exc),
                )
            )

    if patch_set is not None:
        if len(patch_set) == 0:
            violations.append(
                GuardrailViolation(
                    rule="patch.empty",
                    message="Unified diff contains zero changed files.",
                )
            )
        changed_files = [pf.path for pf in patch_set]
        added_lines = sum(pf.added for pf in patch_set)
        removed_lines = sum(pf.removed for pf in patch_set)
        total_diff_lines = added_lines + removed_lines

        patch_test_files = [p for p in changed_files if _is_test_path(p)]
        all_test_files = set(patch_test_files)
        if test_rel_path is not None:
            all_test_files.add(Path(test_rel_path).as_posix())

        metrics = ScopeMetrics(
            changed_files=changed_files,
            changed_file_count=len(changed_files),
            added_lines=added_lines,
            removed_lines=removed_lines,
            total_diff_lines=total_diff_lines,
            test_files_touched=sorted(all_test_files),
        )

        if metrics.changed_file_count > max_changed_files:
            violations.append(
                GuardrailViolation(
                    rule="scope.max_changed_files",
                    message=(
                        f"Patch modifies {metrics.changed_file_count} files "
                        f"(limit: {max_changed_files})."
                    ),
                    detail=", ".join(changed_files),
                )
            )

        if metrics.total_diff_lines > max_diff_lines:
            violations.append(
                GuardrailViolation(
                    rule="scope.max_diff_lines",
                    message=(
                        f"Patch changes {metrics.total_diff_lines} lines "
                        f"(limit: {max_diff_lines})."
                    ),
                )
            )

        if len(all_test_files) > max_test_files:
            violations.append(
                GuardrailViolation(
                    rule="scope.max_test_files",
                    message=(
                        f"Task touches {len(all_test_files)} test files "
                        f"(limit: {max_test_files})."
                    ),
                    detail=", ".join(sorted(all_test_files)),
                )
            )

        # 2. Check clean patch application in isolated sandbox
        with GitSandbox(repo_path=repo_path, base_commit=base_commit) as sandbox:
            check_res = sandbox.check_patch(patch_diff)
            if check_res.exit_code != 0:
                violations.append(
                    GuardrailViolation(
                        rule="patch.apply_check",
                        message="git apply --check failed on the target base commit.",
                        detail=check_res.stderr.strip() or check_res.stdout.strip(),
                    )
                )

    # 3. Anti-leakage checks on instruction.md
    if not instruction_md or not instruction_md.strip():
        violations.append(
            GuardrailViolation(
                rule="anti_leak.empty_instruction",
                message="instruction.md must not be empty.",
            )
        )
    else:
        instr_lower = instruction_md.lower()
        for pattern in forbidden_patterns:
            if pattern.lower() in instr_lower:
                violations.append(
                    GuardrailViolation(
                        rule="anti_leak.pattern",
                        message=f"instruction.md contains forbidden leak pattern: {pattern!r}",
                        detail=pattern,
                    )
                )

        for regex in LINE_HINT_PATTERNS:
            match = regex.search(instruction_md)
            if match:
                violations.append(
                    GuardrailViolation(
                        rule="anti_leak.line_hint",
                        message=f"instruction.md leaks file/line location hint: {match.group(0)!r}",
                        detail=match.group(0),
                    )
                )

        if test_rel_path is not None:
            test_posix = Path(test_rel_path).as_posix()
            test_stem = Path(test_posix).stem
            if test_posix in instruction_md or re.search(
                rf"\b{re.escape(test_stem)}\b", instruction_md
            ):
                violations.append(
                    GuardrailViolation(
                        rule="anti_leak.test_leak",
                        message=f"instruction.md references hidden test file '{test_posix}'.",
                        detail=test_posix,
                    )
                )

        for test_fn in sorted(_extract_test_names(test_content)):
            if re.search(rf"\b{re.escape(test_fn)}\b", instruction_md):
                violations.append(
                    GuardrailViolation(
                        rule="anti_leak.test_leak",
                        message=f"instruction.md leaks hidden test function '{test_fn}'.",
                        detail=test_fn,
                    )
                )

        internal_idents = set(forbidden_identifiers or [])
        if patch_set is not None:
            internal_idents.update(_extract_added_private_identifiers(patch_set))
        for ident in sorted(internal_idents):
            if ident and re.search(rf"\b{re.escape(ident)}\b", instruction_md):
                violations.append(
                    GuardrailViolation(
                        rule="anti_leak.identifier",
                        message=f"instruction.md leaks internal identifier '{ident}'.",
                        detail=ident,
                    )
                )

    return GuardrailResult(
        passed=len(violations) == 0,
        violations=violations,
        metrics=metrics,
    )
