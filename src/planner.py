"""Diverse, non-overlapping coding task planner grounded in RepoMap."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.ingest import FileContext, RepoMap, SymbolContext
from src.validator import load_guardrails_config

TaskCategory = Literal["feature", "edge_case"]

# Only feature/behavior-change tasks — no bug-fix tasks
CATEGORIES: tuple[TaskCategory, ...] = ("feature", "edge_case")


class PlannerError(RuntimeError):
    """Raised when a repository lacks eligible source targets for planning."""


class TaskPlan(BaseModel):
    """Structured task blueprint passed to the task artifact generator."""

    task_id: str
    title: str
    category: TaskCategory
    target_files: list[str] = Field(min_length=1)
    target_symbols: list[str] = Field(default_factory=list)
    test_file: str
    rationale: str
    objective: str
    variation_tags: list[str] = Field(default_factory=list)


def _referenced_symbol_names(repo_map: RepoMap) -> set[str]:
    test_corpus = "\n".join(
        f.source_preview for f in repo_map.files if f.is_test
    )
    tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", test_corpus))
    return tokens


def _candidate_pool(repo_map: RepoMap) -> list[tuple[FileContext, SymbolContext | None, bool]]:
    referenced = _referenced_symbol_names(repo_map)
    pool: list[tuple[FileContext, SymbolContext | None, bool]] = []
    source_set = set(repo_map.source_files)

    for file_ctx in repo_map.files:
        if file_ctx.path not in source_set:
            continue
        # Skip hidden/config directories (e.g. .devcontainer, .github)
        if any(part.startswith(".") for part in Path(file_ctx.path).parts):
            continue
        if file_ctx.symbols:
            for sym in file_ctx.symbols:
                if sym.name.startswith("_"):
                    continue
                is_uncovered = sym.name not in referenced
                pool.append((file_ctx, sym, is_uncovered))
        else:
            pool.append((file_ctx, None, True))

    # Prioritize non-example/docs files with symbols, then uncovered symbols, then path/line.
    def _is_secondary_dir(path: str) -> bool:
        parts = Path(path).parts
        return bool(parts and parts[0] in {"examples", "docs", "scripts", "benchmarks"})

    pool.sort(
        key=lambda item: (
            _is_secondary_dir(item[0].path),
            item[1] is None,
            not item[2],
            item[0].path,
            item[1].start_line if item[1] else 0,
        )
    )
    return pool


def _build_objective(
    category: TaskCategory,
    file_ctx: FileContext,
    sym: SymbolContext | None,
) -> tuple[str, str, str]:
    target_label = f"{sym.name} in {file_ctx.path}" if sym else file_ctx.path
    # Vary the approach so each task targets a distinct behavior or rule.
    _FEATURE_VARIANTS = [
        ("new option or flag", "Add a new optional parameter or flag to {}. The parameter must have a default and must not break any existing callers."),
        ("validation rule", "Add strict input-validation logic to {} that rejects invalid inputs with a clear error message, without changing valid-input behavior."),
        ("output format variant", "Add an alternative output format or representation capability to {} that complements the existing one."),
        ("context-manager support", "Add context-manager (__enter__/__exit__) or with-statement support to {}. Fall back gracefully when the context is not used."),
        ("composable helper", "Extract or add a small public helper function adjacent to {} that can be composed with it, following the existing style."),
    ]
    _EDGE_VARIANTS = [
        ("empty-input guard", "Enforce a guard in {} that raises ValueError (or returns a safe default) for empty or None inputs, with a descriptive message."),
        ("type-coercion boundary", "Enforce strict type checking in {} so that non-string (or non-expected-type) arguments raise TypeError with a clear message."),
        ("max-length / overflow boundary", "Add a maximum-length or overflow boundary check to {} that raises ValueError when exceeded."),
        ("concurrent-access note", "Add a thread-safety note and a lock or copy in {} so the function is safe to call from multiple threads simultaneously."),
        ("unicode / special-character handling", "Ensure {} handles unicode and special characters (null bytes, surrogates) correctly, raising or stripping them with a documented policy."),
    ]

    if category == "feature":
        variant_idx = hash(file_ctx.path + (sym.name if sym else "")) % len(_FEATURE_VARIANTS)
        variant_name, obj_tmpl = _FEATURE_VARIANTS[variant_idx]
        title = f"Add {variant_name} to {sym.name}" if sym else f"Add {variant_name} to {Path(file_ctx.path).stem}"
        objective = obj_tmpl.format(target_label)
        rationale = f"New feature ({variant_name}) around {target_label}."
    else:
        variant_idx = hash(file_ctx.path + (sym.name if sym else "")) % len(_EDGE_VARIANTS)
        variant_name, obj_tmpl = _EDGE_VARIANTS[variant_idx]
        title = f"Enforce {variant_name} in {sym.name}" if sym else f"Enforce {variant_name} in {Path(file_ctx.path).stem}"
        objective = obj_tmpl.format(target_label)
        rationale = f"Edge-case hardening ({variant_name}) for {target_label}."
    return title, objective, rationale


def _test_filename(task_id: str, language: str | None, test_framework: str) -> str:
    if language in ("typescript", "tsx") or test_framework == "vitest":
        return f"test_{task_id}.test.ts"
    if language == "javascript" or test_framework == "npm":
        return f"test_{task_id}.test.js"
    if language in ("cpp", "c") or test_framework == "ctest":
        return f"test_{task_id}.cpp"
    if language == "go" or test_framework == "go":
        return f"{task_id}_test.go"
    if language == "rust" or test_framework == "cargo":
        return f"test_{task_id}.rs"
    return f"test_{task_id}.py"


def plan_tasks(
    repo_map: RepoMap,
    count: int = 5,
    config_path: str | Path | None = None,
) -> list[TaskPlan]:
    """Generate diverse, non-overlapping TaskPlan entries from an ingested RepoMap."""
    if count <= 0:
        return []

    cfg = load_guardrails_config(config_path)
    max_changed_files = int(cfg.get("scope", {}).get("max_changed_files", 3))

    pool = _candidate_pool(repo_map)
    if not pool:
        raise PlannerError(
            f"No eligible source files/symbols found in {repo_map.repo_name} for task planning."
        )

    test_dir = repo_map.test_directories[0] if repo_map.test_directories else "tests"
    plans: list[TaskPlan] = []
    used_targets: set[tuple[str, str | None]] = set()
    used_pairs: set[tuple[str, str | None, TaskCategory]] = set()

    for idx in range(count):
        category = CATEGORIES[idx % len(CATEGORIES)]
        chosen = None

        # Pass 1: Prefer non-overlapping (file, symbol) targets across tasks
        for item in pool:
            target_key = (item[0].path, item[1].name if item[1] else None)
            if target_key not in used_targets:
                chosen = item
                used_targets.add(target_key)
                used_pairs.add((*target_key, category))
                break

        # Pass 2: If fewer distinct targets than requested count, vary (target, category)
        if chosen is None:
            for item in pool:
                pair_key = (item[0].path, item[1].name if item[1] else None, category)
                if pair_key not in used_pairs:
                    chosen = item
                    used_pairs.add(pair_key)
                    break

        if chosen is None:
            chosen = pool[idx % len(pool)]

        file_ctx, sym, is_uncovered = chosen
        task_id = f"task_{idx + 1:03d}"
        title, objective, rationale = _build_objective(category, file_ctx, sym)
        if is_uncovered and sym is not None:
            rationale += f" Symbol '{sym.name}' is not directly referenced in existing tests."

        target_files = [file_ctx.path][:max_changed_files]
        target_symbols = [sym.name] if sym is not None else []
        variation_tags = [category, file_ctx.language or "unknown"]
        if is_uncovered:
            variation_tags.append("coverage_gap")

        plans.append(
            TaskPlan(
                task_id=task_id,
                title=title,
                category=category,
                target_files=target_files,
                target_symbols=target_symbols,
                test_file=f"{test_dir}/{_test_filename(task_id, file_ctx.language, repo_map.test_framework)}",
                rationale=rationale,
                objective=objective,
                variation_tags=variation_tags,
            )
        )

    return plans
