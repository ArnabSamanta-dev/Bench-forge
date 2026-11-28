"""FastAPI local web dashboard and standalone app-window launcher for Coding Task Factory."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Literal, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import factory
from src.generator import generate_task
from src.guardrails import check_guardrails
from src.ingest import ingest_repo
from src.packager import (
    TaskSummaryEntry,
    build_summary_report,
    load_packaged_task,
    package_task,
    write_summary_report,
)
from src.planner import plan_tasks
from src.validator import load_guardrails_config, validate_task

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Coding Task Factory",
    description="Local developer workbench for benchmark task generation, validation, and AI evaluation.",
    version="1.0.0",
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}


class CloneRequest(BaseModel):
    url: str = Field(min_length=1)


class GenerateRequest(BaseModel):
    repo: str = Field(min_length=1)
    count: int = Field(default=5, ge=1, le=10)
    model: Optional[str] = None
    output: Optional[str] = None


class EvalBatchRequest(BaseModel):
    output: str = Field(min_length=1)
    solver: Literal["harbor", "blind-llm"] = "blind-llm"
    agent: Optional[str] = None
    model: Optional[str] = None


def _safe_bundle_dir(bundle: str) -> Path:
    """Resolve *bundle* strictly inside BASE_DIR to prevent path traversal."""
    candidate = (BASE_DIR / bundle).resolve()
    if candidate.parent != BASE_DIR.resolve() or not candidate.name.startswith("output"):
        raise HTTPException(status_code=400, detail=f"Invalid output bundle: {bundle}")
    if not candidate.is_dir():
        raise HTTPException(status_code=404, detail=f"Bundle not found: {bundle}")
    return candidate


def _read_json_if_exists(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_latest_harbor_mean(jobs_dir: Path, bundle_name: str) -> float | None:
    """Read the latest Harbor job mean reward for *bundle_name* if present on disk."""
    if not jobs_dir.is_dir():
        return None
    job_dirs = sorted(
        (p for p in jobs_dir.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for job_dir in job_dirs:
        data = _read_json_if_exists(job_dir / "result.json")
        if not isinstance(data, dict):
            continue
        evals = data.get("stats", {}).get("evals", {})
        for key, entry in evals.items():
            if bundle_name in key or len(evals) == 1:
                metrics = entry.get("metrics", [])
                if metrics and isinstance(metrics[0], dict) and "mean" in metrics[0]:
                    return float(metrics[0]["mean"])
    return None


def _read_latest_harbor_trial_rewards(jobs_dir: Path) -> dict[str, float]:
    """Return {task_id: reward} from the latest Harbor job directory under *jobs_dir*."""
    if not jobs_dir.is_dir():
        return {}
    job_dirs = sorted(
        (p for p in jobs_dir.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not job_dirs:
        return {}
    rewards: dict[str, float] = {}
    for trial_dir in job_dirs[0].iterdir():
        if not trial_dir.is_dir():
            continue
        reward_file = trial_dir / "verifier" / "reward.txt"
        if reward_file.is_file():
            try:
                val = float(reward_file.read_text(encoding="utf-8").strip())
            except ValueError:
                continue
            tid = trial_dir.name.split("__", 1)[0]
            rewards[tid] = val
    return rewards


def _build_bundle_summary(bundle_dir: Path) -> dict[str, Any]:
    """Aggregate summary_report.json, batch_eval_report.json, and Harbor nop/oracle refs."""
    summary_data = _read_json_if_exists(bundle_dir / "summary_report.json")
    batch_eval = _read_json_if_exists(bundle_dir / "batch_eval_report.json")
    nop_rewards = _read_latest_harbor_trial_rewards(BASE_DIR / "jobs_nop")
    oracle_rewards = _read_latest_harbor_trial_rewards(BASE_DIR / "jobs_oracle")

    tasks: list[dict[str, Any]] = []
    if isinstance(summary_data, dict) and isinstance(summary_data.get("tasks"), list):
        tasks = [dict(t) for t in summary_data["tasks"]]
    else:
        for tdir in sorted(bundle_dir.iterdir()):
            if tdir.is_dir() and tdir.name.startswith("task_") and (tdir / "task.toml").is_file():
                val_data = _read_json_if_exists(tdir / "validation_report.json")
                tasks.append(
                    {
                        "task_id": tdir.name,
                        "category": "feature",
                        "status": "ACCEPTED" if (isinstance(val_data, dict) and val_data.get("valid")) else "ACCEPTED",
                        "guardrails_passed": True,
                        "valid": True,
                        "baseline_pass": bool(val_data.get("baseline_pass")) if isinstance(val_data, dict) else False,
                        "patched_pass": bool(val_data.get("patched_pass")) if isinstance(val_data, dict) else False,
                        "unpatched_fail": bool(val_data.get("unpatched_fail")) if isinstance(val_data, dict) else False,
                        "duration_sec": float(val_data.get("duration_sec", 0.0)) if isinstance(val_data, dict) else 0.0,
                    }
                )

    for t in tasks:
        tid = t.get("task_id", "")
        if tid in nop_rewards:
            t["nop_reward"] = nop_rewards[tid]
        if tid in oracle_rewards:
            t["oracle_reward"] = oracle_rewards[tid]

    accepted = (
        int(summary_data["accepted_count"])
        if isinstance(summary_data, dict) and "accepted_count" in summary_data
        else sum(1 for t in tasks if t.get("status") == "ACCEPTED")
    )
    rejected = (
        int(summary_data["rejected_count"])
        if isinstance(summary_data, dict) and "rejected_count" in summary_data
        else len(tasks) - accepted
    )

    avg_solve_time: float | None = None
    if isinstance(batch_eval, dict) and isinstance(batch_eval.get("results"), list) and batch_eval["results"]:
        durations = [float(r.get("duration_sec", 0.0)) for r in batch_eval["results"]]
        avg_solve_time = round(sum(durations) / len(durations), 2)
    elif tasks:
        durations = [float(t.get("duration_sec", 0.0)) for t in tasks if t.get("duration_sec")]
        if durations:
            avg_solve_time = round(sum(durations) / len(durations), 2)

    return {
        "name": bundle_dir.name,
        "repo_name": summary_data.get("repo_name") if isinstance(summary_data, dict) else None,
        "base_commit": summary_data.get("base_commit") if isinstance(summary_data, dict) else None,
        "model_used": summary_data.get("model_used") if isinstance(summary_data, dict) else None,
        "total_tasks": len(tasks),
        "accepted_count": accepted,
        "rejected_count": rejected,
        "avg_solve_time": avg_solve_time,
        "tasks": tasks,
        "batch_eval": batch_eval if isinstance(batch_eval, dict) else None,
        "nop_mean": _read_latest_harbor_mean(BASE_DIR / "jobs_nop", bundle_dir.name),
        "oracle_mean": _read_latest_harbor_mean(BASE_DIR / "jobs_oracle", bundle_dir.name),
    }


def _create_job(kind: str, total: int = 1) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "kind": kind,
            "status": "running",
            "stage": "starting",
            "current": 0,
            "total": total,
            "task_states": {},
            "logs": [],
            "result": None,
            "error": None,
            "started_at": time.time(),
        }
    return job_id


def _update_job(
    job_id: str,
    *,
    status: str | None = None,
    stage: str | None = None,
    current: int | None = None,
    task_state: tuple[str, str] | None = None,
    log: str | None = None,
    result: Any = None,
    error: str | None = None,
) -> None:
    with _JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        if status is not None:
            job["status"] = status
        if stage is not None:
            job["stage"] = stage
        if current is not None:
            job["current"] = current
        if task_state is not None:
            job["task_states"][task_state[0]] = task_state[1]
        if log is not None:
            job["logs"].append(log)
        if result is not None:
            job["result"] = result
        if error is not None:
            job["error"] = error


@app.get("/")
def index() -> FileResponse:
    """Serve the single-page developer workbench."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(str(index_path))


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    """Return workspace repos, output bundles, presets, and existing report summaries."""
    cfg = load_guardrails_config()
    models_cfg = cfg.get("models", {})
    harbor_agents, available_models = factory.get_preset_options()

    repos_dir = BASE_DIR / "repos"
    repos = []
    for p in factory.scan_repos(repos_dir):
        try:
            repos.append(p.relative_to(BASE_DIR).as_posix())
        except ValueError:
            repos.append(str(p))

    bundles = [p.name for p in factory.scan_output_bundles(BASE_DIR)]
    bundle_summaries = {
        name: _build_bundle_summary(BASE_DIR / name)
        for name in bundles
    }

    return {
        "workspace": str(BASE_DIR),
        "repos": repos,
        "bundles": bundles,
        "bundle_summaries": bundle_summaries,
        "harbor_agents": harbor_agents,
        "available_models": available_models,
        "default_generator_model": models_cfg.get(
            "default_generator_model", "gemini/gemini-4-hydrogen"
        ),
        "default_evaluator_model": models_cfg.get(
            "default_evaluator_model", "gemini/gemini-4-hydrogen"
        ),
    }


@app.post("/api/clone")
def api_clone(req: CloneRequest) -> dict[str, Any]:
    """Clone a GitHub repository into ./repos/<name> using factory.clone_github_repo."""
    try:
        dest = factory.clone_github_repo(req.url, repos_dir=BASE_DIR / "repos")
        rel = dest.relative_to(BASE_DIR).as_posix()
        return {"status": "ok", "repo": rel}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _run_generate_worker(job_id: str, req: GenerateRequest) -> None:
    try:
        repo_path = (BASE_DIR / req.repo).resolve()
        cfg = load_guardrails_config()
        model_used = req.model or cfg.get("models", {}).get(
            "default_generator_model", "gemini/gemini-4-hydrogen"
        )
        out_name = req.output or f"output_{repo_path.name}"
        if not out_name.startswith("output"):
            out_name = f"output_{out_name}"
        output_dir = BASE_DIR / out_name

        _update_job(job_id, stage="ingest", log=f"[ingest] Scanning {req.repo}...")
        repo_map = ingest_repo(repo_path)
        _update_job(
            job_id,
            stage="plan",
            log=(
                f"[ingest] {repo_map.repo_name} @ {repo_map.base_commit[:10]} "
                f"({len(repo_map.source_files)} source, {len(repo_map.test_files)} test)"
            ),
        )

        plans = plan_tasks(repo_map, count=req.count)
        _update_job(job_id, log=f"[plan] Planned {len(plans)} tasks (max_workers=3)")

        entries_by_id: dict[str, TaskSummaryEntry] = {}

        def _process_plan(plan: Any) -> TaskSummaryEntry:
            try:
                _update_job(
                    job_id,
                    stage="generate",
                    task_state=(plan.task_id, "Drafting"),
                    log=f"[{plan.task_id}] Drafting ({plan.category}) -> {', '.join(plan.target_files)}...",
                )
                artifacts = generate_task(repo_map, plan, model=model_used)
                _update_job(
                    job_id,
                    stage="guardrails",
                    task_state=(plan.task_id, "3-State Check"),
                    log=f"[{plan.task_id}] Guardrails & 3-State Check (model={artifacts.model_used})...",
                )
                guard = check_guardrails(
                    repo_path=repo_map.repo_path,
                    patch_diff=artifacts.patch_diff,
                    instruction_md=artifacts.instruction_md,
                    test_rel_path=artifacts.test_file_path,
                    test_content=artifacts.test_content,
                    base_commit=repo_map.base_commit,
                )
                if not guard.passed:
                    reasons = [f"{v.rule}: {v.message}" for v in guard.violations]
                    _update_job(
                        job_id,
                        task_state=(plan.task_id, "Rejected"),
                        log=f"[{plan.task_id}] REJECTED (guardrails): {'; '.join(reasons)}",
                    )
                    return TaskSummaryEntry(
                        task_id=plan.task_id,
                        category=plan.category,
                        status="REJECTED",
                        guardrails_passed=False,
                        valid=False,
                        attempts=artifacts.attempts,
                        rejection_reasons=reasons,
                    )

                _update_job(job_id, stage="validate", task_state=(plan.task_id, "3-State Check"))
                val_report = validate_task(
                    repo_path=repo_map.repo_path,
                    task_id=plan.task_id,
                    patch_diff=artifacts.patch_diff,
                    test_content=artifacts.test_content,
                    test_rel_path=artifacts.test_file_path,
                    base_commit=repo_map.base_commit,
                    test_command=repo_map.test_command,
                )
                if val_report.valid:
                    _update_job(job_id, stage="package", log=f"[{plan.task_id}] Packaging Harbor bundle...")
                    pkg_dir = package_task(
                        output_dir=output_dir,
                        repo_name=repo_map.repo_name,
                        repo_path=repo_map.repo_path,
                        base_commit=repo_map.base_commit,
                        test_command=repo_map.test_command,
                        plan=plan,
                        artifacts=artifacts,
                        validation_report=val_report,
                    )
                    _update_job(
                        job_id,
                        task_state=(plan.task_id, "Harbor Packaged"),
                        log=f"[{plan.task_id}] ACCEPTED ({val_report.duration_sec:.2f}s)",
                    )
                    return TaskSummaryEntry(
                        task_id=plan.task_id,
                        category=plan.category,
                        status="ACCEPTED",
                        guardrails_passed=True,
                        valid=True,
                        baseline_pass=val_report.baseline_pass,
                        patched_pass=val_report.patched_pass,
                        unpatched_fail=val_report.unpatched_fail,
                        attempts=artifacts.attempts,
                        duration_sec=val_report.duration_sec,
                        package_dir=str(pkg_dir),
                    )
                reasons = [val_report.rejection_reason or "3-state validation failed"]
                _update_job(
                    job_id,
                    task_state=(plan.task_id, "Rejected"),
                    log=f"[{plan.task_id}] REJECTED (3-state): {reasons[0]}",
                )
                return TaskSummaryEntry(
                    task_id=plan.task_id,
                    category=plan.category,
                    status="REJECTED",
                    guardrails_passed=True,
                    valid=False,
                    baseline_pass=val_report.baseline_pass,
                    patched_pass=val_report.patched_pass,
                    unpatched_fail=val_report.unpatched_fail,
                    attempts=artifacts.attempts,
                    duration_sec=val_report.duration_sec,
                    rejection_reasons=reasons,
                )
            except Exception as task_exc:
                _update_job(
                    job_id,
                    task_state=(plan.task_id, "Rejected"),
                    log=f"[{plan.task_id}] ERROR: {task_exc}",
                )
                return TaskSummaryEntry(
                    task_id=plan.task_id,
                    category=plan.category,
                    status="REJECTED",
                    guardrails_passed=False,
                    valid=False,
                    rejection_reasons=[f"pipeline_error: {task_exc}"],
                )

        workers = max(1, min(3, len(plans)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            fmap = {pool.submit(_process_plan, p): p.task_id for p in plans}
            done_count = 0
            for fut in concurrent.futures.as_completed(fmap):
                tid = fmap[fut]
                entries_by_id[tid] = fut.result()
                done_count += 1
                _update_job(job_id, current=done_count)

        entries = [entries_by_id[p.task_id] for p in plans]

        summary = build_summary_report(
            repo_name=repo_map.repo_name,
            repo_path=repo_map.repo_path,
            base_commit=repo_map.base_commit,
            model_used=model_used,
            entries=entries,
        )
        write_summary_report(summary, output_dir=output_dir)
        _update_job(
            job_id,
            status="completed",
            stage="done",
            log=f"[done] Accepted {summary.accepted_count}/{summary.total_generated} in {out_name}",
            result={"output": out_name, "accepted": summary.accepted_count, "total": summary.total_generated},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", stage="error", error=str(exc), log=f"[error] {exc}")


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> dict[str, Any]:
    """Start background task generation job and return its job_id."""
    job_id = _create_job("generate", total=req.count)
    thread = threading.Thread(
        target=_run_generate_worker,
        args=(job_id, req),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id, "status": "running"}


def _run_eval_batch_worker(job_id: str, req: EvalBatchRequest) -> None:
    try:
        bundle_dir = _safe_bundle_dir(req.output)
        cfg = load_guardrails_config()
        model = req.model or cfg.get("models", {}).get(
            "default_evaluator_model", "gemini/gemini-4-hydrogen"
        )
        _update_job(
            job_id,
            stage="evaluating",
            log=f"[eval-batch] Starting {req.solver} evaluation on {req.output} with model={model}...",
        )
        report = factory.run_eval_batch(
            output_dir=bundle_dir,
            solver=req.solver,
            model=model,
            agent=req.agent,
            jobs_dir=BASE_DIR / "jobs_eval",
        )
        _update_job(
            job_id,
            status="completed",
            stage="done",
            current=report["total_tasks"],
            log=f"[done] Pass@1 = {report['passed_count']}/{report['total_tasks']} ({report['pass_at_1'] * 100:.1f}%)",
            result=report,
        )
    except Exception as exc:
        _update_job(job_id, status="failed", stage="error", error=str(exc), log=f"[error] {exc}")


@app.post("/api/eval-batch")
def api_eval_batch(req: EvalBatchRequest) -> dict[str, Any]:
    """Start background batch evaluation job and return its job_id."""
    _safe_bundle_dir(req.output)
    job_id = _create_job("eval-batch", total=1)
    thread = threading.Thread(
        target=_run_eval_batch_worker,
        args=(job_id, req),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id, "status": "running"}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    """Return status, stage, and live logs for a background job."""
    with _JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return dict(job)


@app.get("/api/bundle/{bundle}/task/{task_id}")
def get_task_artifacts(bundle: str, task_id: str) -> dict[str, Any]:
    """Return instruction.md, solution scripts/diff, tests, and validation metadata for a task."""
    bundle_dir = _safe_bundle_dir(bundle)
    try:
        pkg = load_packaged_task(task_id, output_dir=bundle_dir)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    tdir = pkg.package_dir
    solve_sh_path = tdir / "solution" / "solve.sh"
    test_sh_path = tdir / "tests" / "test.sh"
    task_toml_path = tdir / "task.toml"
    nop_rewards = _read_latest_harbor_trial_rewards(BASE_DIR / "jobs_nop")
    oracle_rewards = _read_latest_harbor_trial_rewards(BASE_DIR / "jobs_oracle")

    return {
        "bundle": bundle,
        "task_id": pkg.manifest.task_id,
        "manifest": pkg.manifest.model_dump(),
        "task_toml": task_toml_path.read_text(encoding="utf-8") if task_toml_path.is_file() else "",
        "instruction_md": pkg.instruction_md,
        "patch_diff": pkg.patch_diff,
        "solve_sh": solve_sh_path.read_text(encoding="utf-8") if solve_sh_path.is_file() else "",
        "test_sh": test_sh_path.read_text(encoding="utf-8") if test_sh_path.is_file() else "",
        "test_rel_path": pkg.test_rel_path,
        "test_content": pkg.test_content,
        "fail_to_pass": _read_json_if_exists(tdir / "tests" / "fail_to_pass.json") or [],
        "pass_to_pass": _read_json_if_exists(tdir / "tests" / "pass_to_pass.json") or [],
        "validation_report": pkg.validation_report.model_dump() if pkg.validation_report else None,
        "eval_report": _read_json_if_exists(tdir / "eval_report.json"),
        "nop_reward": nop_rewards.get(pkg.manifest.task_id),
        "oracle_reward": oracle_rewards.get(pkg.manifest.task_id),
    }


def _find_app_browser() -> str | None:
    """Locate Edge or Chrome executable for standalone --app window mode."""
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    for name in ("msedge", "google-chrome", "chromium", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _launch_app_window(url: str) -> None:
    """Open *url* in a borderless standalone browser window after a short server-boot delay."""
    time.sleep(1.0)
    browser = _find_app_browser()
    if browser:
        subprocess.Popen([browser, f"--app={url}"])
    else:
        webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Coding Task Factory Web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--app",
        action="store_true",
        help="Open in a standalone borderless desktop app window (Edge/Chrome --app mode).",
    )
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if args.app:
        threading.Thread(target=_launch_app_window, args=(url,), daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
