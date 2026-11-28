"""Typer + Rich CLI entrypoint for the Coding Task Factory."""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import IntPrompt, Prompt
from rich.table import Table

from src.evaluator import evaluate_task, write_eval_report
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
from src.validator import load_guardrails_config, validate_task, write_validation_report

app = typer.Typer(
    name="factory",
    help="Coding Task Factory: contamination-free coding benchmark generator, 3-state validator, and blind evaluator.",
    no_args_is_help=True,
)
console = Console()


def scan_repos(repos_dir: Path = Path("repos")) -> list[Path]:
    """Return sorted subdirectories inside *repos_dir* that look like Git repositories."""
    if not repos_dir.is_dir():
        return []
    return sorted(
        p for p in repos_dir.iterdir()
        if p.is_dir() and ((p / ".git").exists() or any(p.iterdir()))
    )


def clone_github_repo(url: str, repos_dir: Path = Path("repos")) -> Path:
    """Clone a GitHub repository URL into *repos_dir/<name>* if not already present."""
    clean_url = url.strip().rstrip("/")
    repo_name = clean_url.rsplit("/", 1)[-1]
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]
    if not repo_name:
        raise typer.BadParameter(f"Could not derive repository name from URL: {url}")

    repos_dir.mkdir(parents=True, exist_ok=True)
    dest = repos_dir / repo_name
    if not dest.exists():
        res = subprocess.run(
            ["git", "clone", clean_url, str(dest)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise typer.BadParameter(
                f"Failed to clone {clean_url}: {res.stderr.strip() or res.stdout.strip()}"
            )
    ingest_repo(dest)
    return dest


def select_repo_interactive(repos_dir: Path = Path("repos")) -> Path:
    """Interactively pick a repository from *repos_dir* or clone a new GitHub URL."""
    existing = scan_repos(repos_dir)
    console.print("\n[bold cyan]Available Repositories:[/bold cyan]")
    for idx, repo_path in enumerate(existing, start=1):
        console.print(f"  [{idx}] {repo_path}")
    console.print("  [0] Enter a new GitHub URL to clone")

    choice = IntPrompt.ask(
        "Select repository number",
        default=1 if existing else 0,
    )
    if choice == 0:
        url = Prompt.ask("Enter GitHub repository URL")
        return clone_github_repo(url, repos_dir=repos_dir)
    if 1 <= choice <= len(existing):
        return existing[choice - 1]
    raise typer.BadParameter(f"Invalid repository selection: {choice}")


def scan_output_bundles(base_dir: Path = Path(".")) -> list[Path]:
    """Scan *base_dir* for output* directories containing packaged task_* bundles."""
    if not base_dir.is_dir():
        return []
    bundles: list[Path] = []
    for p in sorted(base_dir.iterdir()):
        if p.is_dir() and p.name.startswith("output"):
            if any(c.is_dir() and c.name.startswith("task_") for c in p.iterdir()):
                bundles.append(p)
    return bundles


def get_preset_options(
    config_path: str | Path | None = None,
) -> tuple[list[str], list[str]]:
    """Return (harbor_agents, available_models) presets from config/guardrails.toml."""
    cfg = load_guardrails_config(config_path)
    models_cfg = cfg.get("models", {})
    agents = list(
        models_cfg.get("harbor_agents")
        or ["terminus-2", "claude-code", "openhands"]
    )
    models = list(
        models_cfg.get("available_models")
        or [
            "gemini/gemini-3.6-flash",
            "gemini/gemini-3.5-flash",
            "gemini/gemini-4-hydrogen",
        ]
    )
    return agents, models


def _prompt_choice_with_custom(
    label: str,
    presets: list[str],
    allow_custom: bool = True,
) -> str:
    """Display a numbered menu of *presets* (with optional custom input) and return selection."""
    console.print(f"\n[bold cyan]{label}:[/bold cyan]")
    for idx, item in enumerate(presets, start=1):
        console.print(f"  [{idx}] {item}")
    if allow_custom:
        console.print("  [0] Custom input")

    choice = IntPrompt.ask(f"Select {label.lower()}", default=1)
    if allow_custom and choice == 0:
        return Prompt.ask(f"Enter custom {label.lower()}").strip()
    if 1 <= choice <= len(presets):
        return presets[choice - 1]
    raise typer.BadParameter(f"Invalid selection for {label}: {choice}")


def select_agent_and_model(
    solver: str,
    config_path: str | Path | None = None,
) -> tuple[Optional[str], str]:
    """Interactively select Harbor agent (if solver=='harbor') and target LLM model."""
    agents, models = get_preset_options(config_path)
    selected_agent: Optional[str] = None
    if solver == "harbor":
        selected_agent = _prompt_choice_with_custom("Harbor Agent", agents, allow_custom=True)
    selected_model = _prompt_choice_with_custom("Model", models, allow_custom=True)
    return selected_agent, selected_model


@app.command()
def generate(
    repo: Optional[Path] = typer.Option(
        None,
        "--repo",
        help="Path to target Git repository (interactive selector if omitted).",
    ),
    count: int = typer.Option(5, "--count", min=1, help="Number of tasks to plan and generate."),
    gen_model: Optional[str] = typer.Option(
        None,
        "--gen-model",
        help="Override default generator model from config/guardrails.toml.",
    ),
    output: Path = typer.Option(Path("output"), "--output", help="Output directory for task bundles."),
) -> None:
    """Ingest a repository, plan varied tasks, synthesize artifacts, enforce guardrails, and run 3-state validation."""
    if repo is None:
        repo = select_repo_interactive()
    cfg = load_guardrails_config()
    model_used = gen_model or cfg.get("models", {}).get(
        "default_generator_model", "gemini/gemini-4-hydrogen"
    )

    with console.status(f"[bold cyan]Ingesting repository {repo}...[/bold cyan]"):
        repo_map = ingest_repo(repo)

    console.print(
        Panel(
            f"[bold]Repo:[/bold] {repo_map.repo_name} ({repo_map.base_commit[:10]})\n"
            f"[bold]Test Framework:[/bold] {repo_map.test_framework} (`{repo_map.test_command}`)\n"
            f"[bold]Files:[/bold] {len(repo_map.source_files)} source, {len(repo_map.test_files)} test\n"
            f"[bold]Generator Model:[/bold] {model_used}",
            title="Step 1: Repository Ingested",
            border_style="cyan",
        )
    )

    plans = plan_tasks(repo_map, count=count)
    plan_table = Table(title="Step 2: Planned Task Candidates", show_lines=False)
    plan_table.add_column("Task ID", style="bold")
    plan_table.add_column("Category", style="magenta")
    plan_table.add_column("Target Files")
    plan_table.add_column("Symbols")
    for p in plans:
        plan_table.add_row(
            p.task_id,
            p.category,
            ", ".join(p.target_files),
            ", ".join(p.target_symbols) or "-",
        )
    console.print(plan_table)

    summary_entries_by_id: dict[str, TaskSummaryEntry] = {}

    def _run_one_plan(plan: Any, prog_id: Any) -> TaskSummaryEntry:
        try:
            artifacts = generate_task(repo_map, plan, model=model_used)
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
                progress.update(
                    prog_id,
                    description=f"[red]REJECTED[/red] {plan.task_id} (guardrails)",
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
                pkg_dir = package_task(
                    output_dir=output,
                    repo_name=repo_map.repo_name,
                    repo_path=repo_map.repo_path,
                    base_commit=repo_map.base_commit,
                    test_command=repo_map.test_command,
                    plan=plan,
                    artifacts=artifacts,
                    validation_report=val_report,
                )
                progress.update(
                    prog_id,
                    description=f"[green]ACCEPTED[/green] {plan.task_id} ({val_report.duration_sec:.2f}s)",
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
            progress.update(
                prog_id,
                description=f"[red]REJECTED[/red] {plan.task_id} (3-state validation)",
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
        except Exception as exc:
            progress.update(
                prog_id,
                description=f"[red]ERROR[/red] {plan.task_id}: {exc}",
            )
            return TaskSummaryEntry(
                task_id=plan.task_id,
                category=plan.category,
                status="REJECTED",
                guardrails_passed=False,
                valid=False,
                rejection_reasons=[f"pipeline_error: {exc}"],
            )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        prog_ids = {
            plan.task_id: progress.add_task(
                f"Processing {plan.task_id} ({plan.category})...", total=None
            )
            for plan in plans
        }
        workers = max(1, min(3, len(plans)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(_run_one_plan, plan, prog_ids[plan.task_id]): plan.task_id
                for plan in plans
            }
            for future in concurrent.futures.as_completed(future_map):
                tid = future_map[future]
                summary_entries_by_id[tid] = future.result()

    summary_entries = [summary_entries_by_id[p.task_id] for p in plans]

    summary = build_summary_report(
        repo_name=repo_map.repo_name,
        repo_path=repo_map.repo_path,
        base_commit=repo_map.base_commit,
        model_used=model_used,
        entries=summary_entries,
    )
    summary_path = write_summary_report(summary, output_dir=output)

    results_table = Table(title="Factory Run Summary", show_lines=True)
    results_table.add_column("Task ID", style="bold")
    results_table.add_column("Category")
    results_table.add_column("Guardrails")
    results_table.add_column("3-State (B/P/U)")
    results_table.add_column("Status")
    results_table.add_column("Time (s)", justify="right")
    results_table.add_column("Notes")

    for e in summary_entries:
        g_badge = "[green]PASS[/green]" if e.guardrails_passed else "[red]FAIL[/red]"
        b_icon = "P" if e.baseline_pass else "-"
        p_icon = "P" if e.patched_pass else "-"
        u_icon = "F" if e.unpatched_fail else "-"
        status_badge = (
            "[bold green]ACCEPTED[/bold green]"
            if e.status == "ACCEPTED"
            else "[bold red]REJECTED[/bold red]"
        )
        notes = e.package_dir if e.status == "ACCEPTED" else " ".join("; ".join(e.rejection_reasons).split())
        if notes and len(notes) > 96:
            notes = notes[:93] + "..."
        results_table.add_row(
            e.task_id,
            e.category,
            g_badge,
            f"{b_icon}/{p_icon}/{u_icon}",
            status_badge,
            f"{e.duration_sec:.2f}",
            notes or "",
        )

    console.print(results_table)
    console.print(
        f"[bold]Accepted:[/bold] {summary.accepted_count}/{summary.total_generated} | "
        f"[bold]Summary saved:[/bold] {summary_path}"
    )


@app.command()
def validate(
    task_id: str = typer.Option(..., "--task-id", help="Task ID to re-validate (e.g. task_001)."),
    output: Path = typer.Option(Path("output"), "--output", help="Output directory containing task bundles."),
) -> None:
    """Re-run static guardrails and the 3-state quality gate on an existing packaged task."""
    pkg = load_packaged_task(task_id, output_dir=output)
    m = pkg.manifest

    with console.status(f"[bold cyan]Running guardrails & 3-state validation for {task_id}...[/bold cyan]"):
        guard = check_guardrails(
            repo_path=m.repo_path,
            patch_diff=pkg.patch_diff,
            instruction_md=pkg.instruction_md,
            test_rel_path=pkg.test_rel_path,
            test_content=pkg.test_content,
            base_commit=m.base_commit,
        )
        report = validate_task(
            repo_path=m.repo_path,
            task_id=m.task_id,
            patch_diff=pkg.patch_diff,
            test_content=pkg.test_content,
            test_rel_path=pkg.test_rel_path,
            base_commit=m.base_commit,
            test_command=m.test_command,
        )
        write_validation_report(report, pkg.package_dir / "validation_report.json")

    table = Table(title=f"3-State Validation Report: {task_id}", show_lines=True)
    table.add_column("State", style="bold")
    table.add_column("Required")
    table.add_column("Exit Code", justify="right")
    table.add_column("Duration (s)", justify="right")
    table.add_column("Gate Result")

    for key in ("baseline", "patched", "unpatched"):
        st = report.states.get(key)
        if st is None:
            table.add_row(key.title(), "-", "-", "-", "[yellow]SKIPPED[/yellow]")
        else:
            badge = "[bold green]PASS[/bold green]" if st.passed_gate else "[bold red]FAIL[/bold red]"
            table.add_row(
                key.title(),
                st.required_outcome.upper(),
                str(st.exit_code),
                f"{st.duration_sec:.2f}",
                badge,
            )

    console.print(table)
    guard_badge = "[green]PASS[/green]" if guard.passed else "[red]FAIL[/red]"
    overall_badge = "[bold green]VALID[/bold green]" if (guard.passed and report.valid) else "[bold red]INVALID[/bold red]"
    console.print(
        f"[bold]Guardrails:[/bold] {guard_badge} | [bold]Overall:[/bold] {overall_badge} "
        f"([bold]Total:[/bold] {report.duration_sec:.2f}s)"
    )
    if not (guard.passed and report.valid):
        raise typer.Exit(code=1)


@app.command("eval")
def eval_cmd(
    task_id: str = typer.Option(..., "--task-id", help="Task ID to benchmark (e.g. task_001)."),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Target LiteLLM model to evaluate (defaults to config/guardrails.toml).",
    ),
    output: Path = typer.Option(Path("output"), "--output", help="Output directory containing task bundles."),
) -> None:
    """Blindly evaluate a model on a single task using ONLY instruction.md and the base repository."""
    pkg = load_packaged_task(task_id, output_dir=output)
    cfg = load_guardrails_config()
    target_model = model or cfg.get("models", {}).get(
        "default_evaluator_model", "gemini/gemini-4-hydrogen"
    )

    with console.status(
        f"[bold cyan]Blindly evaluating {target_model} on {task_id}...[/bold cyan]"
    ):
        result = evaluate_task(pkg, model=target_model)
        report_path = write_eval_report(result, pkg.package_dir / "eval_report.json")

    status_badge = (
        "[bold green]PASSED[/bold green]"
        if result.passed
        else "[bold red]FAILED[/bold red]"
    )
    table = Table(title=f"Blind Evaluation Result: {task_id}", show_lines=True)
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Task ID", result.task_id)
    table.add_row("Model", result.model)
    table.add_row("Patch Applied", "YES" if result.patch_applied else "NO")
    table.add_row("Exit Code", str(result.exit_code))
    table.add_row("Duration (s)", f"{result.duration_sec:.2f}")
    table.add_row("Status", status_badge)
    if result.error:
        table.add_row("Error", result.error)
    table.add_row("Report Path", str(report_path))
    console.print(table)

    if result.stdout.strip():
        console.print(Panel(result.stdout.strip(), title="Test Output (stdout)", border_style="dim"))
    if result.stderr.strip():
        console.print(Panel(result.stderr.strip(), title="Error Output (stderr)", border_style="red"))

    if not result.passed:
        raise typer.Exit(code=1)


def _find_harbor_executable() -> str:
    """Locate harbor executable adjacent to sys.executable, falling back to 'harbor'."""
    scripts_dir = Path(sys.executable).parent
    for name in ("harbor.exe", "harbor"):
        candidate = scripts_dir / name
        if candidate.is_file():
            return str(candidate)
    return "harbor"


def _parse_harbor_job_results(jobs_dir: Path, task_ids: list[str]) -> list[dict[str, Any]]:
    """Parse the latest Harbor job directory under *jobs_dir* into per-task entries."""
    job_dirs = sorted(
        (p for p in jobs_dir.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
    ) if jobs_dir.is_dir() else []

    if not job_dirs:
        return [
            {
                "task_id": tid,
                "status": "FAILED",
                "passed": False,
                "reward": 0.0,
                "duration_sec": 0.0,
                "error": "No Harbor job output directory found",
            }
            for tid in task_ids
        ]

    latest_job = job_dirs[-1]
    task_map: dict[str, dict[str, Any]] = {}
    for trial_dir in latest_job.iterdir():
        if not trial_dir.is_dir():
            continue
        reward_file = trial_dir / "verifier" / "reward.txt"
        reward = 0.0
        if reward_file.is_file():
            try:
                reward = float(reward_file.read_text(encoding="utf-8").strip())
            except ValueError:
                reward = 0.0
        # Trial directory names typically start with '<task_id>__'
        matched_id = next((tid for tid in task_ids if trial_dir.name.startswith(tid)), trial_dir.name)
        passed = reward >= 1.0
        task_map[matched_id] = {
            "task_id": matched_id,
            "status": "PASSED" if passed else "FAILED",
            "passed": passed,
            "reward": reward,
            "duration_sec": 0.0,
            "error": None,
        }

    return [
        task_map.get(
            tid,
            {
                "task_id": tid,
                "status": "FAILED",
                "passed": False,
                "reward": 0.0,
                "duration_sec": 0.0,
                "error": "Trial result missing",
            },
        )
        for tid in task_ids
    ]


def run_eval_batch(
    output_dir: Path,
    solver: str,
    model: str,
    agent: Optional[str] = None,
    jobs_dir: Path = Path("jobs_eval"),
    eval_fn: Any = None,
) -> dict[str, Any]:
    """Evaluate all packaged tasks in *output_dir* using *solver* ('harbor' or 'blind-llm')."""
    if solver not in ("harbor", "blind-llm"):
        raise typer.BadParameter(f"Unsupported solver '{solver}'. Choose 'harbor' or 'blind-llm'.")

    task_dirs = sorted(
        p for p in output_dir.iterdir()
        if p.is_dir() and p.name.startswith("task_") and (p / "task.toml").is_file()
    )
    if not task_dirs:
        raise typer.BadParameter(f"No packaged tasks found under {output_dir}")

    task_ids = [p.name for p in task_dirs]
    results: list[dict[str, Any]] = []

    if solver == "blind-llm":
        runner = eval_fn or evaluate_task
        for tid in task_ids:
            pkg = load_packaged_task(tid, output_dir=output_dir)
            res = runner(pkg, model=model)
            write_eval_report(res, pkg.package_dir / "eval_report.json")
            results.append(
                {
                    "task_id": res.task_id,
                    "status": res.status,
                    "passed": res.passed,
                    "reward": 1.0 if res.passed else 0.0,
                    "duration_sec": res.duration_sec,
                    "error": res.error,
                }
            )
    else:
        chosen_agent = agent or "terminus-2"
        harbor_bin = _find_harbor_executable()
        cmd = [
            harbor_bin,
            "run",
            "-p",
            str(output_dir),
            "-a",
            chosen_agent,
            "-m",
            model,
            "-o",
            str(jobs_dir),
        ]
        proc = subprocess.run(cmd, capture_output=False, text=True, check=False)
        results = _parse_harbor_job_results(jobs_dir, task_ids)
        if proc.returncode != 0 and all(not r["passed"] for r in results):
            for r in results:
                r["error"] = r["error"] or f"harbor exited with code {proc.returncode}"

    passed_count = sum(1 for r in results if r["passed"])
    total_tasks = len(results)
    pass_at_1 = round(passed_count / total_tasks, 4) if total_tasks else 0.0

    report: dict[str, Any] = {
        "output_dir": str(output_dir),
        "solver": solver,
        "agent": agent if solver == "harbor" else None,
        "model": model,
        "total_tasks": total_tasks,
        "passed_count": passed_count,
        "pass_at_1": pass_at_1,
        "results": results,
    }
    report_path = output_dir / "batch_eval_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    table = Table(title=f"Batch Evaluation Summary ({solver} | {model})", show_lines=True)
    table.add_column("Task ID", style="bold")
    table.add_column("Status")
    table.add_column("Reward", justify="right")
    table.add_column("Duration (s)", justify="right")
    table.add_column("Error")
    for r in results:
        badge = "[bold green]PASSED[/bold green]" if r["passed"] else "[bold red]FAILED[/bold red]"
        table.add_row(
            r["task_id"],
            badge,
            f"{r['reward']:.1f}",
            f"{r['duration_sec']:.2f}",
            r.get("error") or "-",
        )
    console.print(table)
    console.print(
        f"[bold]Pass@1:[/bold] {passed_count}/{total_tasks} ({pass_at_1 * 100:.1f}%) | "
        f"[bold]Saved:[/bold] {report_path}"
    )
    return report


@app.command("eval-batch")
def eval_batch(
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        help="Task bundle directory (interactive selector if omitted).",
    ),
    solver: Optional[str] = typer.Option(
        None,
        "--solver",
        help="Solver runner: 'harbor' or 'blind-llm' (interactive selector if omitted).",
    ),
    agent: Optional[str] = typer.Option(
        None,
        "--agent",
        help="Harbor agent name (when --solver harbor).",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Target LLM model (interactive selector if omitted).",
    ),
    jobs_dir: Path = typer.Option(
        Path("jobs_eval"),
        "--jobs-dir",
        help="Directory for Harbor job outputs.",
    ),
) -> None:
    """Evaluate all tasks in an output bundle using Harbor or blind-llm and write batch_eval_report.json."""
    if output is None:
        bundles = scan_output_bundles()
        if not bundles:
            raise typer.BadParameter("No output* task bundle directories found.")
        chosen = _prompt_choice_with_custom(
            "Task Bundle", [str(b) for b in bundles], allow_custom=True
        )
        output = Path(chosen)

    if solver is None:
        solver = _prompt_choice_with_custom(
            "Solver Runner", ["harbor", "blind-llm"], allow_custom=False
        )

    if model is None or (solver == "harbor" and agent is None):
        sel_agent, sel_model = select_agent_and_model(solver)
        if agent is None:
            agent = sel_agent
        if model is None:
            model = sel_model

    run_eval_batch(
        output_dir=output,
        solver=solver,
        model=model,
        agent=agent,
        jobs_dir=jobs_dir,
    )


@app.command("interactive")
def interactive_menu() -> None:
    """Launch an interactive menu to generate tasks or run batch evaluations."""
    console.print(
        Panel(
            "[bold cyan]Coding Task Factory — Interactive Mode[/bold cyan]\n"
            "  [1] Generate new tasks (interactive repo & model selector)\n"
            "  [2] Batch evaluate an output bundle (Harbor or blind-llm)",
            border_style="cyan",
        )
    )
    action = IntPrompt.ask("Choose an action", default=1)
    if action == 1:
        repo = select_repo_interactive()
        count = IntPrompt.ask("Number of tasks to generate", default=5)
        _, models = get_preset_options()
        gen_model = _prompt_choice_with_custom("Generator Model", models, allow_custom=True)
        out_str = Prompt.ask("Output directory", default=f"output_{repo.name}")
        generate(repo=repo, count=count, gen_model=gen_model, output=Path(out_str))
    elif action == 2:
        eval_batch(output=None, solver=None, agent=None, model=None)
    else:
        raise typer.BadParameter(f"Unknown action: {action}")


if __name__ == "__main__":
    app()
