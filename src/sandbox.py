"""Isolated Git worktree sandbox for safely testing candidate patches and tests."""

from __future__ import annotations

import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class SandboxError(RuntimeError):
    """Raised when sandbox creation, Git operations, or teardown fail."""


class CommandResult(BaseModel):
    """Captured result from executing a subprocess inside the sandbox."""

    command: str
    exit_code: int
    duration_sec: float
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


def _remove_readonly(func: Any, path: str, _exc_info: Any) -> None:
    """Clear read-only bits on Windows before retrying file/dir removal."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


class GitSandbox:
    """Context manager creating a detached Git worktree at a pinned commit."""

    def __init__(
        self,
        repo_path: str | Path,
        base_commit: str | None = None,
        worktree_root: str | Path | None = None,
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        if not self.repo_path.exists():
            raise SandboxError(f"Repository path does not exist: {self.repo_path}")

        self._verify_git_repo()
        self.base_commit = self._resolve_commit(base_commit)
        self.worktree_root = Path(worktree_root).resolve() if worktree_root else None
        self._temp_parent: Path | None = None
        self.path: Path | None = None

    def _run_git(
        self,
        args: list[str],
        cwd: Path | None = None,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        target_cwd = cwd or self.repo_path
        return subprocess.run(
            ["git", "-C", str(target_cwd), *args],
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def _verify_git_repo(self) -> None:
        proc = self._run_git(["rev-parse", "--is-inside-work-tree"])
        if proc.returncode != 0 or proc.stdout.strip().lower() != "true":
            raise SandboxError(
                f"Not a valid Git repository: {self.repo_path} ({proc.stderr.strip()})"
            )

    def _resolve_commit(self, base_commit: str | None) -> str:
        ref = f"{base_commit}^{{commit}}" if base_commit else "HEAD"
        proc = self._run_git(["rev-parse", "--verify", ref])
        if proc.returncode != 0:
            raise SandboxError(
                f"Failed to resolve base commit '{base_commit or 'HEAD'}': {proc.stderr.strip()}"
            )
        return proc.stdout.strip()

    def setup(self) -> Path:
        """Create the detached Git worktree in an isolated temporary directory."""
        if self.path is not None:
            return self.path

        if self.worktree_root is not None:
            self.worktree_root.mkdir(parents=True, exist_ok=True)
        temp_parent = Path(
            tempfile.mkdtemp(prefix="ctf_sandbox_", dir=self.worktree_root)
        )
        worktree_dir = temp_parent / "repo"

        proc = self._run_git(
            ["worktree", "add", "--detach", str(worktree_dir), self.base_commit]
        )
        if proc.returncode != 0:
            shutil.rmtree(temp_parent, onexc=_remove_readonly)
            raise SandboxError(
                f"Failed to create Git worktree at {self.base_commit}: {proc.stderr.strip()}"
            )

        self._temp_parent = temp_parent
        self.path = worktree_dir
        return self.path

    def teardown(self) -> None:
        """Remove the isolated Git worktree and prune worktree metadata."""
        if self.path is not None:
            self._run_git(["worktree", "remove", "--force", str(self.path)])
            self._run_git(["worktree", "prune"])
            self.path = None

        if self._temp_parent is not None and self._temp_parent.exists():
            shutil.rmtree(self._temp_parent, onexc=_remove_readonly)
        self._temp_parent = None

    def __enter__(self) -> GitSandbox:
        self.setup()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.teardown()

    def _require_path(self) -> Path:
        if self.path is None:
            raise SandboxError("Sandbox has not been initialized. Call setup() first.")
        return self.path

    def reset(self) -> None:
        """Hard-reset the sandbox to base_commit and remove all untracked files."""
        worktree = self._require_path()
        reset_proc = self._run_git(["reset", "--hard", self.base_commit], cwd=worktree)
        if reset_proc.returncode != 0:
            raise SandboxError(f"git reset failed: {reset_proc.stderr.strip()}")

        clean_proc = self._run_git(["clean", "-fdx"], cwd=worktree)
        if clean_proc.returncode != 0:
            raise SandboxError(f"git clean failed: {clean_proc.stderr.strip()}")

    @staticmethod
    def _normalize_patch(patch_text: str) -> str:
        if patch_text and not patch_text.endswith("\n"):
            return patch_text + "\n"
        return patch_text

    def check_patch(self, patch_text: str) -> CommandResult:
        """Dry-run git apply --check inside the sandbox."""
        worktree = self._require_path()
        start = time.monotonic()
        proc = self._run_git(
            ["apply", "--check", "--whitespace=nowarn", "-"],
            cwd=worktree,
            input_text=self._normalize_patch(patch_text),
        )
        return CommandResult(
            command="git apply --check --whitespace=nowarn -",
            exit_code=proc.returncode,
            duration_sec=round(time.monotonic() - start, 4),
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    def apply_patch(self, patch_text: str) -> CommandResult:
        """Apply a unified diff inside the sandbox."""
        worktree = self._require_path()
        start = time.monotonic()
        proc = self._run_git(
            ["apply", "--whitespace=nowarn", "-"],
            cwd=worktree,
            input_text=self._normalize_patch(patch_text),
        )
        return CommandResult(
            command="git apply --whitespace=nowarn -",
            exit_code=proc.returncode,
            duration_sec=round(time.monotonic() - start, 4),
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    def write_file(self, rel_path: str | Path, content: str) -> Path:
        """Safely write a file inside the sandbox, blocking path traversal."""
        worktree = self._require_path()
        candidate = (worktree / rel_path).resolve()
        try:
            candidate.relative_to(worktree.resolve())
        except ValueError as exc:
            raise SandboxError(
                f"Refusing to write outside sandbox: {rel_path}"
            ) from exc

        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text(content, encoding="utf-8")
        return candidate

    def run_command(
        self,
        command: str | list[str],
        timeout_sec: int = 60,
        env_overrides: dict[str, str] | None = None,
    ) -> CommandResult:
        """Run a command inside the sandbox with a strict timeout."""
        worktree = self._require_path()
        if isinstance(command, str):
            parts = shlex.split(command)
            cmd_str = command
        else:
            parts = list(command)
            cmd_str = shlex.join(parts)

        if not parts:
            raise SandboxError("Cannot execute an empty command.")

        env = os.environ.copy()
        venv_bin = str(Path(sys.executable).parent)
        env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
        py_paths = [str(worktree)]
        if (worktree / "src").is_dir():
            py_paths.insert(0, str(worktree / "src"))
        if env.get("PYTHONPATH"):
            py_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
        if env_overrides:
            env.update(env_overrides)

        resolved_cmd = self._resolve_executable(parts, env["PATH"])
        start = time.monotonic()
        popen_kwargs: dict = {
            "cwd": worktree,
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(resolved_cmd, **popen_kwargs)
        try:
            stdout, stderr = proc.communicate(timeout=timeout_sec)
            return CommandResult(
                command=cmd_str,
                exit_code=proc.returncode,
                duration_sec=round(time.monotonic() - start, 4),
                stdout=stdout or "",
                stderr=stderr or "",
                timed_out=False,
            )
        except subprocess.TimeoutExpired:
            self._kill_process_tree(proc)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except Exception:
                stdout, stderr = "", ""
            return CommandResult(
                command=cmd_str,
                exit_code=-1,
                duration_sec=round(time.monotonic() - start, 4),
                stdout=stdout or "",
                stderr=stderr or "",
                timed_out=True,
            )

    @staticmethod
    def _kill_process_tree(proc: subprocess.Popen) -> None:
        """Forcefully terminate *proc* and any child processes."""
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=5,
                )
            else:
                import signal
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    @staticmethod
    def _resolve_executable(parts: list[str], path_env: str) -> list[str]:
        head = parts[0]
        if head in ("pytest", "py.test"):
            return [sys.executable, "-m", "pytest", *parts[1:]]
        if head in ("python", "python3"):
            return [sys.executable, *parts[1:]]
        which_path = shutil.which(head, path=path_env)
        if which_path:
            return [which_path, *parts[1:]]
        return parts
