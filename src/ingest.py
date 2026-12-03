"""Repository ingestion and tree-sitter structural slicing."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from typing import Literal

import pathspec
import tree_sitter_language_pack as tslp
from pydantic import BaseModel, Field

DEFAULT_IGNORE_PATTERNS = [
    ".git/",
    "node_modules/",
    ".venv/",
    "venv/",
    "__pycache__/",
    "*.py[cod]",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    "dist/",
    "build/",
    ".worktrees/",
    "worktrees/",
    "tmp_worktrees/",
]

EXTENSION_LANGUAGE_FALLBACK = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".hh": "cpp",
}


class IngestError(RuntimeError):
    """Raised when repository ingestion fails preconditions."""


class SymbolContext(BaseModel):
    """Extracted symbol metadata from tree-sitter parsing."""

    name: str
    kind: Literal["function", "class", "method"]
    signature: str
    docstring: str | None = None
    start_line: int
    end_line: int
    parent: str | None = None


class FileContext(BaseModel):
    """Structural summary for a single repository file."""

    path: str
    language: str | None = None
    is_test: bool = False
    line_count: int = 0
    imports: list[str] = Field(default_factory=list)
    symbols: list[SymbolContext] = Field(default_factory=list)
    source_preview: str = ""


class RepoMap(BaseModel):
    """Complete structural map of an ingested Git repository."""

    repo_name: str
    repo_path: str
    base_commit: str
    is_clean: bool
    test_framework: str
    test_command: str
    test_directories: list[str] = Field(default_factory=list)
    test_files: list[str] = Field(default_factory=list)
    source_files: list[str] = Field(default_factory=list)
    files: list[FileContext] = Field(default_factory=list)


def _run_git(repo_path: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_path), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _load_gitignore_spec(repo_path: Path) -> pathspec.PathSpec:
    lines = list(DEFAULT_IGNORE_PATTERNS)
    gitignore = repo_path / ".gitignore"
    if gitignore.is_file():
        lines.extend(gitignore.read_text(encoding="utf-8", errors="replace").splitlines())
    return pathspec.PathSpec.from_lines("gitignore", lines)


def _is_test_path(rel_posix: str) -> bool:
    p = Path(rel_posix)
    parts_lower = [part.lower() for part in p.parts]
    name_lower = p.name.lower()
    if any(part in ("test", "tests", "__tests__", "test_lib_json") for part in parts_lower[:-1]):
        if p.suffix in (".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".cpp", ".cc", ".cxx", ".c"):
            return p.name != "__init__.py" and p.name != "conftest.py"
    return (
        name_lower.startswith("test_")
        or name_lower.endswith("_test.py")
        or name_lower.endswith("_test.go")
        or name_lower.endswith("_test.cpp")
        or ".test." in name_lower
        or ".spec." in name_lower
    )


def _detect_language(file_path: Path) -> str | None:
    try:
        lang = tslp.detect_language_from_path(str(file_path))
        if lang:
            return lang
    except Exception:
        pass
    return EXTENSION_LANGUAGE_FALLBACK.get(file_path.suffix.lower())


def _node_text(source_bytes: bytes, node: tslp.Node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode(
        "utf-8", errors="replace"
    )


def _clean_docstring(raw: str) -> str | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        val = ast.literal_eval(stripped)
        if isinstance(val, str):
            return val.strip()
    except Exception:
        pass
    for quote in ('"""', "'''", '"', "'"):
        if stripped.startswith(quote) and stripped.endswith(quote) and len(stripped) >= 2 * len(quote):
            return stripped[len(quote) : -len(quote)].strip()
    return stripped


def _extract_python_docstring(source_bytes: bytes, block_node: tslp.Node | None) -> str | None:
    if block_node is None:
        return None
    for child in block_node.children:
        if child.type == "docstring":
            return _clean_docstring(_node_text(source_bytes, child))
        if child.type == "expression_statement":
            for sub in child.children:
                if sub.type == "string":
                    return _clean_docstring(_node_text(source_bytes, sub))
            return None
        if child.type not in ("comment", "newline", "indent"):
            return None
    return None


def _python_signature(source_bytes: bytes, node: tslp.Node) -> str:
    body = node.child_by_field_name("body")
    end_byte = body.start_byte if body is not None else node.end_byte
    sig = source_bytes[node.start_byte : end_byte].decode("utf-8", errors="replace")
    return " ".join(line.strip() for line in sig.strip().splitlines()).rstrip()


def _extract_python_symbols(
    source_bytes: bytes, root: tslp.Node
) -> tuple[list[str], list[SymbolContext]]:
    imports: list[str] = []
    symbols: list[SymbolContext] = []

    def visit_node(node: tslp.Node, parent_class: str | None = None) -> None:
        actual = node
        if node.type == "decorated_definition":
            definition = node.child_by_field_name("definition")
            if definition is not None:
                actual = definition

        if actual.type in ("import_statement", "import_from_statement"):
            imports.append(_node_text(source_bytes, actual).strip())
            return

        if actual.type == "function_definition":
            name_node = actual.child_by_field_name("name")
            if name_node is None:
                return
            name = _node_text(source_bytes, name_node)
            body_node = actual.child_by_field_name("body")
            kind: Literal["function", "class", "method"] = (
                "method" if parent_class else "function"
            )
            symbols.append(
                SymbolContext(
                    name=name,
                    kind=kind,
                    signature=_python_signature(source_bytes, actual),
                    docstring=_extract_python_docstring(source_bytes, body_node),
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    parent=parent_class,
                )
            )
            return

        if actual.type == "class_definition":
            name_node = actual.child_by_field_name("name")
            if name_node is None:
                return
            class_name = _node_text(source_bytes, name_node)
            body_node = actual.child_by_field_name("body")
            symbols.append(
                SymbolContext(
                    name=class_name,
                    kind="class",
                    signature=_python_signature(source_bytes, actual),
                    docstring=_extract_python_docstring(source_bytes, body_node),
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    parent=parent_class,
                )
            )
            if body_node is not None:
                for child in body_node.children:
                    visit_node(child, parent_class=class_name)
            return

        for child in actual.children:
            visit_node(child, parent_class=parent_class)

    for child in root.children:
        visit_node(child)

    return imports, symbols


def _extract_generic_symbols(
    source_bytes: bytes, root: tslp.Node
) -> tuple[list[str], list[SymbolContext]]:
    imports: list[str] = []
    symbols: list[SymbolContext] = []

    func_types = {
        "function_declaration",
        "function_definition",
        "method_declaration",
        "method_definition",
        "function_item",
    }
    class_types = {
        "class_declaration",
        "class_definition",
        "struct_item",
        "interface_declaration",
    }
    import_types = {
        "import_statement",
        "import_declaration",
        "use_declaration",
    }

    def walk(node: tslp.Node, parent_class: str | None = None) -> None:
        if node.type in import_types:
            imports.append(_node_text(source_bytes, node).strip())
            return

        if node.type in func_types:
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                first_line = _node_text(source_bytes, node).splitlines()[0].strip()
                symbols.append(
                    SymbolContext(
                        name=_node_text(source_bytes, name_node),
                        kind="method" if parent_class else "function",
                        signature=first_line.rstrip("{").strip(),
                        start_line=node.start_point[0] + 1,
                        end_line=node.end_point[0] + 1,
                        parent=parent_class,
                    )
                )
            return

        if node.type in class_types:
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                class_name = _node_text(source_bytes, name_node)
                first_line = _node_text(source_bytes, node).splitlines()[0].strip()
                symbols.append(
                    SymbolContext(
                        name=class_name,
                        kind="class",
                        signature=first_line.rstrip("{").strip(),
                        start_line=node.start_point[0] + 1,
                        end_line=node.end_point[0] + 1,
                        parent=parent_class,
                    )
                )
                for child in node.children:
                    walk(child, parent_class=class_name)
                return

        for child in node.children:
            walk(child, parent_class=parent_class)

    walk(root)
    return imports, symbols


def _parse_file(
    file_path: Path, rel_posix: str, max_preview_chars: int
) -> FileContext:
    raw_bytes = file_path.read_bytes()
    if b"\x00" in raw_bytes[:4096]:
        return FileContext(path=rel_posix, is_test=_is_test_path(rel_posix))

    text = raw_bytes.decode("utf-8", errors="replace")
    lang = _detect_language(file_path)
    is_test = _is_test_path(rel_posix)
    imports: list[str] = []
    symbols: list[SymbolContext] = []

    if lang:
        try:
            parser = tslp.get_parser(lang)  # type: ignore[arg-type]
            tree = parser.parse(raw_bytes)
            if lang == "python":
                imports, symbols = _extract_python_symbols(raw_bytes, tree.root_node)
            else:
                imports, symbols = _extract_generic_symbols(raw_bytes, tree.root_node)
        except Exception:
            pass

    return FileContext(
        path=rel_posix,
        language=lang,
        is_test=is_test,
        line_count=len(text.splitlines()),
        imports=imports,
        symbols=symbols,
        source_preview=text[:max_preview_chars],
    )


def _detect_test_framework(
    repo_path: Path, files: list[FileContext]
) -> tuple[str, str]:
    test_files = [f for f in files if f.is_test]
    if any("pytest" in imp for f in test_files for imp in f.imports):
        return "pytest", "pytest -q"
    if (repo_path / "pytest.ini").exists() or (repo_path / "conftest.py").exists():
        return "pytest", "pytest -q"
    pyproject = repo_path / "pyproject.toml"
    if pyproject.is_file() and "pytest" in pyproject.read_text(encoding="utf-8", errors="replace"):
        return "pytest", "pytest -q"
    if any("unittest" in imp for f in test_files for imp in f.imports):
        return "unittest", "python -m unittest discover"
    pkg_json = repo_path / "package.json"
    if pkg_json.is_file():
        pkg_text = pkg_json.read_text(encoding="utf-8", errors="replace")
        if "vitest" in pkg_text:
            return "vitest", "npx vitest run"
        return "npm", "npm test"
    if (repo_path / "CMakeLists.txt").is_file():
        return "ctest", "cmake -B build && cmake --build build && ctest --test-dir build --output-on-failure"
    if (repo_path / "go.mod").is_file():
        return "go", "go test ./..."
    if (repo_path / "Cargo.toml").is_file():
        return "cargo", "cargo test"
    if any(f.path.endswith(".py") for f in files):
        return "pytest", "pytest -q"
    return "unknown", "pytest -q"


def ingest_repo(
    repo_path: str | Path,
    require_clean: bool = True,
    max_preview_chars: int = 4000,
) -> RepoMap:
    """Ingest a target Git repository and return a tree-sitter RepoMap."""
    root = Path(repo_path).resolve()
    if not root.exists():
        raise IngestError(f"Repository path does not exist: {root}")

    inside = _run_git(root, ["rev-parse", "--is-inside-work-tree"])
    if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
        raise IngestError(f"Not a valid Git repository: {root}")

    status = _run_git(root, ["status", "--porcelain"])
    is_clean = status.returncode == 0 and status.stdout.strip() == ""
    if require_clean and not is_clean:
        raise IngestError(
            f"Target Git working tree is not clean:\n{status.stdout.strip()}"
        )

    head = _run_git(root, ["rev-parse", "HEAD"])
    if head.returncode != 0:
        raise IngestError(f"Failed to resolve HEAD commit: {head.stderr.strip()}")
    base_commit = head.stdout.strip()

    spec = _load_gitignore_spec(root)
    files: list[FileContext] = []

    for candidate in sorted(root.rglob("*")):
        rel_posix = candidate.relative_to(root).as_posix()
        check_path = f"{rel_posix}/" if candidate.is_dir() else rel_posix
        if spec.match_file(check_path):
            continue
        if candidate.is_file():
            files.append(_parse_file(candidate, rel_posix, max_preview_chars))

    test_files = [f.path for f in files if f.is_test]
    source_files = [
        f.path
        for f in files
        if not f.is_test and f.language is not None and Path(f.path).name != "__init__.py"
    ]
    test_dirs = sorted(
        {
            Path(tf).parent.as_posix()
            for tf in test_files
            if Path(tf).parent.as_posix() != "."
        }
    )
    framework, test_cmd = _detect_test_framework(root, files)

    return RepoMap(
        repo_name=root.name,
        repo_path=str(root),
        base_commit=base_commit,
        is_clean=is_clean,
        test_framework=framework,
        test_command=test_cmd,
        test_directories=test_dirs,
        test_files=test_files,
        source_files=source_files,
        files=files,
    )
