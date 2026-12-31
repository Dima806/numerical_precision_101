"""House and project convention checks for numerical_precision_101.

All checks must report zero findings (run via ``make conventions``):

1. No em dashes or en dashes anywhere in the tracked source, docs, notebooks or config.
2. uv only: no pip / poetry / conda / pipenv package-manager commands.
3. Notebooks follow the ``0[1-6]_lower_snake_case.ipynb`` naming scheme.
4. No float equality in ``src``: no ``==`` or ``!=`` with a float operand (use
   numpy.isclose or an explicit tolerance). Add ``# allow-float-eq`` to a line to
   exempt a deliberate demonstration of the bug.

This checker is excluded from the dash and package-manager scans of its own source.
"""

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SELF = Path(__file__).resolve()

EM_DASH = "\u2014"
EN_DASH = "\u2013"

SCAN_DIRS = ("src", "tests", "app", "tools", "notebooks", "config")
SCAN_FILES = ("README.md", "CLAUDE.md", "Makefile", "pyproject.toml")
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".ipynb", ".cfg", ".txt"}
SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".ipynb_checkpoints",
    "outputs",
    ".llm",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
}

PACKAGE_MANAGER_PATTERNS = (
    re.compile(r"\bpip[0-9]*\s+install\b"),
    re.compile(r"\bpoetry\s+(add|install|run|lock|update|shell)\b"),
    re.compile(r"\bconda\s+(install|create|activate|env|run)\b"),
    re.compile(r"\bpipenv\b"),
)

NOTEBOOK_PATTERN = re.compile(r"^0[1-6]_[a-z0-9_]+\.ipynb$")

Finding = tuple[Path, int, str]


def _iter_text_files() -> list[Path]:
    files: list[Path] = []
    for name in SCAN_FILES:
        candidate = ROOT / name
        if candidate.is_file():
            files.append(candidate)
    for dirname in SCAN_DIRS:
        base = ROOT / dirname
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            files.append(path)
    return files


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def _rel(path: Path) -> Path:
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def check_dashes(files: list[Path]) -> list[Finding]:
    """Flag any em dash or en dash in a tracked text file."""
    findings: list[Finding] = []
    for path in files:
        if path == SELF:
            continue
        text = _read(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if EM_DASH in line or EN_DASH in line:
                findings.append(
                    (
                        _rel(path),
                        lineno,
                        "contains an em dash or en dash; use a plain hyphen or reword",
                    )
                )
    return findings


def check_package_manager(files: list[Path]) -> list[Finding]:
    """Flag any non-uv package-manager command."""
    findings: list[Finding] = []
    for path in files:
        if path == SELF:
            continue
        text = _read(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pattern in PACKAGE_MANAGER_PATTERNS:
                if pattern.search(line):
                    findings.append(
                        (
                            _rel(path),
                            lineno,
                            f"uses a non-uv package manager ({pattern.pattern}); this project is uv-only",
                        )
                    )
    return findings


def check_notebook_names() -> list[Finding]:
    """Flag any notebook whose name does not follow the 01..06 scheme."""
    findings: list[Finding] = []
    notebooks = ROOT / "notebooks"
    if not notebooks.is_dir():
        return findings
    for path in sorted(notebooks.glob("*.ipynb")):
        if not NOTEBOOK_PATTERN.match(path.name):
            findings.append(
                (_rel(path), 1, "notebook name must match 0[1-6]_lower_snake_case.ipynb")
            )
    return findings


def _line_is_exempt(lines: list[str], lineno: int) -> bool:
    index = lineno - 1
    return 0 <= index < len(lines) and "allow-float-eq" in lines[index]


def _is_float_operand(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, float)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id == "float"
    return False


def check_float_equality() -> list[Finding]:
    """Flag ``==`` or ``!=`` with a float operand anywhere under ``src``."""
    findings: list[Finding] = []
    src = ROOT / "src"
    if not src.is_dir():
        return findings
    for path in sorted(src.rglob("*.py")):
        text = _read(path)
        if text is None:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        lines = text.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            if not any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
                continue
            operands = [node.left, *node.comparators]
            if not any(_is_float_operand(operand) for operand in operands):
                continue
            if _line_is_exempt(lines, node.lineno):
                continue
            findings.append(
                (
                    _rel(path),
                    node.lineno,
                    "float equality (==/!=) in src; use a tolerance such as np.isclose",
                )
            )
    return findings


def main() -> int:
    files = _iter_text_files()
    findings: list[Finding] = []
    findings.extend(check_dashes(files))
    findings.extend(check_package_manager(files))
    findings.extend(check_notebook_names())
    findings.extend(check_float_equality())

    if findings:
        print(f"check_conventions: {len(findings)} finding(s)")
        for path, lineno, message in findings:
            print(f"  {path}:{lineno}: {message}")
        return 1
    print("check_conventions: all conventions satisfied (0 findings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
