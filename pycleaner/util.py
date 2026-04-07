
from __future__ import annotations

import ast
import builtins
import difflib
from pathlib import Path

FRAMEWORK_DECORATOR_HINTS = {
    "app.route",
    "router.get",
    "router.post",
    "router.put",
    "router.patch",
    "router.delete",
    "click.command",
    "click.group",
    "pytest.fixture",
    "fixture",
    "lru_cache",
    "cached_property",
    "property",
    "validator",
    "field_validator",
}

PURE_CALL_BLACKLIST = {
    "print",
    "open",
    "setattr",
    "delattr",
    "exec",
    "eval",
}

PURE_BUILTIN_CALLS = {
    "abs",
    "all",
    "any",
    "bool",
    "bytes",
    "dict",
    "float",
    "frozenset",
    "int",
    "len",
    "list",
    "max",
    "min",
    "repr",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
}

MUTATING_METHOD_NAMES = {
    "append",
    "clear",
    "extend",
    "insert",
    "pop",
    "remove",
    "reverse",
    "sort",
    "update",
    "setdefault",
    "add",
    "discard",
}

IO_CALL_NAMES = {
    "open",
    "print",
    "input",
}

BUILTIN_NAMES = set(dir(builtins))

def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")

def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

def module_name_from_file(file: Path, roots: list[Path]) -> str:
    file = file.resolve()
    for root in roots:
        root = root.resolve()
        try:
            relative = file.relative_to(root)
        except ValueError:
            continue
        without_suffix = relative.with_suffix("")
        parts = list(without_suffix.parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts) if parts else without_suffix.stem
    return file.stem

def package_name_of(module_name: str) -> str:
    if not module_name:
        return ""
    if "." not in module_name:
        return module_name
    return module_name.rsplit(".", 1)[0]

def safe_unparse(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return None

def has_frameworkish_decorator(decorators: list[str]) -> bool:
    normalized = {d.replace(" ", "") for d in decorators}
    return any(
        deco in normalized
        or any(deco.startswith(prefix + "(") for prefix in FRAMEWORK_DECORATOR_HINTS)
        or any(deco.endswith("." + suffix) for suffix in ("command", "route", "fixture"))
        for deco in normalized
    )

def is_dataclass_decorator(text: str) -> bool:
    cleaned = text.replace(" ", "")
    return cleaned == "dataclass" or cleaned.endswith(".dataclass") or cleaned.startswith("dataclass(") or cleaned.endswith(".dataclass(")

def indent_block(text: str, prefix: str = "    ") -> str:
    return "\n".join(prefix + line if line.strip() else line for line in text.splitlines())

def source_segment_from_lines(source: str, line: int, end_line: int | None, col: int | None, end_col: int | None) -> str | None:
    lines = source.splitlines(keepends=True)
    if not (1 <= line <= len(lines)):
        return None
    end_line = end_line or line
    if not (1 <= end_line <= len(lines)):
        return None
    start_idx = sum(len(lines[i]) for i in range(line - 1)) + (col or 0)
    stop_idx = sum(len(lines[i]) for i in range(end_line - 1)) + (end_col if end_col is not None else len(lines[end_line - 1]))
    return source[start_idx:stop_idx]

def replace_span(source: str, *, line: int, end_line: int | None, col: int | None, end_col: int | None, replacement: str) -> str:
    lines = source.splitlines(keepends=True)
    if not (1 <= line <= len(lines)):
        raise ValueError("line out of range for text replacement")
    end_line = end_line or line
    if not (1 <= end_line <= len(lines)):
        raise ValueError("end_line out of range for text replacement")
    start_idx = sum(len(lines[i]) for i in range(line - 1)) + (col or 0)
    stop_idx = sum(len(lines[i]) for i in range(end_line - 1)) + (end_col if end_col is not None else len(lines[end_line - 1]))
    return source[:start_idx] + replacement + source[stop_idx:]

def unified_diff(*, before: str, after: str, file_path: Path) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=str(file_path),
            tofile=str(file_path),
        )
    )

class PurityChecker(ast.NodeVisitor):
    def __init__(self, allowed_names: set[str]) -> None:
        self.allowed_names = allowed_names
        self.is_pure = True

    def visit_Call(self, node: ast.Call) -> None:
        target = safe_unparse(node.func) or ""
        short = target.split(".")[-1]
        if target in PURE_CALL_BLACKLIST or not target:
            self.is_pure = False
            return
        if isinstance(node.func, ast.Name) and node.func.id in PURE_BUILTIN_CALLS:
            self.generic_visit(node)
            return
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"copy"}:
            self.generic_visit(node)
            return
        if short in MUTATING_METHOD_NAMES:
            self.is_pure = False
            return
        self.is_pure = False

    def visit_Await(self, node: ast.Await) -> None:
        self.is_pure = False

    def visit_Yield(self, node: ast.Yield) -> None:
        self.is_pure = False

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self.is_pure = False

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.is_pure = False

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and node.id not in self.allowed_names and node.id not in BUILTIN_NAMES:
            self.is_pure = False

def expression_is_pure(node: ast.AST, allowed_names: set[str]) -> bool:
    checker = PurityChecker(allowed_names)
    checker.visit(node)
    return checker.is_pure

def immutable_default_is_safe(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (str, bytes, int, float, complex, bool, type(None)))
    if isinstance(node, (ast.Tuple, ast.Set, ast.List)):
        return all(immutable_default_is_safe(elt) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return all(immutable_default_is_safe(key) and immutable_default_is_safe(value) for key, value in zip(node.keys, node.values))
    return False

def ast_name_loads(node: ast.AST) -> list[str]:
    return [n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)]

def ast_name_use_order(node: ast.AST) -> list[str]:
    ordered: list[str] = []

    class Visitor(ast.NodeVisitor):
        def visit_Name(self, inner: ast.Name) -> None:
            if isinstance(inner.ctx, ast.Load):
                ordered.append(inner.id)

    Visitor().visit(node)
    return ordered

def count_name_loads(node: ast.AST) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in ast_name_loads(node):
        counts[name] = counts.get(name, 0) + 1
    return counts

def is_test_file(path: Path) -> bool:
    lowered = {part.lower() for part in path.parts}
    return "tests" in lowered or path.name.startswith("test_") or path.name.endswith("_test.py")

def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")

def relative_to_any(path: Path, roots: list[Path]) -> Path:
    for root in roots:
        try:
            return path.resolve().relative_to(root.resolve())
        except ValueError:
            continue
    return Path(path.name)
