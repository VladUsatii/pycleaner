
from __future__ import annotations

import ast
import tempfile
from pathlib import Path

from .calls import resolve_calls
from .deadcode import find_unreachable_blocks
from .discovery import discover_python_files
from .models import ValidationResult
from .symbols import collect_modules
from .util import BUILTIN_NAMES, relative_to_any, write_text


class _Scope:
    def __init__(self, bound: set[str], parent: "_Scope | None" = None) -> None:
        self.bound = set(bound)
        self.parent = parent

    def contains(self, name: str) -> bool:
        if name in self.bound:
            return True
        if self.parent is not None:
            return self.parent.contains(name)
        return name in BUILTIN_NAMES


class _UnresolvedNameFinder(ast.NodeVisitor):
    def __init__(self) -> None:
        self.unresolved: list[str] = []
        self.scope: _Scope | None = None

    def visit_Module(self, node: ast.Module) -> None:
        bound = _collect_scope_bound_names(node.body)
        previous = self.scope
        self.scope = _Scope(bound)
        for stmt in node.body:
            self.visit(stmt)
        self.scope = previous

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function_like(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function_like(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        bound = {arg.arg for arg in node.args.args + node.args.kwonlyargs + node.args.posonlyargs}
        if node.args.vararg:
            bound.add(node.args.vararg.arg)
        if node.args.kwarg:
            bound.add(node.args.kwarg.arg)
        previous = self.scope
        self.scope = _Scope(bound, parent=previous)
        self.visit(node.body)
        self.scope = previous

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        previous = self.scope
        self.scope = _Scope(_collect_scope_bound_names(node.body), parent=previous)
        for stmt in node.body:
            self.visit(stmt)
        self.scope = previous

    def visit_comprehension(self, node: ast.comprehension) -> None:
        self.visit(node.iter)
        self.visit(node.target)
        for item in node.ifs:
            self.visit(item)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            if self.scope is None or not self.scope.contains(node.id):
                self.unresolved.append(f"{node.id}@{getattr(node, 'lineno', 0)}")

    def _visit_function_like(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        bound = _collect_scope_bound_names(node.body)
        bound.update(arg.arg for arg in node.args.args + node.args.kwonlyargs + node.args.posonlyargs)
        if node.args.vararg:
            bound.add(node.args.vararg.arg)
        if node.args.kwarg:
            bound.add(node.args.kwarg.arg)
        previous = self.scope
        self.scope = _Scope(bound, parent=previous)
        for stmt in node.body:
            self.visit(stmt)
        self.scope = previous


def _collect_scope_bound_names(body: list[ast.stmt]) -> set[str]:
    bound: set[str] = set()
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(stmt.name)
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound.add(alias.asname or alias.name.split(".")[-1])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                bound.update(_target_names(target))
        elif isinstance(stmt, ast.AnnAssign):
            bound.update(_target_names(stmt.target))
        elif isinstance(stmt, ast.AugAssign):
            bound.update(_target_names(stmt.target))
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            bound.update(_target_names(stmt.target))
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                if item.optional_vars is not None:
                    bound.update(_target_names(item.optional_vars))
        elif isinstance(stmt, ast.Try):
            for handler in stmt.handlers:
                if handler.name:
                    bound.add(handler.name)
    return bound


def _target_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            names.add(child.id)
    return names


def potential_unresolved_names(source: str, file_name: str) -> list[str]:
    try:
        tree = ast.parse(source, filename=file_name)
    except SyntaxError as exc:
        return [f"<syntaxerror>:{exc.lineno}:{exc.msg}"]
    finder = _UnresolvedNameFinder()
    finder.visit(tree)
    return sorted(set(finder.unresolved))


def validate_rewritten_sources(
    *,
    roots: list[Path],
    all_sources_before: dict[Path, str],
    all_sources_after: dict[Path, str],
    target_func_id: str | None = None,
) -> ValidationResult:
    notes: list[str] = []
    reparsed_files: list[str] = []
    new_unresolved_names: list[str] = []

    for file, after_source in all_sources_after.items():
        try:
            ast.parse(after_source, filename=str(file))
            reparsed_files.append(str(file))
        except SyntaxError as exc:
            return ValidationResult(
                ok=False,
                notes=[f"syntax error after rewrite in {file}:{exc.lineno}: {exc.msg}"],
                new_unresolved_names=[],
                reparsed_files=reparsed_files,
            )
        before_unresolved = set(potential_unresolved_names(all_sources_before[file], str(file)))
        after_unresolved = set(potential_unresolved_names(after_source, str(file)))
        introduced = sorted(name for name in after_unresolved - before_unresolved if not name.startswith("<syntaxerror>"))
        new_unresolved_names.extend(f"{file}:{name}" for name in introduced)

    with tempfile.TemporaryDirectory(prefix="pycleaner_validate_") as tmp:
        temp_root = Path(tmp) / "project"
        temp_root.mkdir(parents=True, exist_ok=True)
        for file, source in all_sources_after.items():
            rel = relative_to_any(file, roots)
            write_text(temp_root / rel, source)
        discovered_roots, discovered_files = discover_python_files([temp_root])
        modules = collect_modules(files=discovered_files, roots=discovered_roots)
        calls = resolve_calls(modules)
        dead = find_unreachable_blocks(modules)
        notes.append(f"revalidated modules={len(modules)} calls={len(calls)} dead_blocks={len(dead)}")
        if target_func_id is not None:
            if any(fn.func_id == target_func_id for module in modules for fn in module.functions):
                notes.append(f"target function {target_func_id} still exists after rewrite")
                return ValidationResult(
                    ok=False,
                    notes=notes,
                    new_unresolved_names=sorted(new_unresolved_names),
                    reparsed_files=reparsed_files,
                )
    ok = not new_unresolved_names
    if new_unresolved_names:
        notes.append("new potentially unresolved names were introduced")
    return ValidationResult(ok=ok, notes=notes, new_unresolved_names=sorted(new_unresolved_names), reparsed_files=reparsed_files)
