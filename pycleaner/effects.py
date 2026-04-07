
from __future__ import annotations

import ast
from collections import defaultdict

from .models import CallSite, EffectSummary, FunctionInfo
from .symbols import ModuleContext
from .util import IO_CALL_NAMES, MUTATING_METHOD_NAMES, PURE_BUILTIN_CALLS, safe_unparse


class _BaseEffectScanner(ast.NodeVisitor):
    def __init__(self, function: FunctionInfo, node: ast.FunctionDef | ast.AsyncFunctionDef, callee_ids: set[str]) -> None:
        self.function = function
        self.node = node
        self.local_names: set[str] = {arg.arg for arg in node.args.args + node.args.kwonlyargs + node.args.posonlyargs}
        if node.args.vararg:
            self.local_names.add(node.args.vararg.arg)
        if node.args.kwarg:
            self.local_names.add(node.args.kwarg.arg)
        self.reads_local_state_only = True
        self.reads_object_state = False
        self.writes_local_state = False
        self.mutates_object_or_global_container = False
        self.may_raise = False
        self.performs_io = False
        self.unknown = False
        self.may_escape = False
        self.callee_ids = callee_ids
        self.witnesses: list[str] = []

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self._handle_write_target(target, kind="assign")
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
        self._handle_write_target(node.target, kind="annassign")
        if node.annotation is not None:
            self.visit(node.annotation)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.value)
        self._handle_write_target(node.target, kind="augassign")
        self.visit(node.target)

    def visit_Delete(self, node: ast.Delete) -> None:
        self.mutates_object_or_global_container = True
        self.witnesses.append(f"delete statement at line {node.lineno}")
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        self.mutates_object_or_global_container = True
        self.reads_local_state_only = False
        self.witnesses.append(f"global declaration at line {node.lineno}")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.mutates_object_or_global_container = True
        self.reads_local_state_only = False
        self.witnesses.append(f"nonlocal declaration at line {node.lineno}")

    def visit_Raise(self, node: ast.Raise) -> None:
        self.may_raise = True
        self.witnesses.append(f"raise at line {node.lineno}")
        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert) -> None:
        self.may_raise = True
        self.witnesses.append(f"assert at line {node.lineno}")
        self.generic_visit(node)

    def visit_Await(self, node: ast.Await) -> None:
        self.unknown = True
        self.may_raise = True
        self.witnesses.append(f"await at line {node.lineno}")
        self.generic_visit(node)

    def visit_Yield(self, node: ast.Yield) -> None:
        self.unknown = True
        self.witnesses.append(f"yield at line {node.lineno}")
        self.generic_visit(node)

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self.unknown = True
        self.witnesses.append(f"yield from at line {node.lineno}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        target = safe_unparse(node.func) or ""
        short = target.split(".")[-1]
        if isinstance(node.func, ast.Name) and node.func.id in IO_CALL_NAMES:
            self.performs_io = True
            self.may_raise = True
            self.witnesses.append(f"I/O call {node.func.id} at line {node.lineno}")
        elif isinstance(node.func, ast.Name) and node.func.id in {"exec", "eval", "__import__", "getattr", "setattr", "delattr"}:
            self.unknown = True
            self.may_raise = True
            self.reads_local_state_only = False
            self.witnesses.append(f"dynamic builtin {node.func.id} at line {node.lineno}")
        elif isinstance(node.func, ast.Name) and node.func.id in PURE_BUILTIN_CALLS:
            pass
        elif isinstance(node.func, ast.Attribute) and node.func.attr in MUTATING_METHOD_NAMES:
            self.mutates_object_or_global_container = True
            self.may_raise = True
            self.witnesses.append(f"mutating method {node.func.attr} at line {node.lineno}")
        elif not self.callee_ids:
            self.unknown = True
            self.may_raise = True
            self.witnesses.append(f"unresolved call {target or '<call>'} at line {node.lineno}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.ctx, ast.Load):
            base = safe_unparse(node.value) or ""
            if base in {"self", "cls"} or base.split(".")[0] in self.local_names:
                self.reads_object_state = True
                self.reads_local_state_only = False
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Load):
            self.reads_local_state_only = False
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            if node.id not in self.local_names and node.id not in {"True", "False", "None"}:
                self.reads_local_state_only = False
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        if isinstance(node.value, ast.Name) and node.value.id in self.local_names:
            self.may_escape = True
        elif isinstance(node.value, ast.Attribute):
            self.may_escape = True
        self.generic_visit(node)

    def _handle_write_target(self, node: ast.AST, *, kind: str) -> None:
        if isinstance(node, ast.Name):
            self.local_names.add(node.id)
            self.writes_local_state = True
            self.witnesses.append(f"{kind} to local {node.id} at line {node.lineno}")
            return
        self.mutates_object_or_global_container = True
        self.reads_local_state_only = False
        self.witnesses.append(f"{kind} to non-local target at line {getattr(node, 'lineno', 0)}")


def infer_effect_summaries(
    *,
    modules: list[ModuleContext],
    functions: list[FunctionInfo],
    calls: list[CallSite],
    function_nodes: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> dict[str, EffectSummary]:
    calls_by_caller: dict[str, set[str]] = defaultdict(set)
    for call in calls:
        if call.caller_func_id is not None:
            calls_by_caller[call.caller_func_id].add(call.callee_func_id)

    base: dict[str, EffectSummary] = {}
    for fn in functions:
        node = function_nodes.get(fn.func_id)
        if node is None:
            base[fn.func_id] = EffectSummary(func_id=fn.func_id, qualified_name=fn.qualified_name, categories=["unknown"], unknown=True, witnesses=["missing AST node"])
            continue
        scanner = _BaseEffectScanner(function=fn, node=node, callee_ids=calls_by_caller.get(fn.func_id, set()))
        scanner.visit(node)
        summary = EffectSummary(
            func_id=fn.func_id,
            qualified_name=fn.qualified_name,
            reads_local_state_only=scanner.reads_local_state_only,
            reads_object_state=scanner.reads_object_state,
            writes_local_state=scanner.writes_local_state,
            mutates_object_or_global_container=scanner.mutates_object_or_global_container,
            may_raise=scanner.may_raise,
            performs_io=scanner.performs_io,
            unknown=scanner.unknown,
            may_escape=scanner.may_escape,
            callees=sorted(calls_by_caller.get(fn.func_id, set())),
            witnesses=scanner.witnesses,
        )
        base[fn.func_id] = _finalize(summary)

    summaries = {func_id: summary for func_id, summary in base.items()}
    changed = True
    iterations = 0
    while changed and iterations < 8:
        iterations += 1
        changed = False
        for func_id, summary in list(summaries.items()):
            merged = EffectSummary(
                func_id=summary.func_id,
                qualified_name=summary.qualified_name,
                reads_local_state_only=summary.reads_local_state_only,
                reads_object_state=summary.reads_object_state,
                writes_local_state=summary.writes_local_state,
                mutates_object_or_global_container=summary.mutates_object_or_global_container,
                may_raise=summary.may_raise,
                performs_io=summary.performs_io,
                unknown=summary.unknown,
                may_escape=summary.may_escape,
                callees=list(summary.callees),
                witnesses=list(summary.witnesses),
            )
            for callee_id in summary.callees:
                callee = summaries.get(callee_id)
                if callee is None:
                    merged.unknown = True
                    merged.may_raise = True
                    continue
                merged.reads_object_state = merged.reads_object_state or callee.reads_object_state
                merged.reads_local_state_only = merged.reads_local_state_only and callee.reads_local_state_only and not callee.reads_object_state
                merged.writes_local_state = merged.writes_local_state or callee.writes_local_state
                merged.mutates_object_or_global_container = merged.mutates_object_or_global_container or callee.mutates_object_or_global_container
                merged.may_raise = merged.may_raise or callee.may_raise
                merged.performs_io = merged.performs_io or callee.performs_io
                merged.unknown = merged.unknown or callee.unknown
                merged.may_escape = merged.may_escape or callee.may_escape
            merged = _finalize(merged)
            if merged.to_dict() != summaries[func_id].to_dict():
                summaries[func_id] = merged
                changed = True
    return summaries


def _finalize(summary: EffectSummary) -> EffectSummary:
    categories: list[str] = []
    if not any(
        [
            summary.reads_object_state,
            summary.writes_local_state,
            summary.mutates_object_or_global_container,
            summary.may_raise,
            summary.performs_io,
            summary.unknown,
        ]
    ):
        summary.pure = True
        summary.reads_local_state_only = True
    else:
        summary.pure = False
    if summary.pure:
        categories.append("pure")
    if summary.reads_local_state_only:
        categories.append("reads_local_state_only")
    if summary.reads_object_state:
        categories.append("reads_object_state")
    if summary.writes_local_state:
        categories.append("writes_local_state")
    if summary.mutates_object_or_global_container:
        categories.append("mutates_object_or_global_container")
    if summary.may_raise:
        categories.append("may_raise")
    if summary.performs_io:
        categories.append("performs_io")
    if summary.unknown:
        categories.append("unknown")
    summary.categories = categories  # type: ignore[assignment]
    return summary
