
from __future__ import annotations

import ast
from dataclasses import dataclass

from .models import FunctionIR, FunctionInfo, PhiJoin, SSADef, SSAUse


@dataclass
class _IRState:
    versions: dict[str, int]

    def clone(self) -> "_IRState":
        return _IRState(versions=dict(self.versions))


class _IRBuilder:
    def __init__(self, function: FunctionInfo, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.function = function
        self.node = node
        self.ir = FunctionIR(func_id=function.func_id, qualified_name=function.qualified_name)
        self.state = _IRState(versions={})
        self._seed_params()

    def build(self) -> FunctionIR:
        self._walk_statements(self.node.body)
        return self.ir

    def _seed_params(self) -> None:
        for arg in list(self.node.args.posonlyargs) + list(self.node.args.args) + list(self.node.args.kwonlyargs):
            self._define(arg.arg, getattr(arg, "lineno", self.node.lineno), kind="param")
        if self.node.args.vararg:
            self._define(self.node.args.vararg.arg, self.node.args.vararg.lineno, kind="vararg")
        if self.node.args.kwarg:
            self._define(self.node.args.kwarg.arg, self.node.args.kwarg.lineno, kind="kwarg")

    def _walk_statements(self, statements: list[ast.stmt]) -> None:
        for stmt in statements:
            if isinstance(stmt, ast.Assign):
                self._record_expr_uses(stmt.value, context="assign_value")
                for target in stmt.targets:
                    self._handle_target(target, stmt.lineno, kind="assign")
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    self._record_expr_uses(stmt.value, context="annassign_value")
                self._handle_target(stmt.target, stmt.lineno, kind="annassign")
            elif isinstance(stmt, ast.AugAssign):
                self._record_expr_uses(stmt.target, context="augassign_target")
                self._record_expr_uses(stmt.value, context="augassign_value")
                self._handle_target(stmt.target, stmt.lineno, kind="augassign")
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    self._record_expr_uses(stmt.value, context="return")
            elif isinstance(stmt, ast.Expr):
                self._record_expr_uses(stmt.value, context="expr")
            elif isinstance(stmt, ast.If):
                self._handle_if(stmt)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                self._handle_for(stmt)
            elif isinstance(stmt, ast.While):
                self._handle_while(stmt)
            elif isinstance(stmt, ast.Try):
                self._handle_try(stmt)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    self._record_expr_uses(item.context_expr, context="with_context")
                    if item.optional_vars is not None:
                        self._handle_target(item.optional_vars, stmt.lineno, kind="with_target")
                self._walk_statements(stmt.body)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            else:
                for child in ast.iter_child_nodes(stmt):
                    if isinstance(child, ast.AST):
                        self._record_expr_uses(child, context=stmt.__class__.__name__.lower())

    def _handle_if(self, stmt: ast.If) -> None:
        self._record_expr_uses(stmt.test, context="if_test")
        before = self.state.clone()
        self._walk_statements(stmt.body)
        body_state = self.state.clone()
        self.state = before.clone()
        self._walk_statements(stmt.orelse)
        else_state = self.state.clone()
        self.state = before.clone()
        self._merge_states(body_state, else_state, line=stmt.lineno)

    def _handle_for(self, stmt: ast.For | ast.AsyncFor) -> None:
        self._record_expr_uses(stmt.iter, context="for_iter")
        self._handle_target(stmt.target, stmt.lineno, kind="loop_target")
        before = self.state.clone()
        self._walk_statements(stmt.body)
        body_state = self.state.clone()
        self.state = before.clone()
        self._walk_statements(stmt.orelse)
        else_state = self.state.clone()
        self.state = before.clone()
        self._merge_states(body_state, else_state, line=stmt.lineno)

    def _handle_while(self, stmt: ast.While) -> None:
        self._record_expr_uses(stmt.test, context="while_test")
        before = self.state.clone()
        self._walk_statements(stmt.body)
        body_state = self.state.clone()
        self.state = before.clone()
        self._walk_statements(stmt.orelse)
        else_state = self.state.clone()
        self.state = before.clone()
        self._merge_states(body_state, else_state, line=stmt.lineno)

    def _handle_try(self, stmt: ast.Try) -> None:
        before = self.state.clone()
        self._walk_statements(stmt.body)
        body_state = self.state.clone()
        handler_states: list[_IRState] = []
        for handler in stmt.handlers:
            self.state = before.clone()
            if handler.type is not None:
                self._record_expr_uses(handler.type, context="except_type")
            if handler.name:
                self._define(handler.name, handler.lineno, kind="except_name")
            self._walk_statements(handler.body)
            handler_states.append(self.state.clone())
        self.state = body_state
        self._walk_statements(stmt.orelse)
        merged = self.state.clone()
        for handler_state in handler_states:
            merged = self._merge_states_returning(merged, handler_state, line=stmt.lineno)
        self.state = merged
        self._walk_statements(stmt.finalbody)

    def _record_expr_uses(self, expr: ast.AST, *, context: str) -> None:
        for node in ast.walk(expr):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                version = self.state.versions.get(node.id)
                self.ir.uses.append(SSAUse(name=node.id, version=version, line=node.lineno, context=context))
                self.ir.read_edges.append({"name": node.id, "version": version, "line": node.lineno, "context": context})

    def _handle_target(self, target: ast.AST, line: int, *, kind: str) -> None:
        if isinstance(target, ast.Name):
            self._define(target.id, line, kind=kind)
            return
        for node in ast.walk(target):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                self._define(node.id, getattr(node, "lineno", line), kind=kind)

    def _define(self, name: str, line: int, *, kind: str) -> None:
        version = self.state.versions.get(name, 0) + 1
        self.state.versions[name] = version
        self.ir.defs.append(SSADef(name=name, version=version, line=line, kind=kind))
        self.ir.write_edges.append({"name": name, "version": version, "line": line, "kind": kind})

    def _merge_states(self, left: _IRState, right: _IRState, *, line: int) -> None:
        self.state = self._merge_states_returning(left, right, line=line)

    def _merge_states_returning(self, left: _IRState, right: _IRState, *, line: int) -> _IRState:
        merged = left.clone()
        for name in sorted(set(left.versions) | set(right.versions)):
            left_version = left.versions.get(name, 0)
            right_version = right.versions.get(name, 0)
            if left_version == right_version:
                merged.versions[name] = left_version
                continue
            new_version = max(left_version, right_version) + 1
            merged.versions[name] = new_version
            self.ir.phi_nodes.append(PhiJoin(name=name, version=new_version, line=line, incoming_versions=[left_version, right_version]))
        return merged


def build_function_irs(
    *,
    functions: list[FunctionInfo],
    function_nodes: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> dict[str, FunctionIR]:
    result: dict[str, FunctionIR] = {}
    for fn in functions:
        node = function_nodes.get(fn.func_id)
        if node is None:
            result[fn.func_id] = FunctionIR(func_id=fn.func_id, qualified_name=fn.qualified_name)
            continue
        result[fn.func_id] = _IRBuilder(fn, node).build()
    return result
