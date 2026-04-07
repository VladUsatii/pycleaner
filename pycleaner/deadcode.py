from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field

from .models import FunctionInfo, UnreachableBlock
from .symbols import ModuleContext
from .util import safe_unparse


_UNKNOWN = object()


@dataclass(slots=True)
class FlowState:
    env: dict[str, object] = field(default_factory=dict)
    broken: bool = False
    continued: bool = False
    returned: bool = False
    raised: bool = False

    def clone(self) -> "FlowState":
        return FlowState(env=copy.deepcopy(self.env), broken=self.broken, continued=self.continued, returned=self.returned, raised=self.raised)

    @property
    def live(self) -> bool:
        return not (self.broken or self.continued or self.returned or self.raised)


class CFGReachabilityAnalyzer:
    def __init__(self, module: ModuleContext, functions_by_line: dict[int, FunctionInfo]) -> None:
        self.module = module
        self.functions_by_line = functions_by_line
        self.function_stack: list[FunctionInfo] = []
        self.blocks: list[UnreachableBlock] = []

    def analyze(self) -> list[UnreachableBlock]:
        self._walk_statement_list(self.module.tree.body, [FlowState()])
        self.blocks.sort(key=lambda block: (str(block.file), block.line, block.reason))
        return self.blocks

    def _walk_statement_list(self, stmts: list[ast.stmt], incoming: list[FlowState]) -> list[FlowState]:
        active = [state for state in incoming if state.live]
        completed = [state for state in incoming if not state.live]
        active = self._normalize_states(active)
        for stmt in stmts:
            if not active:
                self._record_dead_stmt(stmt, "unreachable after terminator")
                continue
            next_states = self._transfer_statement(stmt, active)
            active = self._normalize_states([state for state in next_states if state.live])
            completed.extend(state for state in next_states if not state.live)
        return active + completed

    def _transfer_statement(self, stmt: ast.stmt, states: list[FlowState]) -> list[FlowState]:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn = self.functions_by_line.get(stmt.lineno)
            if fn is not None:
                self.function_stack.append(fn)
                self._walk_statement_list(stmt.body, [FlowState()])
                self.function_stack.pop()
            return states

        if isinstance(stmt, ast.ClassDef):
            self._walk_statement_list(stmt.body, [FlowState()])
            return states

        if isinstance(stmt, ast.Return):
            out: list[FlowState] = []
            for state in states:
                if stmt.value is not None:
                    self._eval_expr(stmt.value, state.env)
                dead = state.clone()
                dead.returned = True
                out.append(dead)
            return []

        if isinstance(stmt, ast.Raise):
            return []

        if isinstance(stmt, ast.Break):
            out: list[FlowState] = []
            for state in states:
                broken = state.clone()
                broken.broken = True
                out.append(broken)
            return out

        if isinstance(stmt, ast.Continue):
            out: list[FlowState] = []
            for state in states:
                continued = state.clone()
                continued.continued = True
                out.append(continued)
            return out

        if isinstance(stmt, ast.Assign):
            for state in states:
                value = self._eval_expr(stmt.value, state.env)
                for target in stmt.targets:
                    self._assign_target(target, value, state.env)
            return states

        if isinstance(stmt, ast.AnnAssign):
            for state in states:
                value = self._eval_expr(stmt.value, state.env) if stmt.value is not None else _UNKNOWN
                self._assign_target(stmt.target, value, state.env)
            return states

        if isinstance(stmt, ast.AugAssign):
            for state in states:
                self._eval_expr(stmt.value, state.env)
                self._assign_target(stmt.target, _UNKNOWN, state.env)
            return states

        if isinstance(stmt, ast.Expr):
            for state in states:
                self._eval_expr(stmt.value, state.env)
            return states

        if isinstance(stmt, ast.Assert):
            out: list[FlowState] = []
            for state in states:
                truth = self._truth_value(stmt.test, state.env)
                if truth is False:
                    continue
                if truth is True:
                    out.append(state)
                    continue
                out.append(state)
            return out

        if isinstance(stmt, ast.If):
            return self._handle_if(stmt, states)

        if isinstance(stmt, ast.While):
            return self._handle_while(stmt, states)

        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            return self._handle_for(stmt, states)

        if isinstance(stmt, ast.Try):
            return self._handle_try(stmt, states)

        if isinstance(stmt, ast.Match):
            return self._handle_match(stmt, states)

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            out: list[FlowState] = []
            for state in states:
                next_state = state.clone()
                for item in stmt.items:
                    self._eval_expr(item.context_expr, next_state.env)
                    if item.optional_vars is not None:
                        self._assign_target(item.optional_vars, _UNKNOWN, next_state.env)
                out.extend(self._walk_statement_list(stmt.body, [next_state]))
            return self._normalize_states(out)

        # Conservative default: evaluate child expressions and keep flow alive.
        for state in states:
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.expr):
                    self._eval_expr(child, state.env)
        return states

    def _handle_if(self, stmt: ast.If, states: list[FlowState]) -> list[FlowState]:
        out: list[FlowState] = []
        for state in states:
            truth = self._truth_value(stmt.test, state.env)
            if truth is True:
                if stmt.orelse:
                    self._record_dead_list(stmt.orelse, "else branch folded away by constant propagation")
                out.extend(self._walk_statement_list(stmt.body, [state.clone()]))
                continue
            if truth is False:
                self._record_dead_list(stmt.body, "branch folded away by constant propagation")
                out.extend(self._walk_statement_list(stmt.orelse, [state.clone()]))
                continue
            body_out = self._walk_statement_list(stmt.body, [state.clone()])
            else_out = self._walk_statement_list(stmt.orelse, [state.clone()])
            out.extend(body_out)
            out.extend(else_out if stmt.orelse else [state.clone()])
        return self._normalize_states(out)

    def _handle_while(self, stmt: ast.While, states: list[FlowState]) -> list[FlowState]:
        out: list[FlowState] = []
        for state in states:
            truth = self._truth_value(stmt.test, state.env)
            if truth is False:
                self._record_dead_list(stmt.body, "while-body folded away by constant propagation")
                out.extend(self._walk_statement_list(stmt.orelse, [state.clone()]))
                continue
            body_in = state.clone()
            body_out = self._walk_statement_list(stmt.body, [body_in])
            surviving_after_loop = [s.clone() for s in body_out if s.broken]
            if truth is True and not surviving_after_loop and not stmt.orelse:
                continue
            base_exit = state.clone() if truth is not True else None
            if base_exit is not None:
                out.append(base_exit)
            cleaned_breaks = []
            for result in surviving_after_loop:
                result.broken = False
                cleaned_breaks.append(result)
            if stmt.orelse:
                out.extend(self._walk_statement_list(stmt.orelse, cleaned_breaks or ([state.clone()] if truth is not True else [])))
            else:
                out.extend(cleaned_breaks)
        return self._normalize_states([s for s in out if s.live])

    def _handle_for(self, stmt: ast.For | ast.AsyncFor, states: list[FlowState]) -> list[FlowState]:
        out: list[FlowState] = []
        for state in states:
            iter_value = self._eval_expr(stmt.iter, state.env)
            zero_iteration = isinstance(iter_value, tuple) and len(iter_value) == 0
            if zero_iteration:
                self._record_dead_list(stmt.body, "loop body folded away by constant propagation")
                out.extend(self._walk_statement_list(stmt.orelse, [state.clone()]))
                continue
            entry = state.clone()
            self._assign_target(stmt.target, _UNKNOWN, entry.env)
            body_out = self._walk_statement_list(stmt.body, [entry])
            cleaned_breaks: list[FlowState] = []
            for result in body_out:
                if result.broken:
                    result.broken = False
                    cleaned_breaks.append(result)
            out.append(state.clone())
            out.extend(cleaned_breaks)
            out.extend(self._walk_statement_list(stmt.orelse, [state.clone()]))
        return self._normalize_states([s for s in out if s.live])

    def _handle_try(self, stmt: ast.Try, states: list[FlowState]) -> list[FlowState]:
        out: list[FlowState] = []
        for state in states:
            body_out = self._walk_statement_list(stmt.body, [state.clone()])
            handler_out: list[FlowState] = []
            for handler in stmt.handlers:
                handler_out.extend(self._walk_statement_list(handler.body, [state.clone()]))
            merged = self._normalize_states(body_out + handler_out)
            if stmt.orelse:
                merged = self._walk_statement_list(stmt.orelse, merged)
            if stmt.finalbody:
                merged = self._walk_statement_list(stmt.finalbody, merged or [state.clone()])
            out.extend(merged)
        return self._normalize_states([s for s in out if s.live])

    def _handle_match(self, stmt: ast.Match, states: list[FlowState]) -> list[FlowState]:
        out: list[FlowState] = []
        for state in states:
            subject_value = self._eval_expr(stmt.subject, state.env)
            matched_case_index = self._constant_match_case(stmt, subject_value, state.env)
            if matched_case_index is not None:
                for idx, case in enumerate(stmt.cases):
                    if idx != matched_case_index:
                        self._record_dead_list(case.body, "match case folded away by constant propagation")
                chosen = stmt.cases[matched_case_index]
                if chosen.guard is not None and self._truth_value(chosen.guard, state.env) is False:
                    self._record_dead_list(chosen.body, "match case guard folded away by constant propagation")
                else:
                    out.extend(self._walk_statement_list(chosen.body, [state.clone()]))
                continue
            for case in stmt.cases:
                if case.guard is not None and self._truth_value(case.guard, state.env) is False:
                    self._record_dead_list(case.body, "match case guard folded away by constant propagation")
                    continue
                out.extend(self._walk_statement_list(case.body, [state.clone()]))
        return self._normalize_states(out)

    def _assign_target(self, target: ast.AST, value: object, env: dict[str, object]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, tuple) and len(value) == len(target.elts):
                for elt, element_value in zip(target.elts, value):
                    self._assign_target(elt, element_value, env)
                return
            for elt in target.elts:
                self._assign_target(elt, _UNKNOWN, env)

    def _truth_value(self, expr: ast.AST, env: dict[str, object]) -> bool | None:
        value = self._eval_expr(expr, env)
        if value is _UNKNOWN:
            return None
        try:
            return bool(value)
        except Exception:
            return None

    def _eval_expr(self, expr: ast.AST | None, env: dict[str, object]) -> object:
        if expr is None:
            return _UNKNOWN
        if isinstance(expr, ast.Constant):
            return expr.value
        if isinstance(expr, ast.Name):
            return env.get(expr.id, _UNKNOWN)
        if isinstance(expr, ast.Tuple):
            items = [self._eval_expr(elt, env) for elt in expr.elts]
            return tuple(items) if all(item is not _UNKNOWN for item in items) else _UNKNOWN
        if isinstance(expr, ast.List):
            items = [self._eval_expr(elt, env) for elt in expr.elts]
            return tuple(items) if all(item is not _UNKNOWN for item in items) else _UNKNOWN
        if isinstance(expr, ast.UnaryOp):
            operand = self._eval_expr(expr.operand, env)
            if operand is _UNKNOWN:
                return _UNKNOWN
            try:
                if isinstance(expr.op, ast.Not):
                    return not operand
                if isinstance(expr.op, ast.USub):
                    return -operand
                if isinstance(expr.op, ast.UAdd):
                    return +operand
            except Exception:
                return _UNKNOWN
        if isinstance(expr, ast.BoolOp):
            values = [self._eval_expr(value, env) for value in expr.values]
            if any(value is _UNKNOWN for value in values):
                return _UNKNOWN
            try:
                if isinstance(expr.op, ast.And):
                    return all(values)
                if isinstance(expr.op, ast.Or):
                    return any(values)
            except Exception:
                return _UNKNOWN
        if isinstance(expr, ast.Compare):
            left = self._eval_expr(expr.left, env)
            rights = [self._eval_expr(comp, env) for comp in expr.comparators]
            if left is _UNKNOWN or any(right is _UNKNOWN for right in rights):
                return _UNKNOWN
            current = left
            for op, right in zip(expr.ops, rights):
                try:
                    if isinstance(op, ast.Eq):
                        ok = current == right
                    elif isinstance(op, ast.NotEq):
                        ok = current != right
                    elif isinstance(op, ast.Lt):
                        ok = current < right
                    elif isinstance(op, ast.LtE):
                        ok = current <= right
                    elif isinstance(op, ast.Gt):
                        ok = current > right
                    elif isinstance(op, ast.GtE):
                        ok = current >= right
                    elif isinstance(op, ast.Is):
                        ok = current is right
                    elif isinstance(op, ast.IsNot):
                        ok = current is not right
                    elif isinstance(op, ast.In):
                        ok = current in right
                    elif isinstance(op, ast.NotIn):
                        ok = current not in right
                    else:
                        return _UNKNOWN
                except Exception:
                    return _UNKNOWN
                if not ok:
                    return False
                current = right
            return True
        if isinstance(expr, ast.BinOp):
            left = self._eval_expr(expr.left, env)
            right = self._eval_expr(expr.right, env)
            if left is _UNKNOWN or right is _UNKNOWN:
                return _UNKNOWN
            try:
                if isinstance(expr.op, ast.Add):
                    return left + right
                if isinstance(expr.op, ast.Sub):
                    return left - right
                if isinstance(expr.op, ast.Mult):
                    return left * right
                if isinstance(expr.op, ast.Div):
                    return left / right
                if isinstance(expr.op, ast.FloorDiv):
                    return left // right
                if isinstance(expr.op, ast.Mod):
                    return left % right
            except Exception:
                return _UNKNOWN
        if isinstance(expr, ast.IfExp):
            truth = self._truth_value(expr.test, env)
            if truth is True:
                return self._eval_expr(expr.body, env)
            if truth is False:
                return self._eval_expr(expr.orelse, env)
            return _UNKNOWN
        if isinstance(expr, ast.Call):
            for arg in expr.args:
                self._eval_expr(arg, env)
            for kw in expr.keywords:
                self._eval_expr(kw.value, env)
            return _UNKNOWN
        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.expr):
                self._eval_expr(child, env)
        return _UNKNOWN

    def _constant_match_case(self, stmt: ast.Match, subject_value: object, env: dict[str, object]) -> int | None:
        if subject_value is _UNKNOWN:
            return None
        for index, case in enumerate(stmt.cases):
            pattern = case.pattern
            if isinstance(pattern, ast.MatchValue):
                value = self._eval_expr(pattern.value, env)
                if value is not _UNKNOWN and value == subject_value:
                    return index
            if isinstance(pattern, ast.MatchSingleton):
                if pattern.value == subject_value:
                    return index
            if isinstance(pattern, ast.MatchAs) and pattern.pattern is None:
                return index
        return None

    def _record_dead_list(self, stmts: list[ast.stmt], reason: str) -> None:
        for stmt in stmts:
            self._record_dead_stmt(stmt, reason)

    def _record_dead_stmt(self, stmt: ast.stmt, reason: str) -> None:
        owner = self.function_stack[-1] if self.function_stack else None
        snippet = ast.get_source_segment(self.module.source, stmt) or safe_unparse(stmt) or "<statement>"
        self.blocks.append(
            UnreachableBlock(
                file=self.module.file,
                line=stmt.lineno,
                end_line=getattr(stmt, "end_lineno", None),
                reason=reason,
                snippet=snippet,
                owner_func_id=owner.func_id if owner else None,
                owner_qualified_name=owner.qualified_name if owner else None,
                confidence="high",
            )
        )

    @staticmethod
    def _normalize_states(states: list[FlowState]) -> list[FlowState]:
        unique: list[FlowState] = []
        seen: set[tuple] = set()
        for state in states:
            if not state.live:
                continue
            key = (
                tuple(sorted(state.env.items(), key=lambda item: item[0])),
                state.broken,
                state.continued,
                state.returned,
                state.raised,
            )
            if key in seen:
                continue
            seen.add(key)
            unique.append(state)
        return unique


def find_unreachable_blocks(modules: list[ModuleContext]) -> list[UnreachableBlock]:
    blocks: list[UnreachableBlock] = []
    for module in modules:
        functions_by_line = {fn.line: fn for fn in module.functions}
        analyzer = CFGReachabilityAnalyzer(module=module, functions_by_line=functions_by_line)
        blocks.extend(analyzer.analyze())
    blocks.sort(key=lambda block: (str(block.file), block.line, block.reason))
    return blocks
