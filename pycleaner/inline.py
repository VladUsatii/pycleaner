
from __future__ import annotations

import ast
import copy
import os
from dataclasses import dataclass
from pathlib import Path

from .models import ApiSurface, CallSite, EffectSummary, FileEdit, FunctionInfo, InlineSuggestion, OwnedSpan, PatchArtifact, ProofObligation
from .symbols import ModuleContext
from .util import (
    ast_name_loads,
    ast_name_use_order,
    count_name_loads,
    expression_is_pure,
    immutable_default_is_safe,
    replace_span,
    safe_unparse,
    source_segment_from_lines,
    unified_diff,
)
from .validation import validate_rewritten_sources

try:
    import libcst as cst
    from libcst.metadata import MetadataWrapper, PositionProvider

    LIBCST_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    cst = None  # type: ignore[assignment]
    MetadataWrapper = None  # type: ignore[assignment]
    PositionProvider = None  # type: ignore[assignment]
    LIBCST_AVAILABLE = False


@dataclass(slots=True)
class InlineableFunction:
    node: ast.FunctionDef | ast.AsyncFunctionDef
    final_expr: ast.AST
    expanded_param_expr: ast.AST
    param_order: list[str]
    defaults: dict[str, ast.AST]
    kwonly_params: list[str]
    kwonly_defaults: dict[str, ast.AST]


class ParamSubstituter(ast.NodeTransformer):
    def __init__(self, mapping: dict[str, ast.AST]) -> None:
        self.mapping = mapping

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if isinstance(node.ctx, ast.Load) and node.id in self.mapping:
            return copy.deepcopy(self.mapping[node.id])
        return node


class NameSafetyChecker(ast.NodeVisitor):
    def __init__(self, allowed_names: set[str]) -> None:
        self.allowed_names = allowed_names
        self.bad_names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and node.id not in self.allowed_names:
            self.bad_names.add(node.id)


def build_inline_suggestion(
    *,
    modules: list[ModuleContext],
    function: FunctionInfo,
    call: CallSite,
    api_surface: ApiSurface,
    effect_summary: EffectSummary,
) -> InlineSuggestion:
    module = next((m for m in modules if m.file == function.file), None)
    caller_module = next((m for m in modules if m.file == call.file), None)
    if module is None or caller_module is None:
        return _unsupported(function, call, "could not locate caller/callee module AST", decision="reject")

    fn_node = _find_function_node(module.tree, function.line, function.simple_name)
    if fn_node is None:
        return _unsupported(function, call, "could not locate function AST", decision="reject")

    inlineable = _extract_inlineable_function(fn_node)
    if inlineable is None:
        return _unsupported(function, call, "function body is not a supported tiny pure helper for codemod inlining", decision="reject")

    call_node = _find_call_node(caller_module.tree, call)
    if call_node is None:
        return _unsupported(function, call, "could not locate call AST at reported source span", decision="reject")

    if call_node.keywords and any(kw.arg is None for kw in call_node.keywords):
        return _unsupported(function, call, "star-kwargs call sites are not supported for codemod inlining", decision="reject")
    if any(isinstance(arg, ast.Starred) for arg in call_node.args):
        return _unsupported(function, call, "star-args call sites are not supported for codemod inlining", decision="reject")

    arg_map_result = _bind_args(inlineable, call_node)
    if isinstance(arg_map_result, str):
        return _unsupported(function, call, arg_map_result, decision="reject")

    substituted = _inline_expression(inlineable, arg_map_result)
    if substituted is None:
        return _unsupported(function, call, "failed to build a safe inlined expression", decision="reject")

    inlined_expr = safe_unparse(substituted)
    if not inlined_expr:
        return _unsupported(function, call, "failed to unparse inlined expression", decision="reject")

    original_call_text = source_segment_from_lines(
        caller_module.source,
        line=call.line,
        end_line=call.end_line,
        col=call.col,
        end_col=call.end_col,
    ) or call.src_text

    obligations = _build_proof_obligations(
        function=function,
        call=call,
        call_node=call_node,
        inlineable=inlineable,
        arg_map=arg_map_result,
        api_surface=api_surface,
        effect_summary=effect_summary,
        inlined_expr=inlined_expr,
    )

    initial_decision = _decision_from_obligations(obligations)
    patch = _build_patch(
        modules=modules,
        callee_module=module,
        caller_module=caller_module,
        function=function,
        fn_node=fn_node,
        call=call,
        inlined_expr=inlined_expr,
        obligations=obligations,
        initial_decision=initial_decision,
    )

    decision = patch.decision if patch is not None else initial_decision
    safety = patch.safety if patch is not None else ("safe" if decision == "auto_apply" else "review")
    reason = _reason_from_obligations(obligations, decision)

    return InlineSuggestion(
        callee_func_id=function.func_id,
        callee_qualified_name=function.qualified_name,
        supported=True,
        safety=safety,
        decision=decision,
        reason=reason,
        original_function=function.source,
        original_call_text=original_call_text,
        inline_preview=inlined_expr,
        rewritten_function_body=f"return {inlined_expr}",
        proof_obligations=obligations,
        patch=patch,
    )


def _unsupported(function: FunctionInfo, call: CallSite, reason: str, *, decision: str) -> InlineSuggestion:
    safety = "unsupported" if decision == "reject" else "review"
    return InlineSuggestion(
        callee_func_id=function.func_id,
        callee_qualified_name=function.qualified_name,
        supported=False,
        safety=safety,  # type: ignore[arg-type]
        decision=decision,  # type: ignore[arg-type]
        reason=reason,
        original_function=function.source,
        original_call_text=call.src_text,
        inline_preview=None,
        rewritten_function_body=None,
        proof_obligations=[],
        patch=None,
    )


def _find_function_node(tree: ast.AST, lineno: int, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno == lineno and node.name == name:
            return node
    return None


def _find_call_node(tree: ast.AST, call: CallSite) -> ast.Call | None:
    candidates: list[ast.Call] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if node.lineno != call.line:
            continue
        if getattr(node, "end_lineno", None) != call.end_line:
            continue
        if getattr(node, "col_offset", None) != call.col:
            continue
        candidates.append(node)
    if len(candidates) == 1:
        return candidates[0]
    for candidate in candidates:
        text = safe_unparse(candidate)
        if text == call.src_text:
            return candidate
    return candidates[0] if candidates else None


def _extract_inlineable_function(node: ast.FunctionDef | ast.AsyncFunctionDef) -> InlineableFunction | None:
    if node.decorator_list:
        return None
    if node.args.vararg or node.args.kwarg:
        return None
    body = list(node.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body:
        return None
    if len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None:
        expr = copy.deepcopy(body[0].value)
        return InlineableFunction(
            node=node,
            final_expr=copy.deepcopy(expr),
            expanded_param_expr=expr,
            param_order=[arg.arg for arg in node.args.posonlyargs + node.args.args],
            defaults=_defaults_map(node),
            kwonly_params=[arg.arg for arg in node.args.kwonlyargs],
            kwonly_defaults=_kw_defaults_map(node),
        )

    if len(body) > 4 or not isinstance(body[-1], ast.Return) or body[-1].value is None:
        return None
    params = [arg.arg for arg in node.args.posonlyargs + node.args.args]
    allowed_names = set(params) | {arg.arg for arg in node.args.kwonlyargs}
    temp_exprs: list[tuple[str, ast.AST]] = []
    for stmt in body[:-1]:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            return None
        name = stmt.targets[0].id
        if name in allowed_names:
            return None
        if not expression_is_pure(stmt.value, allowed_names):
            return None
        temp_exprs.append((name, copy.deepcopy(stmt.value)))
        allowed_names.add(name)
    if not expression_is_pure(body[-1].value, allowed_names):
        return None

    expanded = copy.deepcopy(body[-1].value)
    temp_map: dict[str, ast.AST] = {name: expr for name, expr in temp_exprs}
    expanded = ParamSubstituter(temp_map).visit(expanded)
    ast.fix_missing_locations(expanded)

    return InlineableFunction(
        node=node,
        final_expr=copy.deepcopy(body[-1].value),
        expanded_param_expr=expanded,
        param_order=params,
        defaults=_defaults_map(node),
        kwonly_params=[arg.arg for arg in node.args.kwonlyargs],
        kwonly_defaults=_kw_defaults_map(node),
    )


def _defaults_map(node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, ast.AST]:
    params = [arg.arg for arg in node.args.posonlyargs + node.args.args]
    defaults: dict[str, ast.AST] = {}
    if node.args.defaults:
        offset = len(params) - len(node.args.defaults)
        for index, default in enumerate(node.args.defaults):
            defaults[params[offset + index]] = default
    return defaults


def _kw_defaults_map(node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, ast.AST]:
    defaults: dict[str, ast.AST] = {}
    for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
        if default is not None:
            defaults[arg.arg] = default
    return defaults


def _bind_args(inlineable: InlineableFunction, call_node: ast.Call) -> dict[str, ast.AST] | str:
    mapping: dict[str, ast.AST] = {}
    all_positional = list(inlineable.param_order)
    if len(call_node.args) > len(all_positional):
        return "call passes more positional args than the function defines"

    for name, value in zip(all_positional, call_node.args):
        mapping[name] = value

    for kw in call_node.keywords:
        assert kw.arg is not None
        if kw.arg not in all_positional and kw.arg not in inlineable.kwonly_params:
            return f"keyword argument '{kw.arg}' is not part of the function signature"
        if kw.arg in mapping:
            return f"argument '{kw.arg}' is assigned twice at the call site"
        mapping[kw.arg] = kw.value

    for param in all_positional:
        if param not in mapping:
            default = inlineable.defaults.get(param)
            if default is None:
                return f"missing value for parameter '{param}' and no default is available"
            mapping[param] = default

    for param in inlineable.kwonly_params:
        if param not in mapping:
            default = inlineable.kwonly_defaults.get(param)
            if default is None:
                return f"missing value for keyword-only parameter '{param}' and no default is available"
            mapping[param] = default
    return mapping


def _inline_expression(inlineable: InlineableFunction, arg_map: dict[str, ast.AST]) -> ast.AST | None:
    substituted = ParamSubstituter(arg_map).visit(copy.deepcopy(inlineable.expanded_param_expr))
    ast.fix_missing_locations(substituted)
    if any(isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.NamedExpr)) for node in ast.walk(substituted)):
        return None
    return substituted


def _build_proof_obligations(
    *,
    function: FunctionInfo,
    call: CallSite,
    call_node: ast.Call,
    inlineable: InlineableFunction,
    arg_map: dict[str, ast.AST],
    api_surface: ApiSurface,
    effect_summary: EffectSummary,
    inlined_expr: str,
) -> list[ProofObligation]:
    obligations: list[ProofObligation] = []

    removable = api_surface.removable
    obligations.append(
        ProofObligation(
            key="target_removable",
            description="the callee is removable after rewrite",
            satisfied=removable,
            witnesses=api_surface.reasons if removable else [f"surface classification={api_surface.classification}"],
        )
    )

    bad_defaults = [
        name for name in inlineable.param_order + inlineable.kwonly_params
        if name in arg_map
        and name not in {param for param in inlineable.param_order[: len(call_node.args)]}
        and not any(kw.arg == name for kw in call_node.keywords)
        and not immutable_default_is_safe(arg_map[name])
    ]
    obligations.append(
        ProofObligation(
            key="default_argument_semantics_preserved",
            description="default argument behavior is preserved within a proven subset",
            satisfied=not bad_defaults,
            witnesses=["all used defaults are immutable constants"] if not bad_defaults else [f"unsafe default(s): {', '.join(sorted(bad_defaults))}"],
        )
    )

    param_names = set(inlineable.param_order) | set(inlineable.kwonly_params)
    free_names = sorted(set(ast_name_loads(inlineable.expanded_param_expr)) - param_names)
    obligations.append(
        ProofObligation(
            key="name_binding_preserved",
            description="rewritten expression preserves name binding and removes helper-local names",
            satisfied=not free_names,
            witnesses=["expanded helper expression references only parameters"] if not free_names else [f"free names remain: {', '.join(free_names)}"],
        )
    )

    order_obligation = _evaluation_order_obligation(call_node=call_node, inlineable=inlineable, arg_map=arg_map)
    obligations.append(order_obligation)

    exception_safe = not effect_summary.may_raise and not effect_summary.unknown
    obligations.append(
        ProofObligation(
            key="exception_behavior_preserved",
            description="exception behavior is unchanged within a proven subset",
            satisfied=exception_safe,
            witnesses=["callee summary is no-raise and non-dynamic"] if exception_safe else effect_summary.witnesses[:4] or ["callee may raise or uses unknown behavior"],
        )
    )

    api_safe = api_surface.classification == "private_local_helper"
    obligations.append(
        ProofObligation(
            key="public_api_contract_unchanged",
            description="no public API contract is broken by removing the helper",
            satisfied=api_safe,
            witnesses=[f"classification={api_surface.classification}"] + api_surface.reasons[:3],
        )
    )

    obligations.append(
        ProofObligation(
            key="rewrite_locality",
            description="rewrite owns explicit non-overlapping spans in the target file",
            satisfied=call.file == function.file,
            witnesses=[f"same-file rewrite at {call.file}:{call.line}"] if call.file == function.file else ["cross-file rewrites stay review-only"],
        )
    )

    obligations.append(
        ProofObligation(
            key="inline_preview_built",
            description="an inline preview expression was constructed",
            satisfied=bool(inlined_expr),
            witnesses=[inlined_expr] if inlined_expr else ["failed to render preview"],
        )
    )
    return obligations


def _evaluation_order_obligation(
    *,
    call_node: ast.Call,
    inlineable: InlineableFunction,
    arg_map: dict[str, ast.AST],
) -> ProofObligation:
    unsafe_forms = tuple((ast.BoolOp, ast.IfExp, ast.Compare, ast.Lambda, ast.NamedExpr, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp))
    if any(isinstance(node, unsafe_forms) for node in ast.walk(inlineable.expanded_param_expr)):
        return ProofObligation(
            key="evaluation_order_preserved",
            description="evaluation order, aliasing, and short-circuit semantics are preserved",
            satisfied=False,
            witnesses=["expanded helper expression contains short-circuiting or comprehension forms"],
        )

    use_counts = count_name_loads(inlineable.expanded_param_expr)
    use_order = [name for name in ast_name_use_order(inlineable.expanded_param_expr) if name in use_counts]
    textual_order: list[str] = []
    positional_names = inlineable.param_order[: len(call_node.args)]
    textual_order.extend(positional_names)
    for kw in call_node.keywords:
        if kw.arg is not None:
            textual_order.append(kw.arg)
    normalized_use_order = []
    for name in use_order:
        if name not in normalized_use_order:
            normalized_use_order.append(name)
    normalized_textual = []
    for name in textual_order:
        if name not in normalized_textual:
            normalized_textual.append(name)

    hazards: list[str] = []
    for name, expr in arg_map.items():
        count = use_counts.get(name, 0)
        if count > 1 and not _arg_is_safe_to_duplicate(expr):
            hazards.append(f"{name} is duplicated {count}x with an impure or alias-sensitive argument")
        if count > 1 and isinstance(expr, (ast.Attribute, ast.Subscript)):
            hazards.append(f"{name} duplicates descriptor/property/container access")
    if normalized_use_order != normalized_textual[: len(normalized_use_order)]:
        hazards.append(f"expression order {normalized_use_order} does not match call order {normalized_textual}")
    return ProofObligation(
        key="evaluation_order_preserved",
        description="evaluation order, aliasing, and short-circuit semantics are preserved",
        satisfied=not hazards,
        witnesses=["parameter use order matches call-site argument order"] if not hazards else hazards,
    )


def _arg_is_safe_to_duplicate(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, (ast.Name, ast.Tuple, ast.List, ast.Set, ast.Dict)):
        return False
    return expression_is_pure(expr, set())


def _decision_from_obligations(obligations: list[ProofObligation]) -> str:
    hard_fail = {"target_removable", "name_binding_preserved", "evaluation_order_preserved", "public_api_contract_unchanged", "default_argument_semantics_preserved"}
    for item in obligations:
        if item.key in hard_fail and not item.satisfied:
            return "reject"
    if all(item.satisfied for item in obligations):
        return "auto_apply"
    return "review"


def _reason_from_obligations(obligations: list[ProofObligation], decision: str) -> str:
    failed = [ob.key for ob in obligations if not ob.satisfied]
    if not failed:
        return "all proof obligations in the supported subset were satisfied"
    prefix = {
        "auto_apply": "all proof obligations were satisfied",
        "review": "some obligations remain conservative-review only",
        "reject": "rewrite was rejected because hard safety obligations failed",
    }[decision]
    return prefix + f": {', '.join(failed)}"


def _blocker_from_obligations(obligations: list[ProofObligation], decision: str) -> tuple[str | None, str | None]:
    if decision == "auto_apply":
        return None, None
    failed = {ob.key: ob for ob in obligations if not ob.satisfied}
    if "rewrite_locality" in failed:
        return "cross_file_edit", "cross-file inline requires import-aware CST ownership"
    if "evaluation_order_preserved" in failed:
        return "duplicated_argument_evaluation_hazard", "argument duplication or reordered evaluation could change runtime behavior"
    if "public_api_contract_unchanged" in failed:
        return "unresolved_api_surface", "helper removal may change a public or externally referenced surface"
    if "name_binding_preserved" in failed:
        return "dynamic_reference_risk", "expanded expression still depends on names outside the helper parameter set"
    if "default_argument_semantics_preserved" in failed:
        return "default_argument_semantics", "mutable or non-constant default values are outside the proven subset"
    if "rewrite_validated" in failed:
        return "formatting_backend_unavailable", "rewrite did not pass post-rewrite reparse and rebinding validation"
    if decision == "review":
        return "conservative_review_required", "rewrite stayed review-only because not every proof obligation was discharged"
    return "hard_safety_failure", "one or more hard safety obligations failed"


def _recommended_action_for_patch(decision: str, blocker_class: str | None, backend: str | None) -> str:
    if decision == "auto_apply":
        return "apply now"
    if blocker_class == "cross_file_edit":
        return "install LibCST and regenerate a concrete cross-file patch set"
    if blocker_class == "formatting_backend_unavailable" and backend != "libcst":
        return "install LibCST and regenerate a CST-owned patch"
    if blocker_class == "duplicated_argument_evaluation_hazard":
        return "keep as review-only unless you manually confirm evaluation-order safety"
    if blocker_class == "unresolved_api_surface":
        return "review external references before removing the helper"
    if blocker_class == "dynamic_reference_risk":
        return "inspect the callee body and free-name witnesses before applying"
    return "review proof and diff before applying"



def _build_patch(
    *,
    modules: list[ModuleContext],
    callee_module: ModuleContext,
    caller_module: ModuleContext,
    function: FunctionInfo,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    call: CallSite,
    inlined_expr: str,
    obligations: list[ProofObligation],
    initial_decision: str,
) -> PatchArtifact | None:
    if caller_module.file != callee_module.file:
        patch = _build_cross_file_patch(
            modules=modules,
            callee_module=callee_module,
            caller_module=caller_module,
            function=function,
            fn_node=fn_node,
            call=call,
            inlined_expr=inlined_expr,
            obligations=obligations,
        )
        if patch is not None:
            return patch
        preview_diff = _cross_file_preview_diff(
            caller_source=caller_module.source,
            caller_file=caller_module.file,
            callee_source=callee_module.source,
            callee_file=callee_module.file,
            call=call,
            fn_node=fn_node,
            inlined_expr=inlined_expr,
        )
        return PatchArtifact(
            file=caller_module.file,
            safety="review",
            decision="review",
            strategy="preview_only_cross_file_inline",
            before=None,
            after=None,
            diff=preview_diff,
            target_func_id=function.func_id,
            owned_spans=[],
            proof_obligations=obligations,
            validation=None,
            backend="preview_only",
            blocker_class="cross_file_edit",
            blocker_reason="cross-file inline requires import rewrite + CST ownership",
            recommended_action="review manually or wait for cross-file codemods",
        )

    if call.col is None or call.end_col is None:
        return PatchArtifact(
            file=caller_module.file,
            safety="review",
            decision="review",
            strategy="preview_only_missing_columns",
            before=None,
            after=None,
            diff=None,
            target_func_id=function.func_id,
            owned_spans=[],
            proof_obligations=obligations,
            validation=None,
            backend="preview_only",
            blocker_class="formatting_backend_unavailable",
            blocker_reason="missing source span columns prevent an owned call-site rewrite",
            recommended_action="review manually or regenerate spans from a CST-backed frontend",
        )

    before = caller_module.source
    owned_spans = [
        _call_site_owned_span(call),
        _callee_owned_span(callee_module.file, fn_node),
    ]

    if LIBCST_AVAILABLE:
        after = _libcst_inline_rewrite(source=before, call=call, fn_node=fn_node, fn_name=function.simple_name, inlined_expr=inlined_expr)
        backend = "libcst"
    else:
        after = _fallback_inline_rewrite(source=before, call=call, fn_node=fn_node, inlined_expr=inlined_expr)
        backend = "span_fallback"

    diff = unified_diff(before=before, after=after, file_path=caller_module.file)
    sources_before = {module.file: module.source for module in modules}
    sources_after = dict(sources_before)
    sources_after[caller_module.file] = after
    validation = validate_rewritten_sources(
        roots=_candidate_validation_roots(modules),
        all_sources_before=sources_before,
        all_sources_after=sources_after,
        target_func_id=function.func_id,
    )

    final_obligations = list(obligations)
    final_obligations.append(
        ProofObligation(
            key="rewrite_validated",
            description="rewritten program reparses and rebinds without introducing new unresolved names",
            satisfied=validation.ok,
            witnesses=validation.notes + (validation.new_unresolved_names[:4] if validation.new_unresolved_names else []),
        )
    )

    decision = initial_decision
    safety = "safe"
    if backend != "libcst" and decision == "auto_apply":
        decision = "review"
    if not validation.ok and decision == "auto_apply":
        decision = "review"
    if decision == "reject":
        safety = "unsupported"
    elif decision == "review":
        safety = "review"
    blocker_class, blocker_reason = _blocker_from_obligations(final_obligations, decision)
    if backend != "libcst" and decision == "review" and blocker_class is None:
        blocker_class = "formatting_backend_unavailable"
        blocker_reason = "auto-apply is reserved for CST-owned rewrites; fallback span surgery stays review-only"
    recommended_action = _recommended_action_for_patch(decision, blocker_class, backend)
    return PatchArtifact(
        file=caller_module.file,
        safety=safety,  # type: ignore[arg-type]
        decision=decision,  # type: ignore[arg-type]
        strategy="inline_call_and_remove_helper",
        before=before,
        after=after,
        diff=diff,
        target_func_id=function.func_id,
        owned_spans=owned_spans,
        proof_obligations=final_obligations,
        validation=validation,
        backend=backend,
        blocker_class=blocker_class,
        blocker_reason=blocker_reason,
        recommended_action=recommended_action,
    )



def _build_cross_file_patch(
    *,
    modules: list[ModuleContext],
    callee_module: ModuleContext,
    caller_module: ModuleContext,
    function: FunctionInfo,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    call: CallSite,
    inlined_expr: str,
    obligations: list[ProofObligation],
) -> PatchArtifact | None:
    if not LIBCST_AVAILABLE or call.col is None or call.end_col is None:
        return None

    caller_before = caller_module.source
    callee_before = callee_module.source
    caller_after = _cleanup_unused_imports(_libcst_replace_call(source=caller_before, call=call, inlined_expr=inlined_expr))
    callee_after = _libcst_remove_function(source=callee_before, fn_node=fn_node, fn_name=function.simple_name)

    caller_diff = unified_diff(before=caller_before, after=caller_after, file_path=caller_module.file)
    callee_diff = unified_diff(before=callee_before, after=callee_after, file_path=callee_module.file)
    sources_before = {module.file: module.source for module in modules}
    sources_after = dict(sources_before)
    sources_after[caller_module.file] = caller_after
    sources_after[callee_module.file] = callee_after
    validation = validate_rewritten_sources(
        roots=_candidate_validation_roots(modules),
        all_sources_before=sources_before,
        all_sources_after=sources_after,
        target_func_id=function.func_id,
    )

    final_obligations = _replace_or_append_obligation(
        obligations,
        ProofObligation(
            key="rewrite_locality",
            description="rewrite owns explicit non-overlapping spans across every touched file",
            satisfied=True,
            witnesses=[
                f"caller call-site owned at {caller_module.file}:{call.line}",
                f"callee definition owned at {callee_module.file}:{fn_node.lineno}",
            ],
        ),
    )
    final_obligations.append(
        ProofObligation(
            key="rewrite_validated",
            description="rewritten program reparses and rebinds without introducing new unresolved names",
            satisfied=validation.ok,
            witnesses=validation.notes + (validation.new_unresolved_names[:4] if validation.new_unresolved_names else []),
        )
    )

    decision = _decision_from_obligations(final_obligations)
    if not validation.ok and decision == "auto_apply":
        decision = "review"
    safety = "safe"
    if decision == "reject":
        safety = "unsupported"
    elif decision == "review":
        safety = "review"
    blocker_class, blocker_reason = _blocker_from_obligations(final_obligations, decision)
    recommended_action = _recommended_action_for_patch(decision, blocker_class, "libcst_patchset")
    file_edits = [
        FileEdit(
            file=caller_module.file,
            before=caller_before,
            after=caller_after,
            owned_spans=[_call_site_owned_span(call)],
            diff=caller_diff,
        ),
        FileEdit(
            file=callee_module.file,
            before=callee_before,
            after=callee_after,
            owned_spans=[_callee_owned_span(callee_module.file, fn_node)],
            diff=callee_diff,
        ),
    ]
    return PatchArtifact(
        file=caller_module.file,
        safety=safety,  # type: ignore[arg-type]
        decision=decision,  # type: ignore[arg-type]
        strategy="inline_call_and_remove_helper",
        before=caller_before,
        after=caller_after,
        diff=caller_diff + callee_diff,
        target_func_id=function.func_id,
        owned_spans=[span for edit in file_edits for span in edit.owned_spans],
        file_edits=file_edits,
        proof_obligations=final_obligations,
        validation=validation,
        backend="libcst_patchset",
        blocker_class=blocker_class,
        blocker_reason=blocker_reason,
        recommended_action=recommended_action,
    )



def _replace_or_append_obligation(obligations: list[ProofObligation], replacement: ProofObligation) -> list[ProofObligation]:
    out: list[ProofObligation] = []
    replaced = False
    for item in obligations:
        if item.key == replacement.key:
            out.append(replacement)
            replaced = True
        else:
            out.append(item)
    if not replaced:
        out.append(replacement)
    return out



def _call_site_owned_span(call: CallSite) -> OwnedSpan:
    return OwnedSpan(
        file=call.file,
        start_line=call.line,
        start_col=call.col,
        end_line=call.end_line or call.line,
        end_col=call.end_col,
        label="call_site",
    )



def _callee_owned_span(file: Path, fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> OwnedSpan:
    return OwnedSpan(
        file=file,
        start_line=fn_node.lineno,
        start_col=getattr(fn_node, "col_offset", None),
        end_line=getattr(fn_node, "end_lineno", fn_node.lineno),
        end_col=getattr(fn_node, "end_col_offset", None),
        label="callee_function",
    )



def _cross_file_preview_diff(*, caller_source: str, caller_file: Path, callee_source: str, callee_file: Path, call: CallSite, fn_node: ast.FunctionDef | ast.AsyncFunctionDef, inlined_expr: str) -> str:
    parts: list[str] = []
    if call.col is not None and call.end_col is not None:
        caller_after = replace_span(
            caller_source,
            line=call.line,
            end_line=call.end_line,
            col=call.col,
            end_col=call.end_col,
            replacement=inlined_expr,
        )
        parts.append(unified_diff(before=caller_source, after=caller_after, file_path=caller_file))
    callee_after = _remove_function_span(callee_source, fn_node)
    parts.append(unified_diff(before=callee_source, after=callee_after, file_path=callee_file))
    return "".join(part for part in parts if part)


def _candidate_validation_roots(modules: list[ModuleContext]) -> list[Path]:
    files = [str(module.file.resolve()) for module in modules]
    if not files:
        return [Path(".").resolve()]
    common = Path(os.path.commonpath(files))
    if common.suffix == ".py":
        common = common.parent
    return [common]


def _fallback_inline_rewrite(*, source: str, call: CallSite, fn_node: ast.FunctionDef | ast.AsyncFunctionDef, inlined_expr: str) -> str:
    after = replace_span(
        source,
        line=call.line,
        end_line=call.end_line,
        col=call.col,
        end_col=call.end_col,
        replacement=inlined_expr,
    )
    after = _remove_function_span(after, fn_node)
    after = _cleanup_unused_imports(after)
    return after


def _remove_function_span(source: str, fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    lines = source.splitlines(keepends=True)
    start_line = fn_node.lineno
    end_line = getattr(fn_node, "end_lineno", None) or fn_node.lineno
    start_idx = sum(len(lines[i]) for i in range(start_line - 1))
    stop_idx = sum(len(lines[i]) for i in range(end_line))
    new_source = source[:start_idx] + source[stop_idx:]
    while "\n\n\n" in new_source:
        new_source = new_source.replace("\n\n\n", "\n\n")
    return new_source


def _cleanup_unused_imports(source: str) -> str:
    if LIBCST_AVAILABLE:
        cleaned = _libcst_cleanup_unused_imports(source)
        if cleaned is not None:
            return cleaned
    return _ast_cleanup_unused_imports(source)



def _ast_cleanup_unused_imports(source: str) -> str:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    loaded_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    lines = source.splitlines(keepends=True)
    removals: list[tuple[int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            aliases = [alias.asname or alias.name.split(".")[-1] for alias in node.names]
            if aliases and all(alias not in loaded_names for alias in aliases):
                removals.append((node.lineno, getattr(node, "end_lineno", node.lineno)))
        elif isinstance(node, ast.ImportFrom):
            aliases = [alias.asname or alias.name for alias in node.names if alias.name != "*"]
            if aliases and all(alias not in loaded_names for alias in aliases):
                removals.append((node.lineno, getattr(node, "end_lineno", node.lineno)))
    if not removals:
        return source
    for start_line, end_line in sorted(removals, reverse=True):
        start_idx = sum(len(lines[i]) for i in range(start_line - 1))
        stop_idx = sum(len(lines[i]) for i in range(end_line))
        source = source[:start_idx] + source[stop_idx:]
        lines = source.splitlines(keepends=True)
    while "\n\n\n" in source:
        source = source.replace("\n\n\n", "\n\n")
    return source



def _libcst_cleanup_unused_imports(source: str) -> str | None:
    assert cst is not None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    loaded_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}

    class Transformer(cst.CSTTransformer):
        def leave_Import(self, original_node, updated_node):
            kept = [alias for alias in updated_node.names if _import_alias_local_name(alias) in loaded_names]
            if len(kept) == len(updated_node.names):
                return updated_node
            if not kept:
                return cst.RemoveFromParent()
            return updated_node.with_changes(names=tuple(kept))

        def leave_ImportFrom(self, original_node, updated_node):
            if isinstance(updated_node.names, cst.ImportStar):
                return updated_node
            kept = [alias for alias in updated_node.names if _import_alias_local_name(alias) in loaded_names]
            if len(kept) == len(updated_node.names):
                return updated_node
            if not kept:
                return cst.RemoveFromParent()
            return updated_node.with_changes(names=tuple(kept))

    try:
        transformed = cst.parse_module(source).visit(Transformer())
    except Exception:
        return None
    cleaned = transformed.code
    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")
    return cleaned



def _import_alias_local_name(alias) -> str:
    if alias.asname is not None:
        return alias.asname.name.value
    name = alias.name
    if isinstance(name, cst.Name):
        return name.value
    if hasattr(name, "attr"):
        return name.attr.value
    return str(name)



def _libcst_inline_rewrite(*, source: str, call: CallSite, fn_node: ast.FunctionDef | ast.AsyncFunctionDef, fn_name: str, inlined_expr: str) -> str:
    after = _libcst_replace_call(source=source, call=call, inlined_expr=inlined_expr)
    after = _libcst_remove_function(source=after, fn_node=fn_node, fn_name=fn_name)
    return _cleanup_unused_imports(after)



def _libcst_replace_call(*, source: str, call: CallSite, inlined_expr: str) -> str:
    assert cst is not None and MetadataWrapper is not None and PositionProvider is not None

    class Transformer(cst.CSTTransformer):
        METADATA_DEPENDENCIES = (PositionProvider,)

        def leave_Call(self, original_node, updated_node):
            pos = self.get_metadata(PositionProvider, original_node)
            if pos.start.line == call.line and pos.start.column == (call.col or 0) and pos.end.line == (call.end_line or call.line) and pos.end.column == (call.end_col or pos.end.column):
                return cst.parse_expression(inlined_expr)
            return updated_node

    wrapper = MetadataWrapper(cst.parse_module(source))
    transformed = wrapper.visit(Transformer())
    return transformed.code



def _libcst_remove_function(*, source: str, fn_node: ast.FunctionDef | ast.AsyncFunctionDef, fn_name: str) -> str:
    assert cst is not None and MetadataWrapper is not None and PositionProvider is not None

    class Transformer(cst.CSTTransformer):
        METADATA_DEPENDENCIES = (PositionProvider,)

        def leave_FunctionDef(self, original_node, updated_node):
            pos = self.get_metadata(PositionProvider, original_node)
            if original_node.name.value == fn_name and pos.start.line == fn_node.lineno and pos.end.line == getattr(fn_node, "end_lineno", fn_node.lineno):
                return cst.RemoveFromParent()
            return updated_node

    wrapper = MetadataWrapper(cst.parse_module(source))
    transformed = wrapper.visit(Transformer())
    cleaned = transformed.code
    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")
    return cleaned
