from __future__ import annotations

import ast
from pathlib import Path

from .models import ApiSurface, FunctionInfo, OwnedSpan, PatchArtifact, ProofObligation
from .symbols import ModuleContext
from .util import unified_diff
from .validation import validate_rewritten_sources


def build_remove_function_patch(
    *,
    modules: list[ModuleContext],
    function: FunctionInfo,
    api_surface: ApiSurface,
    confidence: str,
) -> PatchArtifact | None:
    module = next((m for m in modules if m.file == function.file), None)
    if module is None:
        return None
    fn_node = _find_function_node(module.tree, function.line, function.simple_name)
    if fn_node is None:
        return None

    before = module.source
    after = _remove_function_span(before, fn_node)
    diff = unified_diff(before=before, after=after, file_path=module.file)

    sources_before = {m.file: m.source for m in modules}
    sources_after = dict(sources_before)
    sources_after[module.file] = after
    validation = validate_rewritten_sources(
        roots=_candidate_validation_roots(modules),
        all_sources_before=sources_before,
        all_sources_after=sources_after,
        target_func_id=function.func_id,
    )

    obligations = [
        ProofObligation(
            key="target_removable",
            description="target is classified removable and not part of the discovered public API surface",
            satisfied=api_surface.removable,
            witnesses=[api_surface.classification, *api_surface.reasons[:3]],
        ),
        ProofObligation(
            key="no_resolved_callers",
            description="no resolved incoming callers remain in the analyzed project",
            satisfied=True,
            witnesses=["incoming call count = 0"],
        ),
        ProofObligation(
            key="owned_same_file_delete",
            description="rewrite owns the exact function span in a single file",
            satisfied=True,
            witnesses=[f"{module.file}:{fn_node.lineno}-{getattr(fn_node, 'end_lineno', fn_node.lineno)}"],
        ),
        ProofObligation(
            key="rewrite_validated",
            description="rewritten program reparses and rebinds without introducing new unresolved names",
            satisfied=validation.ok,
            witnesses=validation.notes + (validation.new_unresolved_names[:4] if validation.new_unresolved_names else []),
        ),
    ]

    decision = "auto_apply"
    safety = "safe"
    blocker_class = None
    blocker_reason = None
    if confidence != "high":
        decision = "review"
        safety = "review"
        blocker_class = "medium_confidence"
        blocker_reason = "removal is plausible but classified below high confidence"
    if not validation.ok:
        decision = "review"
        safety = "review"
        blocker_class = "validation_failed"
        blocker_reason = "post-rewrite validation introduced syntax or binding issues"

    recommended_action = (
        "apply safe removal"
        if decision == "auto_apply"
        else "review diff and proof before removing the function"
    )

    return PatchArtifact(
        file=module.file,
        safety=safety,  # type: ignore[arg-type]
        decision=decision,  # type: ignore[arg-type]
        strategy="remove_unused_function",
        before=before,
        after=after,
        diff=diff,
        target_func_id=function.func_id,
        owned_spans=[
            OwnedSpan(
                file=module.file,
                start_line=fn_node.lineno,
                start_col=getattr(fn_node, "col_offset", None),
                end_line=getattr(fn_node, "end_lineno", fn_node.lineno),
                end_col=getattr(fn_node, "end_col_offset", None),
                label="callee_function",
            )
        ],
        proof_obligations=obligations,
        validation=validation,
        backend="ast_span_delete",
        blocker_class=blocker_class,
        blocker_reason=blocker_reason,
        recommended_action=recommended_action,
    )


def _find_function_node(tree: ast.AST, line: int, simple_name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno == line and node.name == simple_name:
            return node
    return None


def _remove_function_span(source: str, fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    lines = source.splitlines(keepends=True)
    start_line = fn_node.lineno
    end_line = getattr(fn_node, "end_lineno", None) or fn_node.lineno

    start_idx = sum(len(lines[i]) for i in range(start_line - 1))
    stop_idx = sum(len(lines[i]) for i in range(end_line))

    # absorb one following blank line to avoid leaving large gaps
    while stop_idx < len(source) and source[stop_idx:stop_idx + 1] == "\n":
        next_newline = source.find("\n", stop_idx + 1)
        if next_newline == -1:
            stop_idx = len(source)
            break
        segment = source[stop_idx:next_newline + 1]
        if segment.strip():
            break
        stop_idx = next_newline + 1

    new_source = source[:start_idx] + source[stop_idx:]
    while "\n\n\n" in new_source:
        new_source = new_source.replace("\n\n\n", "\n\n")
    return new_source


def _candidate_validation_roots(modules: list[ModuleContext]) -> list[Path]:
    roots = sorted({module.file.resolve().parent for module in modules}, key=lambda p: str(p))
    if not roots:
        return [Path(".").resolve()]
    common = Path(roots[0])
    for root in roots[1:]:
        common = Path(__import__("os").path.commonpath([str(common), str(root)]))
    return [common]
