
from __future__ import annotations

import tempfile
from collections import defaultdict
from pathlib import Path

from .api_surface import classify_api_surfaces
from .calls import build_definition_index, resolve_calls
from .deadcode import find_unreachable_blocks
from .discovery import discover_python_files
from .effects import infer_effect_summaries
from .inline import build_inline_suggestion
from .ir import build_function_irs
from .models import AnalysisReport, FunctionFinding, PatchArtifact
from .planner import build_patch_plan
from .remove import build_remove_function_patch
from .symbols import collect_modules, likely_unused_candidate
from .util import read_text, relative_to_any, write_text


def analyze_paths(
    paths: list[Path],
    *,
    include_medium: bool = False,
    enable_patch_planner: bool = True,
    max_plan_iterations: int = 3,
) -> AnalysisReport:
    roots, files = discover_python_files(paths)
    base_report = _analyze_files(roots=roots, files=files, include_medium=include_medium)
    if not enable_patch_planner:
        return base_report

    file_sources = {file: read_text(file) for file in files}

    def rebuild_from_sources(current_sources: dict[Path, str]) -> AnalysisReport:
        return _analyze_source_map(roots=roots, source_map=current_sources, include_medium=include_medium)

    base_report.patch_plan = build_patch_plan(
        base_report=base_report,
        file_sources=file_sources,
        rebuild_from_sources=rebuild_from_sources,
        max_iterations=max_plan_iterations,
    )
    return base_report


def _analyze_source_map(
    *,
    roots: list[Path],
    source_map: dict[Path, str],
    include_medium: bool,
) -> AnalysisReport:
    with tempfile.TemporaryDirectory(prefix="pycleaner_plan_") as tmp:
        temp_root = Path(tmp) / "project"
        temp_root.mkdir(parents=True, exist_ok=True)
        for file, source in source_map.items():
            rel = relative_to_any(file, roots)
            write_text(temp_root / rel, source)
        new_roots, new_files = discover_python_files([temp_root])
        return _analyze_files(roots=new_roots, files=new_files, include_medium=include_medium)


def _analyze_files(*, roots: list[Path], files: list[Path], include_medium: bool) -> AnalysisReport:
    modules = collect_modules(files=files, roots=roots)
    functions = sorted(
        [fn for module in modules for fn in module.functions],
        key=lambda fn: (str(fn.file), fn.line, fn.qualified_name),
    )
    classes = sorted(
        [cls for module in modules for cls in module.classes],
        key=lambda cls: (str(cls.file), cls.line, cls.qualified_name),
    )
    calls = resolve_calls(modules)
    unreachable_blocks = find_unreachable_blocks(modules)
    index = build_definition_index(modules)
    api_surface_map = classify_api_surfaces(modules=modules, functions=functions, calls=calls, roots=roots)
    effect_map = infer_effect_summaries(modules=modules, functions=functions, calls=calls, function_nodes=index.function_nodes)
    ir_map = build_function_irs(functions=functions, function_nodes=index.function_nodes)

    incoming: dict[str, list] = defaultdict(list)
    outgoing_count: dict[str, int] = defaultdict(int)
    for call in calls:
        incoming[call.callee_func_id].append(call)
        if call.caller_func_id is not None:
            outgoing_count[call.caller_func_id] += 1

    unused_functions: list[FunctionFinding] = []
    isolated_functions: list[FunctionFinding] = []
    called_once_functions: list[FunctionFinding] = []
    patches: list[PatchArtifact] = []
    patch_targets: set[str] = set()

    for fn in functions:
        incoming_calls = sorted(incoming.get(fn.func_id, []), key=lambda c: (str(c.file), c.line, c.callee_qualified_name))
        fn_outgoing = outgoing_count.get(fn.func_id, 0)
        module_is_init = fn.file.name == "__init__.py"
        eligible, reason = likely_unused_candidate(fn, module_is_init=module_is_init)
        surface = api_surface_map[fn.func_id]
        effect = effect_map[fn.func_id]

        if not incoming_calls and eligible:
            confidence = _unused_confidence(fn, surface)
            why = reason
            if surface.reasons:
                why += "; " + "; ".join(surface.reasons[:3])
            if surface.removable:
                if confidence == "high" or include_medium:
                    finding = FunctionFinding(
                        kind="unused_function",
                        function=fn,
                        confidence=confidence,
                        why=why,
                        incoming_calls=[],
                        outgoing_call_count=fn_outgoing,
                    )
                    unused_functions.append(finding)
                    if fn.func_id not in patch_targets:
                        remove_patch = build_remove_function_patch(
                            modules=modules,
                            function=fn,
                            api_surface=surface,
                            confidence=confidence,
                        )
                        if remove_patch is not None:
                            patches.append(remove_patch)
                            patch_targets.add(fn.func_id)
                    if fn_outgoing == 0:
                        isolated_functions.append(
                            FunctionFinding(
                                kind="isolated_function",
                                function=fn,
                                confidence=confidence,
                                why="function has no resolved incoming calls and also makes no resolved calls outward",
                                incoming_calls=[],
                                outgoing_call_count=0,
                            )
                        )
            elif include_medium:
                unused_functions.append(
                    FunctionFinding(
                        kind="unused_function",
                        function=fn,
                        confidence="medium",
                        why=why + f"; conservative surface classification={surface.classification}",
                        incoming_calls=[],
                        outgoing_call_count=fn_outgoing,
                    )
                )

        if len(incoming_calls) == 1 and not fn.is_property:
            inline = build_inline_suggestion(
                modules=modules,
                function=fn,
                call=incoming_calls[0],
                api_surface=surface,
                effect_summary=effect,
            )
            called_once_functions.append(
                FunctionFinding(
                    kind="called_once",
                    function=fn,
                    confidence="high",
                    why="exactly one resolved call site was found in the analyzed codebase",
                    incoming_calls=incoming_calls,
                    outgoing_call_count=fn_outgoing,
                    inline_suggestion=inline,
                )
            )
            if inline.patch is not None:
                patches.append(inline.patch)

    unused_functions.sort(key=lambda finding: (finding.confidence != "high", str(finding.function.file), finding.function.line, finding.function.qualified_name))
    isolated_functions.sort(key=lambda finding: (finding.confidence != "high", str(finding.function.file), finding.function.line, finding.function.qualified_name))
    called_once_functions.sort(key=lambda finding: (str(finding.function.file), finding.function.line, finding.function.qualified_name))
    patches.sort(key=lambda patch: (patch.decision != "auto_apply", str(patch.file), patch.strategy, patch.target_func_id or ""))
    api_surfaces = sorted(api_surface_map.values(), key=lambda item: (str(item.file), item.line, item.qualified_name))
    effect_summaries = sorted(effect_map.values(), key=lambda item: item.qualified_name)
    function_irs = sorted(ir_map.values(), key=lambda item: item.qualified_name)

    return AnalysisReport(
        project_roots=roots,
        files=files,
        functions=functions,
        classes=classes,
        calls=calls,
        unused_functions=unused_functions,
        isolated_functions=isolated_functions,
        called_once_functions=called_once_functions,
        unreachable_blocks=unreachable_blocks,
        api_surfaces=api_surfaces,
        effect_summaries=effect_summaries,
        function_irs=function_irs,
        patches=patches,
        patch_plan=None,
    )


def _unused_confidence(fn, surface) -> str:
    if surface.classification == "private_local_helper":
        return "high"
    if fn.kind == "nested_function":
        return "high"
    if fn.class_name is not None and fn.simple_name.startswith("_"):
        return "high"
    if fn.simple_name.startswith("_"):
        return "high"
    if fn.simple_name == "main":
        return "medium"
    if fn.is_public:
        return "medium"
    return "high"
