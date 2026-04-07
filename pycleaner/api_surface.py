
from __future__ import annotations

import ast
import tomllib
from collections import defaultdict
from pathlib import Path

from .models import ApiSurface, CallSite, FunctionInfo
from .symbols import ModuleContext
from .util import has_frameworkish_decorator, is_test_file, safe_unparse


def classify_api_surfaces(
    *,
    modules: list[ModuleContext],
    functions: list[FunctionInfo],
    calls: list[CallSite],
    roots: list[Path],
) -> dict[str, ApiSurface]:
    functions_by_key = {(fn.module_name, fn.simple_name): fn for fn in functions if fn.class_name is None}
    module_by_name = {module.module_name: module for module in modules}
    import_refs = _collect_import_references(modules=modules, functions_by_key=functions_by_key)
    cross_module_callers = _collect_cross_module_callers(calls=calls, module_by_name=module_by_name)
    dynamic_refs = _collect_dynamic_references(modules=modules, functions=functions)
    entrypoints = _collect_entrypoint_targets(roots=roots, functions=functions)

    surfaces: dict[str, ApiSurface] = {}
    for fn in functions:
        reasons: list[str] = []
        importer_modules = sorted(import_refs.get(fn.func_id, set()) | cross_module_callers.get(fn.func_id, set()))
        dyn = sorted(dynamic_refs.get(fn.func_id, set()))
        entry_groups = sorted(entrypoints.get(fn.func_id, set()))

        classification = "unknown"
        removable = False

        if entry_groups and any(group != "console_scripts" for group in entry_groups):
            classification = "plugin_discovery_hook"
            reasons.append(f"referenced by pyproject entry point groups: {', '.join(entry_groups)}")
        elif entry_groups:
            classification = "cli_entrypoint"
            reasons.append(f"referenced by console entry points: {', '.join(entry_groups)}")
        elif fn.module_name.endswith("__main__") and fn.simple_name == "main":
            classification = "cli_entrypoint"
            reasons.append("entrypoint-like main inside __main__ module")
        elif has_frameworkish_decorator(fn.decorators):
            classification = "framework_entrypoint"
            reasons.append("decorator pattern suggests framework registration")
        elif fn.is_exported_from_init:
            classification = "reexported_public_api"
            reasons.append("re-exported from package __init__.py or __all__")
        elif dyn:
            classification = "dynamic_surface"
            reasons.extend(dyn)
        elif importer_modules:
            non_test = [name for name in importer_modules if not _module_looks_like_test(module_by_name.get(name))]
            if non_test:
                classification = "package_internal"
                reasons.append(f"same-project references from modules: {', '.join(sorted(non_test))}")
            else:
                classification = "test_imported_surface"
                reasons.append(f"referenced only from tests: {', '.join(sorted(importer_modules))}")
        else:
            classification = "private_local_helper" if not fn.is_public else "unknown"
            if classification == "private_local_helper":
                reasons.append("no same-project imports, entry points, or dynamic references were detected")
                removable = True
            else:
                reasons.append("public symbol without static imports remains conservative review-only")

        if fn.is_property:
            removable = False
            reasons.append("property surface blocks auto-removal")
        if fn.is_dunder:
            removable = False
            reasons.append("dunder methods are never auto-removed")

        surfaces[fn.func_id] = ApiSurface(
            func_id=fn.func_id,
            qualified_name=fn.qualified_name,
            file=fn.file,
            line=fn.line,
            classification=classification,  # type: ignore[arg-type]
            reasons=_dedupe(reasons),
            importer_modules=importer_modules,
            dynamic_references=dyn,
            entrypoint_groups=entry_groups,
            removable=removable,
        )
    return surfaces


def _collect_import_references(
    *,
    modules: list[ModuleContext],
    functions_by_key: dict[tuple[str, str], FunctionInfo],
) -> dict[str, set[str]]:
    refs: dict[str, set[str]] = defaultdict(set)
    for module in modules:
        for binding in module.imports.values():
            canonical_name = binding.canonical_name
            if not canonical_name:
                continue
            target = functions_by_key.get((binding.canonical_module, canonical_name))
            if target is not None and module.module_name != target.module_name:
                refs[target.func_id].add(module.module_name)
    return refs


def _collect_cross_module_callers(
    *,
    calls: list[CallSite],
    module_by_name: dict[str, ModuleContext],
) -> dict[str, set[str]]:
    refs: dict[str, set[str]] = defaultdict(set)
    path_to_module = {module.file.resolve(): module.module_name for module in module_by_name.values()}
    for call in calls:
        caller_module = path_to_module.get(call.file.resolve())
        callee_module = call.callee_qualified_name.rsplit(".", 1)[0] if "." in call.callee_qualified_name else ""
        if caller_module and caller_module != callee_module:
            refs[call.callee_func_id].add(caller_module)
    return refs


def _collect_dynamic_references(
    *,
    modules: list[ModuleContext],
    functions: list[FunctionInfo],
) -> dict[str, set[str]]:
    by_simple_name: dict[str, list[FunctionInfo]] = defaultdict(list)
    by_entry_string: dict[str, FunctionInfo] = {}
    for fn in functions:
        by_simple_name[fn.simple_name].append(fn)
        by_entry_string[f"{fn.module_name}:{fn.simple_name}"] = fn

    refs: dict[str, set[str]] = defaultdict(set)
    for module in modules:
        for node in ast.walk(module.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    for fn in by_simple_name.get(node.args[1].value, []):
                        refs[fn.func_id].add(f"dynamic getattr('{node.args[1].value}') in {module.module_name}:{node.lineno}")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in by_entry_string:
                    refs[by_entry_string[node.value].func_id].add(f"string entrypoint reference '{node.value}' in {module.module_name}:{getattr(node, 'lineno', 0)}")
    return refs



def _collect_entrypoint_targets(
    *,
    roots: list[Path],
    functions: list[FunctionInfo],
) -> dict[str, set[str]]:
    by_entry = {f"{fn.module_name}:{fn.simple_name}": fn for fn in functions if fn.class_name is None}
    refs: dict[str, set[str]] = defaultdict(set)
    for root in roots:
        pyproject = root / "pyproject.toml"
        if not pyproject.exists():
            continue
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except Exception:
            continue
        project = data.get("project", {})
        scripts = project.get("scripts", {})
        for name, target in scripts.items():
            if target in by_entry:
                refs[by_entry[target].func_id].add("console_scripts")
        entry_points = project.get("entry-points", {})
        if isinstance(entry_points, dict):
            for group, mapping in entry_points.items():
                if not isinstance(mapping, dict):
                    continue
                for _, target in mapping.items():
                    if target in by_entry:
                        refs[by_entry[target].func_id].add(str(group))
    return refs


def _module_looks_like_test(module: ModuleContext | None) -> bool:
    if module is None:
        return False
    return is_test_file(module.file)


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out
