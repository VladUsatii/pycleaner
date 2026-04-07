from __future__ import annotations

import ast
import copy
from collections import defaultdict
from dataclasses import dataclass, field

from .models import CallSite, ClassInfo, FunctionInfo, FunctionSummary, ImportBinding, ValueBinding
from .symbols import ModuleContext
from .util import safe_unparse


@dataclass(slots=True)
class DefinitionIndex:
    modules_by_name: dict[str, ModuleContext]
    functions_by_id: dict[str, FunctionInfo]
    classes_by_id: dict[str, ClassInfo]
    top_level_functions: dict[tuple[str, str], FunctionInfo]
    methods: dict[tuple[str, str, str], FunctionInfo]
    classes: dict[tuple[str, str], ClassInfo]
    exports: dict[tuple[str, str], ValueBinding]
    function_nodes: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    function_summaries: dict[str, FunctionSummary]

    def resolve_import(self, binding: ImportBinding) -> ValueBinding | None:
        if binding.binding_kind == "module":
            return ValueBinding(kind="module", module_name=binding.canonical_module, provenance=[f"import module {binding.local_name} -> {binding.canonical_module}"])
        canonical_name = binding.canonical_name
        if not canonical_name:
            return None
        export = self.exports.get((binding.canonical_module, canonical_name))
        if export is not None:
            return copy.deepcopy(export)
        direct_function = self.top_level_functions.get((binding.canonical_module, canonical_name))
        if direct_function is not None:
            return ValueBinding(
                kind="function",
                module_name=direct_function.module_name,
                func_id=direct_function.func_id,
                provenance=[f"import {binding.local_name} -> {direct_function.qualified_name}"],
            )
        direct_class = self.classes.get((binding.canonical_module, canonical_name))
        if direct_class is not None:
            return ValueBinding(
                kind="class",
                module_name=direct_class.module_name,
                class_id=direct_class.class_id,
                class_name=direct_class.simple_name,
                provenance=[f"import class {binding.local_name} -> {direct_class.qualified_name}"],
            )
        nested_module_name = ".".join(part for part in [binding.canonical_module, canonical_name] if part)
        if nested_module_name in self.modules_by_name:
            return ValueBinding(kind="module", module_name=nested_module_name, provenance=[f"import module-like symbol {binding.local_name} -> {nested_module_name}"])
        return None


def build_definition_index(modules: list[ModuleContext]) -> DefinitionIndex:
    modules_by_name = {module.module_name: module for module in modules}
    functions_by_id: dict[str, FunctionInfo] = {}
    classes_by_id: dict[str, ClassInfo] = {}
    top_level_functions: dict[tuple[str, str], FunctionInfo] = {}
    methods: dict[tuple[str, str, str], FunctionInfo] = {}
    classes: dict[tuple[str, str], ClassInfo] = {}
    function_nodes: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}

    for module in modules:
        for cls in module.classes:
            classes_by_id[cls.class_id] = cls
            classes[(cls.module_name, cls.simple_name)] = cls
        for fn in module.functions:
            functions_by_id[fn.func_id] = fn
            if fn.class_name and fn.parent_function is None:
                methods[(fn.module_name, fn.class_name, fn.simple_name)] = fn
            elif fn.class_name is None and fn.parent_function is None:
                top_level_functions[(fn.module_name, fn.simple_name)] = fn
        function_nodes.update(_function_nodes_for_module(module))

    exports: dict[tuple[str, str], ValueBinding] = {}
    for module in modules:
        for fn in module.functions:
            if fn.class_name is None and fn.parent_function is None:
                exports[(module.module_name, fn.simple_name)] = ValueBinding(
                    kind="function",
                    module_name=fn.module_name,
                    func_id=fn.func_id,
                    provenance=[f"top-level function {fn.qualified_name}"],
                )
        for cls in module.classes:
            exports[(module.module_name, cls.simple_name)] = ValueBinding(
                kind="class",
                module_name=cls.module_name,
                class_id=cls.class_id,
                class_name=cls.simple_name,
                provenance=[f"class {cls.qualified_name}"],
            )

    index = DefinitionIndex(
        modules_by_name=modules_by_name,
        functions_by_id=functions_by_id,
        classes_by_id=classes_by_id,
        top_level_functions=top_level_functions,
        methods=methods,
        classes=classes,
        exports=exports,
        function_nodes=function_nodes,
        function_summaries={},
    )

    _populate_reexports(index, modules)
    index.function_summaries = infer_function_summaries(index)
    return index


def _function_nodes_for_module(module: ModuleContext) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    nodes: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in ast.walk(module.tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        source = ast.get_source_segment(module.source, node) or ""
        for fn in module.functions:
            if fn.line == node.lineno and fn.simple_name == node.name and fn.source == source:
                nodes[fn.func_id] = node
                break
    return nodes


def _populate_reexports(index: DefinitionIndex, modules: list[ModuleContext]) -> None:
    for module in modules:
        exported_names = set(module.init_exports)
        if module.file.name == "__init__.py" and not exported_names:
            exported_names.update(
                name for name, binding in module.imports.items() if not name.startswith("_") and binding.imported_name is not None
            )
            exported_names.update(fn.simple_name for fn in module.functions if fn.class_name is None and fn.parent_function is None and fn.is_public)
            exported_names.update(cls.simple_name for cls in module.classes if not cls.simple_name.startswith("_"))
        for name in exported_names:
            if name in module.imports:
                resolved = index.resolve_import(module.imports[name])
                if resolved is not None:
                    resolved.provenance.append(f"re-exported via {module.module_name}")
                    index.exports[(module.module_name, name)] = resolved
                    continue
            fn = index.top_level_functions.get((module.module_name, name))
            if fn is not None:
                index.exports[(module.module_name, name)] = ValueBinding(
                    kind="function",
                    module_name=fn.module_name,
                    func_id=fn.func_id,
                    provenance=[f"exported from {module.module_name}"],
                )
                continue
            cls = index.classes.get((module.module_name, name))
            if cls is not None:
                index.exports[(module.module_name, name)] = ValueBinding(
                    kind="class",
                    module_name=cls.module_name,
                    class_id=cls.class_id,
                    class_name=cls.simple_name,
                    provenance=[f"exported class from {module.module_name}"],
                )


@dataclass(slots=True)
class Scope:
    bindings: dict[str, ValueBinding] = field(default_factory=dict)

    def clone(self) -> "Scope":
        return Scope(bindings={name: copy.deepcopy(binding) for name, binding in self.bindings.items()})


def merge_scopes(left: Scope, right: Scope) -> Scope:
    merged: dict[str, ValueBinding] = {}
    for name in set(left.bindings) & set(right.bindings):
        left_binding = left.bindings[name]
        right_binding = right.bindings[name]
        if left_binding.to_dict() == right_binding.to_dict():
            merged[name] = left_binding
    return Scope(bindings=merged)


class CallResolver(ast.NodeVisitor):
    def __init__(self, module: ModuleContext, index: DefinitionIndex) -> None:
        self.module = module
        self.index = index
        self.calls: list[CallSite] = []
        self.scope_stack: list[Scope] = [self._initial_module_scope()]
        self.current_function_stack: list[FunctionInfo] = []
        self.current_class_stack: list[str] = []

    @property
    def scope(self) -> Scope:
        return self.scope_stack[-1]

    def _initial_module_scope(self) -> Scope:
        bindings: dict[str, ValueBinding] = {}
        for local_name, binding in self.module.imports.items():
            resolved = self.index.resolve_import(binding)
            if resolved is not None:
                bindings[local_name] = resolved
        for fn in self.module.functions:
            if fn.class_name is None and fn.parent_function is None:
                bindings[fn.simple_name] = ValueBinding(kind="function", module_name=fn.module_name, func_id=fn.func_id, provenance=[f"local definition {fn.qualified_name}"])
        for cls in self.module.classes:
            bindings[cls.simple_name] = ValueBinding(kind="class", module_name=cls.module_name, class_id=cls.class_id, class_name=cls.simple_name, provenance=[f"local class {cls.qualified_name}"])
        return Scope(bindings=bindings)

    def resolve(self) -> list[CallSite]:
        self.visit(self.module.tree)
        self.calls.sort(key=lambda call: (str(call.file), call.line, call.callee_qualified_name))
        return self.calls

    def visit_Module(self, node: ast.Module) -> None:
        for stmt in node.body:
            self.visit(stmt)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.current_class_stack.append(node.name)
        class_binding = self.scope.bindings.get(node.name)
        child_scope = self.scope.clone()
        if class_binding is None:
            local_class = self.index.classes.get((self.module.module_name, node.name))
            if local_class is not None:
                child_scope.bindings[node.name] = ValueBinding(kind="class", module_name=local_class.module_name, class_id=local_class.class_id, class_name=local_class.simple_name, provenance=[f"class scope {local_class.qualified_name}"])
        self.scope_stack.append(child_scope)
        for stmt in node.body:
            self.visit(stmt)
        self.scope_stack.pop()
        self.current_class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function_like(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function_like(node)

    def _visit_function_like(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        fn = self._lookup_current_definition(node.name, node.lineno)
        if fn is None:
            for stmt in node.body:
                self.visit(stmt)
            return

        self.current_function_stack.append(fn)
        parent_scope = self.scope.clone()
        child_scope = Scope(bindings={name: copy.deepcopy(binding) for name, binding in parent_scope.bindings.items()})

        if fn.class_name:
            if fn.is_classmethod:
                child_scope.bindings[fn.args[0] if fn.args else "cls"] = ValueBinding(
                    kind="class",
                    module_name=fn.module_name,
                    class_id=".".join([fn.module_name, fn.class_name]),
                    class_name=fn.class_name,
                    provenance=["classmethod receiver"],
                )
            elif not fn.is_staticmethod and fn.args:
                child_scope.bindings[fn.args[0]] = ValueBinding(
                    kind="instance",
                    module_name=fn.module_name,
                    class_id=".".join([fn.module_name, fn.class_name]),
                    class_name=fn.class_name,
                    provenance=["method receiver"],
                )
        for arg in node.args.args + node.args.posonlyargs + node.args.kwonlyargs:
            child_scope.bindings.setdefault(arg.arg, ValueBinding(kind="unknown", confidence="medium", provenance=["parameter"]))
        if node.args.vararg:
            child_scope.bindings.setdefault(node.args.vararg.arg, ValueBinding(kind="unknown", confidence="medium", provenance=["*args parameter"]))
        if node.args.kwarg:
            child_scope.bindings.setdefault(node.args.kwarg.arg, ValueBinding(kind="unknown", confidence="medium", provenance=["**kwargs parameter"]))

        self.scope_stack.append(child_scope)
        for stmt in node.body:
            self.visit(stmt)
        self.scope_stack.pop()
        self.current_function_stack.pop()

        if self.current_function_stack:
            nested_binding = ValueBinding(kind="function", module_name=fn.module_name, func_id=fn.func_id, provenance=[f"nested definition {fn.qualified_name}"])
            self.scope.bindings[node.name] = nested_binding

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        binding = self._infer_binding(node.value)
        for target in node.targets:
            self._bind_target(target, binding)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
            binding = self._infer_binding(node.value)
        else:
            binding = None
        self._bind_target(node.target, binding)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.value)
        self._bind_target(node.target, None)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        before = self.scope.clone()
        self.scope_stack[-1] = before.clone()
        for stmt in node.body:
            self.visit(stmt)
        body_scope = self.scope.clone()
        self.scope_stack[-1] = before.clone()
        for stmt in node.orelse:
            self.visit(stmt)
        else_scope = self.scope.clone()
        self.scope_stack[-1] = merge_scopes(body_scope, else_scope)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self._bind_target(node.target, None)
        before = self.scope.clone()
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)
        self.scope_stack[-1] = merge_scopes(before, self.scope)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit_For(node)  # type: ignore[arg-type]

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        before = self.scope.clone()
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)
        self.scope_stack[-1] = merge_scopes(before, self.scope)

    def visit_Try(self, node: ast.Try) -> None:
        before = self.scope.clone()
        for stmt in node.body:
            self.visit(stmt)
        body_scope = self.scope.clone()
        handler_scopes: list[Scope] = []
        for handler in node.handlers:
            self.scope_stack[-1] = before.clone()
            for stmt in handler.body:
                self.visit(stmt)
            handler_scopes.append(self.scope.clone())
        self.scope_stack[-1] = body_scope
        for stmt in node.orelse:
            self.visit(stmt)
        merged = self.scope.clone()
        for handler_scope in handler_scopes:
            merged = merge_scopes(merged, handler_scope)
        self.scope_stack[-1] = merged
        for stmt in node.finalbody:
            self.visit(stmt)

    def visit_Match(self, node: ast.Match) -> None:
        self.visit(node.subject)
        before = self.scope.clone()
        case_scopes: list[Scope] = []
        for case in node.cases:
            self.scope_stack[-1] = before.clone()
            if case.guard is not None:
                self.visit(case.guard)
            for stmt in case.body:
                self.visit(stmt)
            case_scopes.append(self.scope.clone())
        merged = before
        for scope in case_scopes:
            merged = merge_scopes(merged, scope)
        self.scope_stack[-1] = merged

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self._bind_target(item.optional_vars, None)
        for stmt in node.body:
            self.visit(stmt)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.visit_With(node)  # type: ignore[arg-type]

    def visit_Call(self, node: ast.Call) -> None:
        for child in ast.iter_child_nodes(node):
            if child is not node.func:
                self.visit(child)
        resolved = self._resolve_callable(node.func)
        if resolved is not None:
            caller = self.current_function_stack[-1] if self.current_function_stack else None
            src_text = ast.get_source_segment(self.module.source, node) or (safe_unparse(node) or "<call>")
            self.calls.append(
                CallSite(
                    caller_func_id=caller.func_id if caller else None,
                    callee_func_id=resolved.func_id,
                    caller_qualified_name=caller.qualified_name if caller else None,
                    callee_qualified_name=resolved.qualified_name,
                    file=self.module.file,
                    line=node.lineno,
                    end_line=getattr(node, "end_lineno", None),
                    col=getattr(node, "col_offset", None),
                    end_col=getattr(node, "end_col_offset", None),
                    src_text=src_text,
                    confidence="high",
                    resolution="module-linked-static",
                    provenance=resolved.provenance,
                )
            )
        self.visit(node.func)

    def _lookup_current_definition(self, name: str, lineno: int) -> FunctionInfo | None:
        candidates = [
            fn
            for fn in self.module.functions
            if fn.simple_name == name and fn.line == lineno
        ]
        if len(candidates) == 1:
            return candidates[0]
        return None

    def _bind_target(self, target: ast.AST, binding: ValueBinding | None) -> None:
        if isinstance(target, ast.Name):
            if binding is None:
                self.scope.bindings.pop(target.id, None)
            else:
                self.scope.bindings[target.id] = copy.deepcopy(binding)
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._bind_target(elt, None)

    def _infer_binding(self, expr: ast.AST) -> ValueBinding | None:
        if isinstance(expr, ast.Name):
            return copy.deepcopy(self.scope.bindings.get(expr.id))
        if isinstance(expr, ast.Attribute):
            return self._resolve_value(expr)
        if isinstance(expr, ast.Call):
            callee = self._resolve_value(expr.func)
            if callee is None:
                return None
            if callee.kind == "class":
                return ValueBinding(
                    kind="instance",
                    module_name=callee.module_name,
                    class_id=callee.class_id,
                    class_name=callee.class_name,
                    provenance=callee.provenance + ["constructor call"],
                )
            if callee.kind == "function" and callee.func_id:
                summary = self.index.function_summaries.get(callee.func_id)
                if summary and len(summary.returns_instance_of) == 1:
                    class_id = summary.returns_instance_of[0]
                    class_info = self.index.classes_by_id.get(class_id)
                    return ValueBinding(
                        kind="instance",
                        module_name=class_info.module_name if class_info else callee.module_name,
                        class_id=class_id,
                        class_name=class_info.simple_name if class_info else None,
                        provenance=callee.provenance + ["factory-return summary"],
                    )
                if summary and len(summary.returns_class_of) == 1:
                    class_id = summary.returns_class_of[0]
                    class_info = self.index.classes_by_id.get(class_id)
                    return ValueBinding(
                        kind="class",
                        module_name=class_info.module_name if class_info else callee.module_name,
                        class_id=class_id,
                        class_name=class_info.simple_name if class_info else None,
                        provenance=callee.provenance + ["class-return summary"],
                    )
            return None
        return None

    def _resolve_callable(self, expr: ast.AST) -> ResolvedCall | None:
        binding = self._resolve_value(expr)
        if binding is None:
            return None
        if binding.kind == "function" and binding.func_id:
            fn = self.index.functions_by_id.get(binding.func_id)
            if fn is not None:
                return ResolvedCall(func_id=fn.func_id, qualified_name=fn.qualified_name, provenance=binding.provenance)
        if binding.kind == "method" and binding.class_name and binding.method_name and binding.module_name:
            fn = self.index.methods.get((binding.module_name, binding.class_name, binding.method_name))
            if fn is not None:
                return ResolvedCall(func_id=fn.func_id, qualified_name=fn.qualified_name, provenance=binding.provenance)
        if binding.kind == "class" and binding.class_name and binding.module_name:
            init = self.index.methods.get((binding.module_name, binding.class_name, "__init__"))
            if init is not None:
                return ResolvedCall(func_id=init.func_id, qualified_name=init.qualified_name, provenance=binding.provenance + ["constructor->__init__"])
        return None

    def _resolve_value(self, expr: ast.AST) -> ValueBinding | None:
        if isinstance(expr, ast.Name):
            return copy.deepcopy(self.scope.bindings.get(expr.id))
        if isinstance(expr, ast.Call):
            return self._infer_binding(expr)
        if isinstance(expr, ast.Attribute):
            root = self._resolve_value(expr.value)
            if root is None:
                return None
            return self._resolve_attribute_from_binding(root, expr.attr)
        return None

    def _resolve_attribute_from_binding(self, binding: ValueBinding, attr: str) -> ValueBinding | None:
        if binding.kind == "module" and binding.module_name:
            submodule_name = f"{binding.module_name}.{attr}"
            if submodule_name in self.index.modules_by_name:
                return ValueBinding(kind="module", module_name=submodule_name, provenance=binding.provenance + [f"module attr {attr}"])
            export = self.index.exports.get((binding.module_name, attr))
            if export is not None:
                result = copy.deepcopy(export)
                result.provenance = binding.provenance + [f"module export {binding.module_name}.{attr}"] + result.provenance
                return result
            fn = self.index.top_level_functions.get((binding.module_name, attr))
            if fn is not None:
                return ValueBinding(kind="function", module_name=fn.module_name, func_id=fn.func_id, provenance=binding.provenance + [f"module function {fn.qualified_name}"])
            cls = self.index.classes.get((binding.module_name, attr))
            if cls is not None:
                return ValueBinding(kind="class", module_name=cls.module_name, class_id=cls.class_id, class_name=cls.simple_name, provenance=binding.provenance + [f"module class {cls.qualified_name}"])
            return None
        if binding.kind == "class" and binding.module_name and binding.class_name:
            method = self.index.methods.get((binding.module_name, binding.class_name, attr))
            if method is not None:
                return ValueBinding(kind="method", module_name=method.module_name, class_name=binding.class_name, method_name=attr, provenance=binding.provenance + [f"class method {method.qualified_name}"])
            return None
        if binding.kind == "instance" and binding.module_name and binding.class_name:
            method = self.index.methods.get((binding.module_name, binding.class_name, attr))
            if method is not None:
                return ValueBinding(kind="method", module_name=method.module_name, class_name=binding.class_name, method_name=attr, provenance=binding.provenance + [f"receiver method {method.qualified_name}"])
            return None
        return None

    @staticmethod
    def _attribute_chain(node: ast.Attribute) -> list[str] | None:
        parts: list[str] = []
        current: ast.AST = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
            return list(reversed(parts))
        return None


@dataclass(slots=True)
class ResolvedCall:
    func_id: str
    qualified_name: str
    provenance: list[str]


def infer_function_summaries(index: DefinitionIndex) -> dict[str, FunctionSummary]:
    summaries: dict[str, FunctionSummary] = {func_id: FunctionSummary(func_id=func_id) for func_id in index.functions_by_id}
    changed = True
    iterations = 0
    while changed and iterations < 4:
        iterations += 1
        changed = False
        for func_id, fn in index.functions_by_id.items():
            node = index.function_nodes.get(func_id)
            if node is None:
                continue
            returned_instances: set[str] = set()
            returned_classes: set[str] = set()
            for ret in [n for n in ast.walk(node) if isinstance(n, ast.Return) and n.value is not None]:
                binding = _resolve_return_binding(index, fn, ret.value, summaries)
                if binding is None:
                    continue
                if binding.kind == "instance" and binding.class_id:
                    returned_instances.add(binding.class_id)
                if binding.kind == "class" and binding.class_id:
                    returned_classes.add(binding.class_id)
            prev = summaries[func_id]
            if sorted(prev.returns_instance_of) != sorted(returned_instances) or sorted(prev.returns_class_of) != sorted(returned_classes):
                summaries[func_id] = FunctionSummary(func_id=func_id, returns_instance_of=sorted(returned_instances), returns_class_of=sorted(returned_classes))
                changed = True
    return summaries


def _resolve_return_binding(index: DefinitionIndex, fn: FunctionInfo, expr: ast.AST, summaries: dict[str, FunctionSummary]) -> ValueBinding | None:
    module = index.modules_by_name.get(fn.module_name)
    if module is None:
        return None
    scope: dict[str, ValueBinding] = {}
    for name, binding in module.imports.items():
        resolved = index.resolve_import(binding)
        if resolved is not None:
            scope[name] = resolved
    for cls in module.classes:
        scope.setdefault(cls.simple_name, ValueBinding(kind="class", module_name=cls.module_name, class_id=cls.class_id, class_name=cls.simple_name, provenance=[f"summary local class {cls.qualified_name}"]))
    for local_fn in module.functions:
        if local_fn.class_name is None and local_fn.parent_function is None:
            scope.setdefault(local_fn.simple_name, ValueBinding(kind="function", module_name=local_fn.module_name, func_id=local_fn.func_id, provenance=[f"summary local function {local_fn.qualified_name}"]))
    if fn.class_name:
        scope[fn.args[0] if fn.args else "self"] = ValueBinding(kind="instance", module_name=fn.module_name, class_id=f"{fn.module_name}.{fn.class_name}", class_name=fn.class_name, provenance=["summary self"])
        scope["cls"] = ValueBinding(kind="class", module_name=fn.module_name, class_id=f"{fn.module_name}.{fn.class_name}", class_name=fn.class_name, provenance=["summary cls"])
    if isinstance(expr, ast.Name):
        return scope.get(expr.id)
    if isinstance(expr, ast.Call):
        callee = _resolve_expr_value(index, scope, expr.func, summaries)
        if callee is None:
            return None
        if callee.kind == "class":
            return ValueBinding(kind="instance", module_name=callee.module_name, class_id=callee.class_id, class_name=callee.class_name, provenance=callee.provenance + ["summary constructor"])
        if callee.kind == "function" and callee.func_id:
            summary = summaries.get(callee.func_id)
            if summary and len(summary.returns_instance_of) == 1:
                class_id = summary.returns_instance_of[0]
                class_info = index.classes_by_id.get(class_id)
                return ValueBinding(kind="instance", module_name=class_info.module_name if class_info else callee.module_name, class_id=class_id, class_name=class_info.simple_name if class_info else None, provenance=callee.provenance + ["summary factory"])
            if summary and len(summary.returns_class_of) == 1:
                class_id = summary.returns_class_of[0]
                class_info = index.classes_by_id.get(class_id)
                return ValueBinding(kind="class", module_name=class_info.module_name if class_info else callee.module_name, class_id=class_id, class_name=class_info.simple_name if class_info else None, provenance=callee.provenance + ["summary class-factory"])
    return _resolve_expr_value(index, scope, expr, summaries)


def _resolve_expr_value(index: DefinitionIndex, scope: dict[str, ValueBinding], expr: ast.AST, summaries: dict[str, FunctionSummary]) -> ValueBinding | None:
    if isinstance(expr, ast.Name):
        return copy.deepcopy(scope.get(expr.id))
    if isinstance(expr, ast.Call):
        callee = _resolve_expr_value(index, scope, expr.func, summaries)
        if callee is None:
            return None
        if callee.kind == "class":
            return ValueBinding(kind="instance", module_name=callee.module_name, class_id=callee.class_id, class_name=callee.class_name, provenance=callee.provenance + ["summary constructor"])
        if callee.kind == "function" and callee.func_id:
            summary = summaries.get(callee.func_id)
            if summary and len(summary.returns_instance_of) == 1:
                class_id = summary.returns_instance_of[0]
                class_info = index.classes_by_id.get(class_id)
                return ValueBinding(kind="instance", module_name=class_info.module_name if class_info else callee.module_name, class_id=class_id, class_name=class_info.simple_name if class_info else None, provenance=callee.provenance + ["summary factory"])
            if summary and len(summary.returns_class_of) == 1:
                class_id = summary.returns_class_of[0]
                class_info = index.classes_by_id.get(class_id)
                return ValueBinding(kind="class", module_name=class_info.module_name if class_info else callee.module_name, class_id=class_id, class_name=class_info.simple_name if class_info else None, provenance=callee.provenance + ["summary class-factory"])
        return None
    if isinstance(expr, ast.Attribute):
        root = _resolve_expr_value(index, scope, expr.value, summaries)
        if root is None:
            return None
        attr = expr.attr
        if root.kind == "module" and root.module_name:
            submodule_name = f"{root.module_name}.{attr}"
            if submodule_name in index.modules_by_name:
                return ValueBinding(kind="module", module_name=submodule_name, provenance=root.provenance + [f"summary module {attr}"])
            export = index.exports.get((root.module_name, attr))
            if export is None:
                return None
            current = copy.deepcopy(export)
            current.provenance = root.provenance + [f"summary export {root.module_name}.{attr}"] + current.provenance
            return current
        if root.kind == "class" and root.module_name and root.class_name:
            method = index.methods.get((root.module_name, root.class_name, attr))
            if method is None:
                return None
            return ValueBinding(kind="method", module_name=method.module_name, class_name=root.class_name, method_name=attr, provenance=root.provenance + [f"summary class method {attr}"])
        if root.kind == "instance" and root.module_name and root.class_name:
            method = index.methods.get((root.module_name, root.class_name, attr))
            if method is None:
                return None
            return ValueBinding(kind="method", module_name=method.module_name, class_name=root.class_name, method_name=attr, provenance=root.provenance + [f"summary receiver method {attr}"])
        return None
    return None


def resolve_calls(modules: list[ModuleContext]) -> list[CallSite]:
    index = build_definition_index(modules)
    all_calls: list[CallSite] = []
    for module in modules:
        resolver = CallResolver(module=module, index=index)
        all_calls.extend(resolver.resolve())
    all_calls.sort(key=lambda call: (str(call.file), call.line, call.callee_qualified_name))
    return all_calls
