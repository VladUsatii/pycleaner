

import ast
from dataclasses import dataclass, field
from pathlib import Path

from .models import ClassInfo, FunctionInfo, ImportBinding
from .util import (
    has_frameworkish_decorator,
    is_dataclass_decorator,
    module_name_from_file,
    package_name_of,
    read_text,
    safe_unparse,
)

@dataclass(slots=True)
class ModuleContext:
    file: Path
    module_name: str
    package_name: str
    source: str
    tree: ast.AST
    functions: list[FunctionInfo] = field(default_factory=list)
    classes: list[ClassInfo] = field(default_factory=list)
    imports: dict[str, ImportBinding] = field(default_factory=dict)
    init_exports: set[str] = field(default_factory=set)

class SymbolCollector(ast.NodeVisitor):
    def __init__(self, file: Path, roots: list[Path]) -> None:
        self.file = file
        self.roots = roots
        self.source = read_text(file)
        self.tree = ast.parse(self.source, filename=str(file))
        self.module_name = module_name_from_file(file, roots)
        self.package_name = package_name_of(self.module_name)
        self.context = ModuleContext(
            file=file,
            module_name=self.module_name,
            package_name=self.package_name,
            source=self.source,
            tree=self.tree,
        )
        self.class_stack: list[str] = []
        self.function_stack: list[str] = []
        self._export_names: set[str] = set()

    def collect(self) -> ModuleContext:
        self.visit(self.tree)
        if self.file.name == "__init__.py":
            self.context.init_exports = set(self._export_names)
            for fn in self.context.functions:
                if fn.simple_name in self._export_names:
                    fn.is_exported_from_init = True
        return self.context

    def visit_Assign(self, node: ast.Assign) -> None:
        if self.file.name == "__init__.py":
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    exported = self._read_export_names(node.value)
                    self._export_names.update(exported)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if self.file.name == "__init__.py" and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            exported = self._read_export_names(node.value) if node.value is not None else set()
            self._export_names.update(exported)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            local = alias.asname or alias.name.split(".")[-1]
            self.context.imports[local] = ImportBinding(
                local_name=local,
                source_module=alias.name,
                imported_name=None,
                export_source_module=alias.name,
                export_name=None,
                binding_kind="module",
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = _normalize_import_from(self.module_name, node.module, node.level, is_package_init=self.file.name == "__init__.py")
        for alias in node.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name
            self.context.imports[local] = ImportBinding(
                local_name=local,
                source_module=base,
                imported_name=alias.name,
                export_source_module=None,
                export_name=None,
                binding_kind="symbol",
                is_reexport=self.file.name == "__init__.py",
            )
            if self.file.name == "__init__.py" and alias.asname is None:
                self._export_names.add(alias.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        scope_parts: list[str] = []
        if self.module_name:
            scope_parts.append(self.module_name)
        scope_parts.extend(self.class_stack)
        scope_parts.extend(self.function_stack)
        scope_parts.append(node.name)
        qualified_name = ".".join(scope_parts)
        decorators = [safe_unparse(d) or "<decorator>" for d in node.decorator_list]
        bases = [safe_unparse(base) or "<base>" for base in node.bases]
        self.context.classes.append(
            ClassInfo(
                class_id=qualified_name,
                qualified_name=qualified_name,
                simple_name=node.name,
                module_name=self.module_name,
                file=self.file,
                line=node.lineno,
                end_line=getattr(node, "end_lineno", None),
                decorators=decorators,
                bases=bases,
                is_dataclass=any(is_dataclass_decorator(d) for d in decorators),
            )
        )
        self.class_stack.append(node.name)
        self.generic_visit(node)
        self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_function(node, is_async=True)

    def _record_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, is_async: bool) -> None:
        scope_parts: list[str] = []
        if self.module_name:
            scope_parts.append(self.module_name)
        scope_parts.extend(self.class_stack)
        scope_parts.extend(self.function_stack)
        scope_parts.append(node.name)
        qualified_name = ".".join(scope_parts)
        decorators = [safe_unparse(d) or "<decorator>" for d in node.decorator_list]
        arg_names = [arg.arg for arg in node.args.args]
        posonlyargs = [arg.arg for arg in node.args.posonlyargs]
        kwonlyargs = [arg.arg for arg in node.args.kwonlyargs]
        kind = "async_function" if is_async else "function"
        if self.class_stack:
            kind = "method"
        elif self.function_stack:
            kind = "nested_function"
        source_segment = ast.get_source_segment(self.source, node) or ""
        function = FunctionInfo(
            func_id=qualified_name,
            qualified_name=qualified_name,
            simple_name=node.name,
            module_name=self.module_name,
            file=self.file,
            line=node.lineno,
            end_line=getattr(node, "end_lineno", None),
            col=getattr(node, "col_offset", None),
            kind=kind,  # type: ignore[arg-type]
            class_name=self.class_stack[-1] if self.class_stack else None,
            parent_function=self.function_stack[-1] if self.function_stack else None,
            decorators=decorators,
            args=arg_names,
            posonlyargs=posonlyargs,
            kwonlyargs=kwonlyargs,
            vararg=node.args.vararg.arg if node.args.vararg else None,
            kwarg=node.args.kwarg.arg if node.args.kwarg else None,
            defaults=[safe_unparse(d) for d in node.args.defaults],
            kw_defaults=[safe_unparse(d) for d in node.args.kw_defaults],
            returns=safe_unparse(node.returns),
            is_public=not node.name.startswith("_"),
            is_dunder=node.name.startswith('__') and node.name.endswith('__'),
            is_entrypoint_like=node.name == "main" or has_frameworkish_decorator(decorators),
            is_classmethod=any((safe_unparse(d) or "") in {"classmethod", "abc.classmethod"} for d in node.decorator_list),
            is_staticmethod=any((safe_unparse(d) or "") == "staticmethod" for d in node.decorator_list),
            is_property=any("property" in (safe_unparse(d) or "") for d in node.decorator_list),
            source=source_segment,
        )
        self.context.functions.append(function)
        self.function_stack.append(node.name)
        self.generic_visit(node)
        self.function_stack.pop()

    @staticmethod
    def _read_export_names(node: ast.AST | None) -> set[str]:
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            names: set[str] = set()
            for elt in node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    names.add(elt.value)
            return names
        return set()

def _normalize_import_from(current_module: str, module: str | None, level: int, *, is_package_init: bool = False) -> str:
    raw = "." * level + (module or "")
    if not raw.startswith("."):
        return raw
    dot_count = len(raw) - len(raw.lstrip("."))
    suffix = raw[dot_count:]
    parts = current_module.split(".") if current_module else []
    package_parts = parts if is_package_init else (parts[:-1] if parts else [])
    keep = max(0, len(package_parts) - (dot_count - 1))
    prefix_parts = package_parts[:keep]
    if suffix:
        prefix_parts.extend(suffix.split("."))
    return ".".join([p for p in prefix_parts if p])

def collect_modules(files: list[Path], roots: list[Path]) -> list[ModuleContext]:
    modules: list[ModuleContext] = []
    for file in files:
        collector = SymbolCollector(file=file, roots=roots)
        modules.append(collector.collect())
    modules.sort(key=lambda module: str(module.file))
    return modules

def likely_unused_candidate(fn: FunctionInfo, module_is_init: bool = False) -> tuple[bool, str]:
    if fn.is_dunder:
        return False, "dunder methods are skipped"
    if fn.is_exported_from_init:
        return False, "exported from package __init__.py"
    if has_frameworkish_decorator(fn.decorators):
        return False, "decorator suggests framework registration or external use"
    if fn.is_property:
        return False, "property-style methods are part of class surface"
    if fn.is_entrypoint_like and fn.module_name.endswith("__main__"):
        return False, "entrypoint-like main in __main__ module"
    if module_is_init and fn.is_public:
        return False, "public functions in package __init__.py are treated as package surface"
    return True, "candidate passes conservative unused-function filters"
