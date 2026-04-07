
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


Confidence = Literal["high", "medium"]
FunctionKind = Literal["function", "method", "nested_function", "async_function"]
FindingKind = Literal["unused_function", "isolated_function", "called_once", "unreachable_code"]
BindingKind = Literal["module", "symbol", "class", "function", "method", "instance", "unknown"]
PatchSafety = Literal["safe", "review", "unsupported"]
RewriteDecision = Literal["auto_apply", "review", "reject"]
ReviewState = Literal["pending", "approved", "rejected"]
ApiSurfaceKind = Literal[
    "private_local_helper",
    "package_internal",
    "reexported_public_api",
    "framework_entrypoint",
    "plugin_discovery_hook",
    "dynamic_surface",
    "cli_entrypoint",
    "test_imported_surface",
    "unknown",
]
EffectKind = Literal[
    "pure",
    "reads_local_state_only",
    "reads_object_state",
    "writes_local_state",
    "mutates_object_or_global_container",
    "may_raise",
    "performs_io",
    "unknown",
]


@dataclass(slots=True)
class Location:
    file: Path
    line: int
    end_line: int | None = None
    col: int | None = None
    end_col: int | None = None

    def to_dict(self) -> dict:
        return {
            "file": str(self.file),
            "line": self.line,
            "end_line": self.end_line,
            "col": self.col,
            "end_col": self.end_col,
        }


@dataclass(slots=True)
class ClassInfo:
    class_id: str
    qualified_name: str
    simple_name: str
    module_name: str
    file: Path
    line: int
    end_line: int | None
    decorators: list[str] = field(default_factory=list)
    bases: list[str] = field(default_factory=list)
    is_dataclass: bool = False

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "qualified_name": self.qualified_name,
            "simple_name": self.simple_name,
            "module_name": self.module_name,
            "file": str(self.file),
            "line": self.line,
            "end_line": self.end_line,
            "decorators": list(self.decorators),
            "bases": list(self.bases),
            "is_dataclass": self.is_dataclass,
        }


@dataclass(slots=True)
class FunctionInfo:
    func_id: str
    qualified_name: str
    simple_name: str
    module_name: str
    file: Path
    line: int
    end_line: int | None
    col: int | None
    kind: FunctionKind
    class_name: str | None = None
    parent_function: str | None = None
    decorators: list[str] = field(default_factory=list)
    args: list[str] = field(default_factory=list)
    posonlyargs: list[str] = field(default_factory=list)
    kwonlyargs: list[str] = field(default_factory=list)
    vararg: str | None = None
    kwarg: str | None = None
    defaults: list[str | None] = field(default_factory=list)
    kw_defaults: list[str | None] = field(default_factory=list)
    returns: str | None = None
    is_public: bool = False
    is_dunder: bool = False
    is_entrypoint_like: bool = False
    is_exported_from_init: bool = False
    is_classmethod: bool = False
    is_staticmethod: bool = False
    is_property: bool = False
    source: str = ""

    def location(self) -> Location:
        return Location(file=self.file, line=self.line, end_line=self.end_line, col=self.col)

    def to_dict(self) -> dict:
        return {
            "func_id": self.func_id,
            "qualified_name": self.qualified_name,
            "simple_name": self.simple_name,
            "module_name": self.module_name,
            "file": str(self.file),
            "line": self.line,
            "end_line": self.end_line,
            "col": self.col,
            "kind": self.kind,
            "class_name": self.class_name,
            "parent_function": self.parent_function,
            "decorators": list(self.decorators),
            "args": list(self.args),
            "posonlyargs": list(self.posonlyargs),
            "kwonlyargs": list(self.kwonlyargs),
            "vararg": self.vararg,
            "kwarg": self.kwarg,
            "defaults": list(self.defaults),
            "kw_defaults": list(self.kw_defaults),
            "returns": self.returns,
            "is_public": self.is_public,
            "is_dunder": self.is_dunder,
            "is_entrypoint_like": self.is_entrypoint_like,
            "is_exported_from_init": self.is_exported_from_init,
            "is_classmethod": self.is_classmethod,
            "is_staticmethod": self.is_staticmethod,
            "is_property": self.is_property,
        }


@dataclass(slots=True)
class ImportBinding:
    local_name: str
    source_module: str
    imported_name: str | None
    export_source_module: str | None
    export_name: str | None
    binding_kind: BindingKind
    is_reexport: bool = False

    @property
    def canonical_module(self) -> str:
        return self.export_source_module or self.source_module

    @property
    def canonical_name(self) -> str | None:
        return self.export_name or self.imported_name

    def to_dict(self) -> dict:
        return {
            "local_name": self.local_name,
            "source_module": self.source_module,
            "imported_name": self.imported_name,
            "export_source_module": self.export_source_module,
            "export_name": self.export_name,
            "binding_kind": self.binding_kind,
            "is_reexport": self.is_reexport,
        }


@dataclass(slots=True)
class ValueBinding:
    kind: BindingKind
    module_name: str | None = None
    func_id: str | None = None
    class_id: str | None = None
    class_name: str | None = None
    method_name: str | None = None
    confidence: Confidence = "high"
    provenance: list[str] = field(default_factory=list)

    def describe(self) -> str:
        if self.kind == "function":
            return self.func_id or "<function>"
        if self.kind == "class":
            return self.class_id or self.class_name or "<class>"
        if self.kind == "instance":
            return f"instance<{self.class_name or self.class_id or '?'}>"
        if self.kind == "module":
            return self.module_name or "<module>"
        if self.kind == "method":
            return ".".join(part for part in [self.module_name, self.class_name, self.method_name] if part)
        return "<unknown>"

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "module_name": self.module_name,
            "func_id": self.func_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "method_name": self.method_name,
            "confidence": self.confidence,
            "provenance": list(self.provenance),
        }


@dataclass(slots=True)
class FunctionSummary:
    func_id: str
    returns_instance_of: list[str] = field(default_factory=list)
    returns_class_of: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "func_id": self.func_id,
            "returns_instance_of": list(self.returns_instance_of),
            "returns_class_of": list(self.returns_class_of),
        }


@dataclass(slots=True)
class CallSite:
    caller_func_id: str | None
    callee_func_id: str
    caller_qualified_name: str | None
    callee_qualified_name: str
    file: Path
    line: int
    end_line: int | None
    col: int | None
    end_col: int | None
    src_text: str
    confidence: Confidence
    resolution: str
    provenance: list[str] = field(default_factory=list)

    def location(self) -> Location:
        return Location(file=self.file, line=self.line, end_line=self.end_line, col=self.col, end_col=self.end_col)

    def to_dict(self) -> dict:
        return {
            "caller_func_id": self.caller_func_id,
            "callee_func_id": self.callee_func_id,
            "caller_qualified_name": self.caller_qualified_name,
            "callee_qualified_name": self.callee_qualified_name,
            "file": str(self.file),
            "line": self.line,
            "end_line": self.end_line,
            "col": self.col,
            "end_col": self.end_col,
            "src_text": self.src_text,
            "confidence": self.confidence,
            "resolution": self.resolution,
            "provenance": list(self.provenance),
        }


@dataclass(slots=True)
class UnreachableBlock:
    file: Path
    line: int
    end_line: int | None
    reason: str
    snippet: str
    owner_func_id: str | None
    owner_qualified_name: str | None
    confidence: Confidence = "high"
    finding_id: str = ""

    def to_dict(self) -> dict:
        return {
            "finding_id": self.finding_id,
            "file": str(self.file),
            "line": self.line,
            "end_line": self.end_line,
            "reason": self.reason,
            "snippet": self.snippet,
            "owner_func_id": self.owner_func_id,
            "owner_qualified_name": self.owner_qualified_name,
            "confidence": self.confidence,
        }


@dataclass(slots=True)
class ApiSurface:
    func_id: str
    qualified_name: str
    file: Path
    line: int
    classification: ApiSurfaceKind
    reasons: list[str] = field(default_factory=list)
    importer_modules: list[str] = field(default_factory=list)
    dynamic_references: list[str] = field(default_factory=list)
    entrypoint_groups: list[str] = field(default_factory=list)
    removable: bool = False

    def to_dict(self) -> dict:
        return {
            "func_id": self.func_id,
            "qualified_name": self.qualified_name,
            "file": str(self.file),
            "line": self.line,
            "classification": self.classification,
            "reasons": list(self.reasons),
            "importer_modules": list(self.importer_modules),
            "dynamic_references": list(self.dynamic_references),
            "entrypoint_groups": list(self.entrypoint_groups),
            "removable": self.removable,
        }


@dataclass(slots=True)
class EffectSummary:
    func_id: str
    qualified_name: str
    categories: list[EffectKind] = field(default_factory=list)
    pure: bool = False
    reads_local_state_only: bool = False
    reads_object_state: bool = False
    writes_local_state: bool = False
    mutates_object_or_global_container: bool = False
    may_raise: bool = False
    performs_io: bool = False
    unknown: bool = False
    may_escape: bool = False
    callees: list[str] = field(default_factory=list)
    witnesses: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "func_id": self.func_id,
            "qualified_name": self.qualified_name,
            "categories": list(self.categories),
            "pure": self.pure,
            "reads_local_state_only": self.reads_local_state_only,
            "reads_object_state": self.reads_object_state,
            "writes_local_state": self.writes_local_state,
            "mutates_object_or_global_container": self.mutates_object_or_global_container,
            "may_raise": self.may_raise,
            "performs_io": self.performs_io,
            "unknown": self.unknown,
            "may_escape": self.may_escape,
            "callees": list(self.callees),
            "witnesses": list(self.witnesses),
        }


@dataclass(slots=True)
class SSADef:
    name: str
    version: int
    line: int
    kind: str

    def to_dict(self) -> dict:
        return {"name": self.name, "version": self.version, "line": self.line, "kind": self.kind}


@dataclass(slots=True)
class SSAUse:
    name: str
    version: int | None
    line: int
    context: str

    def to_dict(self) -> dict:
        return {"name": self.name, "version": self.version, "line": self.line, "context": self.context}


@dataclass(slots=True)
class PhiJoin:
    name: str
    version: int
    line: int
    incoming_versions: list[int]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "line": self.line,
            "incoming_versions": list(self.incoming_versions),
        }


@dataclass(slots=True)
class FunctionIR:
    func_id: str
    qualified_name: str
    defs: list[SSADef] = field(default_factory=list)
    uses: list[SSAUse] = field(default_factory=list)
    phi_nodes: list[PhiJoin] = field(default_factory=list)
    read_edges: list[dict[str, str | int | None]] = field(default_factory=list)
    write_edges: list[dict[str, str | int | None]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "func_id": self.func_id,
            "qualified_name": self.qualified_name,
            "defs": [item.to_dict() for item in self.defs],
            "uses": [item.to_dict() for item in self.uses],
            "phi_nodes": [item.to_dict() for item in self.phi_nodes],
            "read_edges": list(self.read_edges),
            "write_edges": list(self.write_edges),
        }


@dataclass(slots=True)
class ProofObligation:
    key: str
    description: str
    satisfied: bool
    witnesses: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "description": self.description,
            "satisfied": self.satisfied,
            "witnesses": list(self.witnesses),
        }


@dataclass(slots=True)
class OwnedSpan:
    file: Path
    start_line: int
    start_col: int | None
    end_line: int
    end_col: int | None
    label: str

    def to_dict(self) -> dict:
        return {
            "file": str(self.file),
            "start_line": self.start_line,
            "start_col": self.start_col,
            "end_line": self.end_line,
            "end_col": self.end_col,
            "label": self.label,
        }


@dataclass(slots=True)
class ValidationResult:
    ok: bool
    notes: list[str] = field(default_factory=list)
    new_unresolved_names: list[str] = field(default_factory=list)
    reparsed_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "notes": list(self.notes),
            "new_unresolved_names": list(self.new_unresolved_names),
            "reparsed_files": list(self.reparsed_files),
        }


@dataclass(slots=True)
class FileEdit:
    file: Path
    before: str | None
    after: str | None
    owned_spans: list[OwnedSpan] = field(default_factory=list)
    diff: str | None = None

    @property
    def is_concrete(self) -> bool:
        return self.before is not None and self.after is not None

    def to_dict(self) -> dict:
        return {
            "file": str(self.file),
            "before": self.before,
            "after": self.after,
            "owned_spans": [span.to_dict() for span in self.owned_spans],
            "diff": self.diff,
            "is_concrete": self.is_concrete,
        }


@dataclass(slots=True)
class PatchArtifact:
    file: Path
    safety: PatchSafety
    decision: RewriteDecision
    strategy: str
    before: str | None
    after: str | None
    diff: str | None
    target_func_id: str | None = None
    owned_spans: list[OwnedSpan] = field(default_factory=list)
    file_edits: list[FileEdit] = field(default_factory=list)
    proof_obligations: list[ProofObligation] = field(default_factory=list)
    validation: ValidationResult | None = None
    backend: str | None = None
    patch_id: str = ""
    patch_filename: str = ""
    blocker_class: str | None = None
    blocker_reason: str | None = None
    recommended_action: str | None = None
    review_state: ReviewState = "pending"

    def __post_init__(self) -> None:
        if not self.file_edits and (self.before is not None or self.after is not None or self.owned_spans):
            self.file_edits = [
                FileEdit(
                    file=self.file,
                    before=self.before,
                    after=self.after,
                    owned_spans=list(self.owned_spans),
                    diff=self.diff,
                )
            ]
        if self.file_edits:
            self.file = self.file_edits[0].file
            if len(self.file_edits) == 1:
                primary = self.file_edits[0]
                if self.before is None:
                    self.before = primary.before
                if self.after is None:
                    self.after = primary.after
                if self.diff is None:
                    self.diff = primary.diff
            if not self.owned_spans:
                spans: list[OwnedSpan] = []
                for edit in self.file_edits:
                    spans.extend(edit.owned_spans)
                self.owned_spans = spans

    @property
    def touched_files(self) -> list[Path]:
        if self.file_edits:
            return [edit.file for edit in self.file_edits]
        return [self.file]

    @property
    def edit_count(self) -> int:
        if self.file_edits:
            return len(self.file_edits)
        return 1 if self.before is not None and self.after is not None else 0

    @property
    def is_concrete(self) -> bool:
        return bool(self.file_edits) and all(edit.is_concrete for edit in self.file_edits)

    def to_dict(self) -> dict:
        return {
            "patch_id": self.patch_id,
            "patch_filename": self.patch_filename,
            "file": str(self.file),
            "safety": self.safety,
            "decision": self.decision,
            "strategy": self.strategy,
            "before": self.before,
            "after": self.after,
            "diff": self.diff,
            "target_func_id": self.target_func_id,
            "owned_spans": [span.to_dict() for span in self.owned_spans],
            "file_edits": [edit.to_dict() for edit in self.file_edits],
            "edit_count": self.edit_count,
            "touched_files": [str(file) for file in self.touched_files],
            "is_concrete": self.is_concrete,
            "proof_obligations": [ob.to_dict() for ob in self.proof_obligations],
            "obligations_satisfied": [ob.key for ob in self.proof_obligations if ob.satisfied],
            "validation": self.validation.to_dict() if self.validation else None,
            "backend": self.backend,
            "blocker_class": self.blocker_class,
            "blocker_reason": self.blocker_reason,
            "recommended_action": self.recommended_action,
            "review_state": self.review_state,
        }


@dataclass(slots=True)
class InlineSuggestion:
    callee_func_id: str
    callee_qualified_name: str
    supported: bool
    safety: PatchSafety
    decision: RewriteDecision
    reason: str
    original_function: str
    original_call_text: str | None
    inline_preview: str | None
    rewritten_function_body: str | None
    proof_obligations: list[ProofObligation] = field(default_factory=list)
    patch: PatchArtifact | None = None

    def to_dict(self) -> dict:
        return {
            "callee_func_id": self.callee_func_id,
            "callee_qualified_name": self.callee_qualified_name,
            "supported": self.supported,
            "safety": self.safety,
            "decision": self.decision,
            "reason": self.reason,
            "original_function": self.original_function,
            "original_call_text": self.original_call_text,
            "inline_preview": self.inline_preview,
            "rewritten_function_body": self.rewritten_function_body,
            "proof_obligations": [ob.to_dict() for ob in self.proof_obligations],
            "obligations_satisfied": [ob.key for ob in self.proof_obligations if ob.satisfied],
            "patch": self.patch.to_dict() if self.patch else None,
        }


@dataclass(slots=True)
class FunctionFinding:
    kind: FindingKind
    function: FunctionInfo
    confidence: Confidence
    why: str
    incoming_calls: list[CallSite] = field(default_factory=list)
    outgoing_call_count: int = 0
    inline_suggestion: InlineSuggestion | None = None
    finding_id: str = ""

    def to_dict(self) -> dict:
        return {
            "finding_id": self.finding_id,
            "kind": self.kind,
            "function": self.function.to_dict(),
            "confidence": self.confidence,
            "why": self.why,
            "incoming_calls": [call.to_dict() for call in self.incoming_calls],
            "outgoing_call_count": self.outgoing_call_count,
            "inline_suggestion": self.inline_suggestion.to_dict() if self.inline_suggestion else None,
        }


@dataclass(slots=True)
class PatchPlan:
    iterations: int
    fixed_point_reached: bool
    selected_patches: list[PatchArtifact] = field(default_factory=list)
    rejected_patches: list[PatchArtifact] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "iterations": self.iterations,
            "fixed_point_reached": self.fixed_point_reached,
            "selected_patches": [patch.to_dict() for patch in self.selected_patches],
            "rejected_patches": [patch.to_dict() for patch in self.rejected_patches],
            "conflicts": list(self.conflicts),
        }


@dataclass(slots=True)
class AnalysisReport:
    project_roots: list[Path]
    files: list[Path]
    functions: list[FunctionInfo]
    classes: list[ClassInfo]
    calls: list[CallSite]
    unused_functions: list[FunctionFinding]
    isolated_functions: list[FunctionFinding]
    called_once_functions: list[FunctionFinding]
    unreachable_blocks: list[UnreachableBlock]
    api_surfaces: list[ApiSurface] = field(default_factory=list)
    effect_summaries: list[EffectSummary] = field(default_factory=list)
    function_irs: list[FunctionIR] = field(default_factory=list)
    patches: list[PatchArtifact] = field(default_factory=list)
    patch_plan: PatchPlan | None = None

    def to_dict(self) -> dict:
        auto_apply_count = sum(1 for patch in self.patches if patch.decision == "auto_apply")
        review_count = sum(1 for patch in self.patches if patch.decision == "review")
        reject_count = sum(1 for patch in self.patches if patch.decision == "reject")
        return {
            "project_roots": [str(p) for p in self.project_roots],
            "files": [str(p) for p in self.files],
            "stats": {
                "file_count": len(self.files),
                "function_count": len(self.functions),
                "class_count": len(self.classes),
                "resolved_call_count": len(self.calls),
                "unused_function_count": len(self.unused_functions),
                "isolated_function_count": len(self.isolated_functions),
                "called_once_function_count": len(self.called_once_functions),
                "unreachable_block_count": len(self.unreachable_blocks),
                "api_surface_count": len(self.api_surfaces),
                "effect_summary_count": len(self.effect_summaries),
                "function_ir_count": len(self.function_irs),
                "patch_count": len(self.patches),
                "auto_apply_patch_count": auto_apply_count,
                "review_patch_count": review_count,
                "reject_patch_count": reject_count,
            },
            "functions": [fn.to_dict() for fn in self.functions],
            "classes": [cls.to_dict() for cls in self.classes],
            "calls": [call.to_dict() for call in self.calls],
            "unused_functions": [finding.to_dict() for finding in self.unused_functions],
            "isolated_functions": [finding.to_dict() for finding in self.isolated_functions],
            "called_once_functions": [finding.to_dict() for finding in self.called_once_functions],
            "unreachable_blocks": [block.to_dict() for block in self.unreachable_blocks],
            "api_surfaces": [surface.to_dict() for surface in self.api_surfaces],
            "effect_summaries": [summary.to_dict() for summary in self.effect_summaries],
            "function_irs": [ir.to_dict() for ir in self.function_irs],
            "patches": [patch.to_dict() for patch in self.patches],
            "patch_plan": self.patch_plan.to_dict() if self.patch_plan else None,
        }
