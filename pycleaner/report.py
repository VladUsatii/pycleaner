from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from .apply import ApplyOutcome, write_patch_artifacts
from .models import AnalysisReport, FunctionFinding, PatchArtifact, ProofObligation, UnreachableBlock
BADGE_COLORS = {
    "unused_function": "red",
    "isolated_function": "yellow",
    "called_once": "cyan",
    "unreachable_code": "magenta",
}
DECISION_COLORS = {
    "auto_apply": "bright_green",
    "review": "yellow",
    "reject": "red",
}
ApplyPatchCallback = Callable[[PatchArtifact], tuple[ApplyOutcome, AnalysisReport | None]]
ApplyQueueCallback = Callable[[list[PatchArtifact]], tuple[list[ApplyOutcome], AnalysisReport | None]]
def ensure_stable_ids(report: AnalysisReport) -> AnalysisReport:
    for index, finding in enumerate(_flatten_findings(report), start=1):
        finding.finding_id = f"F{index:04d}"
    for index, patch in enumerate(report.patches, start=1):
        patch.patch_id = f"P{index:04d}"
        patch.patch_filename = f"patch_{index:03d}.diff"
    return report
def write_report(report: AnalysisReport, out_dir: Path) -> tuple[Path, Path]:
    ensure_stable_ids(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_review_state(report, out_dir)
    payload = report.to_dict()
    json_path = out_dir / "report.json"
    snapshot_path = out_dir / "report.terminal.txt"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    snapshot_path.write_text(terminal_summary(report, out_dir=out_dir), encoding="utf-8")
    write_patch_artifacts(report, out_dir, diff_root=_report_diff_root(report))
    if report.patch_plan:
        plan_path = out_dir / "patch_plan.json"
        plan_path.write_text(json.dumps(report.patch_plan.to_dict(), indent=2), encoding="utf-8")
    return json_path, snapshot_path
def terminal_summary(report: AnalysisReport, *, out_dir: Path | None = None, command_base: str | None = None, max_items: int = 6) -> str:
    ensure_stable_ids(report)
    console = Console(record=True, width=132)
    with console.capture() as capture:
        console.print(_summary_renderable(report, max_items=max_items))
        if command_base is not None and out_dir is not None:
            console.print(_next_steps_panel(report, command_base=command_base, out_dir=out_dir))
    return capture.get()
def print_terminal_summary(report: AnalysisReport, *, out_dir: Path | None = None, command_base: str | None = None, max_items: int = 6) -> None:
    ensure_stable_ids(report)
    console = Console()
    console.print(_summary_renderable(report, max_items=max_items))
    if command_base is not None and out_dir is not None:
        console.print(_next_steps_panel(report, command_base=command_base, out_dir=out_dir))
def show_finding(report: AnalysisReport, finding_id: str, *, command_base: str, out_dir: Path) -> None:
    ensure_stable_ids(report)
    finding = find_finding(report, finding_id)
    if finding is None:
        raise ValueError(f"unknown finding id: {finding_id}")
    console = Console()
    console.print(_finding_panel(report, finding, _index_of_finding(report, finding) + 1, len(_flatten_findings(report)), command_base=command_base, out_dir=out_dir))
def show_patch_diff(report: AnalysisReport, patch_token: str) -> None:
    ensure_stable_ids(report)
    patch = find_patch(report, patch_token)
    if patch is None:
        raise ValueError(f"unknown patch id: {patch_token}")
    console = Console()
    renderable = Syntax(patch.diff or patch.blocker_reason or "no diff available", "diff", word_wrap=True)
    with console.pager(styles=True):
        console.print(Panel(renderable, title=f"{patch.patch_id} diff", border_style=DECISION_COLORS.get(patch.decision, "white"), box=box.ROUNDED))
def show_proof(report: AnalysisReport, token: str) -> None:
    ensure_stable_ids(report)
    console = Console()
    finding = find_finding(report, token)
    obligations: list[ProofObligation] = []
    title = token
    if finding is not None:
        obligations = _proof_for_finding(finding, report)
        title = finding.finding_id
    else:
        patch = find_patch(report, token)
        if patch is None:
            raise ValueError(f"unknown proof target: {token}")
        obligations = list(patch.proof_obligations)
        title = patch.patch_id
    with console.pager(styles=True):
        console.print(_proof_panel(obligations, title=title))
def interactive_walkthrough(
    report: AnalysisReport,
    *,
    command_base: str,
    out_dir: Path,
    mode: str = "review",
    apply_patch_callback: ApplyPatchCallback | None = None,
    apply_queue_callback: ApplyQueueCallback | None = None,
) -> None:
    ensure_stable_ids(report)
    session = _ReviewSession(
        report=report,
        command_base=command_base,
        out_dir=out_dir,
        mode=mode,
        apply_patch_callback=apply_patch_callback,
        apply_queue_callback=apply_queue_callback,
    )
    session.run()
def find_finding(report: AnalysisReport, token: str) -> FunctionFinding | UnreachableBlock | None:
    ensure_stable_ids(report)
    token = token.strip().upper()
    for finding in _flatten_findings(report):
        if getattr(finding, "finding_id", "").upper() == token:
            return finding
    return None
def find_patch(report: AnalysisReport, token: str) -> PatchArtifact | None:
    ensure_stable_ids(report)
    normalized = token.strip()
    upper = normalized.upper()
    filename_stem = normalized.removesuffix(".diff")
    for patch in report.patches:
        if patch.patch_id.upper() == upper:
            return patch
        if patch.patch_filename and patch.patch_filename.removesuffix(".diff") == filename_stem:
            return patch
        if patch.patch_filename and patch.patch_filename == normalized:
            return patch
    return None
def _summary_renderable(report: AnalysisReport, max_items: int) -> Group:
    stats = report.to_dict()["stats"]
    header = Panel(
        Group(
            Text("PYCLEANER // PROOF-CARRYING REFACTOR RADAR", style="bold bright_cyan"),
            Text("Mode split: audit for scan, review for action cards, fix for apply + revalidate.", style="white"),
        ),
        border_style="bright_cyan",
        title="scan",
        box=box.ROUNDED,
    )
    stats_table = Table(box=box.SIMPLE_HEAVY, expand=True)
    stats_table.add_column("metric", style="bold white")
    stats_table.add_column("value", justify="right", style="bold bright_green")
    stats_table.add_row("files", str(stats["file_count"]))
    stats_table.add_row("functions", str(stats["function_count"]))
    stats_table.add_row("classes", str(stats["class_count"]))
    stats_table.add_row("resolved calls", str(stats["resolved_call_count"]))
    stats_table.add_row("unused", str(stats["unused_function_count"]))
    stats_table.add_row("isolated", str(stats["isolated_function_count"]))
    stats_table.add_row("called once", str(stats["called_once_function_count"]))
    stats_table.add_row("dead code", str(stats["unreachable_block_count"]))
    stats_table.add_row("patch candidates", str(stats["patch_count"]))
    stats_table.add_row("auto-apply", str(stats["auto_apply_patch_count"]))
    stats_table.add_row("review", str(stats["review_patch_count"]))
    stats_table.add_row("reject", str(stats["reject_patch_count"]))
    previews = Table(box=box.SIMPLE, expand=True)
    previews.add_column("bucket", style="bold")
    previews.add_column("preview")
    previews.add_row("called once", _preview_called_once(report, max_items))
    previews.add_row("unused", _preview_unused(report, max_items))
    previews.add_row("dead code", _preview_dead(report, max_items))
    patch_table = Table(box=box.SIMPLE, expand=True)
    patch_table.add_column("patch")
    patch_table.add_column("decision")
    patch_table.add_column("target")
    patch_table.add_column("blocker")
    patch_table.add_column("next")
    for patch in report.patches[:max_items]:
        patch_table.add_row(
            patch.patch_id,
            patch.decision,
            patch.target_func_id or patch.file.name,
            patch.blocker_class or "—",
            patch.recommended_action or "review proof + diff",
        )
    if not report.patches:
        patch_table.add_row("—", "—", "—", "—", "no codemod patches emitted")
    return Group(
        header,
        Rule(style="bright_black"),
        stats_table,
        Rule(style="bright_black"),
        previews,
        Rule("patch queue", style="bright_black"),
        patch_table,
        _plan_panel(report),
    )
def _next_steps_panel(report: AnalysisReport, *, command_base: str, out_dir: Path) -> Panel:
    first_finding = _flatten_findings(report)[0] if _flatten_findings(report) else None
    first_patch = report.patches[0] if report.patches else None
    lines = [
        f"Open reviewer  : {command_base}",
        f"Summary only   : {command_base} --summary",
        f"Fix browser    : {command_base} --mode fix",
        f"Apply safe     : {command_base} --apply-safe",
    ]
    if first_finding is not None:
        lines.append(f"Show finding   : {command_base} --show {first_finding.finding_id}")
    if first_patch is not None:
        lines.append(f"Show diff      : {command_base} --diff {first_patch.patch_id}")
        lines.append(f"Show proof     : {command_base} --proof {first_patch.patch_id}")
        lines.append(f"Apply patch    : {command_base} --apply {first_patch.patch_id}")
        lines.append(f"Diff file      : {out_dir / 'patches' / first_patch.patch_filename}")
    return Panel("\n".join(lines), title="do this next", border_style="bright_green", box=box.ROUNDED)
def _plan_panel(report: AnalysisReport) -> Panel:
    if report.patch_plan is None:
        return Panel("Patch planner disabled.", border_style="bright_black", box=box.ROUNDED, title="planner")
    body = Table(box=box.SIMPLE, expand=True)
    body.add_column("field", style="bold")
    body.add_column("value")
    body.add_row("iterations", str(report.patch_plan.iterations))
    body.add_row("fixed point reached", str(report.patch_plan.fixed_point_reached))
    body.add_row("selected patches", str(len(report.patch_plan.selected_patches)))
    body.add_row("rejected patches", str(len(report.patch_plan.rejected_patches)))
    body.add_row("conflicts", str(len(report.patch_plan.conflicts)))
    return Panel(body, border_style="bright_black", box=box.ROUNDED, title="planner")
def _preview_called_once(report: AnalysisReport, max_items: int) -> str:
    lines: list[str] = []
    for finding in report.called_once_functions[:max_items]:
        call = finding.incoming_calls[0] if finding.incoming_calls else None
        patch = _related_patch(finding, report)
        where = f" -> {call.file.name}:{call.line}" if call else ""
        patch_label = patch.patch_id if patch else "—"
        decision = finding.inline_suggestion.decision if finding.inline_suggestion else "—"
        lines.append(f"{finding.finding_id} {patch_label} {decision:>10} {finding.function.qualified_name}{where}")
    return "\n".join(lines) if lines else "none"
def _preview_unused(report: AnalysisReport, max_items: int) -> str:
    lines = [f"{finding.finding_id} {finding.function.qualified_name} ({finding.function.file.name}:{finding.function.line})" for finding in report.unused_functions[:max_items]]
    return "\n".join(lines) if lines else "none"
def _preview_dead(report: AnalysisReport, max_items: int) -> str:
    lines = [f"{block.finding_id} {block.owner_qualified_name or '<module>'} @ {block.file.name}:{block.line}" for block in report.unreachable_blocks[:max_items]]
    return "\n".join(lines) if lines else "none"
def _flatten_findings(report: AnalysisReport) -> list[FunctionFinding | UnreachableBlock]:
    return [*report.called_once_functions, *report.unused_functions, *report.isolated_functions, *report.unreachable_blocks]
def _index_of_finding(report: AnalysisReport, target: FunctionFinding | UnreachableBlock) -> int:
    findings = _flatten_findings(report)
    for index, finding in enumerate(findings):
        if finding is target:
            return index
    return 0
def _related_patch(finding: FunctionFinding, report: AnalysisReport | None = None) -> PatchArtifact | None:
    inline = finding.inline_suggestion
    if inline and inline.patch:
        return inline.patch
    if report is not None:
        for patch in report.patches:
            if patch.target_func_id == finding.function.func_id:
                return patch
    return None
def _function_finding_panel(report: AnalysisReport, finding: FunctionFinding, index: int, total: int, *, command_base: str, out_dir: Path) -> Panel:
    fn = finding.function
    badge_color = BADGE_COLORS.get(finding.kind, "white")
    patch = _related_patch(finding, report)
    title = Text.assemble(
        (f"[{index}/{total}] ", "bold bright_black"),
        (finding.finding_id, "bold bright_white"),
        (f"  {finding.kind.upper()}  ", f"bold {badge_color}"),
        (fn.qualified_name, "bold white"),
    )
    body: list[object] = [
        Text(f"location: {fn.file}:{fn.line}", style="bright_cyan"),
        Rule("action card", style="bright_black"),
        _action_card_for_function_finding(finding, patch=patch, command_base=command_base, out_dir=out_dir),
    ]
    if finding.incoming_calls:
        call = finding.incoming_calls[0]
        body.extend(
            [
                Rule("why flagged", style="bright_black"),
                Text(finding.why, style="white"),
                Text(f"single caller: {call.file}:{call.line}", style="cyan"),
            ]
        )
    else:
        body.extend([Rule("why flagged", style="bright_black"), Text(finding.why, style="white")])
    if patch is not None and patch.blocker_class:
        body.extend(
            [
                Rule("why not auto-applied?", style="bright_black"),
                Text(f"{patch.blocker_class}: {patch.blocker_reason}", style="yellow"),
            ]
        )
    if patch is not None and patch.proof_obligations:
        body.extend([Rule("proof snapshot", style="bright_black"), _proof_table(patch.proof_obligations)])
    body.append(Rule("do this next", style="bright_black"))
    body.append(Text(_procedural_block_for_function(finding, patch=patch, command_base=command_base, out_dir=out_dir), style="white"))
    return Panel(Group(*body), title=title, border_style=badge_color, box=box.ROUNDED)
def _dead_block_panel(block: UnreachableBlock, index: int, total: int, *, command_base: str, out_dir: Path) -> Panel:
    title = Text.assemble(
        (f"[{index}/{total}] ", "bold bright_black"),
        (block.finding_id, "bold bright_white"),
        ("  UNREACHABLE_CODE  ", "bold magenta"),
        (block.owner_qualified_name or "<module>", "bold white"),
    )
    action = Table(box=box.SIMPLE, expand=True)
    action.add_column("field", style="bold")
    action.add_column("value")
    action.add_row("why flagged", block.reason)
    action.add_row("safe/unsafe", "review-only: dead-code detection is strong, but no codemod backend is attached yet")
    action.add_row("recommended action", "inspect snippet, then delete or simplify manually")
    action.add_row("exact command", f"{command_base} --show {block.finding_id}")
    body = Group(
        Text(f"location: {block.file}:{block.line}", style="bright_cyan"),
        Rule("action card", style="bright_black"),
        action,
        Rule("snippet", style="bright_black"),
        Syntax(block.snippet, "python", line_numbers=False, word_wrap=True),
        Rule("do this next", style="bright_black"),
        Text(
            "\n".join(
                [
                    f"Open finding : {command_base} --show {block.finding_id}",
                    f"Open source  : {block.file}:{block.line}",
                    "Reason not auto-applied: no dead-code rewrite backend yet",
                ]
            ),
            style="white",
        ),
    )
    return Panel(body, title=title, border_style="magenta", box=box.ROUNDED)
def _finding_panel(report: AnalysisReport, item: FunctionFinding | UnreachableBlock, index: int, total: int, *, command_base: str, out_dir: Path) -> Panel:
    if isinstance(item, FunctionFinding):
        return _function_finding_panel(report, item, index, total, command_base=command_base, out_dir=out_dir)
    return _dead_block_panel(item, index, total, command_base=command_base, out_dir=out_dir)
def _action_card_for_function_finding(finding: FunctionFinding, *, patch: PatchArtifact | None, command_base: str, out_dir: Path) -> Table:
    table = Table(box=box.SIMPLE, expand=True)
    table.add_column("field", style="bold")
    table.add_column("value")
    table.add_row("why flagged", finding.why)
    if patch is None:
        table.add_row("safe/unsafe", "review-only: no automatic patch exists for this finding kind")
        table.add_row("recommended action", "inspect manually; codemod backend not implemented for this finding")
        table.add_row("exact command", f"{command_base} --show {finding.finding_id}")
    else:
        safety_text = f"{patch.decision} / {patch.safety}"
        if patch.blocker_class:
            safety_text += f" ({patch.blocker_class})"
        table.add_row("safe/unsafe", safety_text)
        table.add_row("recommended action", patch.recommended_action or "review proof + diff")
        commands = [f"Show: {command_base} --show {finding.finding_id}"]
        if patch.patch_id:
            commands.append(f"Diff: {command_base} --diff {patch.patch_id}")
            commands.append(f"Proof: {command_base} --proof {patch.patch_id}")
            if patch.diff and patch.after is not None:
                commands.append(f"Apply: {command_base} --apply {patch.patch_id}")
                commands.append(f"Patch file: {out_dir / 'patches' / patch.patch_filename}")
        table.add_row("exact command", "\n".join(commands))
    table.add_row("keys", "A apply patch | D show diff | P show proof | C show caller | F show callee | S skip | Q quit")
    return table
def _procedural_block_for_function(finding: FunctionFinding, *, patch: PatchArtifact | None, command_base: str, out_dir: Path) -> str:
    lines = [f"Open finding: {command_base} --show {finding.finding_id}", f"Open source: {finding.function.file}:{finding.function.line}"]
    if patch is not None and patch.patch_id:
        lines.append(f"Review diff: {out_dir / 'patches' / patch.patch_filename}")
        lines.append(f"Apply now: {command_base} --apply {patch.patch_id}")
        if patch.blocker_reason:
            lines.append(f"Reason not auto-applied: {patch.blocker_reason}")
        else:
            lines.append("Reason not auto-applied: none; patch is eligible for auto-apply")
    else:
        lines.append("Reason not auto-applied: no patch backend exists for this finding")
    return "\n".join(lines)
def _proof_table(obligations: list[ProofObligation]) -> Table:
    table = Table(box=box.SIMPLE, expand=True)
    table.add_column("obligation", style="bold")
    table.add_column("ok", justify="center")
    table.add_column("witness")
    for obligation in obligations:
        witness = "; ".join(obligation.witnesses[:2]) if obligation.witnesses else "—"
        table.add_row(obligation.key, "yes" if obligation.satisfied else "no", witness)
    return table
def _proof_panel(obligations: list[ProofObligation], *, title: str) -> Panel:
    body = Group(_proof_table(obligations))
    return Panel(body, title=f"{title} proof", border_style="bright_cyan", box=box.ROUNDED)
def _proof_for_finding(finding: FunctionFinding | UnreachableBlock, report: AnalysisReport | None = None) -> list[ProofObligation]:
    if isinstance(finding, UnreachableBlock):
        return []
    patch = _related_patch(finding, report)
    if patch is not None and patch.proof_obligations:
        return list(patch.proof_obligations)
    inline = finding.inline_suggestion
    if inline is None:
        return []
    return list(inline.proof_obligations)
def _report_diff_root(report: AnalysisReport) -> Path:
    roots = [root.resolve() for root in report.project_roots if root.exists()]
    if not roots:
        return Path.cwd().resolve()
    return roots[0]

REVIEW_STATE_VALUES = {"pending", "approved", "rejected"}
@dataclass(slots=True)
class _ReviewEntry:
    finding: FunctionFinding
    patch: PatchArtifact
def _review_state_path(out_dir: Path) -> Path:
    return out_dir / "review_state.json"
def _read_review_state_payload(out_dir: Path) -> dict:
    path = _review_state_path(out_dir)
    if not path.exists():
        return {"version": 1, "patches": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"version": 1, "patches": {}}
    if not isinstance(payload, dict):
        return {"version": 1, "patches": {}}
    patches = payload.get("patches")
    if not isinstance(patches, dict):
        payload["patches"] = {}
    payload.setdefault("version", 1)
    return payload
def _patch_review_key(patch: PatchArtifact) -> str:
    material = "|".join(
        [
            str(patch.file),
            patch.target_func_id or "",
            patch.strategy,
            patch.backend or "",
            hashlib.sha1((patch.diff or patch.blocker_reason or patch.patch_id or "").encode("utf-8")).hexdigest(),
        ]
    )
    return hashlib.sha1(material.encode("utf-8")).hexdigest()[:24]
def sync_review_state(report: AnalysisReport, out_dir: Path) -> Path:
    ensure_stable_ids(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = _read_review_state_payload(out_dir)
    patch_entries = payload.setdefault("patches", {})
    by_patch_id = {
        str(entry.get("patch_id")): entry
        for entry in patch_entries.values()
        if isinstance(entry, dict) and entry.get("patch_id")
    }
    for patch in report.patches:
        key = _patch_review_key(patch)
        existing = patch_entries.get(key)
        if not isinstance(existing, dict):
            existing = by_patch_id.get(patch.patch_id, {}) if patch.patch_id else {}
        state = str(existing.get("state", "pending")) if isinstance(existing, dict) else "pending"
        if state not in REVIEW_STATE_VALUES:
            state = "pending"
        patch.review_state = state
        patch_entries[key] = {
            "patch_id": patch.patch_id,
            "state": state,
            "file": str(patch.file),
            "target_func_id": patch.target_func_id,
            "strategy": patch.strategy,
            "decision": patch.decision,
            "has_diff": bool(patch.diff),
        }
    path = _review_state_path(out_dir)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
def _set_review_state(report: AnalysisReport, out_dir: Path, patch: PatchArtifact, state: str) -> None:
    if state not in REVIEW_STATE_VALUES:
        raise ValueError(f"invalid review state: {state}")
    patch.review_state = state
    payload = _read_review_state_payload(out_dir)
    key = _patch_review_key(patch)
    payload.setdefault("patches", {})[key] = {
        "patch_id": patch.patch_id,
        "state": state,
        "file": str(patch.file),
        "target_func_id": patch.target_func_id,
        "strategy": patch.strategy,
        "decision": patch.decision,
        "has_diff": bool(patch.diff),
    }
    _review_state_path(out_dir).write_text(json.dumps(payload, indent=2), encoding="utf-8")
class _ReviewSession:
    def __init__(
        self,
        *,
        report: AnalysisReport,
        command_base: str,
        out_dir: Path,
        mode: str,
        apply_patch_callback: ApplyPatchCallback | None,
        apply_queue_callback: ApplyQueueCallback | None,
    ) -> None:
        self.report = report
        self.command_base = command_base
        self.out_dir = out_dir
        self.mode = mode
        self.console = Console()
        self.apply_patch_callback = apply_patch_callback
        self.apply_queue_callback = apply_queue_callback
        sync_review_state(self.report, self.out_dir)
        self.entries = self._build_entries()
        self.index = self._initial_index()
    def run(self) -> None:
        while True:
            self.entries = self._build_entries()
            if not self.entries:
                self.console.print(
                    Panel(
                        "No patch-backed findings are available for diff review. Use --summary or --show for the full report.",
                        title="pycleaner",
                        border_style="yellow",
                        box=box.ROUNDED,
                    )
                )
                return
            self.index %= len(self.entries)
            current = self.entries[self.index]
            self.console.clear()
            self.console.print(self._review_panel(current, self.index + 1, len(self.entries)))
            prompt = "[bold green]A[/]=apply  [bold red]R[/]=reject  [bold cyan]N[/]=next  [bold cyan]P[/]=prev  [bold white]I[/]=info  [bold blue]O[/]=proof  [bold magenta]D[/]=diff  [bold red]Q[/]=quit"
            prompt += "  [bright_green]X[/]=apply-approved"
            command = self.console.input(prompt + "\n> ").strip().lower()
            if not command:
                self.index = (self.index + 1) % len(self.entries)
                continue
            if command in {"q", "quit", "exit"}:
                return
            if command in {"n", "next"}:
                self.index = (self.index + 1) % len(self.entries)
                continue
            if command in {"p", "prev"}:
                self.index = (self.index - 1) % len(self.entries)
                continue
            if command in {"a", "approve", "apply"}:
                self._apply_current(current)
                continue
            if command in {"r", "reject"}:
                self._reject(current)
                continue
            if command in {"i", "info"}:
                with self.console.pager(styles=True):
                    self.console.print(_finding_panel(self.report, current.finding, _index_of_finding(self.report, current.finding) + 1, len(_flatten_findings(self.report)), command_base=self.command_base, out_dir=self.out_dir))
                continue
            if command in {"o", "proof"}:
                self._show_proof(current.finding)
                continue
            if command in {"d", "diff"}:
                show_patch_diff(self.report, current.patch.patch_id)
                continue
            if command in {"x", "apply-approved"}:
                self._apply_approved()
                continue
    def _build_entries(self) -> list[_ReviewEntry]:
        entries: list[_ReviewEntry] = []
        seen_patch_ids: set[str] = set()
        for finding in _flatten_findings(self.report):
            if not isinstance(finding, FunctionFinding):
                continue
            patch = _related_patch(finding, self.report)
            if patch is None or patch.patch_id in seen_patch_ids:
                continue
            seen_patch_ids.add(patch.patch_id)
            entries.append(_ReviewEntry(finding=finding, patch=patch))
        return entries
    def _initial_index(self) -> int:
        for index, entry in enumerate(self.entries):
            if entry.patch.review_state == "pending" and entry.patch.diff:
                return index
        for index, entry in enumerate(self.entries):
            if entry.patch.diff:
                return index
        for index, entry in enumerate(self.entries):
            if entry.patch.review_state == "pending":
                return index
        return 0
    def _review_panel(self, entry: _ReviewEntry, index: int, total: int) -> Panel:
        finding = entry.finding
        patch = entry.patch
        fn = finding.function
        badge_color = BADGE_COLORS.get(finding.kind, "white")
        state_color = {"pending": "yellow", "approved": "green", "rejected": "red"}.get(patch.review_state, "white")
        header = Text.assemble(
            (f"[{index}/{total}] ", "bold bright_black"),
            (finding.finding_id, "bold bright_white"),
            (f"  {finding.kind}  ", f"bold {badge_color}"),
            (f"{fn.file.name}:{fn.line}  ", "bold cyan"),
            (fn.simple_name or fn.qualified_name, "bold white"),
        )
        meta = Text.assemble(
            (f"patch={patch.patch_id}  ", "bright_white"),
            (f"review={patch.review_state}  ", f"bold {state_color}"),
            (f"decision={patch.decision}/{patch.safety}", f"bold {DECISION_COLORS.get(patch.decision, 'white')}"),
        )
        footer = Text.assemble(
            ("[A] apply   ", "bold green"),
            ("[R] reject   ", "bold red"),
            ("[N] next   ", "bold cyan"),
            ("[P] prev   ", "bold cyan"),
            ("[Q] quit", "bold white"),
        )
        footer.append("   [X] apply-approved", style="bold bright_green")
        if patch.diff:
            diff_panel = Panel(
                Syntax(patch.diff, "diff", line_numbers=False, word_wrap=True),
                title="diff",
                border_style=badge_color,
                box=box.ROUNDED,
            )
        else:
            reason = patch.blocker_reason or "No concrete diff available for this finding."
            diff_panel = Panel(reason, title="no concrete diff", border_style="yellow", box=box.ROUNDED)
        status = self._status_panel(entry)
        body = Group(header, meta, diff_panel, status, footer)
        return Panel(body, border_style=badge_color, box=box.ROUNDED, title="review")
    def _status_panel(self, current: _ReviewEntry) -> Panel:
        approved = sum(1 for entry in self.entries if entry.patch.review_state == "approved")
        rejected = sum(1 for entry in self.entries if entry.patch.review_state == "rejected")
        pending = sum(1 for entry in self.entries if entry.patch.review_state == "pending")
        table = Table(box=box.SIMPLE, expand=True)
        table.add_column("current", style="bold")
        table.add_column("approved", justify="right")
        table.add_column("pending", justify="right")
        table.add_column("rejected", justify="right")
        table.add_row(current.patch.patch_id, str(approved), str(pending), str(rejected))
        return Panel(table, border_style="bright_black", box=box.ROUNDED)
    def _apply_current(self, entry: _ReviewEntry) -> None:
        if not entry.patch.diff or entry.patch.after is None:
            self._message("No concrete diff is attached to this finding, so it cannot be applied.")
            return
        if self.apply_patch_callback is None:
            self._message("Apply callbacks are not enabled in this mode.")
            return
        outcome, refreshed = self.apply_patch_callback(entry.patch)
        if outcome.ok:
            _set_review_state(self.report, self.out_dir, entry.patch, "approved")
        else:
            _set_review_state(self.report, self.out_dir, entry.patch, "pending")
        self._show_outcome(outcome)
        if refreshed is not None:
            self.report = refreshed
            sync_review_state(self.report, self.out_dir)
            self.entries = self._build_entries()
            if self.entries:
                self.index %= len(self.entries)
            else:
                self.index = 0
            return
        if outcome.ok:
            self.entries = self._build_entries()
            if self.entries:
                self.index %= len(self.entries)
            else:
                self.index = 0
            return
    def _reject(self, entry: _ReviewEntry) -> None:
        _set_review_state(self.report, self.out_dir, entry.patch, "rejected")
        self.index = self._next_pending_index(start=self.index)
    def _next_pending_index(self, *, start: int) -> int:
        if not self.entries:
            return 0
        for offset in range(1, len(self.entries) + 1):
            index = (start + offset) % len(self.entries)
            if self.entries[index].patch.review_state == "pending":
                return index
        return (start + 1) % len(self.entries)
    def _show_proof(self, current: FunctionFinding | UnreachableBlock) -> None:
        obligations = _proof_for_finding(current, self.report)
        if not obligations:
            self._message("No proof obligations are attached to this finding.")
            return
        with self.console.pager(styles=True):
            self.console.print(_proof_panel(obligations, title=getattr(current, "finding_id", "finding")))
    def _apply_approved(self) -> None:
        if self.apply_queue_callback is None:
            self._message("Apply callbacks are not enabled in this mode.")
            return
        patches = [entry.patch for entry in self.entries if entry.patch.review_state == "approved" and entry.patch.diff and entry.patch.after is not None]
        if not patches:
            self._message("No approved concrete diffs are queued.")
            return
        outcomes, refreshed = self.apply_queue_callback(patches)
        for outcome in outcomes:
            self._show_outcome(outcome)
        if refreshed is not None:
            self.report = refreshed
            sync_review_state(self.report, self.out_dir)
            self.entries = self._build_entries()
            self.index = self._initial_index()
    def _show_outcome(self, outcome: ApplyOutcome) -> None:
        style = "green" if outcome.ok else "red"
        body = "\n".join(outcome.notes) if outcome.notes else ("ok" if outcome.ok else "failed")
        self.console.print(Panel(body, title=f"{outcome.patch_id} {'applied' if outcome.ok else 'failed'}", border_style=style, box=box.ROUNDED))
        self.console.input("press enter> ")
    def _message(self, text: str) -> None:
        self.console.print(Panel(text, border_style="yellow", box=box.ROUNDED))
        self.console.input("press enter> ")
