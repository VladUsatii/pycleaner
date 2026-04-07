from __future__ import annotations

import difflib
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .models import AnalysisReport, FileEdit, PatchArtifact
from .util import read_text, write_text


@dataclass(slots=True)
class ApplyOutcome:
    patch_id: str
    ok: bool
    notes: list[str] = field(default_factory=list)
    patch_file: Path | None = None
    rolled_back: bool = False


AnalyzeFactory = Callable[[], AnalysisReport]


def write_patch_artifacts(report: AnalysisReport, out_dir: Path, *, diff_root: Path | None = None) -> list[Path]:
    patch_dir = out_dir / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for patch in report.patches:
        patch_text = render_patch_text(patch, diff_root=diff_root)
        if not patch_text:
            continue
        filename = patch.patch_filename or f"patch_{patch.patch_id[1:]}.diff"
        patch_path = patch_dir / filename
        patch_path.write_text(patch_text, encoding="utf-8")
        paths.append(patch_path)
    return paths


def render_patch_text(patch: PatchArtifact, *, diff_root: Path | None = None) -> str:
    edits = _concrete_file_edits(patch)
    if edits:
        chunks: list[str] = []
        for edit in edits:
            if edit.diff:
                chunks.append(edit.diff)
                continue
            chunks.append(_render_edit_diff(edit, diff_root=diff_root))
        return "".join(chunks)
    return patch.diff or ""


def apply_patch_artifact(
    *,
    patch: PatchArtifact,
    out_dir: Path,
    rebuild_report: AnalyzeFactory,
    diff_root: Path | None = None,
) -> ApplyOutcome:
    notes: list[str] = []
    edits = _concrete_file_edits(patch)
    if not edits:
        return ApplyOutcome(
            patch_id=patch.patch_id,
            ok=False,
            notes=[patch.blocker_reason or "patch is preview-only and cannot be applied automatically"],
        )

    mismatches: list[str] = []
    for edit in edits:
        current = read_text(edit.file)
        if current != edit.before:
            mismatches.append(str(edit.file))
    if mismatches:
        return ApplyOutcome(
            patch_id=patch.patch_id,
            ok=False,
            notes=[f"target file changed since scan: {path}" for path in mismatches],
        )

    files = [edit.file for edit in edits]
    git_root = _shared_git_worktree(files)
    patch_diff_root, patch_root_kind = choose_patch_diff_root(files=files, analysis_root=diff_root)

    patch_dir = out_dir / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    patch_filename = patch.patch_filename or f"patch_{patch.patch_id[1:]}.diff"
    patch_path = patch_dir / patch_filename

    patch_text = render_patch_text(patch, diff_root=patch_diff_root)
    patch_path.write_text(patch_text, encoding="utf-8")
    notes.append(f"wrote diff to {patch_path}")

    if patch_root_kind == "analysis" and patch_diff_root is not None:
        notes.append(f"using analysis diff root for patch paths: {patch_diff_root}")
    elif patch_root_kind == "git" and patch_diff_root is not None:
        notes.append(f"using git worktree root for patch paths: {patch_diff_root}")
    elif patch_diff_root is not None:
        notes.append(f"using resolved patch root for patch paths: {patch_diff_root}")

    can_use_git_apply = (
        git_root is not None
        and patch_diff_root is not None
        and git_root.resolve() == patch_diff_root.resolve()
    )

    patch_applied = False
    applied_with_git = False
    try:
        if can_use_git_apply and patch_text:
            ok, output = _run_git_apply_check(git_root, patch_path)
            notes.extend(output)
            if ok:
                ok, output = _run_git_apply(git_root, patch_path)
                notes.extend(output)
                if ok:
                    patch_applied = True
                    applied_with_git = True
                else:
                    notes.append("falling back to exact file-write apply")
            else:
                notes.append("falling back to exact file-write apply")

        if not patch_applied:
            if git_root is not None and patch_diff_root is not None and git_root.resolve() != patch_diff_root.resolve():
                notes.append("git worktree root does not match patch diff root; using direct file write fallback")
            elif git_root is None:
                notes.append("git worktree not detected; using direct file write fallback")
            _write_patch_edits(edits)
            patch_applied = True

        refreshed = rebuild_report()
        if patch.target_func_id and any(fn.func_id == patch.target_func_id for fn in refreshed.functions):
            raise RuntimeError(f"target function {patch.target_func_id} still exists after apply")
        notes.append("revalidation passed: reparse + relink + dead-code scan completed")
        return ApplyOutcome(patch_id=patch.patch_id, ok=True, notes=notes, patch_file=patch_path)
    except Exception as exc:
        notes.append(f"revalidation failed: {exc}")
        if patch_applied:
            _rollback_patch(edits, git_root=git_root if applied_with_git else None, patch_path=patch_path)
            notes.append("rolled back patch")
        return ApplyOutcome(patch_id=patch.patch_id, ok=False, notes=notes, patch_file=patch_path, rolled_back=patch_applied)


def apply_patch_queue(
    *,
    patches: list[PatchArtifact],
    out_dir: Path,
    rebuild_report: AnalyzeFactory,
    diff_root: Path | None = None,
) -> list[ApplyOutcome]:
    outcomes: list[ApplyOutcome] = []
    for patch in patches:
        outcomes.append(
            apply_patch_artifact(
                patch=patch,
                out_dir=out_dir,
                rebuild_report=rebuild_report,
                diff_root=diff_root,
            )
        )
    return outcomes


def choose_patch_diff_root(
    *,
    file: Path | None = None,
    files: list[Path] | None = None,
    analysis_root: Path | None = None,
) -> tuple[Path | None, str]:
    patch_files = list(files or ([] if file is None else [file]))
    if not patch_files:
        if analysis_root is not None:
            return analysis_root.resolve(), "analysis"
        return None, "none"

    git_root = _shared_git_worktree(patch_files)

    candidates: list[tuple[str, Path]] = []
    if analysis_root is not None:
        candidates.append(("analysis", analysis_root.resolve()))
    if git_root is not None:
        candidates.append(("git", git_root.resolve()))

    seen: set[Path] = set()
    for kind, root in candidates:
        if root in seen:
            continue
        seen.add(root)
        if _root_matches_files(root=root, files=patch_files):
            return root, kind

    if analysis_root is not None:
        return analysis_root.resolve(), "analysis"
    if git_root is not None:
        return git_root.resolve(), "git"
    return None, "none"


def find_git_worktree(path: Path) -> Path | None:
    probe = path if path.is_dir() else path.parent
    try:
        proc = subprocess.run(
            ["git", "-C", str(probe), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if proc.returncode != 0:
        return None
    root = Path(proc.stdout.strip())
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return None
    return root


def _shared_git_worktree(files: list[Path]) -> Path | None:
    if not files:
        return None
    roots = {find_git_worktree(file) for file in files}
    if None in roots:
        return None
    if len(roots) != 1:
        return None
    return next(iter(roots))


def _root_matches_file(*, root: Path, file: Path) -> bool:
    resolved_root = root.resolve()
    try:
        relative = file.resolve().relative_to(resolved_root)
    except ValueError:
        return False
    return (resolved_root / relative).exists()


def _root_matches_files(*, root: Path, files: list[Path]) -> bool:
    return all(_root_matches_file(root=root, file=file) for file in files)


def _run_git_apply_check(git_root: Path, patch_path: Path) -> tuple[bool, list[str]]:
    proc = subprocess.run(
        ["git", "-C", str(git_root), "apply", "--check", str(patch_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    notes = ["git apply --check passed"] if proc.returncode == 0 else [f"git apply --check failed: {(proc.stderr or proc.stdout).strip()}"]
    return proc.returncode == 0, notes


def _run_git_apply(git_root: Path, patch_path: Path) -> tuple[bool, list[str]]:
    proc = subprocess.run(
        ["git", "-C", str(git_root), "apply", str(patch_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    notes = ["git apply succeeded"] if proc.returncode == 0 else [f"git apply failed: {(proc.stderr or proc.stdout).strip()}"]
    return proc.returncode == 0, notes


def _rollback_patch(edits: list[FileEdit], *, git_root: Path | None, patch_path: Path | None) -> None:
    if git_root is not None and patch_path is not None and patch_path.exists():
        proc = subprocess.run(
            ["git", "-C", str(git_root), "apply", "-R", str(patch_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return
    for edit in edits:
        if edit.before is not None:
            write_text(edit.file, edit.before)


def _diff_label(path: Path, root: Path | None) -> str:
    if root is None:
        return str(path)
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _concrete_file_edits(patch: PatchArtifact) -> list[FileEdit]:
    edits = [edit for edit in patch.file_edits if edit.before is not None and edit.after is not None]
    if edits:
        return edits
    if patch.before is not None and patch.after is not None:
        return [
            FileEdit(
                file=patch.file,
                before=patch.before,
                after=patch.after,
                owned_spans=list(patch.owned_spans),
                diff=patch.diff,
            )
        ]
    return []


def _render_edit_diff(edit: FileEdit, *, diff_root: Path | None) -> str:
    if edit.before is None or edit.after is None:
        return edit.diff or ""
    label = _diff_label(edit.file, diff_root)
    return "".join(
        difflib.unified_diff(
            edit.before.splitlines(keepends=True),
            edit.after.splitlines(keepends=True),
            fromfile=label,
            tofile=label,
        )
    )


def _write_patch_edits(edits: list[FileEdit]) -> None:
    for edit in edits:
        assert edit.after is not None
        write_text(edit.file, edit.after)
