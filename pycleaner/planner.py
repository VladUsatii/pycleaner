from __future__ import annotations

from pathlib import Path

from .models import AnalysisReport, PatchArtifact, PatchPlan


def build_patch_plan(
    *,
    base_report: AnalysisReport,
    file_sources: dict[Path, str],
    rebuild_from_sources,
    max_iterations: int = 3,
) -> PatchPlan:
    selected: list[PatchArtifact] = []
    rejected: list[PatchArtifact] = []
    conflicts: list[str] = []
    current_sources = dict(file_sources)
    current_report = base_report
    iterations = 0
    fixed_point_reached = False

    while iterations < max_iterations:
        iterations += 1
        candidates = _auto_apply_candidates(current_report)
        if not candidates:
            fixed_point_reached = True
            break

        chosen_this_round: list[PatchArtifact] = []
        touched_files: set[Path] = set()
        for patch in candidates:
            patch_files = set(patch.touched_files)
            overlapping = sorted(str(file) for file in patch_files & touched_files)
            if overlapping:
                conflicts.append(
                    f"iteration {iterations}: skipped {patch.target_func_id or patch.file} because another auto patch already owns {', '.join(overlapping)}"
                )
                rejected.append(patch)
                continue
            chosen_this_round.append(patch)
            touched_files.update(patch_files)

        if not chosen_this_round:
            break

        for patch in chosen_this_round:
            if not patch.is_concrete:
                rejected.append(patch)
                continue
            for edit in patch.file_edits:
                if edit.after is None:
                    rejected.append(patch)
                    break
                current_sources[edit.file] = edit.after
            else:
                selected.append(patch)

        current_report = rebuild_from_sources(current_sources)

    for patch in current_report.patches:
        if patch.decision != "auto_apply":
            rejected.append(patch)

    return PatchPlan(
        iterations=iterations,
        fixed_point_reached=fixed_point_reached,
        selected_patches=selected,
        rejected_patches=_dedupe_patches(rejected),
        conflicts=conflicts,
    )


def _auto_apply_candidates(report: AnalysisReport) -> list[PatchArtifact]:
    candidates: list[PatchArtifact] = []
    for finding in report.called_once_functions:
        inline = finding.inline_suggestion
        if inline is None or inline.patch is None:
            continue
        if inline.patch.decision == "auto_apply":
            candidates.append(inline.patch)
    candidates.sort(key=lambda patch: (str(patch.file), patch.target_func_id or "", patch.strategy))
    return candidates


def _dedupe_patches(items: list[PatchArtifact]) -> list[PatchArtifact]:
    seen: set[tuple[tuple[str, ...], str | None, str]] = set()
    out: list[PatchArtifact] = []
    for patch in items:
        key = (tuple(sorted(str(file) for file in patch.touched_files)), patch.target_func_id, patch.strategy)
        if key in seen:
            continue
        seen.add(key)
        out.append(patch)
    return out
