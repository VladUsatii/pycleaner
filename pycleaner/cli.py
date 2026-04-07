from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from .apply import apply_patch_artifact, apply_patch_queue
from .audit import analyze_paths
from .report import (
    find_patch,
    interactive_walkthrough,
    print_terminal_summary,
    show_finding,
    show_patch_diff,
    show_proof,
    write_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pycleaner",
        description=(
            "Deterministic Python cleanup analyzer for unused functions, called-once helpers, unreachable code, "
            "proof-carrying inline rewrites, API-surface analysis, and terminal-native apply/revalidate flows."
        ),
    )
    parser.add_argument("paths", nargs="+", help="Python file(s) and/or directory roots to analyze.")
    parser.add_argument(
        "--out-dir",
        default="pycleaner_out",
        help="Directory where report.json, report.terminal.txt, patch_plan.json, and patch diffs will be written. Default: ./pycleaner_out",
    )
    parser.add_argument(
        "--include-medium",
        action="store_true",
        help="Include medium-confidence findings that are public or conservative-review-only.",
    )
    parser.add_argument(
        "--no-plan",
        action="store_true",
        help="Disable dependency-aware patch planning and fixed-point cleanup passes.",
    )
    parser.add_argument(
        "--plan-iterations",
        type=int,
        default=3,
        help="Maximum fixed-point patch-planner iterations. Default: 3",
    )
    parser.add_argument(
        "--mode",
        choices=("audit", "review", "fix"),
        default="review",
        help="audit = summary only, review = diff-first reviewer, fix = diff-first reviewer plus apply-approved.",
    )
    parser.add_argument(
        "--step",
        action="store_true",
        help="Backward-compatible alias for --mode review.",
    )
    parser.add_argument("--show", metavar="FINDING_ID", help="Render one action card, for example --show F0001.")
    parser.add_argument("--diff", metavar="PATCH_ID", help="Open one diff in a pager, for example --diff P0001.")
    parser.add_argument("--proof", metavar="ID", help="Open proof obligations for a finding or patch id.")
    parser.add_argument("--apply", metavar="PATCH_ID", help="Apply one patch id, for example --apply P0001.")
    parser.add_argument("--apply-safe", action="store_true", help="Apply all auto-apply patches, then revalidate.")
    parser.add_argument("--apply-approved", action="store_true", help="Apply only patches currently marked approved in review_state.json, then revalidate.")
    parser.add_argument("--apply-interactive", action="store_true", help="Open the diff-first reviewer with apply-approved controls and revalidation.")
    parser.add_argument("--summary", action="store_true", help="Print the summary report first instead of opening the reviewer by default.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        path_objs = [Path(path).expanduser().resolve() for path in args.paths]
        out_dir = Path(args.out_dir).expanduser().resolve()
        mode = _resolve_mode(args)
        command_base = _command_base(path_objs, out_dir, args.include_medium, args.no_plan, args.plan_iterations)

        def rebuild_report():
            return analyze_paths(
                path_objs,
                include_medium=args.include_medium,
                enable_patch_planner=not args.no_plan,
                max_plan_iterations=max(1, args.plan_iterations),
            )

        report = rebuild_report()
        json_path, terminal_path = write_report(report, out_dir)
        direct_action = any([args.show, args.diff, args.proof, args.apply, args.apply_safe, args.apply_approved])
        if not direct_action and mode == "audit":
            print_terminal_summary(report, out_dir=out_dir, command_base=command_base)
            print(f"JSON report      : {json_path}")
            print(f"Terminal snapshot: {terminal_path}")
            print(f"Patch diffs      : {out_dir / 'patches'}")
            print(f"Review state     : {out_dir / 'review_state.json'}")
            if report.patch_plan is not None:
                print(f"Patch plan       : {out_dir / 'patch_plan.json'}")

        if args.show:
            show_finding(report, args.show, command_base=command_base, out_dir=out_dir)
            return 0
        if args.diff:
            show_patch_diff(report, args.diff)
            return 0
        if args.proof:
            show_proof(report, args.proof)
            return 0
        if args.apply:
            patch = find_patch(report, args.apply)
            if patch is None:
                raise ValueError(f"unknown patch id: {args.apply}")
            outcome = apply_patch_artifact(
                patch=patch,
                out_dir=out_dir,
                rebuild_report=rebuild_report,
                diff_root=_analysis_root(report),
            )
            _print_outcome(outcome)
            if outcome.ok:
                refreshed = rebuild_report()
                write_report(refreshed, out_dir)
            return 0 if outcome.ok else 1
        if args.apply_safe:
            patches = [patch for patch in report.patches if patch.decision == "auto_apply" and patch.diff and patch.after is not None]
            outcomes = apply_patch_queue(
                patches=patches,
                out_dir=out_dir,
                rebuild_report=rebuild_report,
                diff_root=_analysis_root(report),
            )
            for outcome in outcomes:
                _print_outcome(outcome)
            ok = all(outcome.ok for outcome in outcomes) if outcomes else True
            if ok:
                refreshed = rebuild_report()
                write_report(refreshed, out_dir)
            return 0 if ok else 1
        if args.apply_approved:
            patches = [patch for patch in report.patches if patch.review_state == "approved" and patch.diff and patch.after is not None]
            outcomes = apply_patch_queue(
                patches=patches,
                out_dir=out_dir,
                rebuild_report=rebuild_report,
                diff_root=_analysis_root(report),
            )
            for outcome in outcomes:
                _print_outcome(outcome)
            ok = all(outcome.ok for outcome in outcomes) if outcomes else True
            if ok:
                refreshed = rebuild_report()
                write_report(refreshed, out_dir)
            return 0 if ok else 1
        if mode in {"review", "fix"}:
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                print("interactive review/fix modes require a TTY", file=sys.stderr)
                return 1

            def apply_patch_callback(patch):
                outcome = apply_patch_artifact(
                    patch=patch,
                    out_dir=out_dir,
                    rebuild_report=rebuild_report,
                    diff_root=_analysis_root(report),
                )
                refreshed = None
                if outcome.ok:
                    refreshed = rebuild_report()
                    write_report(refreshed, out_dir)
                return outcome, refreshed

            def apply_queue_callback(patches):
                outcomes = apply_patch_queue(
                    patches=patches,
                    out_dir=out_dir,
                    rebuild_report=rebuild_report,
                    diff_root=_analysis_root(report),
                )
                refreshed = None
                if outcomes and any(item.ok for item in outcomes):
                    refreshed = rebuild_report()
                    write_report(refreshed, out_dir)
                return outcomes, refreshed

            interactive_walkthrough(
                report,
                command_base=command_base,
                out_dir=out_dir,
                mode=mode,
                apply_patch_callback=apply_patch_callback,
                apply_queue_callback=apply_queue_callback,
            )
        return 0
    except Exception as exc:
        print(f"pycleaner failed: {exc}", file=sys.stderr)
        return 1


def _resolve_mode(args: argparse.Namespace) -> str:
    if args.summary:
        return "audit"
    if args.apply_interactive:
        return "fix"
    if args.step and args.mode == "audit":
        return "review"
    return args.mode


def _command_base(paths: list[Path], out_dir: Path, include_medium: bool, no_plan: bool, plan_iterations: int) -> str:
    parts = ["pycleaner", *[shlex.quote(str(path)) for path in paths], "--out-dir", shlex.quote(str(out_dir))]
    if include_medium:
        parts.append("--include-medium")
    if no_plan:
        parts.append("--no-plan")
    if plan_iterations != 3:
        parts.extend(["--plan-iterations", str(plan_iterations)])
    return " ".join(parts)


def _analysis_root(report) -> Path:
    roots = [root.resolve() for root in report.project_roots if root.exists()]
    if not roots:
        return Path.cwd().resolve()
    return roots[0]


def _print_outcome(outcome) -> None:
    status = "PASS" if outcome.ok else "FAIL"
    print(f"[{status}] {outcome.patch_id}")
    for note in outcome.notes:
        print(f"  - {note}")


if __name__ == "__main__":
    raise SystemExit(main())
