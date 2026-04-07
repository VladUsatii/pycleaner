
# pycleaner 0.3.0

Upgrades in this build:

- proof-carrying rewrite validation with `decision`, `proof_obligations`, `obligations_satisfied`, and witnesses
- CST-native rewrite backend via LibCST when installed, with deterministic span-owned fallback
- whole-project API-surface analysis for `__all__`, re-exports, framework decorators, tests, and pyproject entry points
- SSA-lite per-function IR with defs, uses, and phi-like joins
- interprocedural effect summaries with a small fixed-point engine
- argument-evaluation and alias-preservation checks before inline rewrites
- dependency-aware patch planner with conflict rejection and fixed-point iterations
- semantic revalidation after rewrite by reparsing and rerunning symbol/call/dead-code analysis
- terminal-native reporting for findings, proof obligations, and planner state

Run:

```bash
python -m pycleaner.cli path/to/project --step
```

Recommended install for full rewrite ownership:

```bash
pip install "libcst>=1.4.0"
```
