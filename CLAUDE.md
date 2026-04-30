# Claude Code Project Memory

See @AGENTS.md, @research/Spec.md, @research/Plan.md, @engineering/Code_Plan.md, and @research/Runbook.md.

## Additional Instructions
- Use the conda environment `jax_grad_top_v1`. Do not create or switch to another environment unless the user explicitly approves it.
- Treat the user's local `jax-fem` checkout as a read-only scaffold/reference. Reuse APIs and design patterns, but do not edit that repository from this project.
- For paper reading, prefer `data/1-s2.0-S0045782525007170-main.pdf-b702735e-6298-4556-b071-42a9b3572d78/full.md` and only read the sections needed by the active milestone.
- Follow the active phase gate in `research/Plan.md`. Do not skip from setup or smoke validation directly to the main optimization case.
- Keep reproduction bounded: `Case A -> Case B -> gradient check -> Case C`, 2D before 3D, forward validation before adjoint, adjoint before optimization, `2D damper` before any other paper-scale case.
- In this project, "complete the optimization reproduce process" means: finish `Case A`, `Case B`, the minimal sensitivity check, and `Case C = 2D damper`; it does not include `3D bumper`, `profiled sheet`, or full-paper parameter sweeps unless the user explicitly expands scope.
- After every meaningful change, update `research/Log.md`. If the scientific state changes, also update `research/Plan.md`. If the implementation state changes, also update `engineering/Code_Plan.md`.
