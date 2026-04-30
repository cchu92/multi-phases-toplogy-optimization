# Claude Code Main Task

Use this repository as the working project root.

Read first:
- `AGENTS.md`
- `research/Spec.md`
- `research/Plan.md`
- `engineering/Code_Plan.md`
- `research/Runbook.md`

## Mission
- Reproduce the paper's core optimization pipeline in JAX within the current repository.
- In this project, "complete the optimization reproduce process" means:
  - complete `Case A` material-point validation;
  - complete `Case B` small 2D forward validation;
  - complete a minimal gradient / sensitivity check;
  - complete `Case C = 2D damper` as the main optimization reproduction case;
  - document covered scope, uncovered scope, and likely sources of discrepancy.

## Hard Constraints
- Use only the conda environment `jax_grad_top_v1`.
- Do not create or switch to another environment unless the user explicitly approves it.
- Do not modify `data/**`.
- Treat the user's local `jax-fem` checkout as read-only.
- Do not install new dependencies unless the user explicitly approves it.
- Read only the paper sections needed by the active phase. Prefer:
  - `data/1-s2.0-S0045782525007170-main.pdf-b702735e-6298-4556-b071-42a9b3572d78/full.md`

## Project Boundary
- Follow this order strictly:
  - `Case A -> Case B -> gradient check -> Case C`
- The main reproduction case is fixed to:
  - `Case C = 2D damper`
- This project does not currently include:
  - `3D bumper`
  - `profiled sheet`
  - full-paper parameter sweeps
  - full cost / mass / CO2 scan
  - all paper figures or all application cases

## Phase Gates
- Phase 0: setup/document freeze
  - done when: project memory, permissions, environment policy, and smoke path are consistent
- Phase 1: `Case A` material-point validation
  - done when: finite-strain elastoplastic state update runs, isochoric plastic flow has numerical evidence, and results stay finite
- Phase 2: `Case B` small 2D forward
  - done when: a history-dependent 2D forward case runs stably with saved outputs
- Phase 3: gradient / sensitivity check
  - done when: the optimization gradient pipeline passes a minimal numerical check
- Phase 4: optimization skeleton
  - done when: a toy 2D optimization loop decreases the objective and evolves the design field reasonably
- Phase 5: `Case C = 2D damper`
  - done when: the main optimization case runs to the planned stopping point and produces a concise comparison against the paper

## Execution Rules
- Do not skip phases.
- Do not start `Case C` before `Case A`, `Case B`, and the gradient check are documented as complete.
- After every meaningful change:
  - run the smallest relevant validation;
  - update `research/Log.md`;
  - update `research/Plan.md` if scientific state changed;
  - update `engineering/Code_Plan.md` if implementation state changed.
- If a phase is blocked, document the blocker clearly before moving on.

## Expected Deliverables
- Stable scripts or configs for:
  - `Case A`
  - `Case B`
  - gradient / sensitivity check
  - `Case C`
- Outputs under `results/` that are easy to inspect and compare
- A bounded final reproduction summary that states:
  - what was reproduced;
  - what was not reproduced;
  - what remains blocked or intentionally out of scope

## Start Rule
- Your first action is to confirm the current phase gate from `research/Plan.md`.
- Then continue from the earliest incomplete phase.
