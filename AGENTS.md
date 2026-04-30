# AGENTS.md

## Objective
Reproduce, in a bounded and staged way, the code and main 2D findings of the paper `Multimaterial topology optimization for finite strain elastoplasticity: Theory, methods, and applications` inside this repository. Use JAX as the implementation stack, use the conda environment `jax_grad_top_v1`, and treat `jax-fem` as a read-only scaffold/reference unless the user explicitly authorizes changes outside this project.

## Environment
- Working directory: repository root
- Primary runtime: Python + JAX
- Preferred environment: `jax_grad_top_v1`
- Typical workflow:
  - activate or invoke `jax_grad_top_v1`
  - run the smallest relevant validation for the current round
  - record results in `research/Log.md`
- Primary code:
  - source implementation: `src/`
  - baseline / reference implementation: user-configured local `jax-fem` checkout (read-only reference)
- Allowed entrypoints (preferred order):
  - fast sanity checks:
    - `conda run -n jax_grad_top_v1 python -c "import jax; print(jax.__version__)"`
    - `conda run -n jax_grad_top_v1 python -c "import importlib.util as u; print({m:u.find_spec(m) is not None for m in ['jax_fem','meshio','petsc4py','gmsh']})"`
  - scripted runs:
    - project scripts under `src/`, called through `conda run -n jax_grad_top_v1 python ...`
    - read-only reference benchmark inside the user's local `jax-fem` checkout after dependencies are available
  - notebook or UI entrypoint:
    - structure/material co-design example notebook inside the user's local `jax-fem` checkout (read-only reference)
- Canonical config cases:
  - `configs/cases/`
- Output locations:
  - `results/`
  - `result/night_runs/`

## Scope rules
- Never modify protected raw data directories unless explicitly allowed.
- Never modify the external `jax-fem` reference repository from this project unless explicitly instructed.
- Never tune against the protected test set.
- Prefer config changes over hardcoded source edits.
- Do not overwrite the current best result, checkpoint, or artifact unless explicitly instructed.

## Night mode
- Night mode is optional and only for bounded local exploration after daytime agreement.
- Enter night mode only when the user explicitly requests it.
- Before any night task, read `research/Runbook_Night.md`.
- In night mode, do not change long-term research definition, milestone meaning, or protected files.
- Do not execute a night task until its manifest has been reviewed and explicitly armed by the user.

## Required workflow
1. Read:
   - `research/Spec.md`
   - `research/Plan.md`
   - `engineering/Code_Plan.md`
   - `research/Runbook.md`
2. Work only on the current milestone.
3. After every meaningful change:
   - run the smallest relevant validation
   - update `research/Log.md`
   - update `research/Plan.md` if the active scientific state changed
   - update `engineering/Code_Plan.md` if the active implementation plan changed
4. If validation fails, fix it or mark the run as blocked before continuing.

## Done when
- The success condition defined in `research/Spec.md` is met, or
- the current search budget is exhausted with a documented conclusion.
