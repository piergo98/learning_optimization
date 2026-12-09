# CLAUDE.md

Guidance for Claude Code when working in this repository. **Read `decisions.md` first**: it is the running log
of what was decided, why, and what was found (bugs, mismatches between Paper / OCSLC / Report, benchmark results).
Append to it whenever you make a non-trivial choice.

## Honesty and rigor (non-negotiable)

We have a goal, but we proceed rigorously. Never present something as working when it is not: report failures,
negative results, solver non-convergence, and empirical-vs-certified distinctions plainly (with the numbers).
Sampled estimates are not certificates; a test that was skipped is reported as skipped; a result that only holds
under a changed problem (e.g. different δmin or terminal cost) says so. If a claim in the Paper, a report or our
own notes turns out wrong, log it in `decisions.md`.

## Current roadmap

`report.tex` / `report.pdf` (**Working note**, Dec 2026: Lipschitz-bounded policy, stability of the
receding-horizon controller with optimized sampling, finite-grid certificate, safety filter) is the plan we
follow now. Its review (what is correct, what is not, measured constants) and the agreed steps 1–5 are in
`decisions.md`, section "2026-12-03 — Review of `report.tex`". Not to be confused with the older **Report**
(`nmpc_policy_report-1.pdf`) referenced elsewhere in `decisions.md`.

## What this project is

Research code (Univ. of Pisa, upstream `github.com/piergo98/learning_optimization`): train a neural network
x0 ↦ (u, δ) to solve the **non-uniform-time-sampling continuous-time CLQR** of the Paper
(`Optimal_Non_Uniform_Time_Sampling_in_Continuous_Time_Constrained_LQR.pdf`, Gori, …, Pannocchia, Garabini),
using the **analytic gradient** of the exact cost, and compare it with the Paper's model-based solver
(OCSLC + IPOPT, `github.com/piergo98/OCSLC`).

- N phases, piecewise-constant input u_i, durations δ_i; mode of phase i is `A[i % K], B[i % K]`.
- Cost (Paper Eq. 1a): `J = ½∫(xᵀQx + uᵀRu)dt + ½x(T)ᵀE x(T)`, computed exactly with Van Loan exponentials.
- Constraints (as in OCSLC, see decisions.md): `|u| ≤ 1`, `δ_i ∈ [1e-8, T/10]`, `Σδ = T`.
  Working-note variant: `pannocchia_problem(delta_min=0.01, terminal='lyapunov')` (defaults stay the Paper's).
- Default problem = Paper Sec. V-C ("Pannocchia" system): `pannocchia_problem(N=40)`.
- Training is unsupervised: loss = mean J(x0, decode(NN(x0))) over x0 sampled from `problem.x0_box`.
- The network output is mapped to a feasible schedule by `decode_schedule`: `u = tanh` box,
  `δ = δmin + (δmax−δmin)·sigmoid(b+ν)` with ν found by bisection so that Σδ = T (Report Eq. 6, implicit Jacobian Eq. 10).
  Option `decoder='clip'` (`--decoder clip`, Working note Sec. 4): `u = clip`, δ = projection onto the capped
  simplex. Preferred with the Lipschitz bound (decisions.md, step 3).

## Layout

| Path | Role |
|---|---|
| `src/optimal_control.py` | **Core.** `CLQRProblem`, `pannocchia_problem`, `CLQRTorch` (batched exact cost, `cost_and_grad` = analytic adjoint gradient), `clqr_cost(..., gradient='analytic'|'autograd')`, `decode_schedule`, and independent NumPy references `cost_numpy`/`rollout_numpy`. |
| `src/training.py` | `SwiLinNN` (holds `.problem`, `.ocp`; `.decode()`, `.policy()`), `train_neural_network(..., gradient=)`, `train_pannocchia` (`python -m src.training`), `load_trained`. Legacy `evaluate_cost_functional[_batch]` (bug fixed) and `evaluate_gradient_batch` (now delegates to the adjoint). |
| `src/terminal.py` | Working note Sec. 3: stage matrix, terminal condition check, decrease rate c, terminal-set level, rigorous reachable-set bound. `python -m src.terminal`. |
| `src/lipschitz.py` | Working note Sec. 4: Lipschitz-bounded (sandwich) MLP; `SwiLinNN(lipschitz_gamma=γ)`, CLI `--lipschitz`. Bound on the raw output w.r.t. the state divided by the box half-widths. |
| `src/certify.py` | Point 4a: certificates over the continuum of phase lengths (terminal condition, terminal level, E ≥ P∞) for Theorem 1 in the step-5 setting. `python -m src.certify --cost-level 25`. With `StateConstraints(cost_level=W)` the curvature bound is rigorous (`constraints.cost_state_bound`). |
| `src/closed_loop.py` | Working note Sec. 3/5: receding-horizon closed loop with variable sampling and the stability filter (shifted plan / zero-input fallback); logs W_k, ℓ_k. |
| `src/ocslc_baseline.py` | `OCSLCSolver`: the Paper's solver set up as in `OCSLC/examples/stable_sys_benchmark.py`, with offline/online timing. `ms` = built once (x0 is a parameter); `ss` = rebuilt per x0. |
| `src/validation.py` | `ModelValidator`: NN vs OCSLC at one x0, constraint check, comparison plot. |
| `src/switched_system_simulator.py` | ODE simulation; `simulate_mpc` = closed-loop replanning with a `SwiLinNN` (uses `policy`). |
| `src/switched_linear_torch.py` | Legacy `SwiLin` (float32, Taylor expm). Still used for `model.sys.A/B` and by old notebooks. Not used for training. |
| `benchmarks/benchmark_nn_vs_ocslc.py` | NN vs OCSLC benchmark (cost + time). Results in `benchmarks/results/<run>/`. |
| `benchmarks/closed_loop_benchmark.py` | Closed loop: network ± filter, uncontrolled, solver-based (subset). Needs a `terminal='lyapunov'` model. |
| `benchmarks/variant_eval.py` | Network variants on the Working-note problem: open-loop gap (51 states + 20 near the origin) and closed loop with/without filter. Use `--out` (default overwrites `working_note_variants`). |
| `benchmarks/step3_checks.py` | Solver-based checks: network vs fallback error along the closed loop (A); steepness of solver plans along lines (B). |
| `benchmarks/plot_results.py` | Plots for a benchmark run → `benchmarks/results/<run>/plots/`. |
| `benchmarks/architecture_sweep.py` | Network-size study (depth × width × activation), reuses the solver costs of `results/main`. |
| `examples/NN_MPC.py` | Closed-loop MPC with a trained checkpoint (`--model`). |
| `models/` | `<name>.pt` (state_dict) + `<name>.json` (architecture, problem, decoder, training settings). Load with `load_trained`. Old checkpoints (wrong cost) were deleted; they are in git history. |
| `data/optimal_params.mat` | Stored optimum for the Paper x0 with N = 80 (exact cost 12.72481). |
| `dump/` | Explainability notebooks written for the old softmax decoder and old checkpoints; need updating before use. |
| `tests/` | pytest. `test_optimal_control.py` checks the cost against ODE integration and the analytic gradient against autograd + finite differences. |

## Commands

Run everything **from the repo root** with the venv, and always unset `PYTHONPATH` (ROS Humble is on it here).

```bash
env -u PYTHONPATH venv/bin/python -m pytest --no-cov                              # all tests (~50 s)
env -u PYTHONPATH venv/bin/python -m src.training --hidden 128 128 --epochs 1500    # train (GPU if available)
env -u PYTHONPATH venv/bin/python -m src.validation --model models/<name>.pt        # NN vs OCSLC at Paper x0
env -u PYTHONPATH venv/bin/python -m benchmarks.benchmark_nn_vs_ocslc --models models/<name>.pt --n-test 50   # add --delta-min 0.01 --terminal lyapunov for Working-note models
env -u PYTHONPATH venv/bin/python -m benchmarks.closed_loop_benchmark --model models/<lyapunov model>.pt --t-final 20 --solver-states 3
env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m examples.NN_MPC --model models/<name>.pt
env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m benchmarks.plot_results benchmarks/results/main
venv/bin/tensorboard --logdir logs
```

## Memory safety (non-negotiable: the PC froze on 2026-12-03)

The machine has 31 GB RAM, only 2 GB swap, an 8 GB laptop GPU, and other things running (ROS, containerd,
desktop). On 2026-12-03 at 11:31 it froze and had to be rebooted right after three trainings were launched in
parallel; the kernel log just stops (no out-of-memory-killer entry), so the system thrashed before anything was
killed. Cause not pinned down (one Lipschitz training measured afterwards: ~1.2 GB RAM, 545 MB GPU, flat).
So, from now on:

- **Every heavy command runs under a hard memory cap**, so it is killed instead of freezing the PC:
  `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 env -u PYTHONPATH venv/bin/python ...`
  (trainings, benchmarks, closed-loop runs, solver batches, the full pytest suite). Raise the cap only after
  measuring the peak (`/usr/bin/time -v` → "Maximum resident set size").
- **Check `free -g` before launching**, and keep at least ~12 GB available after the new jobs' caps are summed.
- **At most 3 heavy jobs in parallel**, and never start new ones while an earlier batch is still running
  (`pgrep -af "src.training|benchmarks"` first). Measure one job with a few epochs before launching a batch.
- Avoid building huge tensors at once (e.g. Jacobians over a whole grid, `vmap` over thousands of points,
  certificate grids): chunk them, and estimate size (count × bytes) before running.
- When a job is killed by the cap, report it as such (with the measured peak) and reduce batch size or
  parallelism; don't simply raise the cap.

## Timing (online budget δ_min = 10 ms)

The CPU (i9-13900HX) is hybrid: cores 0–15 are performance cores, 16–31 efficiency cores. A one-thread job
lands on either, and a plan takes ~5 ms on a performance core but ~15 ms on an efficiency core (measured
2026-12-07, same code). **Pin every timing run to a performance core** (`taskset -c 2 ...`; parallel jobs on
different physical cores 2, 4, 6, ...) and run clean timings with nothing else running.
`torch.set_num_threads(1)` does not limit NumPy/SciPy: unpinned batch jobs used ~8 cores each (2026-12-09, three
jobs gave load 20). Launch parallel batch jobs with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.

## Gotchas

- **One cost, one decoder.** Training, validation, simulator and benchmark all go through
  `optimal_control.CLQRTorch` / `cost_numpy` and `SwiLinNN.decode`. Don't re-implement either inline (the old
  code had 6 decoder copies that disagreed, and a training cost with an extra factor ½ on the state terms).
- **Any change to cost/gradient must keep `tests/test_optimal_control.py` green** (ODE integral, autograd, FD).
- With the T/10 duration cap, N ≤ 10 makes the problem uniform or infeasible; `CLQRProblem` raises.
- Cost/gradient run in float64 (the Van Loan block has e^{−Aᵀδ}); the network itself is float32.
- **OCSLC** is pinned to `249a7eb` (the Paper's code). Its MS cost adds `−1e-7 Σ log δ`; its expm is a Taylor
  series. Always re-score solutions with `cost_numpy`. OCSLC's MS-Exp often stalls in IPOPT (dual infeasibility)
  and runs to `max_iter`; SS-Exp converges. See decisions.md.
- Importing `ocslc` prints an ASCII-art banner (`ocslc_baseline` suppresses it).
- `SwiLinNN.forward` returns `(output, activations)`; use `net.policy(x0)` to get a feasible schedule.
- Headless: `MPLBACKEND=Agg`. Figures go to `images/` (git-ignored).
- Removed on 2026-12-02 (recoverable from git history): `experiments/`, old docs describing the deleted
  `optimizers/` package, broken examples, the wrong analytic-gradient notebook, old checkpoints.
- `.gitignore` excludes `logs/`, `images/`, figures, `*.mat`, **`models/*`** (upstream 03ac68c: checkpoints are
  local only; their `.json` + `decisions.md` record how to retrain) and `**/results/` (result files we keep are
  added with `git add -f`).

## Conventions

- black, line length 100.
- Batch-first tensors: `u (B, N, m)`, `delta (B, N)`, `x0 (B, n)`.
- The upstream repo is shared with the author. `git pull --ff-only` before working; don't commit `venv/`.
