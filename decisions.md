# Decisions and work log

Running log of what we decided, why, and what we found. Newest entries at the bottom of each section.
Refs: **Paper** = Gori, De Benedittis, Pierallini, Angelini, Pannocchia, Garabini, *Optimal Non-Uniform
Time Sampling in Continuous-Time Constrained LQR* (`Optimal_Non_Uniform_Time_Sampling_in_Continuous_Time_Constrained_LQR.pdf`).
**Report** = *Direct Learning of Feasible Predictive Control Schedules* (`nmpc_policy_report-1.pdf`).
**OCSLC** = `github.com/piergo98/OCSLC`, the paper's reference implementation.

## Goal

Train a neural network x0 ↦ (u, δ) with the **analytic gradient** of the paper's cost, so that it solves the
**same problem as Sec. V-C of the Paper** (Pannocchia's stable 3-state system) online. Then benchmark optimal
cost and computation time against the model-based approach (OCSLC + IPOPT).

## 2026-12-02 — Environment

- `venv/` (Python 3.10, torch 2.9.1+cu128, RTX 4070 Laptop, i9-13900HX). Installed `.[dev,all]`, tensorboard, OCSLC.
- ROS Humble is on `PYTHONPATH` on this machine and breaks pytest/imports: always run with `env -u PYTHONPATH`.
- HSL (`libcoinhsl.so`, MA27) is available, so OCSLC's IPOPT uses MA27 like the authors' setup.

## 2026-12-02 — Bugs found in the repo (before alignment)

1. **Training cost ≠ Paper cost.** `evaluate_cost_functional[_batch]` (`src/training.py`) had two extra `0.5`
   factors (`S_N = ½Ê`, `S_j = ½T_j + ΦᵀS_{j+1}Φ`) on top of the final `½ x̂ᵀS₀x̂`. It computed
   `¼∫xᵀQx + ½∫uᵀRu + ¼x(T)ᵀEx(T)` = ½·J_paper(Q, **2R**, E). Verified against an independent ODE integration
   (paper cost 12.72481 at the stored optimum; buggy cost 6.46022). Every checkpoint in `models/` was trained
   on this wrong cost. `SwiLin.cost_function` (used in validation/tests) was correct, which hid the bug.
2. **Analytic gradient was wrong.** `evaluate_gradient_batch` (`src/training.py`, identical copy in
   `dump/analytical_gradient.ipynb`) is a placeholder ("simplified version"): 100–1300 % relative error vs autograd,
   and 10–100× slower (256×256 nested quadrature). Never validated in the notebook. Training used autograd, which
   is correct (3·10⁻⁸ vs finite differences).
3. `SwiLinNN.forward` returns `(out, acts)` since `b1ce86f`; validation/simulator/experiments were not updated
   (fixed). A debug `input()` in `simulate_mpc` blocked the MPC loop (commented out).
4. Experiments compared the buggy NN cost to CasADi's correct cost, making the NN look better than it was.
5. `dump/benchmark.ipynb` logs negative CasADi costs (e.g. −10644): failed solver runs reported as costs.

## 2026-12-02 — What the Paper's code (OCSLC) actually solves vs the Paper text

Source: `OCSLC/examples/stable_sys_benchmark.py` and `ocslc/switched_linear_mpc.py` at OCSLC HEAD `249a7eb`
(2026-05-07; file names match the Paper's examples, so HEAD = Paper code).

| Item | Paper text | OCSLC code | **Our choice** |
|---|---|---|---|
| A, B | Eq. (50) | same | same |
| Q, R, T, N | I₃, 0.1, 10 s, 40 | same | same |
| E (terminal) | "E ≥ 0" (not given in V-C) | CARE solution P(A,B,Q,R) | CARE solution |
| x̄0 | (1.344, −4.585, 5.647) | same | same (plus a training box, see below) |
| Input bounds | U polytope (Fig. 3: ±1) | `set_bounds(-1, 1, ...)` | \|u\| ≤ 1 |
| State bounds | X polytope | ±100 on every state (never active here) | none in the NN; ±100 kept in OCSLC; we check violations |
| δ lower bound | δmin = 10⁻⁸·T | 10⁻⁸ (absolute) | 10⁻⁸ (code) |
| **δ upper bound** | **not mentioned** | **T/10** | **T/10** — needed to reproduce the Paper's numbers |
| Σδ = T | yes | yes | yes |
| **Log barrier** | **not mentioned** | **−10⁻⁷ Σ log δ** in MS cost | not in NN loss (≤ 2·10⁻⁵ effect); costs re-evaluated without it |
| **Warm start** | convex CLQR QP on uniform grid | **discrete-LQR-like feedback rollout** on uniform grid (`K=(R+BᵀPB)⁻¹BᵀPA` with continuous-time P, not clipped to ±1) | we reproduce the code's warm start for the baseline |
| Matrix exponential | Van Loan, exact | truncated Taylor series (order from T only) | NN/benchmark scoring uses exact `expm` |

The δ ∈ [10⁻⁸, T/10] box is why the Report uses a sigmoid + bisection decoder: the Report followed OCSLC, not the
Paper text. With N = 40, T/N = 0.25 ∈ [10⁻⁸, 1], so the box is feasible and non-trivial.

## 2026-12-02 — Alignment decisions (implemented)

**D1. One exact cost.** New `src/optimal_control.py` (name taken from the Report). Per phase one Van Loan
exponential of the 2(n+m) block `[[−Āᵀ, Q̄],[0, Ā]]` with `Ā = [[A, B],[0, 0]]` gives Φ, Γ and
`∫e^{Āᵀs}Q̄e^{Ās}ds = [[L, M],[Mᵀ, K]]`; stage cost `½xᵀLx + xᵀMu + ½uᵀ(K + δR)u`, terminal `½x_NᵀE x_N`
(= Paper Theorem 1 / Prop. 1, = Report Eq. 4). Verified against ODE integration to 1e-10 (also with 2 modes).
Runs in float64 on GPU/CPU. Legacy `evaluate_cost_functional[_batch]` fixed (extra ½ removed) and tested
against it.

**D2. Analytic gradient = discrete adjoint** (Report Eq. 9; mathematically the same first derivative as Paper
Theorem 2, but needs no C/D/N matrices and no derivative of expm):
`p_N = E x_N; ∂J/∂u_i = Mᵀx_i + (K+δR)u_i + Γᵀp_{i+1}; ∂J/∂δ_i = ½(x_{i+1}ᵀQx_{i+1} + u_iᵀRu_i) + p_{i+1}ᵀ(A x_{i+1} + B u_i);
p_i = L x_i + M u_i + Φᵀp_{i+1}`. Wrapped in a `torch.autograd.Function`, so autograd only differentiates
the network and the decoder. Matches autograd to <1e-9 and central differences to 1e-6. One SGD step with the
analytic gradient gives the same weights as with autograd. Speed per training step (net 3-128-128-80, N=40):
GPU B=1024 **28.6 ms vs 90.9 ms (3.2×)**; CPU B=1024 93.5 vs 288 ms (3.1×).
Training uses `gradient='analytic'` by default; `'autograd'` is kept for comparison.

**D3. Decoder (constraints by construction).** `u = tanh` scaled to [u_lb, u_ub];
`δ = δmin + (δmax−δmin)σ(b+ν)`, ν by 100-step float64 bisection so that Σδ = T; backward uses the implicit
Jacobian `diag(w) − wwᵀ/1ᵀw` (Report Eq. 10; checked by finite differences). Replaces the old
`T·softmax(b − b_N)` which could not represent the δ ≤ T/10 cap of the Paper's code. One decoder
(`SwiLinNN.decode/policy`) is used everywhere (training, validation, simulator, benchmark).

**D4. Problem = Paper Sec. V-C as coded in OCSLC** (table above): N = 40, |u| ≤ 1, δ ∈ [1e-8, 1], E = CARE.
No state constraints in the NN (OCSLC's ±100 box is never active here; the benchmark checks it).

**D5. Training distribution.** The Paper only solves x0 = (1.344, −4.585, 5.647). For an online policy we need a
set of x0: uniform box `x1 ∈ [−2, 2], x2 ∈ [−6, 6], x3 ∈ [−6, 6]` (contains the Paper's x0 with margin).
Fresh 32768 samples every epoch (no fixed training set → no overfitting to samples), batch 1024, Adam lr 1e-3,
no weight decay, ReduceLROnPlateau on a fixed 1024-sample validation set, early stopping (patience 150).
This box is our choice, not the Paper's: change `pannocchia_problem().x0_box` if a different region matters.

**D6. Two architectures trained in parallel** (no hyper-parameter search yet): A = 3-128-128-80 ReLU,
B = 3-256-256-256-80 tanh, 1500 epochs max. Checkpoints now carry a `.json` with problem/decoder/architecture
(the Report criticized checkpoints without metadata).

**D7. OCSLC upgraded to HEAD `249a7eb`** (Paper code; `cost_function(R, x0)` now augments x0 itself).
`tests/test_cost_gradient.py` updated; it now also checks OCSLC and legacy SwiLin against `cost_numpy`.

**D8. Validation rewritten** (`src/validation.py`): old version had 5 decoder copies, 3 of them without the
`−b_N` shift used in training, and compared N=80 checkpoints with a hard-coded N=80 CasADi model. New version:
NN vs OCSLC SS-Exp at any x0, exact cost, constraint check, plot. The `.mat` ground truth (N = 80) is no longer
used for validation (models are N = 40); it is still used in tests as a cost check.

**D9. Legacy code left as is** (documented in CLAUDE.md): `experiments/` (1-state, 2-mode system that `SwiLinNN`
no longer builds; old softmax decoder), `dump/` notebooks, old `models/*.pt` without `.json` (trained on the wrong
cost, N = 80/10). Not deleted, so nothing of the author's is lost.

## 2026-12-02 — OCSLC behaviour on the Paper x0 (N = 40, HSL MA27, tol 1e-8, max_iter 5000)

| Method | J (exact) | IPOPT status | iterations | time |
|---|---|---|---|---|
| SS-Exp, LQR warm start | 12.724567 | Solve_Succeeded | 79 | build 3.0 s + solve 0.49 s |
| MS-Exp, LQR warm start | 12.724598 | **Maximum_Iterations_Exceeded** | 5000 | solve 30.6 s (build 1.5 s offline) |

Paper Fig. 3 reports J* = 12.7246 for both: **reproduced**. But MS-Exp reaches the optimal objective in ~50
iterations (0.2 s) and then stalls: primal infeasibility ~4e-5, dual infeasibility 0.6–7.5, μ = 2.5e-9, never
meeting tol. Likely cause: durations pushed to the 1e-8 bound + the −1e-7 Σlog δ barrier + Taylor expm. The
Paper's Fig. 5 shows MS-Exp as the fastest for large N, so either their runs converged with other settings or
the timing included non-converged runs; worth asking the authors.

## Benchmark protocol (implemented in `benchmarks/benchmark_nn_vs_ocslc.py`)

- Test set: Paper x0 + 50 x0 uniform in the training box (seed 12345, disjoint RNG from training).
- Methods: NN (forward + decoder), OCSLC SS-Exp with the Paper-code LQR warm start (rebuilt per x0, online =
  build + solve, = Paper Fig. 5 "total"), OCSLC MS-Exp (built once offline, online = solve), OCSLC SS-Exp
  warm-started with the NN schedule (Report Sec. 4.3: second initial guess).
- All costs re-scored with `cost_numpy` (exact). Solver runs count only with IPOPT success.
  `J_best(x0)` = min over successful solver runs = best known local optimum.
- Times: wall clock, single-threaded CPU for every method; NN also on GPU (single and batched).
- Reported: relative gap (%) to the Paper's solver and to `J_best`, # states where the NN is better than the
  solver (> 1e-6 relative), success counts, latency statistics.

## 2026-12-02 — Things in the Report that do not match the Paper / OCSLC / this repo

1. ~~It analyzed code that is not on GitHub.~~ **Corrected 2026-12-02 evening:** the author pushed that
   version to `main` at 16:40 (commit `2201a64`, "last gradient stuff from one year ago": `src/optimal_control.py`
   with `evaluate_cost` + `bounded_durations`, rewritten `training.py`/`validation.py`; `03ac68c` now ignores
   `models/`, `dump/`, `review_results/`, `reports/`). So the Report describes upstream `main`, not a phantom tree.
2. In that upstream version `evaluate_gradient_batch` does use autograd, as the Report says. It is correct but it is
   **not** an analytic gradient: training there differentiates through `matrix_exp` (our D2 is the analytic one).
   The upstream cost has no factor-½ bug. Its float32 + optional Taylor expm match OCSLC rather than the exact cost.
3. **Silent assumption δ ≤ T/10.** It treats δ ∈ [1e-8, T/10] as "the default bounds". That cap is in OCSLC's
   code, not in the Paper text (which only states δ ≥ δmin and Σδ = T). We follow the code (D4), but the Paper
   should state it.
4. **Its benchmark used a uniform grid.** The quoted numbers (mean/max gap 0.542/5.348 % for "the three-state
   N = 10 case") come from `review_results/review_benchmark.json` (not in the repo). By the Report's own
   remark, with N = 10 and δ ≤ T/10 every δ must equal 1: that case does not test non-uniform sampling at all.
   The protocol was also small (256 training / 12 test states). We do not reuse those numbers.
5. **Three different warm starts.** Paper text: convex CLQR QP on a uniform grid. OCSLC code: LQR-like rollout
   with continuous-time P in a discrete-time gain formula, not clipped to |u| ≤ 1. Report: "zero/uniform and
   NN" guesses. We use the OCSLC code (that produced the Paper's numbers) and the NN guess.
6. Correct and useful parts we adopted: the cost formulas (Eq. 4–5), the adjoint gradient (Eq. 9), the decoder
   and its Jacobian (Eq. 6, 10), the remarks that OCSLC uses a Taylor expm and a −1e-7 Σlog δ barrier, and its
   caveats (no state constraints in the NN, no stability guarantee, training stationarity ≠ OCP optimality,
   novelty vs DPC / DC3 / LML must be argued).

**D10. Training length.** First runs (1500 epochs max) plateaued at epoch ~200 (val loss change < 1e-5 after
that; early stopping never fired because each ~1e-6 improvement reset patience). Stopped at epochs 430/392 and
re-ran with the same seeds for 300 epochs.

## 2026-12-02 — Benchmark results (`benchmarks/results/main/`, plots in `plots/`)

Problem: Paper Sec. V-C, N = 40. 51 initial states (Paper x0 + 50 uniform in the training box, seed 12345).
Networks trained 300 epochs with the analytic gradient (~9.5 min each on the RTX 4070, two in parallel).
Cost gap = (J − J_best)/J_best, where J_best = best successful solver run for that state. Times are medians per
state, one CPU thread unless stated.

| Method | Cost at Paper x0 | Gap mean / median / max [%] | Converged | Time per state |
|---|---|---|---|---|
| Network 3×256 tanh (153k parameters) | 12.72764 | 0.072 / 0.040 / 0.60 | always feasible | 1.37 ms CPU; 0.082 ms in a GPU batch of 51 |
| Network 2×128 ReLU (27k parameters) | 12.72822 | 0.157 / 0.089 / 0.85 | always feasible | 1.44 ms CPU |
| Solver, single shooting, Paper warm start | 12.72457 | 0.010 / 0.001 / 0.098 | 51/51 | 3.32 s (rebuild 3.0 s + solve 0.34 s) |
| Solver, multiple shooting, Paper warm start | 12.72460 | 0.030 / 0.013 / 0.71 | **36/51** (15 hit 5000 iterations) | 1.03 s solve (up to 30 s); 1.5 s one-off build |
| Solver, single shooting, warm start from network | 12.72428 | 0.007 / 0 / 0.15 | 51/51 | 3.22 s (solve 0.32 s, 46 iterations vs 53) |

Findings:
- The network is ~2400× faster than the Paper's procedure (1.4 ms vs 3.3 s), ~250× faster than the solve
  alone (0.34 s), and ~40 000× faster per state when states are batched on the GPU, at a mean cost gap of 0.07 %.
- **"Better than the local optimum"**: the network alone beat the Paper's solver on 1/51 states (by 0.016 %);
  it never beat the best solver run. But warm-starting the solver from the network gave a **lower cost than the
  Paper's warm start on 31/51 states** (up to 0.098 %): the problem has several local optima and the network
  points the solver to better ones. That (network + short solve) is the defensible version of the claim.
- Network gaps are largest (0.3–0.85 %) for initial states with small optimal cost (near the origin). Cause:
  the training loss is the mean of absolute costs, dominated by large-cost states. Candidate fix: normalize
  each state's cost (e.g. by the unconstrained LQR cost x0ᵀPx0/2) in the loss.
- Single GPU evaluation (4.1 ms) is slower than CPU (1.4 ms): the 100-step bisection launches many tiny GPU
  kernels. Batched GPU evaluation is the fast path. Fewer bisection steps or Newton steps would cut CPU time too.
- Multiple shooting (the Paper's recommended method) failed to converge on 15/51 states with the Paper's
  settings; its median solve (1.03 s) is slower than single-shooting solve (0.34 s) here.

## 2026-12-02 — Network-size study: prepared, to run 2026-12-03

Script: `benchmarks/architecture_sweep.py` (not run yet, by request). Trains one network per configuration with
the same settings as above (300 epochs, analytic gradient), scores it on the same 51 states reusing the solver
costs in `results/main/per_state.json` (no new solver runs), measures CPU time, and re-trains the best 4 with two
more seeds. Output: `benchmarks/results/arch_sweep/results.csv` + `plots/gap_vs_size_and_time.png`. Resumable.
- `--preset quick`: depth {2, 3} × width {64, 128, 256} × activation {ReLU, tanh} → 12 + 8 seed runs, ~2–3 h.
- `--preset full`: depth {1, 2, 3, 4} × width {32, 64, 128, 256} × {ReLU, tanh, ELU} → 48 + 8 runs, ~6–9 h
  (better overnight).
Don't run solver benchmarks at the same time (CPU timings would be disturbed).

## 2026-12-02 — Clean-up (on branch, recoverable from git history)

Removed: `experiments/` (other system, old decoder), `QUICKREF.md`, `INSTALL.md`, `NEURAL_NETWORK_EXAMPLES.md`,
`src/README.md`, `src/PYTORCH_README.md` (all describe the deleted `optimizers/` package),
`examples/torch_example.py`, `examples/switched_system_examples.py` and the simulator's `__main__` (non-existent
APIs), `dump/analytical_gradient.ipynb` + `dump/visualizing_gradients.py` (wrong gradient),
`dump/benchmark.ipynb` (failed solver runs reported as costs), the 8 old checkpoints (wrong cost).
Kept: `dump/franci.ipynb`, `dump/visualizing_what_net_learns.ipynb` (explainability ideas; need porting to
`net.policy` and new checkpoints), `data/optimal_params.mat` (used by tests), legacy `SwiLin` (used by the simulator).
README rewritten (installation merged in).

## Next steps (proposed)

1. Run the network-size study (quick preset first).
2. Relative-cost loss to fix the larger gaps near the origin; compare with the current loss.
3. Closed-loop receding-horizon comparison network vs solver (the Paper leaves closed loop as future work).
4. Other Paper benchmarks: stiff system (Sec. V-A) and cart-pole with state constraints (Sec. V-B) — the latter
   needs a way to handle state constraints in the network.
5. Ask the authors: the δ ≤ T/10 cap and log barrier not in the Paper; multiple-shooting convergence; warm start.

## 2026-12-02 — Merge with upstream `main` (2201a64, 03ac68c)

Branch `analytic-gradient-benchmark` = our work + merge of `origin/main`. Conflicts in `src/optimal_control.py`,
`src/training.py`, `src/validation.py`: kept ours (superset: analytic gradient, float64, tests, benchmark,
metadata) and re-added upstream's public functions `matrix_exp`, `evaluate_cost`, `bounded_durations` to
`src/optimal_control.py` (test `test_upstream_compat_functions_agree`). Method names `decode`/`policy` were
already identical. Upstream `SwiLinNN(system=..., control_bounds=..., duration_bounds=...)` arguments are
replaced by `problem=CLQRProblem(...)`. Adopted upstream `.gitignore`: trained models (`models/`) are no longer
pushed; only the small benchmark outputs (`benchmarks/results/main/{summary.json, per_state.csv, plots/}`)
are force-added. Re-create models with `python -m src.training` (settings in `decisions.md` D5–D6, D10).

## 2026-12-03 — Review of `report.tex` (Lipschitz-bounded policy + stability certificate)

Checks run on the trained 3×256 tanh network (4096 uniform x0 in the training box; scripts were throw-away):
- **Terminal cost.** E = CARE with K = −R⁻¹BᵀE does **not** satisfy the report's terminal condition (Eq. termLMI)
  for any δ > 0 (max eigenvalue +5e-5 at δ = 0.01, +6.8 at δ = 1): zero-order hold is worse than continuous
  feedback. For this stable A, K = 0 with E = Lyapunov solution of AᵀE + EA + Q = 0 satisfies it with equality
  for every δ (eig E: 0.39, 0.70, 5.0 vs CARE 0.13, 0.39, 1.62). Adopting it changes the problem vs the Paper.
- **Decrease of the network's own cost** Δ(x) = V(F(x)) − V(x): negative on all samples, Δ/V ∈ [−0.72, −0.02].
- Empirical Lipschitz of x ↦ (u, δ): median 2.6, max 8.1. δ₀ ∈ [0.010, 0.47]. F(x) leaves the box for 6 % of x.
- **Certificate grid size.** With the report's composed constants (L_Δ = L_V(1+L_F), sampled sups: L_V = 27,
  L_F = 477, L_Δ ≈ 1.3e4) the covering radius is h ≈ 1e-6 → ~1e19 grid points: impossible. With the sampled
  local slope of Δ (max 2.9) h ≈ 0.25–0.45 → 4e3–2.5e4 points, i.e. a training-sized grid. The certificate is
  practical only with tight per-cell bounds on Lip(Δ), which must be certified (not sampled).

**Plan agreed after the review (2026-12-03):**
1. δmin = 0.01 (physical) and terminal cost E = Lyapunov solution (zero terminal feedback); retrain and re-run
   the benchmark (the solver must use the same E and δmin).
2. Online safety filter (report Sec. 5, "Fallback") in the closed-loop simulation. In steps 1–4 it is a
   **stability** filter: no state constraints are active (terminal set contains the box with K = 0, E = Lyapunov),
   so it only checks the cost decrease J(network plan) ≤ J(shifted previous plan). In step 5 the same filter
   also checks state-constraint feasibility.
3. Lipschitz-bounded (sandwich) network with bound ≈ 10; keep our sigmoid + bisection decoder.
4. Rigorous per-cell certificate. Training grid = coarsest level of the certification grid (jittered grid for the
   cost term, grid nodes for the decrease penalty); refined failing cells are fed back into training.
5. **After steps 1–4: hard state constraints in the network output.** Decided 2026-12-03: apply it first to
   Pannocchia's system (Sec. V-C), then to the cart-pole. Its ±100 box is never active, so step 5 needs tighter,
   active state limits chosen by us (to be stated as our choice, not the Paper's). Two candidates, to compare:
   - *Radial (gauge-like) map on the joint plan (u, δ):* latent cube → direction d; bisection along the ray
     c(x₀) + t·d for the first active constraint (node states, terminal set, input, durations). Always feasible;
     differentiable through the active constraint (implicit function rule). Bijective only if the feasible set
     is star-shaped around c(x₀) (it is not convex in δ). Needs a strictly feasible interior plan c(x₀) (zero
     input for stable A; shifted previous plan online). About 20 rollouts per evaluation.
   - *Differentiable projection layer (quadratic program):* δ from the current decoder, then project u onto
     the polytope {node states, terminal set, |u| ≤ 1}, which is affine in u once δ is fixed (exact). Leaves
     already feasible outputs unchanged; can be infeasible for the network's δ (would need slacks).
   Until then: constraint penalties in the loss + the online safety filter.
   **Assessment (2026-12-03):** the radial map is correct (feasible by construction) but needs a strictly
   feasible interior plan c(x₀) and distorts outputs that are already feasible. The projection layer is the
   preferred first try: it only needs a non-empty feasible set, leaves feasible outputs unchanged, is exact
   with δ fixed inside the layer (the network still outputs u and δ jointly, training stays end to end), and is
   small (N = 40: ~40 variables, ~240 inequalities). Its caveat: infeasible for some network δ → slacks.
   Importance of constraint verification: low for Sec. V-C (limits inactive), a hypothesis of both stability
   theorems of the report, high for the cart-pole and for any publication. The online safety filter is the
   cheapest guarantee; a hard output layer then reduces fallbacks rather than being needed for safety.

## 2026-12-03 — Step 1.1 and 1.2 done (problem options, terminal ingredients)

**1.1 Problem options.** `pannocchia_problem(N, delta_min=1e-8, terminal='care')`: defaults = Paper/OCSLC
(unchanged, test `test_default_problem_is_unchanged`). `terminal='lyapunov'` gives E from AᵀE + EA + Q = 0 and
K_term = 0. `CLQRProblem` has new fields `terminal`, `K_term`. Training: `--delta-min`, `--terminal`; both saved
in the checkpoint `.json` (old checkpoints without the key load as the Paper problem). OCSLC hard-codes the
duration box [1e-8, T/10]; `OCSLCSolver._build` now overwrites `lb_opt_var`/`ub_opt_var` (IPOPT reads them at
solve time). Choice: the solver's LQR warm start keeps using the CARE solution (= Paper warm start) whatever the
terminal cost.

Solver (single shooting, Paper warm start) at the Paper x0, N = 40, all `Solve_Succeeded`:

| δmin | terminal | J (exact) | min δ | durations at δmin |
|---|---|---|---|---|
| 1e-8 | CARE (Paper) | 12.724567 | 2.1e-5 | 0 |
| 0.01 | CARE | 12.724645 (+0.0006 %) | 0.01 | 1 |
| 0.01 | Lyapunov | 12.725211 (+0.005 %) | 0.01 | 1 |

Only one x0 so far; the 51-state benchmark (step 1.3) is still to do.

**1.2 `src/terminal.py`** (tests: `tests/test_terminal.py`), for δmin = 0.01, Lyapunov terminal:
- Terminal condition: holds with **equality for every δ** — exact (identity L(δ) = E − e^{Aᵀδ}Ee^{Aδ}), also
  checked on a 200-point grid (max eigenvalue 2e-15). With CARE it fails on the whole grid (max +6.8 at δ = 1).
- Decrease rate c = λmin(S(δmin)) = **0.00975**; exact, since S(δ) is non-decreasing in δ. With δmin = 1e-8,
  c = 1e-8.
- Terminal set: largest α with {xᵀEx ≤ α} inside the ±100 state box is 4006 (K = 0, so no input condition).
- Rigorous reachable-set bound: for every x0 in the training box, every |u| ≤ 1 and any durations,
  ‖x(t)‖_E ≤ 8.06 + 13.97 = 22.04 for all t ≥ 0 (decay rate λmin(Q)/(2λmax(E)) = 0.1). 22.04² = 486 ≤ 4006, so
  **the terminal constraint and the ±100 state limits can never be active** from the training box: the
  constrained problem of the Working note equals the unconstrained one there (at least for the network
  sampling box; Ω_β etc. still to be defined).

## 2026-12-03 — Step 1.3 done: retrained networks and open-loop benchmark on the Working-note problem

Problem: Pannocchia, N = 40, δ ∈ [0.01, 1], terminal = Lyapunov (K = 0). Networks retrained with the same
settings as before (300 epochs, seed 0, analytic gradient; 575 s each, two in parallel on the GPU):
`models/pannocchia_N40_lyapunov_dmin0.01_{tanh_256x256x256,relu_128x128}`. Benchmark: same 51 states,
`benchmarks/results/working_note_step1/` (plots in `plots/`). Gaps vs the best successful solver run, in %.

| Method | Paper x0 | gap mean / median / max | converged | time per state (median) |
|---|---|---|---|---|
| Network 3×256 tanh | 12.727794 | 0.083 / 0.043 / 0.707 | always feasible | 1.3 ms CPU |
| Network 2×128 ReLU | 12.728972 | 0.152 / 0.086 / 0.900 | always feasible | 1.3 ms CPU |
| Single shooting, Paper warm start | 12.725211 | 0.016 / 0.002 / 0.336 | 51/51 | 2.9 s |
| Multiple shooting, Paper warm start | 12.724726 | 0.017 / 0.008 / 0.097 | 43/51 | 1.13 s |
| Single shooting, network warm start | 12.724577 | 0.007 / 0 / 0.147 | 51/51 | 2.8 s |

- Network accuracy is essentially unchanged by the problem change (tanh 0.083 vs 0.072 % mean gap before).
- Multiple shooting: 43/51 "success" = 24 Solve_Succeeded + 19 Solved_To_Acceptable_Level (CasADi counts both;
  same rule as the old run, which had 36/51 = 27 + 9). Still 6 Maximum_Iterations_Exceeded and 2
  Restoration_Failed (before: 8 and 7). So δmin = 0.01 **reduces but does not remove** the stalls. All returned
  plans have Σδ = T to 1e-14 and are re-scored with the exact cost.
- Network warm start beats the Paper warm start on 30/51 states (31/51 before).

## 2026-12-03 — Step 2: closed loop with the stability filter (`src/closed_loop.py`)

Implementation (nominal, exact model): fallback = cheaper of the shifted plan and the zero-input plan
(J = ½xᵀEx exactly); a candidate (network or solver plan) is applied only if its exact cost is ≤ the fallback's.
Tests (`tests/test_closed_loop.py`): J(shifted plan; x_{k+1}) = W_k − ℓ_k to machine precision (equality,
as the Lyapunov terminal cost predicts); W_{k+1} ≤ W_k − ℓ_k and W_k ≤ ½x_kᵀEx_k at every step with random
candidates; without the filter random plans do violate the decrease (the test is not vacuous).

Benchmark `benchmarks/closed_loop_benchmark.py`, t_final = 20 s, 51 states, tanh network
(`benchmarks/results/working_note_step2/closed_loop.json`):

| Method | closed-loop cost (mean) | Lyapunov violations | steps / state | final ‖x‖ max |
|---|---|---|---|---|
| Network + filter | 6.4094 | 0 / 4090 steps | 81 | 5e-3 |
| Network alone | 6.4219 | decrease violated 9127 / 10123 steps (all 51 states); W > ½xᵀEx 850 | 201 | 3e-2 |
| Uncontrolled (u = 0) | 9.6748 | 0 | 80 | 0.28 |
| Solver (multiple shooting, warm start = network) + filter, 3 states | 12.7267 / 4.4966 / 1.7245 | 0 | 110 | 5e-5 |
| Network + filter, same 3 states | 12.7278 / 4.4989 / 1.7263 (+0.01 / +0.05 / +0.10 %) | 0 | 81 | 3e-3 |

Σℓ ≤ W_0 holds for every state with the filter (guaranteed), not for the network alone.

**Honest reading: the guarantee works, but the network contributes little in closed loop.**
- The filter accepts the network plan in only **2.1 %** of the steps. By cost level W: 28 % accepted for W ≥ 1,
  1.6 % for 0.1 ≤ W < 1, **0 %** below 0.1. Most steps are spent near the origin, so the closed loop mostly runs
  the shifted plan, i.e. the first network plan continued in open loop. In the nominal case that is fine
  (cost within 0.1 % of the solver-based loop), but it is not a feedback controller doing the work.
- Cause near the origin: **the network has no equilibrium at x = 0**: net(0) gives |u| up to 0.26 and
  J = 0.0012 > 0. So near the origin its plan always costs more than doing nothing, and without the filter the
  state does not converge to 0 (‖x(20)‖ up to 3e-2, decrease violated almost everywhere). This also explains the
  larger open-loop gaps near the origin found before.
- Away from the origin, rejections happen because the shifted plan is already near-optimal (nominal model) and
  the network's 0.05–0.1 % error is larger than what re-planning gains.
- Candidate fixes (not decided): (a) force u = 0 at x = 0 by construction, e.g. u-logits f(x) − f(0) (tanh(0) = 0,
  Lipschitz bound unchanged); (b) relative-cost loss (cost / ½xᵀEx) so the network is accurate near the origin;
  (c) accept the network when it is within a margin of the fallback — NOT allowed, it breaks the guarantee.
- Timing: network 2 ms per step for the batch of 51 (single CPU thread); filter (3 exact costs) ~20 ms per step
  for the batch of 51 (≈ 0.4 ms per state); solver 387 ms per step per state.

## 2026-12-03 — Fixes for the network near the origin (tested on the unbounded tanh 3×256 network)

Options added: `SwiLinNN(zero_u_at_origin=True)` (input logits f(x) − f(0) ⇒ u(0) = 0 exactly; durations free;
needs a symmetric input box) and `train_neural_network(loss_type='relative')` (loss = mean J / (½x0ᵀEx0), i.e.
cost relative to the zero-input plan). CLI: `--zero-u-at-origin`, `--loss relative`. Saved in the `.json`.
Three runs, same settings as before (300 epochs, seed 0; ~850 s each, three in parallel). Evaluation:
`benchmarks/variant_eval.py` → `benchmarks/results/working_note_variants/variants.json`. "Near origin" = 20 extra
states x0 = s·v, s log-uniform in [0.01, 0.3] (solver: single shooting, 20/20 Solve_Succeeded). Gaps vs solver, %.

| Variant | gap 51 states mean / max | gap near origin mean / max | closed loop + filter: cost, accepted | network alone: decrease violated, ‖x(20)‖ |
|---|---|---|---|---|
| baseline | 0.083 / 0.71 | 64.6 / 281 | 6.4094, 2.1 % | 90 %, 3e-2 |
| zero u at origin | 0.078 / 0.46 | 17.9 / 66 | 6.4093, 13.7 % | 14 %, 7e-7 |
| relative loss | 0.069 / 0.29 | 2.4 / 12.9 | 6.4088, 6.3 % | 92 %, 6e-3 |
| both | 0.068 / 0.32 | **1.9 / 5.9** | 6.4089, 7.1 % | 48 %, 6e-6 |

Findings:
- Both fixes help open loop; the relative loss is what fixes accuracy near the origin (65 % → 2 %); the zero-u
  construction gives the exact equilibrium (without it u(0) = 0.045 even with the relative loss). Combined is
  best near the origin; far from it all variants are similar (differences ≤ 0.015 % mean, one seed only).
- Closed-loop cost is the same for all (6.409 ± 0.001): it is dominated by the first plan.
- **Acceptance by the filter stays low (6–14 %).** Not structural: the solver's plans were accepted in 95 % of the
  steps (step 2, 3 states). Re-planning does improve on the shifted plan, but by less than the network's error
  (~0.05 %). With the relative loss acceptance at W ≥ 0.1 rose from 2–28 % to 23–36 %.
- "Network alone" with zero u at origin converges to the origin (‖x(20)‖ ≤ 7e-7), but still violates the
  report's decrease condition W_{k+1} ≤ W_k − ℓ_k in 14–48 % of the steps, so it has no guarantee without the filter.
- Idea, not tested: polish the network plan by solving for u with the network's δ fixed — a convex quadratic
  program with box bounds (40 variables) — to close the 0.05 % gap cheaply and raise acceptance.
- Recommendation for step 3: use zero_u_at_origin + relative loss. (Single seed; differences between the
  last two variants far from the origin are within noise.)
