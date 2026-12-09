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
- **Decision (2026-12-03):** the input re-optimization idea is discarded: we do not separate the optimization of
  durations and inputs, and the filter-acceptance issue is an intermediate step; the goal is step 3. Step 3 uses
  zero_u_at_origin + relative loss.

## 2026-12-03 — PC freeze while launching step 3 trainings; memory-safety rules

At 11:31 three trainings of the Lipschitz-bounded network (step 3, bounds γ = 10, 30, 100; tanh 3×256,
zero_u_at_origin + relative loss) were launched in parallel and the PC froze (hard reboot). Their logs are
empty; the system log stops at 11:31:08 with no out-of-memory-killer entry. The exact launch command was lost.
Measured after the reboot, under a cap: one such training uses ~1.2 GB RAM (1.6 GB RSS) and 545 MB GPU, flat
over 40 epochs; `tests/test_lipschitz.py` peaks at 1.1 GB. So the three runs alone (~5 GB) do not explain a
31 GB saturation: **cause not determined.** Rules added to CLAUDE.md ("Memory safety"): hard per-job cap with
`systemd-run --user --scope -p MemoryMax=… -p MemorySwapMax=0`, check free memory first, ≤ 3 heavy jobs.

## 2026-12-03 — Step 3: Lipschitz-bounded networks (sandwich layers, `src/lipschitz.py`)

`SwiLinNN(lipschitz_gamma=γ)` / `--lipschitz γ`: sandwich MLP (Wang & Manchester 2023), bound
‖f(x_a) − f(x_b)‖₂ ≤ γ ‖(x_a − x_b)/s‖₂ on the **raw network output** (before the decoder), s = box half-widths;
guaranteed by construction for any parameters (tests in `tests/test_lipschitz.py` only falsify it).
Runs: tanh 3×256, zero_u_at_origin + relative loss, 300 epochs, seed 0, γ ∈ {10, 30, 100}, three in parallel
under a 4 GB cap each (1034 s each; whole-PC peak 6.7 GB). Evaluation: `benchmarks/variant_eval.py` → `benchmarks/results/working_note_lipschitz/variants.json` (same states
as the previous entry). Sampled slope = spectral norm of the Jacobian of the raw output w.r.t. the normalized
state at 2000 uniform states (sampled, not certified).

| Network | sampled slope median / max | gap 51 states mean / max % | gap near origin mean / max % | filter accepts | network alone: decrease violated, ‖x(20)‖ |
|---|---|---|---|---|---|
| unbounded (zero_rel) | 24.5 / 64.3 | 0.068 / 0.32 | 1.9 / 5.9 | 7.1 % | 48 % (6407/13284), 6e-6 |
| γ = 10 | 8.7 / 9.2 | 0.69 / 3.3 | 8.3 / 15.8 | 29.2 % | 85 % (5231/6163), 1.4e-3 |
| γ = 30 | 18.6 / 22.8 | 0.116 / 0.61 | 6.3 / 31.1 | 23.8 % | 13 % (1127/8483), 3.5e-6 |
| γ = 100 | 28.9 / 38.1 | 0.087 / 0.74 | 5.7 / 24.7 | 9.6 % | 19 % (1955/10357), 2.5e-6 |

Closed-loop cost with filter: 6.4089 / 6.4303 / 6.4110 / 6.4096.
Findings:
- The unbounded network is steeper than the report's suggested γ ≈ 10 (sampled max 64 on the raw output), so
  γ = 10 is active (slopes pinned near 9) and costs 10× in open-loop gap (0.07 % → 0.69 %).
- γ = 30 is close to unbounded far from the origin (0.12 %) and has the fewest decrease violations alone (13 %).
- **Near the origin all bounded networks are worse (5.7–8.3 % vs 1.9 %), even γ = 100 whose bound is never
  reached (max 38).** So the loss there comes from the parameterization / training (300 epochs, same lr), not only
  from the bound. One seed each; not yet separated.
- Filter acceptance rises (7 % → 24–29 %) with γ = 10, 30; reason not analyzed (smoother plans closer to the
  shifted one is a guess, not checked).

### 2026-12-03 — Follow-ups on step 3 (in progress)

- Longer training running: unbounded, γ = 30, γ = 100, 1000 epochs, patience 300 (tags `*_e1000`), to tell
  whether the near-origin loss of the bounded networks is a training-length effect.
- **Filter acceptance (closed loop with filter, 51 states, 20 s; analysis script was throw-away):**
  - 60–70 % of closed-loop steps are at W < 1e-3, i.e. near the origin, where the networks' error is 2–8 %
    while the fallback (shifted earlier plan, built when far from the origin) is close to optimal. Acceptance
    therefore measures mostly near-origin behaviour, and it is **not** an accuracy measure: γ = 10 has the highest
    acceptance (29 %) and the worst closed-loop cost (6.4303 vs 6.4089).
  - Across networks acceptance follows the length of the proposed first interval: median δ0 = 0.074 / 0.100 /
    0.120 / 0.164 s (unbounded / γ 100 / 30 / 10) vs acceptance 7 / 10 / 24 / 29 %. Within each network δ0 is
    almost constant (≥ 97 % of steps in [0.05, 0.2)), so this is a correlation, not shown to be causal.
  - Self-consistency: after an accepted step (fallback = the network's own previous plan shifted) the network
    is accepted again in 73 % of steps for γ = 30, 36 % for γ = 100, 21 % unbounded, 3.7 % for γ = 10. γ = 10
    is accepted mostly after rejected steps (39 %): unexplained.
  - Not yet done: solver costs at sampled closed-loop states, to measure the error of the network and of the
    fallback w.r.t. the optimum (decisive for the explanation).
- **Slope of the plan vs of the raw output** (finite differences, normalized state, 1000 states × 4 directions):
  median / max: unbounded raw 17.3/58.6, plan 3.8/30.7 (u 3.3/30.4, δ 1.4/6.7); γ = 10 raw 8.3/9.1, plan
  3.3/7.9; γ = 30 raw 15.9/22.4, plan 4.0/16.5; γ = 100 raw 21.2/37.7, plan 4.1/25.3. 7–16 % of inputs have
  |u| > 0.99. The bound constrains the raw output; the tanh/sigmoid decoder compresses it, and saturated inputs
  need large raw values (tanh is flat there), so the raw slope needed exceeds the plan's slope.
- **Longer training does not help (1000 epochs, patience 300; `benchmarks/results/working_note_lipschitz_e1000/`).**
  All three stopped early (unbounded 478, γ = 30 at 471, γ = 100 at 771 epochs); validation loss flat from
  epoch ~200 (changes in the 6th–7th digit). Evaluation identical to the 300-epoch networks (γ = 30: near origin
  6.41 % vs 6.34 %; γ = 100: 5.70 % vs 5.74 %; unbounded 1.92 % both). The near-origin loss of the tanh-decoded
  bounded networks is therefore not a training-length effect (with this learning-rate schedule).
- **Filter acceptance explained (`benchmarks/step3_checks.py --part A`, `acceptance_vs_solver.json`).** 8 visited
  states per W level per network, solver single shooting (best of LQR / network warm start), 160/160 solved
  (local optima, not certified global). Median error w.r.t. the solver, network / fallback:

  | W level | unbounded | γ = 10 | γ = 30 | γ = 100 |
  |---|---|---|---|---|
  | ≥ 1 | 0.08 / 0.16 % | 2.3 / 0.77 % | 0.34 / 0.16 % | 0.15 / 0.15 % |
  | [0.1, 1) | 0.32 / 0.26 % | 5.3 / 1.5 % | 1.4 / 0.31 % | 1.0 / 0.28 % |
  | [0.01, 0.1) | 0.46 / 0.20 % | 5.0 / 2.7 % | 4.3 / 1.2 % | 4.3 / 0.67 % |
  | [1e-3, 0.01) | 0.71 / 0.28 % | 4.9 / 5.0 % | 7.7 / 2.5 % | 5.3 / 4.0 % |
  | < 1e-3 | 0.70 / 0.27 % | 4.9 / 4.7 % | 8.3 / 5.3 % | 5.8 / 3.6 % |

  The fallback is built from the network's own earlier plans, so a less accurate network also has a less
  accurate fallback: near the origin the unbounded network's fallback is within 0.3 % of the optimum, the bounded
  ones' within 2.5–5.3 %. The bounded networks are accepted more often because they compete with a worse
  fallback, **not** because they are more accurate. Acceptance rate is not a quality measure; closed-loop cost
  and error w.r.t. the solver are. (n = 8 per cell: indicative.)
- **Clipping decoder (`decode_schedule(kind='clip')`, `SwiLinNN(decoder='clip')`, `--decoder clip`).**
  u = clip(raw, ±1); δ = Euclidean projection of the raw durations onto {0.01 ≤ δ ≤ 1, Σδ = 10}
  (δ_i = clip(b_i − ν), ν by bisection, implicit gradient 1_F(g − mean_F g) on the free set F). Working note
  Sec. 4. Tests: feasibility, KKT of the projection, finite-difference gradient, non-expansiveness, bound on the
  plan of a bounded network (`tests/test_lipschitz.py`, 9 pass; full suite 41 pass). Trained like the others
  (300 epochs, 4 GB cap). Results (`benchmarks/results/working_note_lipschitz_clip/`):

  | Network | gap 51 states mean / max % | near origin mean / max % | raw slope med / max | plan slope med / max | filter accepts | alone: decrease violated |
  |---|---|---|---|---|---|---|
  | tanh, unbounded | 0.068 / 0.32 | 1.9 / 5.9 | 17 / 59 | 3.8 / 31 | 7 % | 48 % |
  | tanh, γ = 10 | 0.69 / 3.3 | 8.3 / 15.8 | 8.3 / 9.1 | 3.3 / 7.9 | 29 % | 85 % |
  | tanh, γ = 30 | 0.116 / 0.61 | 6.3 / 31 | 16 / 22 | 4.0 / 16.5 | 24 % | 13 % |
  | **clip, γ = 10** | 0.132 / 0.84 | 5.1 / 11.0 | 5.5 / 8.5 | 3.8 / 8.5 | 5.6 % | 92 % |
  | **clip, γ = 30** | **0.084 / 0.70** | **2.5 / 5.0** | 6.9 / 13.7 | 4.6 / 12.8 | 79 % | 12 % |

  Closed-loop cost with filter: clip γ = 10 6.4108, clip γ = 30 6.4092 (unbounded 6.4089). With clip, raw and plan
  slopes nearly coincide (the bound now limits the plan). Clip γ = 10 ≈ tanh γ = 30 far from the origin and
  better near it; clip γ = 30 is close to the unbounded network everywhere. No training stall observed
  (18–19 % of inputs at |u| > 0.99, same as tanh). Clip γ = 30 alone ends at ‖x(20)‖ = 2.9e-4 (others ~1e-6):
  not analyzed. Its 79 % acceptance has not been checked against the solver (see the acceptance caveat above).
- **Steepness of the optimal plan (`step3_checks.py --part B`, `optimal_plan_slope.json`).** 5 lines through the
  box (line 0 through the origin and the Paper x0), 41 points each, 205/205 solved; slope between neighbours in
  box units. Solver plans: median 1.8–13.2, max 34–146 per line. Networks on the same lines: median 2.6–6.6,
  max 4.5–24.7. **But the large solver values are not a property of the problem:** at the three steepest spots,
  re-solving the same state from the neighbour's solution gives a plan at distance 0.5–2.1 from the first one with
  cost within 2e-6 – 2.5e-5 (relative). The cost is very flat in many directions, so many quite different plans are
  near-optimal; the "optimal plan" the solver returns depends on its warm start. With the neighbour's solution as
  warm start the slopes at those spots drop from 53 / 125 / 13 to 2.2 / 9.7 / 3.7. Consequences: (i) sampling the
  solver does not give a useful lower bound on the needed Lipschitz constant; the meaningful quantity is the best
  cost reachable by a γ-Lipschitz plan, which only training measures (as above); (ii) continuation slopes (2–10)
  are of the order of the networks' plan slopes, so γ ≈ 10–30 on the plan is consistent with near-optimal cost;
  (iii) labels from the solver would be inconsistent (supports the Working note's choice of training on the cost).
- **Recommendation for step 4:** clipping decoder with γ = 30 (accuracy close to unbounded, plan slope ≤ 12.8
  sampled). γ = 10 with clipping is the cheaper alternative for the certificate (grid ~27× smaller) at 2× the
  open-loop gap (0.13 % vs 0.08 %) and 5 % vs 2.5 % near the origin. Single seed each.
- Correction to CLAUDE.md: it said `models/*.pt` are tracked; since upstream 03ac68c `.gitignore` has `models/*`,
  so checkpoints are local only (fixed in CLAUDE.md). The redundant 1000-epoch checkpoints were deleted.

## 2026-12-03 — Step 4 feasibility: the grid certificate with analytic constants is hopeless as written

Network: clip decoder, γ = 30 (and 10). Constants computed as in the Working note Sec. 5 (eq. lipcl) but
**per cell** (depending on the cell's max state norm r), using the rigorous input bound
|u_j| ≤ min(1, γ‖x/s‖) (zero input at the origin + Lipschitz + clip non-expansive), trajectory bound
‖x(t)‖ ≤ sup‖e^{At}‖ r + ∫‖e^{As}B‖ ū, costate bound, ∂J/∂u_j and ∂J/∂δ_j (Hamiltonian) bounds, and
L_Δ = L_V(F(C))·L_F + L_V(C). (Throw-away script; the time integrals were by quadrature + 1 %, not yet
rigorous — irrelevant given the outcome.)
- Sampled decrease of V_θ: negative at all 16 000 samples (4 shells from ‖x/s‖∞ = 0.01 to 1); Δ/V median −0.19
  to −0.38, worst −0.006 (γ = 30) / −0.013 (γ = 10).
- Analytic L_Δ: 6e6 – 4e8 (γ = 30), 6e5 – 4e7 (γ = 10). Required cell half-widths 1e-11 – 1e-9 (box units)
  → **10²⁴ – 10³⁰ cells**. Dominant loss: the duration term √N·H·γ (Hamiltonian bound × all 40 durations ×
  global γ) and the composition L_V·L_F.
- True (autograd, sampled) ‖∇Δ_θ‖ ≈ 0.15 ‖x‖ (max 0.38 ‖x‖): the analytic bound is 7–8 orders of magnitude
  loose. With a bound as tight as the true gradient the grid would need ~3e3 cells (outer shell) and ~3e2 per
  inner shell, i.e. feasible. The bottleneck is the tightness of certified bounds, not the number of points.
- The Working note's remark "acceptable for n ≤ 4" holds only with near-tight certified local bounds, which it
  does not provide.
- Side observation: the terminal cost W(x) = ½xᵀEx also decreased along the network's first step at all
  1000 sampled states (γ = 30).
- **Second-order behaviour of Δ_θ (clip, γ = 30; 300 states per shell, random directions, sampled):**
  R = Δ(x + h d) − Δ(x) − h ∇Δ(x)·d gives M = 2|R|/h² with median 0.15–0.17 (both shells, h from 0.1‖x‖ to
  0.001‖x‖), 99th percentile ≤ 2.2, max 12.9 at the smallest step in the outer shell (growth as h shrinks =
  a kink of the clip / projection, R ∝ h there). So Δ_θ is close to a quadratic form with small curvature:
  a first-order Taylor bound with exact centre derivatives (autograd / adjoint) and a certified second-order
  remainder only needs a remainder constant within ~100× of the truth to give ~1e4 cells per shell.

## 2026-12-03 — Revised problem (δmin = 0.01, Lyapunov E) vs the Paper's problem (δmin = 1e-8, CARE E)

Same 51 states, best successful solver plan of each benchmark run (`results/main` vs `results/working_note_step1`),
all re-scored with `cost_numpy` (no new solves; local optima, not certified global):
- Optimal cost, revised vs Paper: +0.0013 % mean, +0.0067 % max. Paper x0: 12.724280 vs 12.724577.
- Cross-scoring: revised plan under the Paper cost is within 0.0039 % of the Paper optimum (mean 0.0005 %); the
  Paper plan under the revised cost is within 0.014 % of the revised optimum (but 30/51 Paper plans are
  infeasible for the revised problem: 1–13 durations below 0.01, smallest 5.4e-6).
- 41/51 revised plans have durations at the minimum 0.01 (within 1e-6; IPOPT stays ~1e-8 inside the bound),
  up to 6 per plan: the δmin constraint is active.
- The plans themselves differ much more than the costs: ‖u_rev − u_Paper‖ median 0.65 (‖u‖ ≈ 3.3), durations
  median 0.76 — the same flatness of the cost seen in step 3 (many near-equivalent plans).
- The terminal cost is ~0.0007 % of J at T = 10 (state has decayed), so the choice CARE vs Lyapunov E is
  irrelevant for the cost; it matters only for the stability proof (terminal condition).

## 2026-12-03 — Decision: drop the deterministic grid certificate (Theorem 2); go for probabilistic guarantees

Decided with the user after the step-4 feasibility study and the scaling discussion: the grid certificate is
exponential in the state dimension (and, with analytic constants, 10⁷× too loose already for n = 3), so it is not
pursued. New direction: (i) deterministic stability online via the filter (Theorem 1, any candidate);
(ii) probabilistic (scenario / statistical-validation) guarantees for the network used alone, with sample count
independent of the state dimension; (iii) training that makes the network satisfy the decrease condition
(Working note Algorithm 1 idea, without the grid). The Lipschitz-bounded network loses its theoretical role
(it served Theorem 2); it is kept as an option and judged on data. Plan in the next entries.

## 2026-12-03 — Phase A: statistical validation of the network alone (`src/stat_validation.py`)

K = 15 000 initial states i.i.d. uniform in the box (seed 20261203, not used in training), network alone, until
½xᵀEx ≤ α_s = 1e-6 (then u = 0) or 60 s. Per trajectory: strong (W_{k+1} ≤ W_k − ℓ_k every step), weak
(W_{k+1} < W_k), cap (W_k ≤ ½x_kᵀEx_k), reach (X_s reached). ε = Clopper-Pearson upper bound on the failure
probability under the uniform distribution, confidence 1 − β. Tests: `tests/test_stat_validation.py` (zero-input
policy passes with exact cost accounting; random plans fail; ε formula). Results in
`benchmarks/results/stat_validation/`.

| Network | weak | cap | reach | strong | strong: violating steps (median) | worst violation / W_k (median, max) | W at worst / W_0 (median) | closed-loop cost − W_0 (median, max) |
|---|---|---|---|---|---|---|---|---|
| unbounded tanh (zero_rel) | 15000/15000 | 15000/15000 | 15000/15000 | 0/15000 | 90 % | 0.35 %, 1.6 % | 4e-5 | +0.05 %, +2.4 % |
| clip γ = 30 | 15000/15000 | 15000/15000 | 15000/15000 | 1/15000 | 13 % | 0.33 %, 1.9 % | 0.09 | +0.08 %, +0.9 % |

- Already obtained (both networks): with confidence 1 − 1e-6, the fraction of initial states in the box whose
  network-alone closed loop fails "cost decreasing at every step, never above the zero-input cost, X_s reached
  within 60 s" is at most ε = 9.2e-4. Statistical, for the uniform distribution on the box; a strictly
  decreasing W without a rate is not by itself a proof of asymptotic stability, "reach" is checked separately.
- The strong condition (which would give exponential stability and closed-loop cost ≤ W_0) fails on
  essentially every trajectory, by small amounts (median worst 0.3 % of W_k). For the unbounded network the
  violations sit very close to the origin (W/W_0 ~ 4e-5), for clip γ = 30 earlier (W/W_0 ~ 0.09) but on fewer steps.
- Realized closed-loop cost exceeds the network's own prediction W_0 by 0.05–0.08 % (median), up to 2.4 %.
- **Filter and terminal feasibility (clarified 2026-12-03).** Theorem 1 needs every applied plan to be feasible,
  including the terminal constraint x_N ∈ X_f. The shifted plan inherits it from the previous plan (X_f
  invariant under u = Kx); a network plan does not, so in general the filter must check feasibility (node
  constraints + x_N ∈ X_f) before comparing costs. `src/closed_loop.py` checks the cost only. This is valid
  for the Working-note Pannocchia problem because the terminal set (α = 4006) contains every state reachable
  from the box with any |u| ≤ 1 and any durations (rigorous bound 486, step 1.2): every plan is feasible.
  **To do in step 5 / cart-pole:** add the feasibility check to the filter (and to the statistical validation).

## 2026-12-03 — Step 5 design (agreed in discussion, not implemented yet)

State constraints: durations from the network (projection onto the capped simplex, as now); inputs mapped into the
convex slice {u : |u| ≤ 1, node-state limits, terminal set} for those durations by a **gauge map** (Tabas & Zhang
2022 style) centred at an interior plan c (zero input with the network's durations on Pannocchia). Preferred over
the radial correction (no aliasing: bijection latent box → slice) and over projection (no online optimization,
no aliasing). Training stays end to end, so u and δ are still optimized jointly (δ gets gradient through the
slice). Online: stability filter with feasibility check (deterministic stability + fallback where c is not
strictly feasible). Baseline to compare: penalties + feasibility check only. Caveats: boundary points need a
saturated latent (‖z‖∞ = 1); c must be strictly interior; the gauge distorts already-feasible outputs.
Gauge details (discussion 2026-12-03): for linear limits the gauge of the slice in a direction is a closed-form
max of ratios over the constraints (ellipsoidal terminal set: closed-form root) → piecewise smooth, a.e.
differentiable, same cost as the radial correction. For fixed δ it is a homeomorphism latent box → slice, so any
continuous feasible policy can be written as gauge ∘ continuous latent policy: no loss of approximation power
(the radial correction instead maps whole half-lines to one boundary point: aliasing). Boundary plans (u = ±1,
active state limits) need ‖z‖∞ = 1 exactly: the latent is clipped (tanh would need infinite raw values), so the
mild clip aliasing stays, as today. The gauge includes |u| ≤ 1 in the slice, so it replaces the current input clip.
Distortion is large when c is near the boundary of the slice (training may be harder there).

## 2026-12-03 — Phase B: training for the decrease condition, and the relaxed condition

Fine-tuning of clip γ = 30 (`--decrease-weight μ --decrease-margin 1e-3 --init-from ... --lr 3e-4`, 150 epochs;
penalty = mean relu(J(net(x⁺); x⁺) − J(shifted; x⁺) + 1e-3·J₀) / (½x₀ᵀEx₀); validation/early stopping on cost +
penalty; analytic gradients incl. the new dJ/dx₀ = initial costate, tested against autograd). Models
`clip30_dec_w{1,10,100}`. Validation measure added: per trajectory α_min = min_k (W_k − W_{k+1})/ℓ_k;
the relaxed condition W_{k+1} ≤ W_k − αℓ_k (Lincoln–Rantzer / Grüne–Rantzer relaxed dynamic programming) gives
exponential stability (with the cap) and closed-loop cost ≤ W₀/α. 15 000 fresh uniform states each,
`benchmarks/results/stat_validation/`; open-loop gaps from `benchmarks/results/phaseB/`.

| Network | gap 51 states mean / max | near origin mean | α_min over 15 000 (min / 1 % / median) | largest α passed by all 15 000 | realized cost − W₀ (median / max) |
|---|---|---|---|---|---|
| unbounded tanh | 0.068 / 0.32 % | 1.9 % | 0.929 / 0.943 / 0.969 | 0.9 | +0.05 / +2.4 % |
| clip γ 30 | 0.084 / 0.70 % | 2.5 % | 0.934 / 0.948 / 0.976 | 0.9 | +0.08 / +0.9 % |
| clip γ 30, μ = 1 | 0.091 / 0.40 % | 1.8 % | 0.953 / 0.961 / 0.982 | **0.95** | −0.006 / +0.35 % |
| clip γ 30, μ = 10 | 0.21 / 1.1 % | 2.6 % | 0.555 / 0.605 / 0.869 | 0.5 | −0.06 / +0.8 % |
| clip γ 30, μ = 100 | 0.91 / 3.8 % | 6.2 % | 0.989 / 0.992 / 0.998 | 0.95 (0.99: 17 failures) | −0.57 / −0.08 % |

All five: weak, cap and reach pass on 15 000/15 000 (ε = 9.2e-4 at β = 1e-6).
Findings:
- **Even without penalty training the networks satisfy the relaxed condition with α = 0.9 on every sampled
  trajectory**: with confidence 1 − 1e-6, at most 0.092 % of initial states (uniform on the box) fail
  "W_{k+1} ≤ W_k − 0.9 ℓ_k at every step outside X_s, cost ≤ zero-input cost, X_s reached in 60 s". This gives
  exponential stability and realized cost ≤ W₀/0.9 for the network alone (statistically).
- μ = 1 is the best trade-off: α = 0.95 on all samples with accuracy unchanged (0.091 % mean gap; near origin
  even better, 1.8 % vs 2.5 %).
- μ = 100 reaches α ≈ 0.99 but costs 10× in accuracy. μ = 10 is anomalous (α_min 0.55, worse than no penalty):
  not explained; single run (possibly the early-stopping choice on cost + penalty); to be re-run with another seed
  before drawing conclusions.
- **Deferred (decided 2026-12-03):** phase C (final run with ~50 000 trajectories), the μ = 10 rerun, and phase D
  (state-noise robustness, keep/drop the Lipschitz bound) are skipped on Pannocchia's system; postponed to the
  paper-writing phase (on the final system, cart-pole, where the guarantees matter). Current claim stays at K = 15 000 (ε = 9.2e-4, β = 1e-6).

## 2026-12-03 — End of day: where we are, what is next

- Done today: step 3 (Lipschitz network, clip decoder chosen, γ = 30); step 4 dropped (deterministic certificate
  infeasible and not scalable); phases A–B (statistical validation of the network alone; decrease-penalty
  fine-tuning, μ = 1 best: α = 0.95 on 15 000/15 000 trajectories, accuracy unchanged).
- **To do in the paper-writing phase** (postponed, decided with the user): final statistical certificate with
  ~50 000 trajectories; μ sweep with several seeds (incl. the μ = 10 anomaly); state-noise robustness and the
  keep/drop decision on the Lipschitz bound; update `report.tex` (demote Theorem 2, add the statistical part).
- **Next (tomorrow):** step 5, state constraints on Pannocchia's system: choose active state limits, gauge on u
  with durations from the network (entries above), stability filter with feasibility check, baseline
  penalties + check only; then the cart-pole (terminal ingredients for an unstable system are a known gap).

## 2026-12-04 — Step 5 groundwork: state limits on Pannocchia's system (measurements, no code yet)

Throw-away scripts (scratchpad), network `clip30_dec_w1`, sampled unless stated.
- Network plans from the box reach |x2| ≤ 6.4, |x3| ≤ 7.2 at the phase boundaries (box half-widths 6, 6).
- **Little input authority.** Linear programs (|u| ≤ 1, uniform 40 × 0.25 s grid, limit checked every
  0.025 s): the input can lower the peak of |x3| below the free motion by median 0.028, max 0.39 (300 states);
  |x2|: median 0.25, max 0.30. With |u| ≤ 10: x3 median 0.12 / max 2.0, x2 median 1.1 / max 3.0. So with
  |u| ≤ 1 a state limit is either inactive or infeasible except in a thin band: a weak test of any hard-constraint layer.
- |x3| ≤ 6 (continuous time): no valid input from 5.3 % of the box (600 states). With the network's own
  durations the input set is non-empty for the same 94.7 %; among those, zero plan violates 1/568 (worst −0.014),
  saturated LQR plan 0/568 (smallest margin 0.020). The earlier "zero plan violates 4.4 %" counted mostly
  states where nothing is feasible.
- **Box certificate.** For fixed durations, the set of starting states from which the limits can be met is
  convex (constraints linear in (x0, u)), so the whole box is feasible iff its 8 corners are (rigorous up to the
  between-check-points margin). Uniform grid: needs |x3| limit > 7.39 and |x2| limit > 7.39 (check every 0.005 s).
- Zero plan as gauge centre: valid only because A is Hurwitz and E is the Lyapunov solution (level sets of xᵀEx
  invariant under free motion; the largest one inside |x3| ≤ 6 holds 67.5 % of the box). Not general: dropped
  as a design ingredient (decided with the user). The same caveat applies to our terminal ingredients (K = 0).
- **Gauge on u needs S(x0, δ) ≠ ∅ for the network's δ** (user's point, agreed). If it is empty, no u is valid
  and the gauge has nothing to map onto. Existence of some good δ is not enough: a known strictly feasible
  reference plan is needed, plus a rule that keeps δ where S has an interior. Options under discussion: see the
  chat plan of 2026-12-04 (pull δ toward a reference grid; joint radial map; network for δ + quadratic program for u).
- **Decided with the user (2026-12-04):** Pannocchia's system gets a larger input limit plus active state limits
  (option (b); exact values from step 5.0, stated as our choice, not the Paper's). One network must output the
  whole plan (u, δ) (analytic gradients kept): "network for δ + quadratic program for u" is out of scope.
  The zero reference plan is not general: not used. Next: compare the gauge with a differentiable projection
  (predictive safety filter inside the network); proposal in the chat of 2026-12-04, awaiting confirmation.

## 2026-12-04 — Step 5: method decided (with the user)

Goal: one network outputs the whole plan (u, δ); constraints met by construction, transparently (the decoder
can reach every valid plan, so the network can represent the optimal plan in principle); analytic gradients;
online effort compatible with real time.
- **Decoder = chain of maps.** (1) δ: projection onto the capped simplex (existing clip decoder). (2) Guard on
  δ: if S(x0, δ) = {valid u for these durations} is empty, move δ toward a certified uniform grid δ_c
  (δ_c + λ(δ_net − δ_c), bisection on λ; λ = 0 always works). Identity when S ≠ ∅, so it never blocks the optimum.
  δ_c is certified for the whole box by the corner test (convexity in x0 for fixed durations). Training: elastic
  slack + penalty instead of the guard. (3) u: **both** candidates, to be compared:
  - *projection* (predictive safety filter inside the network): closest valid u; identity on valid outputs
    (most transparent); derivative by implicit differentiation of the optimality conditions;
  - *gauge*: centre = analytic centre of S(x0, δ) (continuous in x0, δ, needed for learnability; an LP centre can
    jump); the centre's optimization cost is acceptable (user).
  Not a control barrier function: those act on the current input only, need a barrier function (= a control
  invariant set) and assume continuous input updates; the predictive filter uses the OCP's own constraints and
  terminal set, consistent with the shifted-plan stability argument.
- **State limits meaning:** checked at points inside every phase **plus a rigorous between-points margin**
  (continuous-time safe, slightly conservative). The network then solves this tightened problem exactly in
  principle; the solver baseline must use the same constraints.
- **Online timing:** the next plan is computed during the current phase for the predicted next state. Budget =
  **δ_min (10 ms) always**, not the current phase length, since the new plan may choose its own first phase as
  short as δ_min (user). Deadline missed or failure → previous plan shifted forward (valid, no computation).
- Limits of "exact in principle": the optimal plan can jump with x0 (non-convex in δ), so any continuous network
  misses thin regions around jumps; gauge cannot reach optima where S has empty interior.
- Plan: 5.0 setting (larger input limit, active state limits, box certified, limits binding on ≳ 20 % of
  states, check terminal set activity); 5.1 constraint rows + margin, tested; 5.2 terminal ingredients without
  relying on stability (gain valid for any hold in [δmin, δmax]); 5.3 solver baseline with the same constraints;
  5.4 layers (projection, gauge, guard) tested + timed + memory measured; 5.5 training (pretrain with penalties,
  fine-tune through each layer; baseline penalties + filter); 5.6 online closed loop with deadline + statistical
  validation; 5.7 cart-pole.

## 2026-12-04 — Step 5.0: choosing the setting (uniform-grid proxy)

All numbers on the uniform reference grid (40 × 0.25 s), where the problem in u is a convex quadratic program
(qpOASES via CasADi); state limits checked at 10 points per phase, no between-points margin yet; "binding" =
the input-limited optimum without state limits violates the limit; sampled (300–400 states). Proxy only: plans
with optimized durations may differ. Script `benchmarks/step5_setting.py` (+ scratchpad variants).
- **Whole training box valid ⇒ the limits almost never bind.** Symmetric limits on x2, x3 or both, set at the
  corner-test minimum + 0.25: binding 0 % for |u| ≤ 1, 3, 5, 10 (one case 0.3 %). Search over 300 one-sided
  limits a'x ≤ b (b = corner minimum + 0.1): best 1.0 % (|u| ≤ 10, a = ±e1). Reason: the worst-case corners
  force the limit up to where ordinary optimal trajectories never go. Terminal set (K = 0, largest level inside
  the limits) never active in any setting.
- **Initial set = box ∩ X0**, X0 = starting states that can meet the limits on the uniform grid (one linear program
  each; convex): binding within X0 is low for |u| ≤ 1 (≤ 0.7 %) and |u| ≤ 5 (≤ 8.8 %), but meaningful for
  |u| ≤ 10 with an x2 limit:

  | |u| ≤ | limit | box in X0 | binding within X0 | cost increase median / max |
  |---|---|---|---|---|
  | 10 | |x2| ≤ 3.0 | 49.8 % | 39.7 % | +7.9 / +52.5 % |
  | 10 | |x2| ≤ 3.5 | 59.8 % | 29.3 % | +3.6 / +31.8 % |
  | 10 | |x2| ≤ 4.0 | 70.2 % | 18.5 % | +2.8 / +26.6 % |

  |u| ≤ 20 gives the same numbers (±1 %). Adding |x3| ≤ 5 lowers binding to ~3.5 % (it removes the states where
  x2 overshoots).
- **Smaller certified box** (x1 ∈ [−2, 2], x2 ∈ [−L, L], x3 ∈ [−s, s], largest s whose corners meet the limit with
  margin 0.05), |u| ≤ 10: L = 3.5 → s = 4.17, binding 6.0 % (cost +0.4 / +9.1 %); L = 4 → s = 4.35, binding 2.2 %.
  Binding states lie near the edge of X0, which is not box-shaped, so a certified box loses most of them.
- Open choice for the user: certified box (clean "every state in the box admits valid inputs", little binding)
  vs box ∩ X0 with per-state membership test (exact characterization, convex, 19–30 % binding).
- **Decided (user, 2026-12-04):** option A. Setting for step 5: |u| ≤ 10, |x2| ≤ 3.5 (our choice, not the
  Paper's); starting states = box ∩ X0, i.e. **training/validation data only where a valid solution exists**
  (membership test on the uniform grid, with the same constraint rows and margin as the network).

## 2026-12-04 — Step 5.1 done: continuous-time state-limit rows (`src/constraints.py`, `tests/test_constraints.py`)

- `pannocchia_problem(..., u_max=10, x2_limit=3.5)` (defaults unchanged: |u| ≤ 1, ±100 box); `build_network`
  reads `u_max`, `x2_limit` from the checkpoint json (train_pannocchia must still write them: step 5.5).
- `StateConstraints(prob, n_check)`: for fixed δ, rows G(δ, x0) u ≤ r(δ, x0), batched torch float64,
  differentiable in δ and x0 (autograd through matrix_exp; gradcheck passes). Checks at n_check points per phase
  + margin: interior sub-intervals max(f(a), f(b)) + Mτ²/8; first sub-interval (starts at x0, cannot be
  tightened) by a Taylor row f(0) + τ f'(0) + Mτ²/2 ≤ limit. Curvature bound M from x'' = A(Ax + Bu) with
  |x_k| bounded by its own limit for limited coordinates (self-consistency argument, valid when
  ρ(K)τ²/2 < 1, checked in the constructor; it refused n_check = 2) and by a numerical reachable bound X_k for
  the others (fine grid + 5 % safety: the one non-rigorous ingredient). Only coordinates that can reach their
  limit get rows: here only x2 (X = 28.4, 21.4, 18.7 vs ±100, ±3.5, ±100).
- Numbers (|u| ≤ 10, |x2| ≤ 3.5): M = 347; margin for a phase of 0.25 / 0.5 / 1 s: 0.027 / 0.11 / 0.43 with
  n_check = 10, 0.007 / 0.027 / 0.11 with n_check = 20. Rows: 2(40·n_check + 1) (802 for 10).
  Conservativeness in practice: plans pushed to the limit by a linear program (8 each) reach a dense peak
  |x2| of 3.478–3.500 (n_check 10) and 3.499–3.500 (n_check 20), never above 3.5.
- Tests: check states vs ODE integration; rows vs cheap rollout (2e-15); vertex plans of the rows densely
  checked (|x2(t)| ≤ 3.5 + 1e-9 at 400 points per phase, curvature ≤ M); gradients vs finite differences;
  membership examples. Full suite 55 passed.
- `feasible_on_grid` / `sample_feasible_states`: dataset = box ∩ X0 on the uniform grid with the same rows
  (one linear program per state, 3.5 ms with n_check 10, 6.8 ms with 20). Acceptance 58 % (proxy without margin
  was 59.8 %).
- n_check not fixed yet (10 vs 20): to be decided with the online timing of step 5.4 (rows double with 20).

## 2026-12-04 — Step 5.2 done: terminal ingredients without stability (`terminal='sampled'`)

- Installing `cvxpy` was refused by the permission system; a nonlinear-program version (CasADi/IPOPT with
  "−matrix = L Lᵀ" slacks) failed (max-iterations / "infeasible", violating results). Final method: the standard
  convex reformulation W = E⁻¹, Y = K W (congruence + Schur complement → linear matrix inequalities on a grid
  of 60 holding times, geometric near δmin + linear), solved by a small dense barrier (interior-point) method in
  numpy (`terminal._lmi_barrier`, phase I + central path, exact gradient/Hessian), minimizing trace(E)
  (via [[X, I], [I, W]] ≥ 0). Strict margin: condition ≤ −1e-4·δ·I. ~15 s, cached in
  `data/terminal_sampled_cache.json` (keyed by A, B, Q, R, δ range, limits).
- Result for |u| ≤ 10, |x2| ≤ 3.5, δ ∈ [0.01, 1]: K = [−1.028, −0.011, 0.411], eig E = 0.39 / 0.65 / 1.74,
  trace 2.78 vs Lyapunov (K = 0) 6.09: the general design also gives a tighter terminal cost. Check on 2000–4000
  holding times: max eigenvalue −1e-6 (= the margin at δmin). Grid check, not a proof for the continuum (as
  before for CARE/Lyapunov; Lyapunov K = 0 was exact).
- Unstable variant (A11 = +0.3): K = [−2.27, 0.03, 0.35], trace E 4.97, condition holds on the fine grid. So the
  design does not rely on stability (needed for the cart-pole).
- Terminal set {x'Ex ≤ α}: α = 5.10, limited by x2 staying within ±3.5 **during** a terminal phase of up to 1 s
  (u = Kx held; sup over t on a 1e-3 grid, ×0.99 safety; input limit gives α = 89, not active). Invariant at
  phase ends by the terminal condition; dense simulation test from boundary points passes.
- `CLQRProblem.terminal_alpha` (None = no terminal constraint, as before); `closed_loop.terminal_plan` now does
  the sample-and-hold rollout for K ≠ 0. Tests: tests/test_terminal.py (11 passed).
- Note: the step-5 problem is now `pannocchia_problem(40, delta_min=0.01, terminal='sampled', u_max=10,
  x2_limit=3.5)`: terminal cost and constraint differ from the Lyapunov variant used up to step 4.

## 2026-12-04 — Step 5.1 revised (shift invariance) and step 5.3: solver baseline with the same constraints

**Flaw found in my 5.1 rows, fixed.** The first sub-interval used a Taylor row (margin Mτ²/2, cannot tighten x0)
while the others used max(f(a), f(b)) + Mτ²/8. That tightened problem is not shift-invariant: the tail of a valid
plan could violate the new first-interval row, and the appended terminal phase was covered by the exact
continuous-time terminal set but not by the row margins. So the shifted plan (the filter's fallback) was not
guaranteed valid. Fix: one rule everywhere; the first point is x0 itself with row x0_j + m_0 ≤ limit (no u,
depends on δ_0 only); the terminal level is recomputed so that from X_f the terminal phase meets the rows with
margins for every holding time (`StateConstraints.terminal_level`, holding-time grid of 400, ×0.99):
α = 3.92 (n_check 10) / 4.79 (n_check 20) vs 5.10 exact continuous-time. `sc.terminal_alpha` is the one used
by solver, membership test and (later) the layers. Test: a solved plan shifted 8 times stays valid
(`tests/test_constrained_solver.py::test_shifted_plan_stays_feasible`). Self-consistency condition now
ρ(K)τ²/8 < 1.
- Analytic Jacobian of the rows in δ (`violation_and_jacobians`): moving the end of phase k shifts later states
  by Ψ·(A x_{k+1} + B u_k); check points inside phase i move at rate s/ns; margins closed form. 12 ms for 802
  rows (reverse-mode autograd 5.1 s, forward-mode 0.18 s); agrees with autograd to 1e-13 (test; at exact ties
  max(m_i, m_{i+1}) autograd splits 50/50, the closed form takes one side — tests use tie-free durations).
- Membership test now also requires ending in a box inscribed in X_f (linear, conservative).

**Solver baseline** (`src/constrained_solver.py`): (1) uniform-grid quadratic program (qpOASES) as start;
(2) SLSQP on (u, δ) with the exact cost + adjoint gradient, rows + analytic Jacobians, terminal ellipsoid;
independent feasibility re-check of the result. OCSLC not used here: it constrains states only at phase ends and
uses a Taylor exponential. Cold start: converges in ~450–480 iterations (~10 s); after 300 iterations the cost is
within 2e-6 (relative) of the converged value. On 8 sampled states the optimized durations lower the cost by
0.2–21 % vs the uniform grid, all plans valid (max state violation 6e-12). Local method: results depend on the
start. Warm-started from the shifted plan in closed loop: ~5 iterations, ~0.2 s per step.

## 2026-12-04 — Closed loop with the constrained solver (`benchmarks/step5_closed_loop.py`, results/step5_closed_loop)

3 initial states (where the x2 limit binds), 8 s, solver warm-started from the shifted plan, filter (accept iff
independently valid and J ≤ J(shifted)); x2 sampled 20× per applied phase (continuous time).

| x0 | max |x2| with limit | without limit | realized cost with / without | steps | solver time per step |
|---|---|---|---|---|---|
| (0.55, −2.76, −5.51) | 3.486 | 3.870 | 7.571 / 7.481 (+1.2 %) | 33 | 0.10 s |
| (−0.80, −0.93, −5.66) | 3.499 | 4.340 | 8.283 / 7.904 (+4.8 %) | 62 | 4.9 s |
| (0.46, −1.40, 5.97) | 3.481 | 4.544 | 8.240 / 7.275 (+13.3 %) | 59 | 2.6 s |

All solver plans accepted; decrease W_{k+1} ≤ W_k − ℓ_k holds at every step (worst +(-4e-13)…(-1e-10));
realized cost = W₀ up to 3e-4. First phases go down to 0.03–0.04 s near the end of the transient. Solver time per
step 0.1–4.9 s on average (SLSQP, Python): far from the 10 ms budget — the point of the network.

Environment notes (2026-12-04): CUDA unusable in this session (`torch.cuda` "unknown error", nvidia-smi fine;
needs a driver-module reload with sudo) → everything on CPU. `SwiLin` defaulted to device='cuda'
unconditionally (broke `SwiLinNN` and `test_stat_validation`): now CUDA only if available. Thread
oversubscription (load 45 on 32 cores; torch/BLAS start ~100 threads per process) made small linear algebra
10–100× slower: run jobs with OMP/MKL/OPENBLAS_NUM_THREADS = 2–4 and torch.set_num_threads.

### 2026-12-04 — Step 5.5 started: dataset, online timing, pretraining

- **Dataset** (`benchmarks/step5_data.py states`, n_check 10): train 20000 (seed 1), validation 2000 (seed 2),
  test 500 (seed 3), all in box ∩ X0 (a valid plan exists on the uniform grid). Acceptance of the box sampler
  ≈ 0.56–0.57, i.e. about 43 % of the original box has no valid plan under |u| ≤ 10, |x2| ≤ 3.5 and is excluded
  (user decision: train only where a solution exists). Committed (`data/step5/states.npz`).
- **Online path, one state, one thread** (Python prototype, after merging rows + end map into one pass and
  calling the duration guard only where the layer fails): network + duration projection 1.0 ms; penalty plan
  1.0 ms; projection plan 5.7 ms; gauge plan 8.1 ms (was 9.0 / 18.7 ms). Both are now below the 10 ms budget
  (δ_min) in this prototype, but with little room for the gauge; timing on the test set comes from
  `benchmarks/step5_eval.py`.
- **Pretraining A** (`s5_pre`): 3×256 tanh, layer = plain clip of u, no penalty (pen-weight 0), 1500 epochs of
  20000 states, batch 256, CPU 8 threads, ≈ 1.8 s/epoch, peak memory ≈ 1.1 GB. Purpose: a good starting point
  for the three fine-tunings (penalty, projection, gauge); its own validity is expected to be poor (≈ 65 % of
  validation plans valid after 2 epochs).
- **Solver reference**: SLSQP on the first 100 test states (`data/step5/solver_test.npz`), ≈ 17 s per state.

### 2026-12-04 — Step 5.5/5.6 results: three fine-tuned networks (projection, gauge, penalty)

All three start from `s5_pre` (pretrained, 75 % of validation plans valid, relative cost 0.638). CPU, 4 threads.
- `s5_pen`: penalty weight 10, 300 epochs × 5000 states. `s5_proj`: elastic projection, slack weight 10, 150 × 4000,
  lr 3e-4. `s5_gauge`: gauge + guard, 100 × 4000, lr 3e-4 (80 min). Validation (500 states): relative cost 0.648 /
  0.643 / 0.657 (penalty / projection / gauge), all 500 plans valid for all three.

**Open loop, 500 test states** (`benchmarks/results/step5_eval/<model>/results.json`; validity = independent
check of rows with margins + terminal set; gap vs the solver on the first 100 test states):

| | valid | gap to solver mean / median / max / min | time mean / p99 (one state, Python) |
|---|---|---|---|
| projection | 500/500 | −1.3 % / −1.1 % / +0.2 % / −5.3 % | 6.7 / 7.5 ms |
| gauge | 500/500 | +0.6 % / +0.6 % / +10.4 % / −2.1 % | 10.5 / 13.3 ms |
| penalty | 499/500 | −0.7 % / −0.5 % / +2.7 % / −4.8 % | 1.2 / 1.3 ms |

- **Negative gaps mean the solver is not globally optimal**: SLSQP from the uniform grid stops in local minima of
  the (non-convex in δ) problem; the networks, trained over all states, often find better schedules. So the
  "gap" is to a local reference, not to the optimum. Do not read it as "the network beats the optimum".
- Projection and gauge: 100 % valid by construction (sampled check on 500 states, not a certificate over X0).
  Penalty: 1 invalid plan out of 500 (and 1 of the 100 with a solver reference), as expected without a layer.
- Timing: projection is under the 10 ms budget on all 500 states (p99 7.5 ms); **the gauge is over it on
  average (10.5 ms)**. Prototype numbers; the gauge's centre computation dominates.

**Closed loop, 30 test states, 8 s, outer filter** (candidate applied iff valid and J ≤ J(shifted plan)):
- All three: max |x2| (20 points per applied phase) ≤ 3.4994 (projection), 3.492 (gauge), 3.481 (penalty);
  decrease W_{k+1} ≤ W_k − ℓ_k holds up to 1e-12 (rounding); final ‖x‖ ≤ 0.028; first plan always accepted.
- Acceptance of the network's plan (mean / worst run): projection 96 % / 79 %, penalty 98 % / 88 %,
  **gauge 39 % / 15 %**: the gauge's plans are often worse than the shifted previous plan (its map pulls u toward
  the centre, which costs more), so the filter keeps the shifted plan. Stability is unaffected (filter), but the
  gauge network is not doing the work.
- Candidate time per step: projection mean 6.5 ms, max 17 ms (one outlier above the budget); gauge 8.9 / 14 ms;
  penalty 1.2 / 4 ms.
- First-phase lengths differ: in 8 s the penalty network replans ~750 times (δ0 ≈ δ_min), projection ~220,
  gauge ~80, solver 33–62. Short first phases are allowed (budget δ_min) but this was not intended; worth a look.

**Same 3 starting states as the solver closed loop** (`benchmarks/results/step5_eval/compare.json`, plot
`plots/compare.png`): realized cost relative to the solver with the limit: projection −2.3 / −1.5 / −5.8 %,
gauge −0.6 / +1.0 / −2.6 %, penalty −1.5 / +0.3 / −3.3 %. Max |x2| ≤ 3.4996 everywhere.

**Assessment.** The projection layer gives what step 5 asked for in this setting: valid plans on every sampled
state, cost at or below the (local) solver, closed loop within the state limit, and online time mostly within
δ_min. The gauge is valid too but costlier, slower and mostly rejected by the filter. Open points: a proof (not
sampling) of validity over all of X0 for the projection (it is valid whenever S(x0, δ) is non-empty, guard
otherwise; the guard was never triggered on test states); the 17 ms outlier; the very short first phases.

### 2026-12-04 — Best known optimum (multi-start) and zoomed plots

`benchmarks/step5_optimum.py`: for the 3 states of the solver closed loop, SLSQP is started from the uniform grid,
from the plans of the 3 networks, and from 4 random duration vectors; all 24 runs ended valid. The lowest cost
is the "best known optimum" (NOT certified global). Results (`benchmarks/results/step5_eval/optimum_table.json`),
open-loop cost of the first plan relative to the best known optimum:

| x0 | best known | solver from uniform grid | projection net | gauge net | penalty net |
|---|---|---|---|---|---|
| (0.55, −2.76, −5.51) | 7.381 | +2.6 % | +0.9 % | +4.6 % | +2.5 % |
| (−0.80, −0.93, −5.66) | 8.132 | +1.9 % | +0.8 % | +5.7 % | +3.3 % |
| (0.46, −1.40, 5.97) | 7.735 | +6.5 % | +0.7 % | +4.2 % | +4.0 % |

- In all three, the best result came from starting SLSQP at the penalty network's plan; starting at the uniform grid
  (the Paper-style reference used for "gap to solver" in the 100-state test) was never best, and two random starts
  ended much worse (10.17, 11.43). This confirms that the earlier negative gaps reflect local minima of the solver.
- The projection network is within 0.7–0.9 % of the best known optimum on these states, open loop.
- Plots zoomed on the transient: `plots/open_loop_zoom.png` (0–3 s), `plots/closed_loop_zoom.png` (0–2.5 s).

### 2026-12-04 — Does the projection layer limit what the network can represent? (argument, not yet in a test)

Map: raw output (a, b) → δ = projection of b onto the duration set (capped simplex) → u = projection of a onto
S(x0, δ). Both projections are the identity on their target sets, so every valid plan (u*, δ*) is an output (take
a = u*, b = δ*): the layer is onto the valid set and loses nothing. For fixed δ the u-projection is 1-Lipschitz, so
it never enlarges the network's error in u: ‖Π(a) − u*‖ ≤ ‖a − u*‖ when u* ∈ S(x0, δ). Claim: for any continuous
valid policy π* on a compact set of starting states, with S(x0, δ*(x0)) having an interior point (Slater) for every
x0, there are networks whose layered output is valid everywhere and uniformly within any ε of π* (universal
approximation of the raw output + continuity of δ ↦ S(x0, δ) under Slater). Limits: (i) the optimal policy itself may
be discontinuous (several local optima in δ, switching with x0); then no continuous map approximates it uniformly,
with or without the layer; (ii) where S has no interior a small δ error can make S empty and the guard changes δ;
(iii) "valid" means the tightened constraints (check points + margins, δ ≥ δ_min, terminal set), slightly
conservative w.r.t. the exact continuous-time limit; (iv) existence, not a training guarantee. The gauge's factor
‖z‖∞/γ can enlarge errors; the projection's cannot.

## 2026-12-07 — Step-5 closed loop matched to Theorem 1 (rule 4) and full-step timing

- **Rule 4 added** to `benchmarks/step5_eval.closed_loop`. Fallback = shifted plan z+; on X_f, if J(z+) > ½x'Ex,
  the terminal plan z_f (u = Kx held on z+'s grid) instead. This gives W ≤ ½x'Ex on X_f, the upper bound used
  for exponential stability. New test `test_terminal_plan_valid_and_bounded_on_terminal_set`: 20 random states
  of X_f with random admissible grids give a valid z_f with J(z_f) ≤ ½x'Ex. Passes. Full suite: 71 passed.
- **The first timing including the acceptance check failed the budget.** Candidate 7.9 ms + check 12.1 ms =
  20 ms mean for projection, and every step was over 10 ms. Causes: the check recomputed the rows (3.3 ms), rolled
  out and costed the shifted plan (2.2 ms), and built and checked z_f at every step in X_f (5.5 ms).
- **Fixes (all exact, no approximation):**
  - (a) the layer returns its row residuals, terminal value q and end state, and the check uses them (rows are
    recomputed only for the penalty layer);
  - (b) J(z+; x+) = J(z; x) − ℓ₀ − ½x_N'Ex_N + ℓ(x_N, Kx_N, δ₀) + ½x_{N+1}'Ex_{N+1} (one phase of algebra);
  - (c) z_f is built only when J(z+) > ½x'Ex;
  - (d) projection shortcut: if the raw output is strictly inside S, then u = raw output with identity
    derivative, and the quadratic program is skipped.

  A slow independent check of every applied plan (rows + terminal + full cost) still runs, untimed.
- **Results, 30 test states × 8 s, one thread** (`benchmarks/results/step5_eval_rule4/`):

  | | candidate mean | check mean | step mean / p99 / max after 1st step | steps > 10 ms | first step |
  |---|---|---|---|---|---|
  | projection | 5.6 ms | 1.4 ms | 6.9 / ≤ 10.2 / 10.6 ms | 0.44 % | 109 ms (one-time setup) |
  | gauge | 10.6 ms | 1.4 ms | 12.0 / ≤ 50 / 18.9 ms | nearly all | 122 ms |
  | penalty | 1.4 ms | 5.3 ms | 6.8 / ≤ 8.5 / 35.6 ms | 0.03 % | — |

  - Costs, acceptance (projection 96 %, gauge 39 %, penalty 98 %), max |x2| and decrease are identical to the
    earlier run, as expected from exact shortcuts.
  - Independent verification: 0 failures.
  - z_f was never needed (0 % of steps), but W ≤ ½x'Ex held on X_f (worst −6e-9).
  - The first-step outlier is one-time setup (solver instance creation); it can be done at start-up.
  - The remaining projection steps over 10 ms (0.44 %) are Python overhead; a compiled implementation is
    expected to remove them, but this has not been measured.
  - The gauge stays over budget.

## 2026-12-07 — Step 5, point 2: short first phases, dead phases, border states, timing, 10 vs 20 check points

- **Short first phases are optimal, not a bug.** Best known optimum (3 states): first phases 0.017–0.047 s, many
  short phases early (fast transient: input saturating, x2 riding the limit). The solver from the uniform grid keeps
  0.08–0.25 s (local minimum). Projection network: d0 ≈ 0.035–0.06 s (median 0.038 on 100 test states).
- **Defect found: dead phases.** Durations stuck exactly at δ_min = 0.01: projection network 6–8 of 40 per plan,
  penalty 21–23 (including the first two, hence its replanning every 10 ms), best known optimum 0–1. Cause: the
  capped-simplex decoder gives zero gradient to clipped components, so a phase pushed to the bound can never return.
- **Fix: revival term** `--revive-weight w`: loss + w · mean Σ relu(δ_min − y_i), with y = b − ν the raw duration
  before clipping (`optimal_control.capped_simplex_raw`, exact: clip(y) = δ to 1e-16). The forward plan is
  unchanged, and the term is zero whenever no raw value lies past its bound, so no plan is excluded.
  - Fine-tuned from s5_proj, 150 × 4000, lr 3e-4: w = 1 (`s5_proj_rev1`) and w = 0.1 (`s5_proj_rev01`).
    Dead phases per validation plan 7 → 0.0 (both), validation relative cost 0.6433 → 0.6426 / 0.6425.
  - Penalty network with w = 1 (`s5_pen_rev1`): worse (validity 99.6 %, cost 0.691); not pursued.
- **s5_proj_rev01 vs s5_proj** (`benchmarks/results/step5_eval_rev/`):
  - open-loop gap to the solver mean −1.41 % vs −1.27 % (max +0.11 % vs +0.20 %), 500/500 valid;
  - closed loop (30 runs): realized cost −0.07 % on average (worst +0.002 %), acceptance 92 % vs 96 %, max |x2|
    3.4997, decrease holds, 0 verification failures.
  - **Conclusion:** dead phases were not the cause of the ~0.8 % gap to the best known optimum. Kept
    s5_proj_rev01 as the main model (no wasted phases), but the gain is small.
- **Border states** (`benchmarks/step5_border.py`, results/step5_border): 78 states within 1e-4 (along rays from
  200 test states) of the edge of the uniform-grid membership region.
  - Projection (both networks): 100 % valid, median 1.1–1.2 % cheaper than the solver (20 states).
  - Gauge: valid, median +3.9 %, max +48 %. Penalty: **83 % valid**.
  - **The duration guard never triggered.** Caveat: the edge is that of the uniform-grid region (a sufficient
    condition), smaller than the true region, so the guard is still exercised only by its unit test.
- **Clean timing** (one job at a time, one thread, 500 test states, network + layer):
  - both projection networks average 5.1 ms, p99 7.8 ms, max ≤ 9.9 ms after warm-up;
  - the quadratic program is solved on 31–32 % of states (the rest take the exact interior shortcut);
  - an 84 ms call occurs only on the first quadratic program of a fresh process (solver-instance creation; warm
    it up at start-up);
  - the "5.4 % over budget" of the first s5_proj_rev01 evaluation came from running beside the border job.
    Lesson: time only with nothing else running.
- **n_check 10 vs 20: keep 10.**
  - 15 solver plans with the limit active, re-solved with 20 points warm-started from the 10-point solution:
    cost −0.08 % median (at most −0.19 %).
  - Projection with 20-point rows: mean 6.7–6.8 ms, p99 13.2–13.4 ms, 17–19 % of plans over 10 ms (1602 rows
    instead of 802).

## 2026-12-07 — Step 5, point 3: larger validation; duration-guard flaw found and fixed

- **Guard flaw (found by the 300-run closed loop, which crashed at first).** In one run the network's durations
  left S(x, δ) empty, and the guard tried to pull δ toward the uniform grid. But the uniform grid is guaranteed
  to admit a valid input only for starting states in X0, not for states reached in closed loop (they stay valid
  through the shifted plan with non-uniform durations), so the guard raised. **Fix:** `guard(..., anchor=)`.
  In closed loop the anchor is the shifted previous durations, which admit the shifted inputs (shift invariance of
  the rows), so λ = 0 always works; at k = 0 (state in X0) the anchor stays the uniform grid. The eval treats any
  remaining guard failure as "no candidate this step" (fallback = shifted plan) and counts it.
  - Not yet covered by a unit test; exercised once in closed loop, where it worked.
  - The earlier remark "the guard never triggered" was for open-loop test and border states only.
- **Best known optimum on 100 test states** (`benchmarks/step5_optimum.py --test-range`, 7 solver starts per
  state: uniform grid, 4 networks, 2 random; results/step5_eval_rev/optimum_summary.json,
  plots/gap_to_best_known.png). Open-loop cost above the best known optimum:

  | | valid | median | p90 | max | within 1 % |
  |---|---|---|---|---|---|
  | projection s5_proj_rev01 | 100 | 0.18 % | 0.37 % | 0.61 % | 100 % |
  | projection s5_proj (before revival) | 100 | 0.33 % | 0.64 % | 0.96 % | 100 % |
  | solver from uniform grid | 100 | 1.60 % | 3.38 % | 6.31 % | 39 % |
  | gauge | 100 | 1.81 % | 3.86 % | 10.5 % | 16 % |
  | penalty | 99 | 0.71 % | 1.84 % | 4.29 % | 60 % |

  - The best result came from the penalty network's start on 87/100 states (its plans have many phases at δ_min,
    which seems to put SLSQP in a better basin), and from the uniform-grid start once.
  - The best known optimum is not certified global.
  - The 3-state estimate (+0.7–0.9 %) was pessimistic; on 100 states the revival gain is clearer (0.33 → 0.18 %
    median) than the validation cost suggested.
- **Closed loop, 300 test states × 8 s**, s5_proj_rev01 (results/step5_cl300):
  - max |x2| 3.4998; decrease holds at every step (worst +9e-13, rounding); independent verification 0 failures;
    W ≤ ½x'Ex on X_f always; terminal plan never needed;
  - acceptance mean 92 % (worst run 67 %); guard acted in 1 step of 1 run; 0 failed candidates;
  - time per full step (one thread): mean 5.1 ms, p99 ≤ 8.4 ms in every run; 0.003 % of steps over 10 ms. Max
    67 ms after the first step (probably solver-instance creation for a new constraint size, e.g. in the guard
    step: not verified); 86 ms at the very first step (setup).

## 2026-12-07 — Second system: linearized cart-pole (decided with the user)

The second system is the cart-pole **linearized around the upright position** (linear, unstable, 4 states,
track-length state limit), not the nonlinear cart-pole: the exact cost and the convexity of the valid input set
for fixed durations (needed by the projection layer) rely on linear dynamics; a nonlinear plant would need
piecewise-affine models. Testing on the nonlinear plant is at most a final robustness experiment.
Theory framing re-checked against the 2026-12-03 decisions: deterministic part = Theorem 1 (network + filter, any
candidate), made rigorous; probabilistic part = statistical validation of the network alone (phases A–C), final
run on the cart-pole; no state-space grid. The one-dimensional checks over the phase length belong to the terminal
ingredients of Theorem 1, not to a certificate of the network.

## 2026-12-08 — Point 4a: Theorem 1 made rigorous for the step-5 setting (report.tex Sec. "Theorem 1 in the setting...")

Agreed framing (re-checked against 2026-12-03): deterministic = Theorem 1 for ANY candidate (network absent from
the statement); probabilistic = network alone (later, on the cart-pole). Done:
- **Rigorous state bound from the cost** (`constraints.cost_state_bound`, option `StateConstraints(cost_level=W)`):
  cost still to come from any t >= 1/2 x(t)'P_inf x(t) when E >= P_inf (Riccati comparison), so plans with J <= W
  have |x_k(t)| <= sqrt(2W (P_inf^-1)_kk). Works for unstable systems. Replaces the numerical reachable bound
  (grid + 5 %, stable A only). W = 25 (design choice; uniform-grid cost <= 21.8 on 5500 sampled starting states):
  bound (5.8, 18.9, 12.1), **M = 264 instead of 347** (smaller margins: 0.021 vs 0.027 for a 0.25 s phase), alpha
  4.19 instead of 3.92, x1/x3 limits provably inactive. Hypothesis E - P_inf >= 0: min eigenvalue 0.084.
- **Starting region** X0(W) = {uniform-grid program valid and cost <= W} (exact per-state test). First step of the
  closed loop: fallback = uniform-grid plan, the network plan is accepted only if valid and no more expensive.
  `benchmarks/step5_eval.py --cost-level 25` (timing statistics now exclude the first step = initialization).
- **Certificates over the continuum of phase lengths** (`src/certify.py`, `tests/test_certify.py`): terminal
  condition by the interval lemma in delta with a closed-form bound on ||D''|| and bisection: certified on 730
  intervals, lmax D <= -1.5e-8 on all of [0.01, 1]. Terminal level by a Lipschitz-in-delta bound: certified 4.229
  >= 4.186 in use. Decrease constant c exact (monotone in delta). Float64, not interval arithmetic.
- **report.tex**: new section with Lemmas (between check points, cost bound, curvature, shift/terminal plan),
  certified terminal assumption, scheme as implemented, Theorem (recursive feasibility, continuous-time limits,
  decrease, exponential stability with explicit kappa, lambda) and proof; old sketch kept for the general setting.
- **Found while writing the proof**: the claim "network + projection + anchored guard keeps the limits without the
  cost check" needs J <= W (the curvature bound depends on it): without the acceptance rule a cheap check
  J(candidate) <= W is still required. Logged as a remark in the report.
- **Weak point, stated**: the certified rate is very slow (rho = 0.99953 per step) because c is the stage cost of
  the shortest phase and c2 uses a crude bound outside X_f; a per-time version needs c~ = min lmin S(delta)/delta
  (0.30 on a grid, not certified yet).
- **Closed loop with the rigorous rows** (`--cost-level 25`, s5_proj_rev01 trained with the old rows, 300 test
  states × 8 s, results/step5_cl300_cert/part{0,100,200}): max |x2| 3.4998; decrease at every step (worst +1.6e-13,
  rounding); 0 independent-check failures; accepted 91–93 % (first plan always accepted); all 300 states in
  X0(25) (largest reference cost 17.1, W never above the level); guard acted in 1 step; terminal plan never needed.
  Timing NOT clean (three jobs in parallel): step 5.6 ms mean, p99 <= 9.8 ms. Full test suite: 81 passed.
- Trajectory files (`traj_*.npz`, 58 MB for 300 runs) are no longer committed; the one pushed in ca185f7 was
  removed from the index (still in history).

## 2026-12-08 — Point 4a re-checked in depth (requested by the user)

Line-by-line re-read of the proof against the code, plus independent adversarial checks (scratch scripts):
- **Adversarial margin test:** maximize |x2| at random instants BETWEEN check points over plans meeting the rows,
  |u| <= 10 and J <= 25 (convex program, cost constraint active, 40 cases): max 3.49995 <= 3.5. Without the cost
  constraint (LP vertices, all with J > 25, outside the theorem): max 3.49909.
- Shifted plans with the new rows: 60/60 valid (10 consecutive shifts from 6 solver plans). From X_f under the
  terminal law, |x2(t)| <= 3.15 densely, |Kx| <= 2.17. Dense lmax D (4e4 points) <= -1e-6, consistent with the
  certificate. The cost lower bound 1/2 x'P_inf x is nearly tight (solver plan 3.529 vs 3.528).
- **Corrections to the write-up (no change to results):** (1) the cost-bound lemma now has a self-contained proof
  by completing the square with the algebraic Riccati equation (no comparison theorem needed); (2) the curvature
  lemma's inequality chain was worded backwards, fixed, and it states symmetric limits; (3) "membership checked
  exactly" -> decided per state by solving the convex uniform-grid program (not sampling); (4) the code's
  tolerances (rows 1e-8, terminal alpha(1+1e-8)) are stated: limit holds up to 1e-8, terminal level still below
  the certified one. Tests added: terminal set in continuous time, shifted plans with the rigorous rows.

## 2026-12-08 — Point A: full proof of the approximation proposition (report.tex, new section)

- **Proof** (normalized convex constraints g_i(u; x, delta), jointly continuous; slack s; modulus omega in delta):
  uniform interior point on compact sets (finite subcover); perturbation lemma: v = (1 - lam) u* + lam u_slater with
  lam = omega/s is valid for the perturbed durations, so dist <= D_u omega / s and the guard is never triggered;
  projection near a valid point (||P(a) - u*|| <= ||a - u*|| + 2 ||v - u*||); universal approximation (Leshno et al.
  1993) with the zero-input-at-origin structure. Error bound 2 eta + 2 D_u omega(eta) / s.
- **Corollary (new):** for any continuous duration rule (e.g. the uniform grid) with interior points, the optimal
  inputs are unique and continuous (strictly convex cost, Hausdorff-continuous valid set, Berge), so the network with
  the layer can be uniformly within epsilon of that cost: provably never worse than the uniform-grid optimum.
- **Moving-set lemma:** ||P_C(a) - P_D(a)||^2 <= h (d(a,C) + d(a,D)) for Hausdorff distance h: with this argument
  the layer is only square-root (Hölder) continuous in the durations -> a Lipschitz raw output does not give a
  Lipschitz plan by itself (input for the Lipschitz-network study).
- **Numbers** (`benchmarks/step5_approx.py`, results/step5_approx, rows with cost level 25): interior slack positive
  on all 578 sampled states; uniform grid min 0.0017 / median 0.29 (500 test), 0.0011–0.0019 (78 border); network
  durations min 0.0067 / median 0.31 (test), 0.0037–0.054 (border). Trained network vs exact uniform-grid optimum
  (terminal box never active, so exact): better on all 578 states, median -4.8 % (test), -6.4 % (border), at least
  0.09 % better on every state.
- **Stated limits:** constants very conservative (omega is a sup over the input box: ~6.8 for a duration change of
  norm 5e-3, slacks ~0.3), existence only; open whether an epsilon-optimal continuous policy exists for the joint
  (u, delta) problem (epsilon-optimal set not convex, selection theorems do not apply); slacks sampled, not
  certified over the region. Tests: `tests/test_approximation.py` (5); full suite 88 passed.

## 2026-12-08 — Part B started: Lipschitz-bounded networks with the projection layer

- **Recap of 2026-12-03:** sandwich layers (Wang & Manchester 2023 = LipKernel for MLPs) bound the raw output by
  construction; their only theoretical role was the grid certificate (dropped). Kept as an option, to be judged on
  data (accuracy, robustness). Step-5 networks so far are unbounded.
- **Theory (report.tex, Prop. "Continuity of the layered policy"):** with raw bound gamma, durations are
  gamma-Lipschitz; inputs satisfy ||u - u'|| <= gamma t + sqrt(2 D_u L_g (1+gamma) t (d(a,S)+d(a,S')) / s0)
  (moving-set lemma + perturbation lemma): gamma transfers to the plan only where the projection is inactive.
  Sampled on the unbounded network: raw slope median 23 / max 30 (box units), plan input slope median 16 / max 72.
- **Choice of gamma:** 10 (active), 20, 30 (about the unbounded network's maximum raw slope). The 3 Dec values were
  for |u| <= 1; here |u| <= 10.
- **Trainings** (`logs/runs/lip_pipeline.sh`): exactly the recipe of s5_proj_rev01 (control): pretrain 1500 epochs
  (penalty layer, no penalty) -> projection 150 epochs -> projection 150 epochs + revival 0.1; seed 0; default
  rows (as the control). Probe: 3 s/epoch alone, 1.1 GB; three in parallel ~4.3 s/epoch.
- Code: `--lipschitz` in src/train_step5.py; eval-mode cache of the sandwich matrices (src/lipschitz.py, cleared on
  train/eval switch and load; test added) so online timing is not inflated by the matrix inversions;
  `benchmarks/step5_lip_eval.py` (open loop vs best known optimum, slopes, time); `benchmarks/step5_robust.py`
  (closed loop with measurement noise 1 % / 3 % of the box, input gain -10 %, plant 5 % faster; with the
  acceptance rule and network alone; NOT covered by Theorem 1).

## 2026-12-07 — Part B results: Lipschitz-bounded networks (report.tex Sec. "Lipschitz-bounded networks...")

- **Trainings** (3 pipelines in parallel, ~5.5 h, all finished): s5_proj_lip{10,20,30}_rev01 (+ s5_proj_lip10 before
  the revival stage). For gamma = 10 the revival stage became unstable (training loss 0.66 -> 0.89 -> 0.68,
  revival term up to 7.5) because the network left ~16 of 40 phases at delta_min before it; the best checkpoint is
  its epoch 0. gamma = 20, 30 trained smoothly (final 0.640, control 0.637).
- **Timing lesson (cause of a false alarm):** first open-loop timing gave ~8 ms mean and 20 % of plans over 10 ms,
  also for the control and also with the code of 4082a8c (the clean-timing commit). Cause: hybrid CPU; a one-thread
  job lands on a performance core (5.2 ms mean, max 8.7 ms) or an efficiency core (14.7 ms, every plan over
  10 ms). Timing runs are now pinned (`taskset -c 2`); rule added to CLAUDE.md. The budget claim holds on a
  performance core only.
- **Open loop** (100 test states, benchmarks/results/step5_lip/open_loop.json, pinned, alone): median / max gap to
  the best known optimum: control 0.18 / 0.60 %, gamma 10 2.6 / 10.2 % (before revival) and 3.8 / 13.3 %, gamma 20
  0.51 / 1.87 %, gamma 30 0.63 / 1.75 %. All plans valid. Raw slope sits at the bound for 10 and 20 (9.9, 19.0 max);
  for 30 max 24.6 (control 29). Plan input slope max: control 72, bounded 41-50 (proposition: the moving set adds
  slope). Time 5.0-5.4 ms mean, max <= 8.5 ms.
- **Closed loop** (100 test states x 8 s, cost level 25, 3 pinned jobs in parallel; control = results/step5_cl300_cert
  part0): every network kept the limits (max |x2| <= 3.4998), the decrease, 0 check failures, all in X0(25).
  Realized cost vs control (median / max): gamma 20 +0.26 / +0.72 %, gamma 30 +0.24 / +0.88 %, gamma 10 +1.8 /
  +7.1 % and +2.3 / +7.6 %. **Acceptance**: control 93.5 % (worst run 67 %), gamma 20 99.4 % (98 %), gamma 30
  99.0 % (91 %), gamma 10 72-75 % (worst runs 0-20 %; first plan rejected in 19-28 % of runs: worse than the
  uniform-grid optimum). One seed per network: the acceptance gain is not yet separated from training noise.
- **Robustness** (results/step5_robust, 50 states x 5 s): no gain from the bound. Runs violating 3.5 (of 50) and
  largest excess, network alone: noise 1 %: control 5 / 0.12, bounded 7-9 / 0.13-0.16; noise 3 %: control 7 / 0.36,
  bounded 7-10 / 0.43-0.47; gain -10 %: 8 / 0.20 vs 8-10 / 0.18-0.22; plant 5 % faster: 8 / 0.09 vs 8-10 /
  0.08-0.09. The acceptance rule changes counts by at most one run. Nominal: no violation anywhere.
- **Decided with the user (2026-12-08): Lipschitz bounds dropped.** Keep the unbounded network as the main one; the bound gives no
  guarantee and no robustness (gamma = 20 had higher acceptance for ~0.3 % cost, not pursued). The sandwich code
  stays in src/lipschitz.py as an option. Robustness to noise would need tightened constraints in the plan, not a smoother policy.

## 2026-12-08 — Goal agreed with the user, and the checklist to reach it

**Goal now:** a framework that is well-posed theoretically and validated on the simplest system (Pannocchia's,
with state limits). Optional items (per-time decay rate, constraint tightening for noise) are set aside. The
linearized cart-pole (with the final ~50 000-run statistical validation) stays the very last step.
What was missing on 2026-12-08 (user asked to keep this list; status updated as items close):
1. **Network-alone theory** (report Sec. "The network alone"): Lemma "validity for any network" (projection +
   duration guard anchored at the shifted durations; proof by induction on the shift lemma, which does not need
   J <= W_bar) and Theorem "network alone" (deterministic per trajectory with decrease factor a, plus the
   Clopper-Pearson statement). *Status: done 2026-12-08 (numbers in; remark on choosing a after the runs added).*
2. **Statistical runs** (`benchmarks/step5_stat.py`, 3 x 5000 states, uniform on box cap X0(25), network alone,
   switch to the terminal law at x'Ex <= 1e-4). *Status: done 2026-12-08, see the entry below.*
3. **Report brought in line with the decisions** (biggest item, ~1 day): report.tex is still built around the old
   plan (goal "Lipschitz bound by construction"; Sections 4-5 = Lipschitz network and grid certificate Theorem 2,
   both dropped). Restructure: problem -> deterministic guarantee (Theorem 1) -> network and approximation result
   -> network-alone probabilistic guarantee -> validation; dropped parts to a short appendix or removed.
   *Status: done 2026-12-08 (report.tex restructured: Secs 1-12 + Appendix A "Approaches tried and dropped";
   content moved, not deleted; pre-restructure version in git history at 37f9f62).*
4. **Unit test of the anchored guard.** *Status: done (tests/test_step5_layers.py, state found next to the limit
   where the uniform grid fails and the shifted durations work).*

## 2026-12-08 — Point 4b results: statistical validation of the network alone

Runs: `benchmarks/step5_stat.py`, network s5_proj_rev01, 3 parts x 5000 states (seeds 20261208 + 1000 i), cores 2/4/6,
10:25-13:47. Distribution: uniform on box cap X0(25) by rejection (26 273 draws, 57 % accepted). 3 971 285 plans.
Numbers: `benchmarks/results/step5_stat/summary.json` (+ part*.npz, per-trajectory records).

- **Validity, level, cap, reach: 0 failures out of 15 000.** max |x2| = 3.49977 (dense simulation); no non-finite
  network output; guard moved in 179 steps; max W0 = 14.6 <= 25; every run reaches x'Ex <= 1e-4 by 10.6 s.
  First plan cheaper than the uniform-grid optimum on every state (median -4.6 %). Realized cost <= W0 + 0.02 %.
- **Decrease W_{k+1} <= W_k - a l_k: not met with the expected a = 0.95.** Failures: a = 1: 14 120; 0.99: 642;
  0.95: 116; 0.9: 95; 0.75: 59; **0.5: 0**. Clopper-Pearson, beta = 1e-6: a = 0.95 -> eps = 1.17 %; a = 0.5 ->
  eps = 0.092 %, or 0.104 % with the union bound over the six factors (beta/6 each).
- Where the decrease fails (8 worst replayed): one step (sometimes two) among the first four, at x'Ex = 25-31 (far
  outside X_f, alpha = 4.19), from high-cost states (median W0 8.9 vs 3.2 overall); the cost still drops by 60-64 %
  of the stage cost; afterwards a = 0.95 holds. Smallest ratio over all runs 0.603. The strict (a = 1) failures are
  tiny (median per-run minimum ratio 0.99975): without the cost comparison the new plan is often slightly worse
  than the shifted one.
- **Decision (taken by me while the user was away, as they authorized; to be reviewed):** state the result with
  a = 0.5, using the union bound over the six factors fixed in the script before the run (committed in 37f9f62), so
  that choosing a after the run is legitimate: with confidence 1 - 1e-6, at least 99.9 % of starting states are good
  with a = 0.5, rho_a = 0.99977 per step. The a = 0.95 number (1.2 %) is reported next to it. No rerun: the union
  bound already makes the statement valid; a fresh run with a fixed would only change 0.104 % into 0.092 %.
- Possible improvement (not done, would change the network): more training weight on high-cost states near the
  state limit, where the network is least accurate.
- `step5_stat.py`: summary now also gives `eps_simultaneous` (beta / number of factors) and `plans_total`.
- Report: Sec. "The network alone: statistical validation" filled in; remark on choosing a after the runs; summary
  box updated. With this, items 1-4 of the checklist are closed: the goal (well-posed framework validated on
  Pannocchia's system) is reached, pending the user's review.


## 2026-12-08 (evening) — Report made rigorous for the user's review; final validation in one configuration

User (2026-12-08): accepted the a = 0.5 statement; asked to update the report rigorously, with simulations, before
reading it tomorrow; cart-pole after that.

**Independent review** (fresh agent, read-only, report.tex only). Found and fixed:
- **Error:** "at least 99.9 % / at most 0.1 %" used the single-factor bound 0.092 %, but a = 0.5 was chosen after the
  run: the valid figure is the simultaneous one, **0.104 % (at least 99.89 %)**. Fixed in summary and Sec. statval.
- **Error:** the approximation proposition/corollary cannot hold on all of X0: at a boundary point of X0 inside the box
  the valid set has no interior (otherwise nearby states would be in X0). Domain now stated: compact sets with
  slack >= s0 > 0, exhausting the interior of X0. Summary item reworded. Validity is unaffected (lemma alonevalid).
- **Overclaim:** "validity for every weight during training" (training uses the elastic layer; limits at every
  instant need W <= W_bar). Reworded.
- **Gaps closed in the text:** kappa_f >= 1 and J(z_f) <= alpha/2 <= W_bar in the network-alone proof; tolerances do
  not accumulate along the induction (terminal level alpha(1+1e-8) < certified 4.229); "finite outputs"; the
  closed-loop cost bound is W0/a + 1/2 x'(E - P_inf)x (<= W0/a + alpha_s/2), not W0/a; what exactly is sampled
  (code-accepted subset; tolerance 1e-9 on the events); informal Theorem 1(ii) restricted to bounded-cost starting
  sets; x0 row in the normalized constraints; E >= P_inf listed in the curvature lemma; alpha = 3.92 vs 4.19
  explained; the network-alone remark in rem:full reconciled with the scheme (a cheap J <= W_bar check would make the
  continuous-time limits deterministic; not used); sample-count notation n, f (was K, k: clashes); leftovers from
  the Lipschitz approach; "margins far above rounding" replaced by the number (-1.5e-8). Not changed: other
  notation overloads (S, M, rho, lambda used for several objects) — to tidy before a submission.

**Final validation** (`benchmarks/final_eval.py`, results/final_eval/summary.json; 60 test states x 10 s; network
s5_proj_rev01, rows cost level 25, anchored guard; network runs pinned to core 2, alone; solver/fixed-sampling runs
3 in parallel on cores 2/4/6). Realized cost vs online solver (optimized sampling, SLSQP warm start + acceptance):
- fixed sampling (uniform 0.25 s, convex program each period): +4.8 % median, [+0.2, +28.9] %, never cheaper;
- network + rule and network alone: -1.4 % median, [-5.8, +0.003] %, cheaper on 58 / 57 of 60 (the solver is local).
- max |x2|: 3.4975 / 3.4862 / 3.49978 / 3.49979. Rule: 0 check failures in 20 050 steps, decrease up to 1.8e-13,
  acceptance median 98 % (worst run 75 %), first plan always accepted, terminal plan never needed, guard never moved.
  Network alone: smallest decrease ratio 0.993.
- Time per instant: solver mean 0.92 s, median 0.15 s, max 8.7 s (always above 10 ms); fixed sampling 9.2 ms (with
  QP construction; its budget is 0.25 s); network + rule 5.5 ms mean, 8.1 ms max; alone 4.4 / 7.5 ms; 0 steps above
  10 ms. First step of the rule scheme (uniform-grid program) up to 85 ms, excluded.
- Figures: results/final_eval/plots/{closed_loop,cost_time,stat}.png (`benchmarks/plot_final.py`).
- Report: Sec. Validation rewritten: final configuration first (closed loop of 4 controllers, open loop, statistical,
  robustness), earlier evaluations moved to a subsection "How the final configuration was chosen" with their settings
  stated (rows M = 347, first network, unpinned timing). Old figures of s5_proj dropped from the report.
- **Best known optimum recomputed with the final rows** (`step5_optimum.py --cost-level 25`, starts: uniform grid,
  network, 4 random, earlier best; results/final_eval/optimum/summary.json): network first plan +0.18 % median,
  +0.36 % p90, +0.60 % max, within 1 % on 100/100; solver from the uniform grid +1.66 % median, +6.3 % max, within
  1 % on 39/100. The reference moved by at most 0.003 % vs the earlier one (old rows). Not certified global.
  Incident: one random start had no valid input and qpOASES raised (part 50-99 crashed after 48 states, nothing
  saved); fixed by skipping such starts (try/except), part rerun as 50-75 and 75-100; random-start seed = absolute
  test index.

## 2026-12-09 — Validation section extended (user request): closed loop vs open-loop optimum, phases, perturbed plant

User (2026-12-09), before the cart-pole: add to the report (1) the closed-loop network against the open-loop global
optimum, (2) the phases (durations) obtained, (3) perfect model vs a model with noise / uncertainties.

**(1) Closed loop vs open-loop optimum** (`benchmarks/final_extra.py`, results/final_eval/extra.json; stored runs
only). Rigorous lower bound for ANY controller on the same cost: 1/2 x0'P_inf x0, because E >= P_inf. This is the
existing report lemma costbound at t = 0 (I first wrote it as a new lemma, then saw the duplicate and removed it). It turned out very tight: the best known optimum is
0.047 % above it in the median (0.044 % median / 0.80 % max on the 51 states where the limit is not nearly active;
2.4 % median on the 9 where it is, the bound ignores the limits). So "not certified global" is now quantified: on half
of the states the global optimum is at most 0.047 % cheaper than the best known one. Realized closed-loop cost over
10 s vs J* (60 states): network + rule +0.052 % median, max +0.18 %, cheaper than J* on 5/60 (it uses ~300 phases, not
40); network alone +0.055 %; online solver +1.48 % (max +6.3 %); fixed sampling +6.1 % (max +31.7 %). The closed loop
of the network is closer to J* than its own first plan (+0.18 %): replanning corrects it; realized < W0 on every
state (median -0.12 %).

**(2) Phases** (100 states, first plans). Both schedules strongly non-uniform (short first phases, long last ones),
but the network does NOT reproduce the optimal schedule: optimum first phase 15 ms (10-70), 20 phases within 0.62 s,
3 phases at the 1 s cap; network first phase 30 ms (22-68), 20 phases within 2.2 s, 0 at the cap; largest switching
time difference 2.9 s in the median state. Costs still within 0.18 %: many schedules are nearly optimal (same
reason the local solver stops at different points). Checked and NOT claimed: "late phases do not matter" (7 % of the
optimal cost is incurred after 1 s, 2 % after 2 s). Closed loop: network replans every 31 ms (10th-90th pct 29-31.5 ms)
all the way, also near the origin; consistent with the optimum because without active limits the cost is homogeneous
of degree 2, so optimal durations depend only on the direction of x. Note: the `uniform_*` arrays in
results/final_eval/optimum/*.npz are the SOLVER STARTED FROM the uniform grid, not the uniform grid.

**(3) Perfect vs perturbed plant** (`benchmarks/final_robust.py`, results/final_robust/summary.json; 60 states x 10 s,
1500 runs, all completed; controllers plan with the nominal model). Replaces the old robustness paragraph (step5_robust,
50 states x 5 s, network alone without the switch). Perturbations: noise 1 %/3 % of box half-widths, input gain -10 %,
A x 1.05, random 5 % on every nonzero entry of A, B (seed 1000+i), random + noise 1 %. Controllers: network + rule,
network alone (switch at x'Ex <= 1e-4 as in final_eval), fixed sampling, open-loop optimum without feedback (model
errors only). Cost measure: excess over the lower bound of the TRUE plant 1/2 x0'P_inf(Ap,Bp)x0 (cost vs own nominal
mixes plant change and controller loss: the faster plant is ~3 % cheaper for everyone). Rigorous only if
E >= P_inf(Ap,Bp): fails for 6/60 random plants (min eig down to -0.098), excluded from those cost numbers.
Network + rule, median (p90) above the true bound: nominal 0.10 (0.79) %; noise 1 % 1.0 (2.9); noise 3 % 5.8 (18.5);
gain 0.12 (0.62); faster 0.12 (0.71); random 0.14 (0.73); random+noise 1.0 (2.9). Open loop: 0.05 nominal -> 0.46-0.75 %
with model errors (feedback absorbs model error in cost). Fixed sampling ~6-7 % throughout, 11.4 % at 3 % noise.
Noise adds a roughly constant absolute cost: +0.17 (network) vs +0.10 (fixed sampling) median at 3 % (hence +53 % on a
state of nominal cost 0.30). Limit exceeded: networks 5-8 runs of 60 (max 0.36), fixed sampling 8-14 (max 0.38),
open loop 5-8 (max 0.29). Rule and alone: cost within 0.31 % on every run, same runs exceed the limit.

**Oddities found and checked (user asked to look for strange behaviour, 2026-12-09):**
- Alternation of the rule near the origin: 973 of 20 050 applied phases < 20 ms (45 runs) with the rule, none for the
  network alone. Replay of run 7: network plans (29.6, 13.5, 14.4, ...) ms; every other step its new plan is slightly
  costlier than the shifted one, the rule applies the shifted plan (first phase = network's previous 2nd phase,
  13.5 ms), then accepts the network again. Harmless (guarantee, cost), but consecutive network plans are not
  consistent with each other. Same effect as the decrease ratios slightly < 1. In report Sec. phases.
- Report statement corrected: "shortest 10 ms: the first phase of their plans is short" was wrong; the 10.4 ms phase is
  a shifted plan applied by the rule; the network alone never applies a phase < 21 ms.
- Under perturbations the network sometimes returns NO plan (layer and guard fail): only at steps where the shifted plan
  is also invalid at the measured state (state beyond the limit, or a measurement beyond it). Then the shifted plan is
  applied, also by "network alone". 5-10 runs per perturbation, 17-29 steps. Never a finite plan failing the check.
- With noise the network alone rarely reaches its switch level 1e-4 (24/60 runs at 1 %, 0/60 at 3 %): below the noise
  floor; a real implementation needs a larger switch level.
- Rule rejections: 5.7 % of steps nominal (alternation), 0.6-1.2 % with gain/faster plant, 26 % with random parameters
  (up to 76 % in one run). Cost identical to network alone within 0.04 % in those runs. Cause NOT traced (open).
- Checked, not bugs: network alone switching at 1.5 s on a perturbed plant (same state switches at 2.4 s nominally;
  nominal switch times 1.42-9.83 s); qpOASES "QP infeasible" messages in logs (states with no valid plan).
- Batch jobs used ~8 cores each (NumPy/SciPy threads; torch.set_num_threads does not limit them): 4x slower with 3
  in parallel. Now launched with OMP/OPENBLAS/MKL_NUM_THREADS=1 (CLAUDE.md). Published timings were pinned with
  taskset, unaffected.

## 2026-12-09 — Cart-pole: proposed plan and setup (NOT started; awaiting the user's decisions)

The user asked for the plan first, then put the cart-pole on hold (questions on the report come first). Nothing
implemented. Probes (scratchpad scripts, not kept; numbers below):
- **Model:** Paper Eq. 49 (M = 1, m = 0.1, l = 0.5): A = [[0,1,0,0],[0,0,-0.981,0],[0,0,0,1],[0,0,21.582,0]],
  B = [0,1,0,-2]'; Q = diag(1, 0.1, 100, 0.1), R = 0.01, |F| <= 10, T = 5 s, N = 40, delta_min = 10 ms.
  Unstable pole 4.646 rad/s (doubling time 0.15 s). Paper reference x0 = [-5,0,0,0]: lower bound
  1/2 x0'P_inf x0 = 20.18 vs Paper J* = 20.535 (Paper uses another terminal cost): consistent.
- **Terminal ingredients (design_sampled_terminal), cap on the phase length:** feasible for 0.5 s (= T/10) but
  trace E = 567 vs trace P_inf = 18.8 (terminal cost dominates); 0.25 s: trace 48.8, E - P_inf min eig 1.5e-4,
  K = [0.86, 1.61, 25.05, 5.2]; 0.2 s: trace 35.9. Fine-grid check max eig <= -1e-6 in all cases (grid check,
  not yet certified on the continuum). Proposal: cap 0.25 s (our choice, not the Paper's T/10).
- **Single shooting is numerically broken:** condensed Hessian of the uniform-grid input problem has condition
  number 3e13 (T = 3 s), 1e18 (4 s), 4e21 (5 s); at T = 5 s the box-constrained solve returns cost 76.96 (lower bound
  20.18: wrong). Affects solver, state rows, projection layer and training gradients alike.
- **Fix (proposed): pre-stabilized parametrization** u_i = K x_i + v_i (K = sampled terminal gain, x_i = state at
  the start of phase i); the network outputs v. Same plans (bijection for fixed durations), still piecewise
  constant; condition number 26 (T = 5 s), unconstrained uniform-grid cost 20.47. Pannocchia = special case K = 0
  (test: reproduce it exactly). Terminal phase of the shifted plan = "v = 0". Input limit becomes linear rows in v.
  Cost and gradient to be computed in closed-loop form (not by chaining dJ/du, which has entries ~1e10).
- **To fix by measurement:** track limit |p| <= L (binding on 20-40 % of starting states, as for Pannocchia), angle
  limit ~0.35 rad (linearization credible), start box ~ p +-5, pdot +-2, theta +-0.2, thetadot +-1 intersected with
  the valid-start set; Paper x0 as a test state; one plan within the 10 ms budget (rows roughly double).
- **Steps:** 0 code (builder, feedback form everywhere, tests; terminal certificates; limits/box), 1 solver
  baseline (check Paper case), 2 data + training (short measured run first), 3 validation as for Pannocchia
  (open loop vs best known optimum, closed loop 4 controllers, ~50 000-state statistical run of the network alone,
  perturbed plant; optional nonlinear cart-pole plant as robustness only), 4 report section.
- **Decisions asked of the user:** (1) cap 0.25 s; (2) network outputs v (corrections to the terminal feedback);
  (3) track + angle limits, values by measurement; (4) keep the Paper's weights, input limit, T = 5 s.
- Also pending: reword the index-matched "2.9 s switching-time difference" in report Sec. phases (comparison by
  phase index exaggerates; phase length vs time: network ~1.7x longer in the first second, ~0.6x after 3 s).

## 2026-12-09 — Future development (user: "note it"): terminal gain depending on the phase length, K(δ)

Not implemented; recorded as a possible future development at the user's request.
- **Idea:** Assumption 3(a) asks one gain K and one E for every holding time in [δmin, δmax]. The phase appended
  by the shift (eq. shift) has a KNOWN length δ0 (the applied first phase), so the terminal law may be
  u = K(δ0) x with a common E: condition (a) per δ with its own K(δ), (b) per δ with K(δ). Lemma 4 still holds
  (invariance of X_f and the cost decrease come from the common E). Network-alone switch to the terminal law
  would hold u = K(δ)x with the δ used.
- **Why:** less conservative. For unstable systems one K for all lengths forces a small δmax (cart-pole probe:
  δmax 0.5 s gives trace E 30x trace P_inf; 0.25 s gives 2.6x). K(δ) could allow longer phases and/or smaller E.
- **Computation:** common Y = E^-1, one W(δ) = K(δ)Y per grid point in the LMI (13): still convex. Cost: the
  certificate on the continuum of δ needs K(δ) between grid points (e.g. interpolation of W(δ), or the
  sampled-data LQR gain K_d(δ) with its own continuity bound); the level α must hold for every δ with K(δ).
- Related observations from the same discussion (not yet in the report; offered to the user): (i) E ⪰ P_inf
  (Assumption 3(c)) follows from 3(a) — sum (a) over infinitely many terminal phases: ½x'Ex ≥ cost of that
  input ≥ ½x'P_inf x; (ii) existence of terminal ingredients: always for A Hurwitz (K = 0, Lyapunov E, exact
  for every δ); for (A, B) stabilizable, for δmax small enough (expand D(δ) = δ[(A+BK)'E + E(A+BK) + Q + K'RK]
  + O(δ²) with K the continuous-time LQR gain and E making the bracket −ε(Q + K'RK)).

## 2026-12-09 — Report revision for readability, and re-check of the theory (user request)

User request: introductions ("cappelli") to the sections, a short high-level introduction before the theory (what
we want and why), brief comments on how good the assumptions are, a re-check of all the theory (revise, split or
demote results where needed), and a look at the experimental part. Done in `report.tex` (compiles, no overfull
lines, no undefined references):
- **Introductions:** every section opens with "What this section does". **New section** "The guarantees: what is
  proved, and why" before the theory: goals G1 safety at every instant, G2 exponential stability, G3 cost
  (measured only); why the network itself is not certified (dropped Lipschitz/grid approach); the three results;
  a table of the assumptions with status and how restrictive each is.
- **Assumptions commented** where used: (A1)-(A3) (only "exact model, no noise, no delay" is an idealization);
  terminal ingredients (new Proposition "Existence of terminal ingredients": A Hurwitz -> K = 0 and the Lyapunov
  E satisfy (12) with equality for every δ; (A, B) stabilizable -> holds for δ up to some δ̄ via D(δ) = δD'(0) +
  O(δ²); level α small -> inclusions); Assumption 3 ("How restrictive"); self-consistency ρ(𝒦)τ²/8 < 1
  (ρ(𝒦) = 21 with x2 the only limited coordinate: 0.026 at n_c = 10, 0.66 at n_c = 2, 2.6 at n_c = 1, so
  n_c >= 2 suffices); starting region X0(W̄).
  Cart-pole numbers quoted there (probe, not certified): the first-order construction of the proposition works
  only up to δ ≈ 5-40 ms (continuous-time LQR gain, ε in [0.01, 1]); the LMI design is feasible up to 0.5 s but
  with trace E ≈ 30 x trace P_inf (2.6 x at 0.25 s).
- **Theory changes:**
  - The informal "Theorem 1" is now a box "The guarantee, informally" (not a theorem); `thm:full` is the
    precise statement. Theorem numbers shift: acceptance rule = Theorem 1, network alone = Theorem 2.
  - Assumption 3(c) E ⪰ P_inf removed: it follows from 3(a) (new Lemma `lem:EP`, via the integrated Riccati
    inequality (riccint) applied to the terminal-law input over infinitely many phases). Still checked: 0.084.
  - Network alone: old Theorem 3 split into Definition (good state), Proposition `prop:goodtraj` (a finite check
    certifies the whole trajectory, old part (i)) and Theorem `thm:alone` (old part (ii)) with ε(f, n, β) defined
    by the binomial equation (eq:cp), a proof of the Clopper-Pearson bound, a worked example, and a remark that
    the statistics is standard (Clopper-Pearson; Hertneck 2018 uses Hoeffding) and what is specific. The table
    values were recomputed independently with scipy (beta quantiles): all match.
  - Hypothesis α <= 2W̄ made explicit (used after the switch to the terminal law; 4.19 <= 50 here).
  - Rule 4 and the informal box reworded (decrease written W_{k+1} <= W_k - ½c‖x_k‖²; why rule 4 is needed).
  - Notation clashes removed: Schur complement S(δ) -> Σ(δ) (vs valid set S(x0, δ)); blocks M, Λ of T̃ -> L_xu,
    L_u (vs curvature M); W = KY in the LMI -> Z (vs cost W_k); compact set 𝒦 of Lemma "uniform interior point" ->
    𝒞 (vs 𝒦 = |A²|); interval [a, b] of Lemma "between check points" -> [t_a, t_b] (vs raw outputs a, b); decrease
    factor a -> ζ (vs raw inputs a_k).
  - Section 7: "interior point" defined as a Slater point (every constraint strict; equivalent here except for
    the row at x0, which must hold strictly); the domain paragraph now says why the sets X^{s0} exhaust the
    interior of X0 (joint convexity in (u, x) for fixed durations, strict at (0, 0)).
- **Experimental part:** numbers re-checked against `final_eval/summary.json`, `extra.json`,
  `step5_stat/summary.json` (all consistent). Sec. "The phases" rewritten: the index-matched "2.9 s
  switching-time difference" is now presented as an artefact of comparing by index; the comparison at the same
  time and four flatness tests come from the new script `benchmarks/final_phases_why.py` (results
  `final_eval/phases_why.json`, 2 min 44 s, 1.0 GB peak): network/optimum phase length 1.66 (first second),
  0.75 (1-3 s), 0.62 (after 3 s, ~last 1 % of the cost; 99 % of the optimal cost is paid by 2.85 s in the median);
  state trajectories within 1.0 % of ‖x0‖ (median; 3.0 % max); optimum's durations after 1 s set equal (best
  inputs) +0.025 % (max 0.11 %); network durations with best inputs 0.15 % vs 0.18 %; along the segment between
  the two duration vectors the cost decreases monotonically in the median, 11/100 states have an interior bump
  (<= 0.29 %); SLSQP started at the network plan (first 20 states) ends within 0.03 % (median; max 0.29 %) of the
  best known optimum but at the optimum's schedule on only 6/20. Not used in the report: the optimum's phase
  length vs the slope of its own input (rank correlation -0.98) — partly circular, since the slope is computed
  from the same durations. Figure `phases.png`, middle panel: now phase length vs time (`final_extra.py`;
  `extra.json` regenerated and unchanged, checked). Timing row label clarified (median over runs of the mean;
  max over all instants). Summary box updated; open issues: cart-pole probe findings, K(δ) item.
- **Independent review of the theory** (a separate agent, given only the tex, on the snapshot taken before these
  edits; it redid the algebra and recomputed the constants: X = (5.83, 18.88, 12.05), M2 = 264.15,
  spr(𝒦)τ²/8 = 0.02625, c = 0.009746, c2 = 10.39, ρ = 0.999531, ρ(ζ=0.5) = 0.999766, λmin(E - P_inf) = 0.0843,
  all 18 Clopper-Pearson entries). Verdict: Theorem "acceptance rule", the per-trajectory part of "network
  alone" and all lemmas hold as proved. Found, and fixed in the report:
  - *Error:* Section 7 said "S has an interior point iff max σ > 0"; false when the row at x0 (independent of u)
    is active. The hypothesis is now "a strictly valid input" (Slater point) everywhere.
  - *Error:* the Section 5 statement of the approximation proposition lacked u*(0) = 0 (every network with the
    layer has zero input at the origin); added there and in the summary. Tietze replaced by the isolated-point
    argument.
  - *Gap (statistics):* the runs decide "good" with tolerances (decrease ratio >= ζ(1 - 1e-9); cap W <=
    ½x'Ex(1 + 1e-9) + 1e-15; checked in `benchmarks/step5_stat.py` l. 103, 158), i.e. leniently, so the bound
    was on the lenient event, not on the exact one as stated. Fixed by putting the tolerances θ = 1e-9,
    θ0 = 1e-15 in the definition of a good state; the per-trajectory proposition holds with
    ρ_ζ = 1 - (1-θ)ζc/(2c2'), c2' = λmax(E) max(½(1+θ) + θ0/α_s, W̄/α) = c2 here (ρ_ζ changes by < 1e-12).
  - *Gaps (unstated hypotheses):* α_s <= 2W̄ (used after the switch); coordinates without rows need x̄_k >= X_k
    (±100 >= 5.8, 12.1); margins below the limits, M τmax²/8 < x̄ (0.33 < 3.5; zero input valid at the origin).
    All stated now. Lemma "cost bounds the state" now notes that only A'P + PA + Q - PBR⁻¹B'P ⪰ 0 and E ⪰ P are
    needed: the computed P_inf has Riccati residual 6.8e-15 (λmin(Q) = 1), so P = (1 - 1e-14)P_inf is exact.
  - *Clarity:* "limits by construction" now says rows at check points by construction, limits at every instant
    for plans of bounded cost; "no continuous map approximates it, with or without the layer" restricted to the
    durations (continuous where the guard is inactive); ρ ∈ [0, 1) with c <= λmin(E) from (a); the first plan at
    k = 0 in the Sec. 3 scheme; the starting regions told apart (X0 of Sec. 5, X0(W̄), X_δ̄ in Sec. 7); symbols:
    𝒳 -> 𝒟 for the compact set of Sec. 7, 𝒰 -> 𝒰^N for the plan box, spectral radius ρ(𝒦) -> spr(𝒦), sup S_j ->
    χ_j, m_j written out, y = off + Qu -> x_N, Ψ = Φ_K noted, elastic penalty symbol removed, curvature constants
    defined before "valid" (was a forward reference); gradient through the layer: affine only where the active
    set is locally constant and the ellipsoid inactive; statistical sample: seeds never used before, and the
    network, W̄, α_s, time limit and factor list fixed before drawing (checked in this log, 2026-12-08 entry);
    corollary renamed "Within ε of ..."; Hausdorff bound needs ω < s/2; Remark "inter-sample" now uses the
    first/last-exit argument.
  - Not changed: τ is both a node time (Secs 1-2, always indexed) and the sub-interval length (Secs 5-6); S_j
    (cost recursion, the Paper's notation) vs S(x0, δ) (valid set).
