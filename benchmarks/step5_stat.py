"""Point 4b: statistical validation of the step-5 network used ALONE (no acceptance rule), with state limits.

Scheme ("network alone, dual mode"): outside the switch set X_s = {x'Ex <= switch_level} (default 1e-4, X_s inside
the terminal set X_f = {x'Ex <= alpha}) the applied plan is the network plan after the projection layer, with the
duration guard anchored at the shifted previous durations (uniform grid at k = 0); no cost comparison, no fallback.
At the first sampling instant with x in X_s the controller switches to the terminal law u = K x (certified for every
holding time, point 4a): from there on, limits, invariance and exponential decay are deterministic, so the simulation
stops.

Deterministic part (report, lemma on the network alone): every plan is valid whatever the weights (projection +
anchored guard). It is still checked here, independently. Random part: per trajectory from x0,
    valid  : every applied plan passes the independent check (rows, box, terminal; tolerance 1e-7), and the dense
             simulation (`dense` points per phase) keeps |x2| <= limit + 1e-7;
    level  : W_0 <= W_bar (cost level of the rigorous rows; with the decrease it gives W_k <= W_bar, which the
             continuous-time margin needs);
    cap    : W_k <= 1/2 x'Ex at every step with x in X_f (before the switch);
    decr   : W_{k+1} <= W_k - a l_k at every step before X_s is reached (a = 1 "strong"; the relaxed factors
             ALPHAS are fixed in advance, and eps_simultaneous uses beta / len(ALPHAS) so that a may be chosen later);
    reach  : X_s reached before t_final.
Success = all five. With f failures out of n i.i.d. starting states, the failure probability under the sampling
distribution is <= eps (Clopper-Pearson) with confidence 1 - beta. Distribution: uniform on box cap X0(W_bar),
X0(W_bar) = {uniform-grid convex program feasible with cost <= W_bar} (rejection sampling; rate reported).
This is a statement about that distribution, not a certificate for every state.

    env -u PYTHONPATH venv/bin/python -m benchmarks.step5_stat --model models/s5_proj_rev01.pt --K 5000 --part 0
    env -u PYTHONPATH venv/bin/python -m benchmarks.step5_stat --merge   (combines the parts)
Output: benchmarks/results/step5_stat/part<i>.npz, summary.json
"""

import argparse
import glob
import json
import os
import warnings

import numpy as np
import scipy.linalg as sl
import torch

from benchmarks.step5_eval import candidate_fn, load
from src.constrained_solver import ConstrainedSolver
from src.constraints import StateConstraints, feasible_on_grid
from src.stat_validation import eps_upper
from src.terminal import stage_matrix

OUT = "benchmarks/results/step5_stat"
SEED0 = 20261208  # fresh: training draws its states from other seeds
ALPHAS = (1.0, 0.99, 0.95, 0.9, 0.75, 0.5)
BETAS = (1e-3, 1e-6)


def sample_x0(cs, K, seed):
    """K states uniform on box cap X0(W_bar) by rejection. Returns states, their uniform-grid cost, #drawn."""
    p, lvl = cs.prob, cs.sc.cost_level
    lo, hi = p.x0_box
    rng = np.random.default_rng(seed)
    X, Jr, drawn = [], [], 0
    while len(X) < K:
        x = lo + (hi - lo) * rng.random(p.n)
        drawn += 1
        if not feasible_on_grid(cs.sc, x[None])[
            0
        ]:  # same membership test as the training data (linear program)
            continue
        try:
            u, d, ok = cs.uniform_qp(x)
        except RuntimeError:  # qpOASES raises instead of reporting infeasibility
            ok = False
        if not ok:
            continue
        J = float(
            cs.ocp.cost(torch.tensor(u[None]), torch.tensor(d[None]), torch.tensor(x[None]))[0]
        )
        if J <= lvl:
            X.append(x)
            Jr.append(J)
    return np.array(X), np.array(Jr), drawn


def run_alone(f, cs, x0, t_final, switch_level, dense=10, max_steps=20000):
    """Network alone until x'Ex <= switch_level (then terminal law). Returns per-trajectory record."""
    p = cs.prob
    E, alpha, lim = p.E, cs.sc.terminal_alpha, cs.sc.ub[list(cs.sc.coords).index(1)]
    Z = np.zeros((p.n + p.m, p.n + p.m))
    Z[: p.n, : p.n], Z[: p.n, p.n :] = p.A[0], p.B[0]
    T = lambda a: torch.tensor(np.asarray(a)[None])
    x, t, prev_d = np.asarray(x0, float), 0.0, None
    W, ell = [], []
    valid, failed, guard, peak, cap, t_xf = True, False, 0, abs(x[1]), True, np.nan
    while float(x @ E @ x) > switch_level and t < t_final and len(W) < max_steps:
        xEx = float(x @ E @ x)
        if xEx <= alpha and np.isnan(t_xf):
            t_xf = t
        anchor = None if prev_d is None else np.r_[prev_d[1:], prev_d[0]]
        u, d, info = f(x, anchor)
        if not np.all(np.isfinite(u)):  # guard could not repair: should never happen (lemma)
            failed, valid = True, False
            break
        guard += int(info.get("guard_moved", 0))
        valid &= bool(cs.check_plan(u, d, x, tol=1e-7)["ok"])
        W.append(float(cs.ocp.cost(T(u), T(d), T(x))[0]))
        if xEx <= alpha:  # on X_f: W <= 1/2 x'Ex (upper bound of the theorem)
            cap &= W[-1] <= 0.5 * xEx * (1 + 1e-9) + 1e-15
        d0, u0 = float(d[0]), np.asarray(u[0]).reshape(-1)
        z = np.r_[x, u0]
        ell.append(0.5 * z @ stage_matrix(p, d0) @ z)
        for s in range(1, dense + 1):
            Mt = sl.expm(Z * d0 * s / dense)
            xs = Mt[: p.n, : p.n] @ x + Mt[: p.n, p.n :] @ u0
            peak = max(peak, abs(xs[1]))
        x, t, prev_d = xs, t + d0, np.asarray(d)
    W, ell = np.array(W), np.array(ell)
    a_k = (W[:-1] - W[1:]) / np.maximum(ell[:-1], 1e-300)
    reach = float(x @ E @ x) <= switch_level
    return dict(
        valid=valid and peak <= lim + 1e-7,
        failed=failed,
        peak=peak,
        W0=W[0] if len(W) else np.nan,
        alpha_min=float(a_k.min()) if len(a_k) else np.inf,
        cap=cap,
        n_viol=int(np.sum(W[1:] > W[:-1] - ell[:-1] + 1e-12 * max(1.0, W[0]))) if len(W) > 1 else 0,
        reach=reach,
        t_reach=t if reach else np.nan,
        t_xf=t_xf,
        steps=len(W),
        guard=guard,
        realized=float(ell.sum() + 0.5 * x @ E @ x) if reach else np.nan,
    )


def summarize(R, K, drawn, lvl):
    lvl_ok = (R["steps"] == 0) | (R["W0"] <= lvl)  # steps = 0: started in X_f (terminal law only)
    succ_base = R["valid"] & lvl_ok & R["cap"] & R["reach"]
    out = dict(
        K=int(K),
        drawn=int(drawn),
        acceptance_rate_X0=K / drawn,
        cost_level=lvl,
        distribution="uniform on x0_box cap X0(cost level)",
        checks={},
        relaxed={},
    )
    checks = dict(
        valid=R["valid"],
        level=lvl_ok,
        cap=R["cap"],
        decr=R["alpha_min"] >= 1 - 1e-9,
        reach=R["reach"],
    )
    checks["all"] = np.all(list(checks.values()), axis=0)
    for c, ok in checks.items():
        k = int((~ok).sum())
        out["checks"][c] = dict(failures=k, eps={f"{b:g}": eps_upper(k, K, b) for b in BETAS})
    # The factors in ALPHAS are fixed in advance; choosing one after seeing the data is covered by the union
    # bound: all len(ALPHAS) statements hold together with confidence 1 - beta when each uses beta / len(ALPHAS).
    for a in ALPHAS:
        k = int((~(succ_base & (R["alpha_min"] >= a * (1 - 1e-9)))).sum())
        out["relaxed"][f"{a:g}"] = dict(
            failures=k,
            eps={f"{b:g}": eps_upper(k, K, b) for b in BETAS},
            eps_simultaneous={f"{b:g}": eps_upper(k, K, b / len(ALPHAS)) for b in BETAS},
        )
    am = R["alpha_min"][np.isfinite(R["alpha_min"])]
    out["alpha_min"] = dict(
        min=float(am.min()), p1=float(np.percentile(am, 1)), median=float(np.median(am))
    )
    out["steps_violating_strong"] = int(R["n_viol"].sum())
    out["candidate_failed"] = int(R["failed"].sum())
    out["guard_steps"] = int(R["guard"].sum())
    out["max_abs_x2"] = float(R["peak"].max())
    out["W0_max"] = float(np.nanmax(R["W0"]))
    fp = (R["W0"] - R["J_ref"]) / R["J_ref"]
    fp = fp[np.isfinite(fp)]
    out["first_plan_vs_uniform"] = dict(
        median=float(np.median(fp)),
        max=float(np.max(fp)),
        share_not_worse=float(np.mean(fp <= 1e-12)),
    )
    out["started_in_Xf"] = int(np.sum(R["t_xf"] == 0))
    out["t_enter_Xf"] = dict(median=float(np.nanmedian(R["t_xf"])), max=float(np.nanmax(R["t_xf"])))
    rel = (R["realized"] - R["W0"]) / R["W0"]
    out["realized_minus_W0_rel"] = dict(median=float(np.nanmedian(rel)), max=float(np.nanmax(rel)))
    out["t_reach"] = dict(
        median=float(np.nanmedian(R["t_reach"])), max=float(np.nanmax(R["t_reach"]))
    )
    out["steps"] = dict(median=float(np.median(R["steps"])), max=int(R["steps"].max()))
    out["plans_total"] = int(R["steps"].sum())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/s5_proj_rev01.pt")
    ap.add_argument("--K", type=int, default=5000, help="trajectories in this part")
    ap.add_argument("--part", type=int, default=0, help="seed offset (parts must differ)")
    ap.add_argument("--cost-level", type=float, default=25.0)
    ap.add_argument("--t-final", type=float, default=30.0)
    ap.add_argument(
        "--switch-level",
        type=float,
        default=1e-4,
        help="switch to the terminal law when x'Ex <= this",
    )
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    keys = (
        "valid",
        "failed",
        "peak",
        "W0",
        "alpha_min",
        "cap",
        "n_viol",
        "reach",
        "t_reach",
        "t_xf",
        "steps",
        "guard",
        "realized",
    )
    if args.merge:
        parts = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(args.out, "part*.npz")))]
        R = {
            k: np.concatenate([q[k] for q in parts])
            for k in parts[0]
            if k not in ("drawn", "seed", "switch_level")
        }
        drawn = int(sum(int(q["drawn"]) for q in parts))
        res = summarize(R, len(R["W0"]), drawn, args.cost_level)
        res["parts"] = len(parts)
        res["switch_level"] = float(parts[0]["switch_level"])
        res["seeds"] = [int(q["seed"]) for q in parts]
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        print(json.dumps(res, indent=1))
        return
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    net, meta = load(args.model)
    sc = StateConstraints(net.problem, n_check=meta["n_check"], cost_level=args.cost_level)
    cs = ConstrainedSolver(net.problem, n_check=meta["n_check"], sc=sc)
    f = candidate_fn(net, sc, meta["step5_layer"])
    seed = SEED0 + 1000 * args.part
    X, Jr, drawn = sample_x0(cs, args.K, seed)
    print(f"part {args.part}: {args.K} states in X0 out of {drawn} drawn", flush=True)
    recs = []
    for i, x0 in enumerate(X):
        recs.append(run_alone(f, cs, x0, args.t_final, args.switch_level))
        if (i + 1) % 500 == 0:
            print(
                i + 1,
                "done; failures so far",
                sum(
                    not (
                        r["valid"]
                        and r["cap"]
                        and not r["W0"] > args.cost_level
                        and r["alpha_min"] >= 0.95
                        and r["reach"]
                    )
                    for r in recs
                ),
                "(relaxed 0.95)",
                flush=True,
            )
    R = {k: np.array([r[k] for r in recs]) for k in keys}
    R["J_ref"] = Jr
    np.savez(
        os.path.join(args.out, f"part{args.part}.npz"),
        x0=X,
        drawn=drawn,
        seed=seed,
        switch_level=args.switch_level,
        **R,
    )
    print(json.dumps(summarize(R, args.K, drawn, args.cost_level), indent=1))


if __name__ == "__main__":
    main()
