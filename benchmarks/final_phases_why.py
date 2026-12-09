"""Why do the network's schedule and the best known optimum differ so much at almost the same cost?

Report, Sec. "The phases". Uses the stored first plans of benchmarks/results/final_eval/optimum (100 test states:
network plan and best known optimum), plus convex programs on fixed durations (optimal inputs for given durations)
and, on the first states, the local solver (SLSQP) started from the network plan. Measures:
  - how much of the gap is due to the durations: network durations with the best inputs for them;
  - the cost along the straight line between the two duration vectors (best inputs on each);
  - sensitivity to the late phases: optimum durations after 1 s replaced by equal lengths (best inputs);
  - phase length as a function of time (network / optimum), instead of a comparison by phase index;
  - how close the state trajectories and the inputs are;
  - whether the optimum's phase length follows the slope of its own input (long phases where u changes slowly);
  - the solver started from the network plan: where it ends (cost, distance to both schedules).

    env -u PYTHONPATH OMP_NUM_THREADS=1 venv/bin/python -m benchmarks.final_phases_why --n-solve 20
Output: benchmarks/results/final_eval/phases_why.json
"""

import argparse
import json
import os
import time
import warnings

import numpy as np
import torch
from scipy.stats import spearmanr

from benchmarks.final_extra import NET, OUT, load_opt, plan_traj
from benchmarks.step5_eval import load
from src.constrained_solver import ConstrainedSolver
from src.constraints import StateConstraints
from src.optimal_control import cost_numpy

WINDOWS = [(0.0, 1.0), (1.0, 3.0), (3.0, 10.0)]
TG = np.linspace(0.0, 10.0, 4001)


def setup():
    net, meta = load('models/s5_proj_rev01.pt')
    p = net.problem
    sc = StateConstraints(p, n_check=meta['n_check'], cost_level=25.0)
    return p, ConstrainedSolver(p, n_check=meta['n_check'], sc=sc)


def qp_cost(p, cs, x0, d):
    """Cost of the optimal inputs for fixed durations d (convex program), nan if no valid input."""
    try:
        u, _, ok = cs.uniform_qp(x0, delta=d)
    except RuntimeError:
        return np.nan
    if not ok or not cs.check_plan(u, d, x0, tol=1e-7)['ok']:
        return np.nan
    return cost_numpy(p, u, d, x0)


def local_length(d, t):
    """Length of the phase containing each time in t."""
    k = np.minimum(np.searchsorted(np.cumsum(d), t, side='right'), len(d) - 1)
    return d[k]


def schedule_distance(d1, d2, t_end):
    """Median over t in [0, t_end] of |log(length of the phase at t)| ratio: 0 = same local phase lengths."""
    t = TG[TG <= t_end]
    return float(np.median(np.abs(np.log(local_length(d1, t) / local_length(d2, t)))))


def profile(p, x0, u, d):
    """Cumulative share of the cost over time (stage integral, terminal term at the end), input and state on TG."""
    tt, xx = plan_traj(p, x0, u, d, n=40)
    sw = np.r_[0.0, np.cumsum(d)]
    U = np.asarray(u).reshape(p.N, -1)
    k = np.clip(np.searchsorted(sw, tt, side='right') - 1, 0, p.N - 1)
    uu = U[k]
    ell = 0.5 * (np.einsum('ti,ij,tj->t', xx, p.Q, xx) + np.einsum('ti,ij,tj->t', uu, p.R, uu))
    cum = np.r_[0.0, np.cumsum(0.5 * (ell[1:] + ell[:-1]) * np.diff(tt))]
    J = cum[-1] + 0.5 * xx[-1] @ p.E @ xx[-1]
    kg = np.clip(np.searchsorted(sw, TG, side='right') - 1, 0, p.N - 1)
    xg = np.array([np.interp(TG, tt, xx[:, i]) for i in range(p.n)]).T
    return tt, cum / J, U[kg, 0], xg


def per_state(p, cs, o):
    x0, Jo = o['x0'], o['best_J']
    dn, un = o[f'{NET}_delta'], o[f'{NET}_u']
    do, uo = o['best_delta'], o['best_u']
    tto, cso, ugo, xgo = profile(p, x0, uo, do)
    _, _, ugn, xgn = profile(p, x0, un, dn)
    t99 = float(tto[np.argmax(cso >= 0.99)])
    m = TG <= t99
    r = dict(gap_network=float(o[f'{NET}_J'] / Jo - 1), t99_opt=t99)
    r['t999_opt'] = float(tto[np.argmax(cso >= 0.999)])
    r['x_diff_max_rel'] = float(np.max(np.linalg.norm(xgo - xgn, axis=1)) / np.linalg.norm(x0))
    r['u_diff_max_before_t99'] = float(np.max(np.abs(ugo - ugn)[m]))
    r['u_max_before_t99'] = float(np.max(np.abs(ugo)[m]))
    r['gap_network_durations_best_inputs'] = float(qp_cost(p, cs, x0, dn) / Jo - 1)
    lam = np.linspace(0.0, 1.0, 11)
    r['line'] = [float(qp_cost(p, cs, x0, (1 - a) * dn + a * do) / Jo - 1) for a in lam]
    k = int(np.searchsorted(np.cumsum(do), 1.0)) + 1  # phases that start before 1 s are kept
    d2 = np.r_[do[:k], np.full(p.N - k, (p.T - do[:k].sum()) / (p.N - k))]
    r['gap_opt_tail_equal'] = (
        float(qp_cost(p, cs, x0, d2) / Jo - 1) if d2.max() <= p.delta_max + 1e-12 else np.nan
    )
    for a, b in WINDOWS:
        w = (TG >= a) & (TG < b)
        r[f'length_ratio_{a:g}_{b:g}'] = float(
            np.median(local_length(dn, TG[w]) / local_length(do, TG[w]))
        )
    swn, swo = np.cumsum(dn)[:-1], np.cumsum(do)[:-1]
    r['switch_diff_by_index_max'] = float(np.max(np.abs(swn - swo)))
    r['schedule_distance_net_opt'] = schedule_distance(dn, do, t99)
    # optimum: phase length against the slope of its own input (phases inside [0, t99], interior ones)
    mid = np.r_[0.0, np.cumsum(do)][:-1] + do / 2
    uo1 = np.asarray(uo).reshape(-1)
    slope = np.abs(np.gradient(uo1, mid))
    sel = (mid <= t99) & (slope > 1e-9)
    sel[0] = sel[-1] = False
    r['opt_length_vs_slope_spearman'] = (
        float(spearmanr(np.log(do[sel]), np.log(slope[sel]))[0]) if sel.sum() > 5 else np.nan
    )
    if sel.sum() > 5:
        r['opt_length_vs_slope_loglog_slope'] = float(
            np.polyfit(np.log(slope[sel]), np.log(do[sel]), 1)[0]
        )
    return r


def solve_from_network(p, cs, o):
    t0 = time.perf_counter()
    s = cs.solve(o['x0'], u_init=o[f'{NET}_u'], d_init=o[f'{NET}_delta'])
    dn, do, ds = o[f'{NET}_delta'], o['best_delta'], np.asarray(s['delta'])
    tto, cso, _, _ = profile(p, o['x0'], o['best_u'], do)
    t99 = float(tto[np.argmax(cso >= 0.99)])
    return dict(
        valid=bool(s['check']['ok']),
        gap=float(s['J'] / o['best_J'] - 1),
        gap_network=float(o[f'{NET}_J'] / o['best_J'] - 1),
        distance_to_network=schedule_distance(ds, dn, t99),
        distance_to_optimum=schedule_distance(ds, do, t99),
        distance_network_optimum=schedule_distance(dn, do, t99),
        time=time.perf_counter() - t0,
    )


def q(a):
    a = np.asarray(a, float)
    return dict(
        median=float(np.nanmedian(a)),
        p10=float(np.nanquantile(a, 0.1)),
        p90=float(np.nanquantile(a, 0.9)),
        min=float(np.nanmin(a)),
        max=float(np.nanmax(a)),
        n_nan=int(np.isnan(a).sum()),
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--n-solve',
        type=int,
        default=20,
        help='states on which SLSQP is started at the network plan',
    )
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(1)
    p, cs = setup()
    O = load_opt()
    ids = sorted(O)
    R = [per_state(p, cs, O[i]) for i in ids]
    out = dict(n_states=len(ids))
    for k in R[0]:
        if k != 'line':
            out[k] = q([r.get(k, np.nan) for r in R])
    L = np.array([r['line'] for r in R])
    out['line_median_profile'] = [float(v) for v in np.nanmedian(L, 0)]
    out['line_interior_above_both_ends'] = int(
        np.sum(np.nanmax(L[:, 1:-1], 1) > np.maximum(L[:, 0], L[:, -1]) + 1e-5)
    )
    out['line_max_interior_excess'] = float(
        np.nanmax(np.nanmax(L[:, 1:-1], 1) - np.maximum(L[:, 0], L[:, -1]))
    )
    S = []
    for i in ids[: args.n_solve]:
        S.append(dict(state=i, **solve_from_network(p, cs, O[i])))
        print(S[-1], flush=True)
    out['solve_from_network'] = dict(
        n=len(S),
        valid=int(sum(s['valid'] for s in S)),
        **{k: q([s[k] for s in S]) for k in S[0] if k not in ('state', 'valid')},
        runs=S,
    )
    with open(os.path.join(OUT, 'phases_why.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'solve_from_network'}, indent=1))
    print(json.dumps({k: v for k, v in out['solve_from_network'].items() if k != 'runs'}, indent=1))


if __name__ == '__main__':
    main()
