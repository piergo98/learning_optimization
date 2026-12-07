"""Step 5 / part B (Lipschitz study): closed loop under measurement noise and model mismatch (phase D, postponed
on 2026-12-03). NOT covered by Theorem 1 (nominal): here the guarantees can fail, and we measure how much.

The controller sees x_hat = x + noise (Gaussian, std = sigma * box half-widths) and plans with the nominal model;
the true plant (A_p, B_p) is simulated densely (20 points per phase). Modes:
  filter: acceptance rule as in benchmarks/step5_eval.py, but every quantity re-evaluated at x_hat (the shifted
          plan is no longer guaranteed valid or cheaper): candidate applied iff valid at x_hat and
          J <= J(fallback); fallback = shifted plan (terminal plan on X_f if cheaper/needed); if neither is valid
          the candidate (or else the shifted plan) is applied and an "infeasible step" is logged.
  alone:  the network plan (projection layer, anchored guard) is always applied.
Per run: true max |x2|, violation of 3.5, realized cost (true stage costs), acceptance, infeasible steps, final
norm. Configurations: nominal, noise sigma in {0.01, 0.03}, input gain -10 % (B_p = 0.9 B), faster plant
(A_p = 1.05 A).

    env -u PYTHONPATH venv/bin/python -m benchmarks.step5_robust --model models/s5_proj_rev01.pt --n 50
Output: benchmarks/results/step5_robust/<model>.json
"""
import argparse
import json
import os
import warnings

import numpy as np
import scipy.linalg as sl
import torch

from benchmarks.step5_eval import candidate_fn, load
from src.closed_loop import shift_plan, terminal_plan
from src.constrained_solver import ConstrainedSolver
from src.constraints import StateConstraints
from src.optimal_control import phase_matrices_numpy

OUT = 'benchmarks/results/step5_robust'
CONFIGS = {'nominal': dict(), 'noise1': dict(sigma=0.01), 'noise3': dict(sigma=0.03),
           'gain90': dict(b_scale=0.9), 'fast105': dict(a_scale=1.05)}


def run(net, layer, cs, x0, t_final, mode, sigma=0.0, a_scale=1.0, b_scale=1.0, seed=0):
    p = cs.prob
    A, B, K, E = p.A[0], p.B[0], p.K_term, p.E
    Ap, Bp = A * a_scale, B * b_scale
    Zp = np.zeros((4, 4))
    Zp[:3, :3], Zp[:3, 3:] = Ap, Bp
    alpha = cs.sc.terminal_alpha
    half = (p.x0_box[1] - p.x0_box[0]) / 2
    rng = np.random.default_rng(seed)
    f = candidate_fn(net, cs.sc, layer)
    T = lambda a: torch.tensor(np.asarray(a)[None])

    def cost(u, d, x):
        return float(cs.ocp.cost(T(u), T(d), T(x))[0])

    def valid(u, d, x):
        return bool(np.all(np.isfinite(u))) and cs.check_plan(u, d, x, tol=1e-8)['ok']

    x, t, prev = np.asarray(x0, float), 0.0, None
    peak, realized, acc, infeas, steps = abs(x[1]), 0.0, 0, 0, 0
    while t < t_final:
        xh = x + sigma * half * rng.normal(size=3)
        anchor = None if prev is None else np.r_[prev[1][1:], prev[1][0]]
        try:
            u, d, _ = f(xh, anchor)
        except RuntimeError:
            u, d = np.full((p.N, p.m), np.nan), None
        ok_c = d is not None and valid(u, d, xh)
        if prev is None:
            uf, df, ok_r = cs.uniform_qp(xh)
            fb = (uf, df) if ok_r else None
        else:
            us, ds = shift_plan(p, cs.ocp, T(prev[2]), T(prev[0]), T(prev[1]))
            fb = (us[0].numpy(), ds[0].numpy())
        ok_f = fb is not None and valid(*fb, xh)
        in_xf = float(xh @ E @ xh) <= alpha
        if in_xf and (not ok_f or cost(*fb, xh) > 0.5 * xh @ E @ xh):
            grid = T(fb[1] if fb is not None else prev[1])
            uf, df = terminal_plan(p, cs.ocp, T(xh), grid)
            fb, ok_f = (uf[0].numpy(), df[0].numpy()), True
        if mode == 'alone':
            use_c = ok_c or (d is not None and np.all(np.isfinite(u)))
        else:
            use_c = ok_c and (not ok_f or cost(u, d, xh) <= cost(*fb, xh) + 1e-12)
        if not ok_c and not ok_f:
            infeas += 1
        if use_c:
            acc += 1
        else:
            if fb is None:                                          # nothing usable at k = 0
                break
            u, d = fb
        u, d = np.asarray(u).reshape(p.N, p.m), np.asarray(d)
        d0, u0 = float(d[0]), u[0]
        Phi, Gam, Lm, Mm, Km = phase_matrices_numpy(Ap, Bp, p.Q, d0)
        realized += 0.5 * x @ Lm @ x + x @ Mm @ u0 + 0.5 * u0 @ (Km + d0 * p.R) @ u0
        for s in range(1, 21):
            Mt = sl.expm(Zp * d0 * s / 20)
            peak = max(peak, abs((Mt[:3, :3] @ x + Mt[:3, 3:] @ u0)[1]))
        prev = (u, d, xh)
        x = Phi @ x + Gam @ u0
        t += d0
        steps += 1
    return dict(peak=float(peak), violation=float(max(0.0, peak - 3.5)), realized=float(realized),
                accepted=acc / max(steps, 1), infeasible=int(infeas), steps=steps, final_norm=float(np.linalg.norm(x)),
                completed=bool(t >= t_final))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--t-final', type=float, default=5.0)
    ap.add_argument('--cost-level', type=float, default=25.0)
    ap.add_argument('--configs', nargs='+', default=list(CONFIGS))
    ap.add_argument('--modes', nargs='+', default=['filter', 'alone'])
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(1)
    os.makedirs(OUT, exist_ok=True)
    net, meta = load(args.model)
    sc = StateConstraints(net.problem, n_check=meta['n_check'], cost_level=args.cost_level)
    cs = ConstrainedSolver(net.problem, n_check=meta['n_check'], sc=sc)
    X = np.load('data/step5/states.npz')['test'][:args.n]
    name = os.path.splitext(os.path.basename(args.model))[0]
    res = {}
    for cfg in args.configs:
        for mode in args.modes:
            rs = [run(net, meta['step5_layer'], cs, x0, args.t_final, mode, seed=i, **CONFIGS[cfg])
                  for i, x0 in enumerate(X)]
            agg = {k: [r[k] for r in rs] for k in rs[0]}
            res[f'{cfg}/{mode}'] = dict(
                runs_violating=int(np.sum(np.array(agg['violation']) > 1e-9)),
                max_violation=float(np.max(agg['violation'])), max_peak=float(np.max(agg['peak'])),
                realized_mean=float(np.mean(agg['realized'])), accepted_mean=float(np.mean(agg['accepted'])),
                infeasible_steps=int(np.sum(agg['infeasible'])), final_norm_max=float(np.max(agg['final_norm'])),
                completed=int(np.sum(agg['completed'])), realized=agg['realized'])
            print(name, cfg, mode, json.dumps({k: v for k, v in res[f'{cfg}/{mode}'].items() if k != 'realized'}),
                  flush=True)
    with open(os.path.join(OUT, f'{name}.json'), 'w') as fh:
        json.dump(res, fh, indent=1)


if __name__ == '__main__':
    main()
