"""Step 5.6: evaluation of trained networks on the constrained problem.

  open loop  : test states (data/step5/states.npz): share of valid plans (rows with margins + terminal set,
               independent check), mean relative cost, gap to the solver on the states it solved
               (data/step5/solver_test.npz).
  closed loop: network (+ layer + duration guard) as candidate, outer filter: the candidate is applied iff it
               passes the independent validity check and J(candidate) <= J(shifted previous plan); otherwise
               the shifted plan (valid by recursive feasibility). At k = 0 an invalid candidate is replaced by
               the uniform-grid quadratic program (exists for every state of the dataset).
               Logs: acceptance, max |x2| in continuous time (20 points per applied phase), decrease
               W_{k+1} <= W_k - l_k, realized cost, wall time per step of the candidate (network + layer).

    OMP_NUM_THREADS=4 env -u PYTHONPATH venv/bin/python -m benchmarks.step5_eval --models models/a.pt models/b.pt
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np
import scipy.linalg as sl
import torch

from src.closed_loop import shift_plan, terminal_plan
from src.constrained_solver import ConstrainedSolver
from src.constraints import StateConstraints, uniform_grid
from src.terminal import stage_matrix
from src.train_step5 import build, plan


def load(path):
    with open(os.path.splitext(path)[0] + '.json') as fh:
        meta = json.load(fh)
    net = build(meta['layer_sizes'][1:-1], lipschitz_gamma=meta.get('lipschitz_gamma'))
    net.load_state_dict(torch.load(path))
    net.eval()
    return net, meta


def candidate_fn(net, sc, layer):
    def f(x, anchor=None):
        """anchor: durations known to admit a valid input at x (closed loop: shifted previous durations), used by
        the duration guard; None = uniform grid (valid for starting states in X0)."""
        with torch.no_grad():
            try:
                u, d, info = plan(net, sc, torch.as_tensor(x[None], dtype=torch.float64), layer, elastic=False,
                                  anchor=None if anchor is None else np.asarray(anchor)[None])
            except RuntimeError:                      # guard without a valid anchor: no candidate this step
                N, m = net.problem.N, net.problem.m
                return np.full((N, m), np.nan), np.full(N, np.nan), dict(failed=True)
        return u[0].numpy(), d[0].numpy(), info
    return f


def open_loop(net, layer, cs, X, solver=None):
    rows = []
    f = candidate_fn(net, cs.sc, layer)
    t_all = []
    for i, x0 in enumerate(X):
        t0 = time.perf_counter()
        u, d, info = f(x0)
        t_all.append(time.perf_counter() - t0)
        ok = bool(np.all(np.isfinite(u))) and cs.check_plan(u, d, x0, tol=1e-8)['ok']
        J = float(cs.ocp.cost(torch.tensor(u[None]), torch.tensor(d[None]), torch.tensor(x0[None]))[0]) \
            if np.all(np.isfinite(u)) else np.nan
        rows.append((ok, J, info.get('guard_moved', 0)))
    ok = np.array([r[0] for r in rows])
    J = np.array([r[1] for r in rows])
    out = dict(valid_share=float(ok.mean()), J_mean=float(np.nanmean(J)), guard_moved=int(sum(r[2] for r in rows)),
               time_mean=float(np.mean(t_all)), time_p99=float(np.quantile(t_all, 0.99)),
               time_max_after_first=float(np.max(t_all[1:])), over_budget=float(np.mean(np.array(t_all) > 0.01)))
    if solver is not None:
        n = len(solver['J'])
        Js, okS = solver['J'], solver['ok'].astype(bool)
        gap = (J[:n] - Js) / Js
        m = okS & np.isfinite(gap)
        out.update(gap_mean=float(gap[m].mean()), gap_median=float(np.median(gap[m])), gap_max=float(gap[m].max()),
                   gap_min=float(gap[m].min()), n_gap=int(m.sum()),
                   valid_where_gap=float(ok[:n][m].mean()))
    return out


def _phase(p, d0):
    """Phi, Gamma and stage matrix of one phase of length d0 (numpy)."""
    from src.optimal_control import phase_matrices_numpy
    Phi, Gam, L, M, Lam = phase_matrices_numpy(p.A[0], p.B[0], p.Q, d0)
    Tt = np.block([[L, M], [M.T, Lam + d0 * p.R]])
    return Phi, Gam, 0.5 * (Tt + Tt.T)


def closed_loop(net, layer, cs, x0, t_final, dense=20, verify=True):
    """Receding horizon with the acceptance rule of the report (Sec. 3, rules 1-4).

    Fallback z_bar = shifted previous plan z+ (valid by shift invariance of the tightened rows); on the terminal
    set X_f, if J(z+) > 1/2 x'Ex, the terminal plan z_f (u = K x held on z+'s grid, J(z_f) <= 1/2 x'Ex) instead
    (rule 4: gives W <= 1/2 x'Ex on X_f, the upper bound for exponential stability). The network plan is applied
    iff it is valid and J <= J(z_bar).
    First step (k = 0): z_bar = the uniform-grid plan (quadratic program on the uniform durations). Its cost
    J_ref must be <= the cost level W_bar of the rows (cs.sc.cost_level, if set): that is the starting region of
    Theorem 1 (point 4a), so that every applied plan has cost <= W_bar and the rigorous curvature bound holds.
    Timed per step: candidate (network + layer) and filter. The filter reuses what is already known: validity
    of the candidate from the layer's own row residuals (rows recomputed only for the penalty layer), J(z+) by
    one-phase algebra from the previous plan's cost and end state, z_f only when needed.
    verify=True additionally runs the slow independent check of every applied plan (not timed) and logs
    disagreements.
    """
    p = cs.prob
    A, B, K = p.A[0], p.B[0], p.K_term
    E, alpha = p.E, cs.sc.terminal_alpha
    f = candidate_fn(net, cs.sc, layer)
    x, t, prev = np.asarray(x0, float), 0.0, None
    log = dict(W=[], ell=[], acc=[], tc=[], tf=[], d0=[], term=[], in_xf=[], w_over=[], bad=[], guard=[], failed=[])
    peak = abs(x[1])
    traj_t, traj_x, traj_u = [0.0], [x.copy()], []
    Z = np.zeros((4, 4))
    Z[:3, :3], Z[:3, 3:] = A, B

    def cost(u, d, x):
        return float(cs.ocp.cost(torch.tensor(np.asarray(u)[None]), torch.tensor(np.asarray(d)[None]),
                                 torch.tensor(x[None]))[0])

    while t < t_final:
        t0 = time.perf_counter()
        anchor = None if prev is None else np.r_[prev[1][1:], prev[1][0]]
        u, d, info = f(x, anchor)
        t1 = time.perf_counter()
        log['guard'].append(info.get('guard_moved', 0))
        log['failed'].append(bool(info.get('failed', False)))
        # --- filter
        if not np.all(np.isfinite(u)):
            valid = False
        elif 'row_viol' in info:
            valid = float(info['row_viol'][0]) <= 1e-8 and float(info['q'][0]) <= alpha * (1 + 1e-8)
            xN_c = info['xN'][0].numpy()
        else:
            valid = cs.check_plan(u, d, x, tol=1e-8)['ok']
            xN_c = None
        Jc = cost(u, d, x) if valid else np.inf
        if valid and xN_c is None:
            xN_c = cs.ocp.rollout(torch.tensor(u[None]), torch.tensor(d[None]), torch.tensor(x[None]))[0, -1].numpy()
        in_xf = float(x @ E @ x) <= alpha
        bound = 0.5 * float(x @ E @ x)
        fb = None                                           # (u, d, J, xN, is_terminal)
        if prev is None:                                    # k = 0: reference plan on the uniform grid
            u_r, d_r, ok_r = cs.uniform_qp(x)
            if not ok_r:
                raise RuntimeError("starting state outside X0: no valid plan on the uniform grid")
            J_r = cost(u_r, d_r, x)
            x_r = cs.ocp.rollout(torch.tensor(u_r[None]), torch.tensor(d_r[None]), torch.tensor(x[None]))[0, -1]
            fb = (u_r, d_r, J_r, x_r.numpy(), False)
            log['J_ref'] = J_r
        else:
            u_p, d_p, x_p, J_p, xN_p = prev
            Phi0, Gam0, T0 = _phase(p, d_p[0])
            z0 = np.r_[x_p, u_p[0]]
            uK = K @ xN_p
            zN = np.r_[xN_p, uK]
            xN1 = Phi0 @ xN_p + Gam0 @ uK
            J_s = J_p - 0.5 * z0 @ T0 @ z0 - 0.5 * xN_p @ E @ xN_p + 0.5 * zN @ T0 @ zN + 0.5 * xN1 @ E @ xN1
            fb = (np.vstack([u_p[1:], uK[None]]), np.r_[d_p[1:], d_p[0]], J_s, xN1, False)
        if in_xf and (fb is None or fb[2] > bound):
            grid = torch.tensor((fb[1] if fb is not None else uniform_grid(p))[None])
            uf, df = terminal_plan(p, cs.ocp, torch.tensor(x[None]), grid)
            uf, df = uf[0].numpy(), df[0].numpy()
            xNf = cs.ocp.rollout(torch.tensor(uf[None]), torch.tensor(df[None]), torch.tensor(x[None]))[0, -1].numpy()
            fb = (uf, df, cost(uf, df, x), xNf, True)
        tf = time.perf_counter() - t1
        term_used = False
        acc = valid and Jc <= fb[2] + 1e-12
        if acc:
            W, xN = Jc, xN_c
        else:
            u, d, W, xN, term_used = fb
        if verify:                                          # independent check of the applied plan (not timed)
            log['bad'].append(not cs.check_plan(u, d, x, tol=1e-7)['ok'] or abs(cost(u, d, x) - W) > 1e-8 * max(1, W))
        d0, u0 = float(d[0]), np.asarray(u[0]).reshape(-1)
        z = np.r_[x, u0]
        log['W'].append(W)
        log['ell'].append(0.5 * z @ stage_matrix(p, d0) @ z)
        log['acc'].append(acc)
        log['tc'].append(t1 - t0)
        log['tf'].append(tf)
        log['d0'].append(d0)
        log['term'].append(term_used)
        log['in_xf'].append(in_xf)
        log['w_over'].append(W - bound if in_xf else -np.inf)
        for s in range(1, dense + 1):
            Mt = sl.expm(Z * d0 * s / dense)
            xs = Mt[:3, :3] @ x + Mt[:3, 3:] @ u0
            peak = max(peak, abs(xs[1]))
            traj_t.append(t + d0 * s / dense)
            traj_x.append(xs.copy())
        traj_u.append((t, t + d0, float(u0[0])))
        prev = (np.asarray(u).reshape(p.N, p.m), np.asarray(d), x.copy(), W, np.asarray(xN))
        x = xs
        t += d0
    W, ell = np.array(log['W']), np.array(log['ell'])
    dec = W[1:] - (W[:-1] - ell[:-1])
    tc, tf = np.array(log['tc']), np.array(log['tf'])
    st = tc + tf
    lvl = cs.sc.cost_level
    return dict(steps=len(W), max_abs_x2=float(peak), realized=float(ell.sum()), W0=float(W[0]),
                J_ref=float(log['J_ref']), in_region=bool(lvl is None or log['J_ref'] <= lvl),
                max_W_over_level=float(W.max() - lvl) if lvl is not None else None,
                accepted=float(np.mean(log['acc'])), first_accepted=bool(log['acc'][0]),
                terminal_plan_used=float(np.mean(log['term'])), in_xf_share=float(np.mean(log['in_xf'])),
                max_W_minus_terminal_bound=float(np.max(log['w_over'])),
                verify_failures=int(np.sum(log['bad'])), guard_steps=int(np.sum(log['guard'])),
                candidate_failed=int(np.sum(log['failed'])),
                max_decrease_violation=float(dec.max()) if len(dec) else 0.0,
                t_candidate_mean=float(tc.mean()), t_candidate_max=float(tc.max()),
                t_filter_mean=float(tf.mean()), t_filter_max=float(tf.max()),
                t_step_mean=float(st.mean()), t_step_max=float(st.max()),
                t_step_max_after_first=float(st[1:].max()) if len(st) > 1 else float(st.max()),
                t_step_p99=float(np.quantile(st[1:] if len(st) > 1 else st, 0.99)),       # k = 0 = initialization
                t_step_over_budget=float(np.mean((st[1:] if len(st) > 1 else st) > p.delta_min)),
                final_norm=float(np.linalg.norm(x)),
                traj=dict(t=np.array(traj_t), x=np.array(traj_x), u=np.array(traj_u), acc=np.array(log['acc']),
                          W=W, ell=ell, tc=tc, tf=tf, d0=np.array(log['d0'])))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--n-open', type=int, default=500)
    ap.add_argument('--n-closed', type=int, default=30)
    ap.add_argument('--t-final', type=float, default=8.0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default='benchmarks/results/step5_eval')
    ap.add_argument('--skip-open', action='store_true')
    ap.add_argument('--layer-override', default=None, help='evaluate a model with another output layer')
    ap.add_argument('--cost-level', type=float, default=None,
                    help='rows with the rigorous cost-based curvature bound (point 4a); default: numerical bound')
    ap.add_argument('--first', type=int, default=0, help='first test state used')
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(args.threads)
    data = np.load('data/step5/states.npz')
    X = data['test']
    solver = dict(np.load('data/step5/solver_test.npz')) if os.path.exists('data/step5/solver_test.npz') else None
    os.makedirs(args.out, exist_ok=True)
    results = {}
    for path in args.models:
        net, meta = load(path)
        layer = args.layer_override or meta['step5_layer']
        sc = StateConstraints(net.problem, n_check=meta['n_check'], cost_level=args.cost_level)
        cs = ConstrainedSolver(net.problem, n_check=meta['n_check'], sc=sc)
        name = os.path.splitext(os.path.basename(path))[0] + ('' if not args.layer_override else f'@{layer}')
        ol = {} if args.skip_open else open_loop(net, layer, cs, X[:args.n_open], solver)
        print(name, 'open loop', json.dumps(ol), flush=True)
        cl = [closed_loop(net, layer, cs, x0, args.t_final) for x0 in X[args.first:args.first + args.n_closed]]
        trajs = [c.pop('traj') for c in cl]
        np.savez(os.path.join(args.out, f'traj_{name}.npz'), X=X[args.first:args.first + args.n_closed],
                 **{f'{k}_{i}': v for i, tr in enumerate(trajs) for k, v in tr.items()})
        agg = {k: [c[k] for c in cl] for k in cl[0]}
        cls = dict(n=len(cl), max_abs_x2=float(np.max(agg['max_abs_x2'])),
                   accepted_mean=float(np.mean(agg['accepted'])), accepted_min=float(np.min(agg['accepted'])),
                   first_accepted=float(np.mean(agg['first_accepted'])),
                   in_region=float(np.mean(agg['in_region'])), J_ref_max=float(np.max(agg['J_ref'])),
                   max_W_over_level=(float(np.max(agg['max_W_over_level']))
                                     if agg['max_W_over_level'][0] is not None else None),
                   max_decrease_violation=float(np.max(agg['max_decrease_violation'])),
                   realized_over_W0_max=float(np.max(np.array(agg['realized']) / np.array(agg['W0']))),
                   t_candidate_mean=float(np.mean(agg['t_candidate_mean'])),
                   t_candidate_max=float(np.max(agg['t_candidate_max'])),
                   t_filter_mean=float(np.mean(agg['t_filter_mean'])), t_filter_max=float(np.max(agg['t_filter_max'])),
                   t_step_mean=float(np.mean(agg['t_step_mean'])), t_step_max=float(np.max(agg['t_step_max'])),
                   t_step_p99_max=float(np.max(agg['t_step_p99'])),
                   t_step_max_after_first=float(np.max(agg['t_step_max_after_first'])),
                   verify_failures=int(np.sum(agg['verify_failures'])),
                   guard_steps=int(np.sum(agg['guard_steps'])), candidate_failed=int(np.sum(agg['candidate_failed'])),
                   runs_with_guard=int(np.sum(np.array(agg['guard_steps']) > 0)),
                   t_step_over_budget=float(np.mean(agg['t_step_over_budget'])),
                   terminal_plan_used=float(np.mean(agg['terminal_plan_used'])),
                   max_W_minus_terminal_bound=float(np.max(agg['max_W_minus_terminal_bound'])),
                   final_norm_max=float(np.max(agg['final_norm'])))
        print(name, 'closed loop', json.dumps(cls), flush=True)
        results[name] = dict(layer=layer, open_loop=ol, closed_loop=cls, closed_loop_runs=cl)
        with open(os.path.join(args.out, 'results.json'), 'w') as fh:
            json.dump(results, fh, indent=1)


if __name__ == '__main__':
    main()
