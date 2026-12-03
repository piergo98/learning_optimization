"""Working note step 3: solver-based checks (results logged in decisions.md).

A. Filter acceptance. Closed loop with the filter (51 benchmark states, 20 s) for each network; at a stratified
   sample of visited states (by W level) compare the network's plan cost J_c and the fallback's cost J_bar with
   the solver J* (single shooting, best of LQR and network warm starts; a local optimum, not certified global).
   Acceptance happens iff J_c <= J_bar, i.e. iff (network error) <= (fallback error).
B. Steepness of the optimal plan. Solver along straight lines through the training box (continuation warm start
   + LQR warm start, best kept); slope between neighbours ||plan_a - plan_b|| / ||(x_a - x_b) / s|| (s = box
   half-widths), i.e. in the same units as the network's Lipschitz bound. Sampled: a lower estimate, and big
   isolated values flag jumps between local optima. The networks' plans on the same lines for comparison.

    env -u PYTHONPATH venv/bin/python -m benchmarks.step3_checks --models models/a.pt ... [--part A B]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from src.closed_loop import simulate
from src.training import load_trained

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LEVELS = [(1, np.inf), (0.1, 1), (1e-2, 0.1), (1e-3, 1e-2), (0, 1e-3)]


def best_solve(sol, x, warms):
    best = None
    for w in warms:
        try:
            r = sol.solve(x, warm=w)
        except Exception as e:                          # noqa: BLE001  (report, keep going)
            print('  solver error', e)
            continue
        if r['success'] and (best is None or r['J'] < best['J']):
            best = r
    return best


def plan_vec(u, d):
    return np.concatenate([np.asarray(u, float).ravel(), np.asarray(d, float).ravel()])


def part_a(nets, sol, x0s, per_level, rng):
    out = {}
    for name, net in nets.items():
        prob, ocp = net.problem, net.ocp
        log = []

        def cand(x):
            with torch.no_grad():
                u, d = net.policy(x.float())
            u, d = u.double(), d.double()
            log.append((x.numpy().copy(), u.numpy().copy(), d.numpy().copy(), ocp.cost(u, d, x).numpy()))
            return u, d
        sim = simulate(prob, x0s, cand, 20.0, use_filter=True)
        W, acc, Js = sim['W'], sim['accepted'].astype(bool), sim['J_shift']
        X = np.nan_to_num(sim['x'])
        Jf = 0.5 * np.einsum('sbi,ij,sbj->sb', X, prob.E, X)
        Jbar = np.where(np.isnan(Js), Jf, np.minimum(np.nan_to_num(Js, nan=np.inf), Jf))
        rows = []
        for lo, hi in LEVELS:
            idx = np.argwhere(~np.isnan(W) & (W >= lo) & (W < hi))
            if len(idx) == 0:
                continue
            pick = idx[rng.choice(len(idx), min(per_level, len(idx)), replace=False)]
            for k, b in pick:
                x = log[k][0][b]
                s = best_solve(sol, x, ['lqr', (log[k][1][b], log[k][2][b])])
                if s is None:
                    rows.append(dict(level=f'[{lo:g},{hi:g})', solver='failed'))
                    continue
                rows.append(dict(level=f'[{lo:g},{hi:g})', W=float(W[k, b]), accepted=bool(acc[k, b]),
                                 e_net=float(log[k][3][b] / s['J'] - 1), e_fallback=float(Jbar[k, b] / s['J'] - 1)))
        out[name] = rows
        ok = [r for r in rows if 'e_net' in r]
        print(f'\n[A] {name}: {len(ok)}/{len(rows)} solved')
        for lev in dict.fromkeys(r['level'] for r in ok):
            rr = [r for r in ok if r['level'] == lev]
            en = np.array([r['e_net'] for r in rr]) * 100
            ef = np.array([r['e_fallback'] for r in rr]) * 100
            print(f'   W in {lev:12s} n={len(rr):2d}  network error median {np.median(en):7.3f} %   '
                  f'fallback error median {np.median(ef):7.3f} %   accepted {np.mean([r["accepted"] for r in rr])*100:4.0f} %')
    return out


def part_b(nets, sol, prob, n_lines, n_pts, rng):
    lo, hi = prob.x0_box
    s = (hi - lo) / 2
    ends = [(lo + (hi - lo) * rng.random(3), lo + (hi - lo) * rng.random(3)) for _ in range(n_lines - 1)]
    ends.insert(0, (-np.asarray(prob.x0_ref), np.asarray(prob.x0_ref)))      # through the origin and the Paper x0
    res = []
    for li, (a, b) in enumerate(ends):
        xs = a[None] + np.linspace(0, 1, n_pts)[:, None] * (b - a)[None]
        plans, J, prev = [], [], None
        for x in xs:
            warms = ['lqr'] + ([prev] if prev is not None else [])
            r = best_solve(sol, x, warms)
            if r is None:
                plans.append(None); J.append(np.nan); continue
            prev = (r['u'], r['delta'])
            plans.append(plan_vec(r['u'], r['delta'])); J.append(r['J'])
        dxn = np.linalg.norm((xs[1] - xs[0]) / s)
        slope_opt = [np.linalg.norm(plans[i + 1] - plans[i]) / dxn if plans[i] is not None and plans[i + 1] is not None
                     else np.nan for i in range(n_pts - 1)]
        entry = dict(a=a.tolist(), b=b.tolist(), step_normalized=float(dxn), J=list(map(float, J)),
                     slope_optimal=list(map(float, slope_opt)), slope_net={})
        for name, net in nets.items():
            with torch.no_grad():
                u, d = net.policy(torch.as_tensor(xs, dtype=torch.float32))
            P = np.concatenate([u.reshape(n_pts, -1).numpy(), d.numpy()], 1)
            entry['slope_net'][name] = (np.linalg.norm(np.diff(P, axis=0), axis=1) / dxn).tolist()
        res.append(entry)
        so = np.array(slope_opt)
        print(f'\n[B] line {li}: |b-a|/s = {np.linalg.norm((b - a) / s):.2f}, step {dxn:.3f}; solved '
              f'{np.sum(~np.isnan(J))}/{n_pts}; optimal-plan slope median {np.nanmedian(so):.1f} max {np.nanmax(so):.1f}')
        for name in nets:
            sn = np.array(entry['slope_net'][name])
            print(f'     {name:36s} median {np.median(sn):.1f} max {sn.max():.1f}')
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--part', nargs='+', default=['A', 'B'])
    ap.add_argument('--per-level', type=int, default=8)
    ap.add_argument('--lines', type=int, default=5)
    ap.add_argument('--points', type=int, default=41)
    ap.add_argument('--out', default=os.path.join(ROOT, 'benchmarks', 'results', 'working_note_lipschitz'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(1)
    nets = {}
    for p in a.models:
        net, _ = load_trained(p, 'cpu')
        nets[os.path.splitext(os.path.basename(p))[0]] = net
    prob = next(iter(nets.values())).problem
    from src.ocslc_baseline import OCSLCSolver
    sol = OCSLCSolver(prob, 'ss', 'exp')
    rows = json.load(open(os.path.join(ROOT, 'benchmarks', 'results', 'working_note_step1', 'per_state.json')))
    x0s = np.array([r['x0'] for r in rows])
    t0 = time.time()
    if 'A' in a.part:
        resA = part_a(nets, sol, x0s, a.per_level, np.random.default_rng(0))
        json.dump(resA, open(os.path.join(a.out, 'acceptance_vs_solver.json'), 'w'), indent=1)
    if 'B' in a.part:
        resB = part_b(nets, sol, prob, a.lines, a.points, np.random.default_rng(1))
        json.dump(resB, open(os.path.join(a.out, 'optimal_plan_slope.json'), 'w'), indent=1)
    print(f'\ntotal {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
