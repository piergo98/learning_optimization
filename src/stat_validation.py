"""Statistical validation of a network policy used ALONE (no filter), Working-note Pannocchia problem.

Plan phase A (decisions.md, 2026-12-03). For K initial states drawn i.i.d. uniformly in the training box
(fresh seed, not used in training), simulate the receding-horizon loop with the network alone:
    z_k = net(x_k),  W_k = J(z_k; x_k),  x_{k+1} = F(x_k, z_k)  (first interval applied exactly).
Per trajectory, over the steps with x_k outside the switch-off set X_s = {1/2 x'Ex <= alpha_s} (inside X_s the
controller switches to u = 0, which is stable: K = 0 and E Lyapunov), check
    strong : W_{k+1} <= W_k - l_k                 (gives stability AND closed-loop cost <= W_0)
    weak   : W_{k+1} <  W_k                       (the network's cost is a decreasing sequence)
    cap    : W_k <= 1/2 x_k'E x_k                 (no worse than the zero-input plan)
    reach  : X_s reached before t_final.
With K = 0 and the Lyapunov E, J(shifted z_k; x_{k+1}) = W_k - l_k exactly (tests/test_closed_loop.py), so
"strong" is "the new plan is no worse than the shifted previous plan"; it is evaluated in that form (vectorized).

Guarantee: if k of K i.i.d. trajectories fail, the failure probability p (under the uniform distribution on the
box) satisfies p <= eps with confidence >= 1 - beta, eps = Clopper-Pearson upper bound. For k = 0,
eps = 1 - beta^(1/K) ~ ln(1/beta)/K. This is a probabilistic statement about the sampled distribution, not a
certificate for every state.

    env -u PYTHONPATH venv/bin/python -m src.stat_validation --model models/<name>.pt --K 15000
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, Sequence

import numpy as np
import torch
from scipy.stats import beta as beta_dist

from src.closed_loop import shift_plan

CHECKS = ('strong', 'weak', 'cap', 'reach')


def eps_upper(k: int, K: int, beta: float) -> float:
    """One-sided Clopper-Pearson upper bound on the failure probability, confidence 1 - beta."""
    if k >= K:
        return 1.0
    return float(beta_dist.ppf(1 - beta, k + 1, K - k))


@torch.no_grad()
def simulate_alone(net, x0: np.ndarray, t_final: float, alpha_s: float, rtol: float = 1e-9,
                   max_steps: int = 20000) -> Dict[str, np.ndarray]:
    """Network-alone loop for a batch; returns per-trajectory pass flags and statistics (float64 cost)."""
    prob, ocp = net.problem, net.ocp
    E = torch.as_tensor(prob.E, dtype=torch.float64)
    x = torch.as_tensor(x0, dtype=torch.float64)
    B = x.shape[0]
    t = torch.zeros(B, dtype=torch.float64)
    quad = lambda y: 0.5 * torch.einsum('bi,ij,bj->b', y, E, y)
    ok = {c: torch.ones(B, dtype=torch.bool) for c in ('strong', 'weak', 'cap')}
    worst_strong = torch.full((B,), -np.inf, dtype=torch.float64)   # max of (W_{k+1} - J_shift) / W_k
    W_at_worst = torch.full((B,), np.nan, dtype=torch.float64)       # W_k where that max occurs
    n_viol = torch.zeros(B, dtype=torch.long)                         # steps violating the strong condition
    alpha_min = torch.full((B,), np.inf, dtype=torch.float64)         # min_k (W_k - W_{k+1}) / l_k
    done = quad(x) <= alpha_s                                          # in X_s: switched to u = 0
    W0 = torch.full((B,), np.nan, dtype=torch.float64)
    cost_cl = torch.zeros(B, dtype=torch.float64)                      # realized cost until X_s (sum of l_k)
    prev = None
    steps = torch.zeros(B, dtype=torch.long)
    for _ in range(max_steps):
        active = (~done) & (t < t_final)
        if not bool(active.any()):
            break
        u, d = net.policy(x.float())
        u, d = u.double(), d.double()
        W = ocp.cost(u, d, x)
        W0 = torch.where(torch.isnan(W0), W, W0)
        Wq = quad(x)
        ok['cap'] &= ~active | (W <= Wq * (1 + rtol) + 1e-15)
        if prev is not None:
            px, pu, pd, pW, pact = prev
            u_s, d_s = shift_plan(prob, ocp, px, pu, pd)
            J_shift = ocp.cost(u_s, d_s, x)                             # = W_{k-1} - l_{k-1}
            l_prev = pW - J_shift
            cost_cl += torch.where(pact, l_prev, torch.zeros_like(l_prev))
            both = active & pact
            ok['strong'] &= ~both | (W <= J_shift + rtol * pW + 1e-15)
            ok['weak'] &= ~both | (W < pW)
            v = (W - J_shift) / pW
            new_worst = both & (v > worst_strong)
            W_at_worst = torch.where(new_worst, pW, W_at_worst)
            worst_strong = torch.where(new_worst, v, worst_strong)
            n_viol += (both & (W > J_shift + rtol * pW + 1e-15)).long()
            a_k = (pW - W) / l_prev.clamp_min(1e-300)
            alpha_min = torch.where(both, torch.minimum(alpha_min, a_k), alpha_min)
        Phi, Gam = ocp.phase_matrices(d[:, :1])[:2]
        x_next = (Phi[:, 0] @ x[..., None] + Gam[:, 0] @ u[:, 0, :, None])[..., 0]
        prev = (x.clone(), u, d, W, active.clone())
        x = torch.where(active[:, None], x_next, x)
        t = torch.where(active, t + d[:, 0], t)
        steps += active.long()
        done |= quad(x) <= alpha_s
    # last applied interval's stage cost (trajectories that entered X_s at the final step)
    if prev is not None:
        px, pu, pd, pW, pact = prev
        u_s, d_s = shift_plan(prob, ocp, px, pu, pd)
        cost_cl += torch.where(pact, pW - ocp.cost(u_s, d_s, x), torch.zeros_like(pW))
    # inside X_s the zero-input tail costs exactly 1/2 x'Ex (Lyapunov E)
    cost_cl += quad(x)
    return dict(strong=ok['strong'].numpy(), weak=ok['weak'].numpy(), cap=ok['cap'].numpy(),
                reach=done.numpy(), worst_strong=worst_strong.numpy(), W_at_worst=W_at_worst.numpy(),
                n_viol=n_viol.numpy(), alpha_min=alpha_min.numpy(), W0=W0.numpy(),
                cost_closed_loop=cost_cl.numpy(), steps=steps.numpy(), t_end=t.numpy())


def validate(net, K: int, seed: int, t_final: float, alpha_s: float, betas: Sequence[float] = (1e-3, 1e-6),
             chunk: int = 2000) -> Dict[str, object]:
    prob = net.problem
    lo, hi = prob.x0_box
    rng = np.random.default_rng(seed)
    X0 = lo + (hi - lo) * rng.random((K, prob.n))
    parts = [simulate_alone(net, X0[i:i + chunk], t_final, alpha_s) for i in range(0, K, chunk)]
    R = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out = dict(K=K, seed=seed, t_final=t_final, alpha_s=alpha_s, distribution='uniform on x0_box', checks={})
    for c in CHECKS + ('all',):
        passed = np.all([R[q] for q in CHECKS], axis=0) if c == 'all' else R[c]
        k = int((~passed).sum())
        out['checks'][c] = dict(failures=k, pass_rate=1 - k / K,
                                eps={f'{b:g}': eps_upper(k, K, b) for b in betas})
    ws = R['worst_strong'][np.isfinite(R['worst_strong'])]
    out['worst_strong_violation_rel'] = dict(median=float(np.median(ws)), p99=float(np.percentile(ws, 99)),
                                             max=float(ws.max())) if len(ws) else None
    fin = np.isfinite(R['worst_strong']) & (R['worst_strong'] > 0)
    if fin.any():
        out['W_at_worst_over_W0'] = dict(median=float(np.median(R['W_at_worst'][fin] / R['W0'][fin])),
                                         p10=float(np.percentile(R['W_at_worst'][fin] / R['W0'][fin], 10)))
    # relaxed decrease W_{k+1} <= W_k - alpha l_k (Lincoln-Rantzer / Gruene-Rantzer): exp. stability and
    # closed-loop cost <= W_0 / alpha. Pass iff alpha_min >= alpha (and weak/cap/reach).
    base = R['cap'] & R['reach']
    out['relaxed'] = {}
    for al in (1.0, 0.99, 0.95, 0.9, 0.75, 0.5):
        passed = base & (R['alpha_min'] >= al * (1 - 1e-9))
        k = int((~passed).sum())
        out['relaxed'][f'{al:g}'] = dict(failures=k, eps={f'{b:g}': eps_upper(k, K, b) for b in betas})
    am = R['alpha_min'][np.isfinite(R['alpha_min'])]
    out['alpha_min'] = dict(min=float(am.min()), p1=float(np.percentile(am, 1)), median=float(np.median(am)))
    out['violating_steps_fraction'] = dict(median=float(np.median(R['n_viol'] / np.maximum(R['steps'] - 1, 1))),
                                           max=float(np.max(R['n_viol'] / np.maximum(R['steps'] - 1, 1))))
    rel = (R['cost_closed_loop'] - R['W0']) / R['W0']
    out['closed_loop_cost_minus_predicted_rel'] = dict(median=float(np.median(rel)), max=float(rel.max()))
    out['steps'] = dict(median=float(np.median(R['steps'])), max=int(R['steps'].max()))
    out['_per_trajectory'] = {k: v.tolist() for k, v in R.items()}
    out['_x0'] = X0.tolist()
    return out


def main():
    from src.training import load_trained
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--K', type=int, default=15000)
    ap.add_argument('--seed', type=int, default=20261203)
    ap.add_argument('--t-final', type=float, default=60.0)
    ap.add_argument('--alpha-s', type=float, default=1e-6, help='switch-off level of 1/2 x\'Ex')
    ap.add_argument('--chunk', type=int, default=2000)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    net, meta = load_trained(a.model, 'cpu')
    t0 = time.time()
    res = validate(net, a.K, a.seed, a.t_final, a.alpha_s, chunk=a.chunk)
    res['model'] = os.path.basename(a.model)
    res['time_s'] = time.time() - t0
    for c, v in res['checks'].items():
        print(f"{c:7s} failures {v['failures']:6d}/{a.K}  pass {100 * v['pass_rate']:.3f} %   "
              + '  '.join(f'eps(beta={b}) {e:.2e}' for b, e in v['eps'].items()))
    print('worst strong violation (relative to W_k):', res['worst_strong_violation_rel'])
    print('closed-loop cost vs predicted W_0 (relative):', res['closed_loop_cost_minus_predicted_rel'])
    print('alpha_min over trajectories:', res['alpha_min'])
    for al, v in res['relaxed'].items():
        print(f"relaxed alpha={al:5s} failures {v['failures']:6d}/{a.K}  " + '  '.join(f'eps(beta={b}) {e:.2e}' for b, e in v['eps'].items()))
    print('violating steps fraction:', res['violating_steps_fraction'], ' W at worst / W0:', res.get('W_at_worst_over_W0'))
    print('steps:', res['steps'], f"time {res['time_s']:.0f} s")
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, 'w'))


if __name__ == '__main__':
    main()
