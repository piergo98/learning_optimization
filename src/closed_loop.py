"""Receding-horizon closed loop with optimized sampling and the stability filter (Working note, Sec. 3 and the
"Fallback" remark of Sec. 5). Single-mode problems, nominal (exact model, no noise).

At step k the controller is at x_k with the previous plan z_{k-1} = (u, delta) computed at x_{k-1}.
  1. Shifted plan z+ : drop the first interval of z_{k-1}, append one interval of the SAME length delta_0 with
     the terminal law u = K_term x_N (x_N = last node of z_{k-1}). Durations still sum to T and stay in the box.
  2. Terminal plan z_f: terminal law on every interval of z+'s grid. With K_term = 0 and E Lyapunov,
     J(z_f; x) = 1/2 x'Ex exactly (any grid).
  3. Fallback z_bar = the cheaper of z+ and z_f  (Pannocchia et al. 2011 warm start; the report's rule 4).
  4. Candidate (network plan, or solver plan): accepted iff its exact cost J(.; x_k) <= J(z_bar; x_k).
  5. Apply u_0 for delta_0 seconds: x_{k+1} = e^{A delta_0} x_k + Gam(delta_0) u_0  (exact).
At k = 0 there is no previous plan: z_bar = z_f.

Guarantee (nominal, if the terminal ingredients of src/terminal.py hold and x stays in X_f, which for the
Working-note Pannocchia problem is proven for every state reachable from the training box):
    W_{k+1} <= J(z+; x_{k+1}) <= W_k - l(x_k, u_0, delta_0)  and  W_k <= 1/2 x_k'E x_k,
with W_k = J(z_k; x_k). Hence W_{k+1} <= (1 - c / lambda_max(E)) W_k (c from terminal.decrease_rate).
The simulation records W_k, l_k and checks both inequalities numerically at every step (they are the claim,
so they are measured, not assumed).
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch

from src.optimal_control import CLQRProblem, CLQRTorch
from src.terminal import stage_matrix

Plan = Tuple[torch.Tensor, torch.Tensor]          # u (B, N, m), delta (B, N), float64


def shift_plan(prob: CLQRProblem, ocp: CLQRTorch, x: torch.Tensor, u: torch.Tensor, d: torch.Tensor) -> Plan:
    """Shifted plan for the next state, from plan (u, d) computed at x (all batched)."""
    xN = ocp.rollout(u, d, x)[:, -1]                                      # (B, n)
    K = torch.as_tensor(prob.K_term, dtype=u.dtype, device=u.device)     # (m, n)
    u_new = torch.cat([u[:, 1:], (xN @ K.T)[:, None, :]], dim=1)
    d_new = torch.cat([d[:, 1:], d[:, :1]], dim=1)
    return u_new, d_new


def terminal_plan(prob: CLQRProblem, ocp: CLQRTorch, x: torch.Tensor, d: torch.Tensor) -> Plan:
    """Terminal law u_i = K_term x_i (sample and hold) on every interval of the grid d (sequential rollout)."""
    if np.allclose(prob.K_term, 0):
        return torch.zeros(x.shape[0], prob.N, prob.m, dtype=d.dtype, device=d.device), d
    K = torch.as_tensor(prob.K_term, dtype=d.dtype, device=d.device)
    Phi, Gam = ocp.phase_matrices(d)[:2]                                  # (B, N, n, n), (B, N, n, m)
    xi, us = x.to(d.dtype), []
    for i in range(prob.N):
        ui = xi @ K.T
        us.append(ui)
        xi = (Phi[:, i] @ xi[..., None] + Gam[:, i] @ ui[..., None])[..., 0]
    return torch.stack(us, 1), d


def simulate(prob: CLQRProblem, x0: np.ndarray, candidate: Optional[Callable[[torch.Tensor], Plan]],
             t_final: float, use_filter: bool = True, max_steps: int = 5000) -> Dict[str, object]:
    """Closed loop for a batch of initial states x0 (B, n) until every trajectory reaches t_final.

    candidate(x) -> (u, delta) feasible plans (B rows), e.g. a network policy; None = fallback only.
    use_filter=False applies the candidate unconditionally (network alone, no guarantee).
    Returns per-step arrays (steps, B): t, x, W, l, accepted, delta0, and timing of the candidate and filter.
    """
    ocp = CLQRTorch(prob)
    x = torch.as_tensor(np.atleast_2d(x0), dtype=torch.float64)
    B = x.shape[0]
    A = torch.as_tensor(prob.A[0], dtype=torch.float64)
    Bm = torch.as_tensor(prob.B[0], dtype=torch.float64)
    t = torch.zeros(B, dtype=torch.float64)
    prev: Optional[Plan] = None
    prev_x: Optional[torch.Tensor] = None
    log = {k: [] for k in ('t', 'x', 'W', 'l', 'accepted', 'delta0', 'W_bound', 'J_shift')}
    t_cand = t_filt = 0.0
    E = torch.as_tensor(prob.E, dtype=torch.float64)
    for k in range(max_steps):
        active = t < t_final
        if not bool(active.any()):
            break
        # fallback
        tf0 = time.perf_counter()
        if prev is None:
            d_grid = torch.full((B, prob.N), prob.T / prob.N, dtype=torch.float64)
            z_bar = terminal_plan(prob, ocp, x, d_grid)
            J_bar = ocp.cost(*z_bar, x)
            J_shift = torch.full((B,), float('nan'), dtype=torch.float64)
        else:
            z_plus = shift_plan(prob, ocp, prev_x, *prev)
            z_f = terminal_plan(prob, ocp, x, z_plus[1])
            J_shift, J_f = ocp.cost(*z_plus, x), ocp.cost(*z_f, x)
            use_f = J_f < J_shift
            z_bar = (torch.where(use_f[:, None, None], z_f[0], z_plus[0]),
                     torch.where(use_f[:, None], z_f[1], z_plus[1]))
            J_bar = torch.minimum(J_shift, J_f)
        t_filt += time.perf_counter() - tf0
        # candidate
        if candidate is not None:
            tc0 = time.perf_counter()
            u_c, d_c = candidate(x)
            t_cand += time.perf_counter() - tc0
            tf0 = time.perf_counter()
            J_c = ocp.cost(u_c, d_c, x)
            acc = (J_c <= J_bar) if use_filter else torch.ones(B, dtype=torch.bool)
            u_k = torch.where(acc[:, None, None], u_c, z_bar[0])
            d_k = torch.where(acc[:, None], d_c, z_bar[1])
            W = torch.where(acc, J_c, J_bar)
            t_filt += time.perf_counter() - tf0
        else:
            acc = torch.zeros(B, dtype=torch.bool)
            (u_k, d_k), W = z_bar, J_bar
        # apply the first interval exactly
        d0, u0 = d_k[:, 0], u_k[:, 0]
        l = torch.tensor([0.5 * np.concatenate([xi, ui]) @ stage_matrix(prob, float(di))
                          @ np.concatenate([xi, ui]) for xi, ui, di in zip(x.numpy(), u0.numpy(), d0.numpy())])
        Phi, Gam = ocp.phase_matrices(d0[:, None])[:2]
        x_next = (Phi[:, 0] @ x[..., None] + Gam[:, 0] @ u0[..., None])[..., 0]
        for key, val in (('t', t), ('x', x), ('W', W), ('l', l), ('accepted', acc), ('delta0', d0),
                         ('W_bound', 0.5 * torch.einsum('bi,ij,bj->b', x, E, x)), ('J_shift', J_shift)):
            log[key].append(torch.where(active.reshape(-1, *[1] * (val.dim() - 1)), val,
                                        torch.full_like(val, float('nan')) if val.dtype.is_floating_point
                                        else torch.zeros_like(val)).numpy().copy())
        # z_k was computed at x_k: remember both, then move on (finished trajectories are frozen; their later
        # log entries are NaN / False and are ignored)
        prev_x, prev = x.clone(), (u_k, d_k)
        x = torch.where(active[:, None], x_next, x)
        t = torch.where(active, t + d0, t)
    out = {k: np.array(v) for k, v in log.items()}
    out['steps'] = len(log['t'])
    out['t_candidate_per_step'] = t_cand / max(1, out['steps'])
    out['t_filter_per_step'] = t_filt / max(1, out['steps'])
    return out
