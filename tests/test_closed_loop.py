"""Closed loop with the stability filter (src/closed_loop.py) on the Working-note Pannocchia problem."""
import numpy as np
import torch

from src.closed_loop import simulate
from src.optimal_control import decode_schedule, pannocchia_problem

PROB = pannocchia_problem(40, delta_min=0.01, terminal="lyapunov")
X0 = np.array([PROB.x0_ref, [2.0, -6.0, 6.0], [-1.0, 3.0, -2.0]])


def random_candidate(seed):
    g = torch.Generator().manual_seed(seed)

    def cand(x):
        logits = 3 * torch.randn(x.shape[0], PROB.N * (PROB.m + 1), generator=g, dtype=torch.float64)
        return decode_schedule(logits, PROB)
    return cand


def _check_lyapunov(out, tol=1e-9):
    W, l, Js, Wb = out['W'], out['l'], out['J_shift'], out['W_bound']
    ok = ~np.isnan(W[1:]) & ~np.isnan(W[:-1])
    # shifted plan costs exactly W_k - l_k (terminal condition holds with equality)
    assert np.allclose(Js[1:][ok], (W[:-1] - l[:-1])[ok], rtol=1e-9, atol=1e-10)
    # decrease and upper bound (the guarantee)
    assert np.all(W[1:][ok] <= (W[:-1] - l[:-1])[ok] + tol)
    fin = ~np.isnan(W)
    assert np.all(W[fin] <= Wb[fin] + tol)


def test_fallback_only_is_lyapunov():
    out = simulate(PROB, X0, None, t_final=5.0)
    _check_lyapunov(out)


def test_filter_with_random_candidates_keeps_guarantee():
    out = simulate(PROB, X0, random_candidate(0), t_final=5.0)
    _check_lyapunov(out)
    assert out['accepted'].any()            # the filter does accept some candidates


def test_without_filter_random_candidates_break_decrease():
    """Sanity check that the test above is not vacuous: random plans applied blindly violate the decrease."""
    out = simulate(PROB, X0, random_candidate(0), t_final=5.0, use_filter=False)
    W, l = out['W'], out['l']
    ok = ~np.isnan(W[1:]) & ~np.isnan(W[:-1])
    assert np.any(W[1:][ok] > (W[:-1] - l[:-1])[ok] + 1e-6)


def test_zero_u_at_origin_gives_equilibrium_and_relative_loss():
    from src.training import SwiLinNN, _loss_from_cost
    torch.manual_seed(0)
    net = SwiLinNN([3, 32, 32, PROB.N * 2], activation='tanh', problem=PROB, zero_u_at_origin=True)
    u, d = net.policy(torch.zeros(1, 3))
    assert torch.all(u == 0) and abs(d.sum().item() - PROB.T) < 1e-9
    assert float(net.ocp.cost(u, d, torch.zeros(1, 3, dtype=torch.float64))) == 0.0
    # relative loss of the zero-input plan is exactly 1 (Lyapunov terminal cost)
    x = torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float64)
    J = net.ocp.cost(torch.zeros(1, PROB.N, 1, dtype=torch.float64), d.detach(), x)
    assert abs(_loss_from_cost(net, J, x, 'relative').item() - 1.0) < 1e-10
