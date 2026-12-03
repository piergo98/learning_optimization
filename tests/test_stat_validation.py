"""Statistical validation of the network used alone (src/stat_validation.py)."""
import numpy as np
import torch

from src.optimal_control import CLQRTorch, decode_schedule, pannocchia_problem
from src.stat_validation import eps_upper, simulate_alone, validate

PROB = pannocchia_problem(40, delta_min=0.01, terminal="lyapunov")


class _Policy:
    def __init__(self, fn):
        self.problem, self.ocp, self.fn = PROB, CLQRTorch(PROB), fn

    def policy(self, x):
        return self.fn(x)


def _zero(x):
    B = x.shape[0]
    return (torch.zeros(B, PROB.N, PROB.m, dtype=torch.float64),
            torch.full((B, PROB.N), PROB.T / PROB.N, dtype=torch.float64))


def _random(seed):
    g = torch.Generator().manual_seed(seed)
    return lambda x: decode_schedule(3 * torch.randn(x.shape[0], 80, generator=g, dtype=torch.float64), PROB)


def test_clopper_pearson_zero_failures():
    for K in (100, 15000):
        assert abs(eps_upper(0, K, 1e-6) - (1 - 1e-6 ** (1 / K))) < 1e-12
    assert eps_upper(3, 1000, 1e-3) > eps_upper(0, 1000, 1e-3)


def test_zero_input_policy_passes_with_exact_cost_accounting():
    x0 = np.array([PROB.x0_ref, [2.0, -6.0, 6.0], [-1.0, 3.0, -2.0]])
    R = simulate_alone(_Policy(_zero), x0, t_final=200.0, alpha_s=1e-6)
    assert R['strong'].all() and R['weak'].all() and R['cap'].all() and R['reach'].all()
    # the zero plan costs exactly 1/2 x'Ex, and so does the realized closed loop
    assert np.allclose(R['cost_closed_loop'], R['W0'], rtol=1e-9)


def test_random_plans_fail_strong_condition():
    R = simulate_alone(_Policy(_random(0)), np.array([PROB.x0_ref, [2.0, -6.0, 6.0]]), t_final=10.0, alpha_s=1e-6)
    assert not R['strong'].all()


def test_validate_reports_eps():
    res = validate(_Policy(_zero), K=20, seed=0, t_final=200.0, alpha_s=1e-4, chunk=8)
    assert res['checks']['all']['failures'] == 0
    assert abs(res['checks']['all']['eps']['1e-06'] - (1 - 1e-6 ** (1 / 20))) < 1e-12


def test_decrease_penalty_analytic_matches_autograd_and_shift():
    from src.closed_loop import shift_plan
    from src.training import SwiLinNN, _decrease_penalty
    torch.manual_seed(0)
    net = SwiLinNN([3, 32, 32, 80], activation='tanh', problem=PROB, zero_u_at_origin=True, decoder='clip')
    net.double()
    X = (torch.rand(16, 3, dtype=torch.float64) * 2 - 1) * torch.tensor([2.0, 6.0, 6.0], dtype=torch.float64)
    grads = {}
    for g in ('analytic', 'autograd'):
        net.zero_grad()
        u, d = net.policy(X)
        J0 = net.ocp.cost(u, d, X)
        pen, frac = _decrease_penalty(net, X, u, d, J0, margin=0.5, gradient=g)   # big margin: all active
        pen.backward()
        grads[g] = torch.cat([p.grad.flatten() for p in net.parameters()])
    assert grads['analytic'].norm() > 0
    assert ((grads['analytic'] - grads['autograd']).norm() / grads['autograd'].norm()).item() < 1e-7
    # the shifted plan used in the penalty is the closed-loop shift (K = 0)
    with torch.no_grad():
        u, d = net.policy(X)
        us, ds = shift_plan(PROB, net.ocp, X, u, d)
        assert torch.allclose(us[:, -1], torch.zeros_like(us[:, -1])) and torch.allclose(ds[:, -1], d[:, 0])


def test_zero_input_policy_achieves_alpha_one():
    R = simulate_alone(_Policy(_zero), np.array([PROB.x0_ref]), t_final=200.0, alpha_s=1e-6)
    assert abs(R['alpha_min'][0] - 1.0) < 1e-6         # equality W_{k+1} = W_k - l_k for the zero plan
