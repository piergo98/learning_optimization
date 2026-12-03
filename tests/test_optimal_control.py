"""
Checks for src/optimal_control.py: exact cost (vs independent ODE integration), analytic adjoint gradient
(vs autograd and finite differences), and the feasible decoder (constraints + implicit Jacobian).
"""
import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from src.optimal_control import (
    CLQRProblem, CLQRTorch, pannocchia_problem, cost_numpy, clqr_cost, decode_schedule,
)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def integrated_cost(prob, u, delta, x0):
    """Paper cost 1/2 int (x'Qx + u'Ru) + 1/2 x(T)'E x(T) by high-accuracy ODE integration."""
    n = prob.n
    z = np.concatenate([x0, [0.0]])
    for i in range(prob.N):
        A, B = prob.A[prob.mode(i)], prob.B[prob.mode(i)]
        ui = u[i]
        f = lambda t, z: np.concatenate([A @ z[:n] + B @ ui,
                                         [0.5 * (z[:n] @ prob.Q @ z[:n] + ui @ prob.R @ ui)]])
        z = solve_ivp(f, (0, delta[i]), z, method='DOP853', rtol=1e-12, atol=1e-14).y[:, -1]
    return z[n] + 0.5 * z[:n] @ prob.E @ z[:n]


def random_schedule(prob, B, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, prob.N * (prob.m + 1), generator=g, dtype=torch.float64)
    return decode_schedule(logits, prob)


def test_cost_matches_ode_integration():
    prob = pannocchia_problem(N=10, delta_max=5.0)
    u, delta = random_schedule(prob, 1)
    x0 = prob.x0_ref
    J_ode = integrated_cost(prob, u[0].numpy(), delta[0].numpy(), x0)
    J_np = cost_numpy(prob, u[0].numpy(), delta[0].numpy(), x0)
    J_t = CLQRTorch(prob).cost(u, delta, torch.tensor(x0)[None]).item()
    assert J_np == pytest.approx(J_ode, rel=1e-9)
    assert J_t == pytest.approx(J_ode, rel=1e-9)


def test_cost_matches_stored_paper_optimum():
    """data/optimal_params.mat (N=80) has paper cost 12.72481 (independently integrated)."""
    from data.data_loader import load_data
    d = load_data('optimal_params.mat')
    prob = pannocchia_problem(N=int(d['n_phases'].item()))
    J = cost_numpy(prob, d['controls'].T, d['phases_duration'], prob.x0_ref)
    assert J == pytest.approx(12.72481, abs=2e-5)


def test_two_modes_cost_matches_ode():
    A1 = np.array([[0.0, 1.0], [-2.0, -0.3]]); A2 = np.array([[-1.0, 0.5], [0.0, -0.5]])
    B1 = np.array([[0.0, 1.0], [1.0, 0.0]]); B2 = np.array([[1.0, 0.0], [0.5, 1.0]])
    prob = CLQRProblem(A=[A1, A2], B=[B1, B2], Q=np.diag([1.0, 2.0]), R=np.diag([0.3, 0.1]),
                       E=np.eye(2), T=0.6, N=3, u_lb=-2, u_ub=2, delta_min=0.0, delta_max=0.6)
    u = np.array([[0.3, -1.0], [1.2, 0.4], [-0.5, 0.9]]); delta = np.array([0.1, 0.3, 0.2])
    x0 = np.array([1.0, -0.5])
    J_ode = integrated_cost(prob, u, delta, x0)
    assert cost_numpy(prob, u, delta, x0) == pytest.approx(J_ode, rel=1e-10)
    J_t = CLQRTorch(prob).cost(torch.tensor(u)[None], torch.tensor(delta)[None], torch.tensor(x0)[None])
    assert J_t.item() == pytest.approx(J_ode, rel=1e-10)


@pytest.mark.parametrize("N", [10, 40])
def test_analytic_gradient_matches_autograd(N):
    prob = pannocchia_problem(N=N, delta_max=5.0 if N <= 10 else None)
    ocp = CLQRTorch(prob)
    u, delta = random_schedule(prob, 8, seed=1)
    x0 = torch.tensor(np.random.default_rng(1).uniform(-5, 5, (8, 3)))
    u, delta, x0 = u.to(DEVICE), delta.to(DEVICE), x0.to(DEVICE)
    ua, da = u.clone().requires_grad_(), delta.clone().requires_grad_()
    ocp.cost(ua, da, x0).sum().backward()
    J, gu, gd = ocp.cost_and_grad(u, delta, x0)
    assert torch.allclose(J, ocp.cost(u, delta, x0))
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    assert rel(gu, ua.grad) < 1e-9
    assert rel(gd, da.grad) < 1e-9


@pytest.mark.parametrize("terminal", ["care", "lyapunov"])
def test_analytic_gradient_wrt_x0(terminal):
    """dJ/dx0 (initial costate) against autograd, and through clqr_cost when x0 requires grad."""
    prob = pannocchia_problem(N=40, delta_min=0.01, terminal=terminal)
    ocp = CLQRTorch(prob)
    u, delta = random_schedule(prob, 6, seed=4)
    x0 = torch.tensor(np.random.default_rng(4).uniform(-5, 5, (6, 3)))
    xa = x0.clone().requires_grad_()
    ocp.cost(u, delta, xa).sum().backward()
    _, _, _, gx = ocp.cost_and_grad(u, delta, x0, with_x0=True)
    assert ((gx - xa.grad).norm() / xa.grad.norm()).item() < 1e-9
    xb = x0.clone().requires_grad_()
    w = torch.randn(6, dtype=torch.float64)
    (clqr_cost(ocp, u, delta, xb) * w).sum().backward()
    assert torch.allclose(xb.grad, w[:, None] * xa.grad.new_tensor(gx), rtol=1e-9)


def test_analytic_gradient_matches_finite_differences():
    prob = pannocchia_problem(N=10, delta_max=5.0)
    ocp = CLQRTorch(prob)
    u, delta = random_schedule(prob, 1, seed=2)
    x0 = torch.tensor(prob.x0_ref)[None]
    _, gu, gd = ocp.cost_and_grad(u, delta, x0)
    h = 1e-6
    for i in range(prob.N):
        e = torch.zeros_like(u); e[0, i, 0] = h
        fd = (ocp.cost(u + e, delta, x0) - ocp.cost(u - e, delta, x0)).item() / (2 * h)
        assert gu[0, i, 0].item() == pytest.approx(fd, rel=1e-6, abs=1e-8)
        e = torch.zeros_like(delta); e[0, i] = h
        fd = (ocp.cost(u, delta + e, x0) - ocp.cost(u, delta - e, x0)).item() / (2 * h)
        assert gd[0, i].item() == pytest.approx(fd, rel=1e-6, abs=1e-8)


def test_analytic_autograd_function_chains_through_decoder():
    prob = pannocchia_problem(N=10, delta_max=5.0)
    ocp = CLQRTorch(prob)
    x0 = torch.tensor(prob.x0_ref)[None]
    logits = torch.randn(1, prob.N * 2, dtype=torch.float64)
    grads = {}
    for mode in ('analytic', 'autograd'):
        lg = logits.clone().requires_grad_()
        u, d = decode_schedule(lg, prob)
        clqr_cost(ocp, u, d, x0, gradient=mode).sum().backward()
        grads[mode] = lg.grad
    assert torch.allclose(grads['analytic'], grads['autograd'], rtol=1e-8, atol=1e-10)


def test_decoder_feasibility_and_jacobian():
    prob = pannocchia_problem(N=40)
    logits = 5 * torch.randn(64, prob.N * 2, dtype=torch.float64)
    u, d = decode_schedule(logits, prob)
    assert (u.abs() <= 1).all()
    assert (d >= prob.delta_min).all() and (d <= prob.delta_max).all()
    assert torch.allclose(d.sum(-1), torch.full((64,), prob.T, dtype=torch.float64), atol=1e-10)
    # implicit Jacobian vs central differences
    b = torch.randn(1, prob.N, dtype=torch.float64)
    full = lambda bb: decode_schedule(torch.cat([torch.zeros(1, prob.N, dtype=torch.float64), bb], 1), prob)[1]
    bb = b.clone().requires_grad_()
    v = torch.randn(prob.N, dtype=torch.float64)
    (full(bb)[0] @ v).backward()
    h = 1e-6
    fd = torch.stack([((full(b + h * e[None]) - full(b - h * e[None]))[0] @ v) / (2 * h)
                      for e in torch.eye(prob.N, dtype=torch.float64)])
    assert torch.allclose(bb.grad[0], fd, rtol=1e-5, atol=1e-8)


def test_upstream_compat_functions_agree():
    """evaluate_cost / bounded_durations (API of upstream 2201a64) agree with the main implementation."""
    from src.training import SwiLinNN
    from src.optimal_control import evaluate_cost, bounded_durations
    net = SwiLinNN(layer_sizes=[3, 8, 80], n_phases=40)
    swi, prob = net.sys, net.problem
    logits = torch.randn(4, 80, dtype=torch.float64)
    u, d = decode_schedule(logits, prob)
    d2 = bounded_durations(logits[:, 40:], prob.T, prob.delta_min, prob.delta_max)
    assert torch.allclose(d, d2)
    x0 = torch.randn(4, 3, dtype=torch.float64)
    J_up = evaluate_cost(swi, u.to(swi.device, torch.float32), d.to(swi.device, torch.float32),
                         x0.to(swi.device, torch.float32)).double().cpu()
    J = CLQRTorch(prob).cost(u, d, x0)
    assert torch.allclose(J_up, J, rtol=1e-3)
