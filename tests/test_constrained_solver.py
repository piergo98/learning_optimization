"""Tests for src/constrained_solver.py (step-5 solver baseline)."""
import numpy as np
import pytest
import torch

from src.constrained_solver import ConstrainedSolver, condensed
from src.constraints import inscribed_box
from src.optimal_control import cost_numpy, pannocchia_problem


@pytest.fixture(scope="module")
def cs():
    return ConstrainedSolver(pannocchia_problem(40, delta_min=0.01, terminal="sampled", u_max=10, x2_limit=3.5))


def test_condensed_cost_matches_reference(cs):
    p = cs.prob
    rng = np.random.default_rng(0)
    d = np.full(p.N, p.T / p.N)
    _, _, H, C, c0 = condensed(p, d)
    x0, u = rng.normal(size=3), rng.uniform(-10, 10, p.N)
    assert np.isclose(0.5 * u @ H @ u + x0 @ C @ u + 0.5 * x0 @ c0 @ x0, cost_numpy(p, u, d, x0), rtol=1e-10)


def test_inscribed_box_inside_ellipsoid(cs):
    p = cs.prob
    h = inscribed_box(p.E, cs.sc.terminal_alpha)
    corners = np.array(np.meshgrid(*[[-x, x] for x in h])).reshape(3, -1).T
    assert np.einsum('bi,ij,bj->b', corners, p.E, corners).max() <= cs.sc.terminal_alpha * (1 + 1e-12)


def test_solve_is_feasible_and_improves_on_uniform_grid(cs):
    x0 = np.array([0.55, -2.76, -5.51])            # a state where the x2 limit binds
    u0, d0, ok = cs.uniform_qp(x0)
    assert ok and cs.check_plan(u0, d0, x0)['ok']
    r = cs.solve(x0)
    assert r['check']['ok'] and r['success']
    assert r['J'] < r['J_start'] * 0.9             # optimized durations help a lot here (-21 %)


def test_shifted_plan_stays_feasible(cs):
    """Recursive feasibility of the tightened problem: the tail of a valid plan + one terminal-law phase is
    valid at the next state (rows with margins, terminal set), for several consecutive steps."""
    from src.closed_loop import shift_plan
    p = cs.prob
    x = np.array([0.55, -2.76, -5.51])
    r = cs.solve(x)
    u, d = torch.tensor(r['u'][None]), torch.tensor(r['delta'][None])
    xt = torch.tensor(x[None])
    for _ in range(8):
        assert cs.check_plan(u[0].numpy(), d[0].numpy(), xt[0].numpy(), tol=1e-9)['ok']
        x_next = cs.ocp.rollout(u, d, xt)[:, 1]
        u, d = shift_plan(p, cs.ocp, xt, u, d)
        xt = x_next


def test_terminal_plan_valid_and_bounded_on_terminal_set():
    """Report rule 4: from any x in X_f the terminal plan (u = K x held) on any admissible grid is valid for the
    tightened rows and the terminal set, and J(z_f; x) <= 1/2 x'Ex (telescoped terminal condition)."""
    import torch
    from src.closed_loop import terminal_plan
    prob = pannocchia_problem(40, delta_min=0.01, terminal='sampled', u_max=10, x2_limit=3.5)
    cs = ConstrainedSolver(prob)
    rng = np.random.default_rng(0)
    L = np.linalg.cholesky(prob.E)
    for k in range(20):
        v = rng.normal(size=3)
        x = np.linalg.solve(L.T, v / np.linalg.norm(v)) * np.sqrt(cs.sc.terminal_alpha) * rng.uniform(0.3, 1.0)
        d = prob.delta_min + (prob.T - prob.N * prob.delta_min) * rng.dirichlet(np.ones(prob.N) * 0.5)
        d = np.clip(d, prob.delta_min, prob.delta_max)
        for _ in range(50):                                 # re-normalize to sum T within the bounds
            d = np.clip(d + (prob.T - d.sum()) / prob.N, prob.delta_min, prob.delta_max)
        assert abs(d.sum() - prob.T) < 1e-9
        u, dd = terminal_plan(prob, cs.ocp, torch.tensor(x[None]), torch.tensor(d[None]))
        assert cs.check_plan(u[0].numpy(), dd[0].numpy(), x, tol=1e-9)['ok'], k
        J = float(cs.ocp.cost(u, dd, torch.tensor(x[None]))[0])
        assert J <= 0.5 * x @ prob.E @ x + 1e-12, (k, J, 0.5 * x @ prob.E @ x)
