"""Tests for src/constraints.py (continuous-time state limits as linear rows in u)."""
import numpy as np
import pytest
import scipy.linalg as sl
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import linprog

from src.constraints import StateConstraints
from src.optimal_control import pannocchia_problem


@pytest.fixture(scope="module")
def setup():
    prob = pannocchia_problem(40, delta_min=0.01, terminal="lyapunov", u_max=10, x2_limit=3.5)
    return prob, StateConstraints(prob, n_check=10)


def _random_delta(rng, prob, B):
    d = rng.dirichlet(np.ones(prob.N) * 0.7, B) * prob.T
    d = np.clip(d, prob.delta_min, prob.delta_max)
    for _ in range(50):                      # crude repair onto the capped simplex
        d = np.clip(d + (prob.T - d.sum(1, keepdims=True)) / prob.N, prob.delta_min, prob.delta_max)
    assert np.allclose(d.sum(1), prob.T)
    return torch.tensor(d)


def test_only_x2_is_limited(setup):
    prob, sc = setup
    assert sc.coords == [1]                  # x1, x3 cannot reach +-100 from the box (X bound)
    assert sc.n_rows == 2 * (40 * 10 + 1)


def test_check_states_match_ode(setup):
    prob, sc = setup
    rng = np.random.default_rng(0)
    x0 = rng.uniform(*prob.x0_box)
    delta = _random_delta(rng, prob, 1)
    u = rng.uniform(-10, 10, (1, prob.N, 1))
    xs = sc.check_states(torch.tensor(u), delta, torch.tensor(x0[None])).numpy()[0]
    A, B = prob.A[0], prob.B[0]
    x, t0 = x0.copy(), 0.0
    for i in range(prob.N):
        di = float(delta[0, i])
        ts = np.minimum(di * np.arange(1, sc.n_check + 1) / sc.n_check, di)
        sol = solve_ivp(lambda t, z: A @ z + B[:, 0] * u[0, i, 0], (0, di), x, t_eval=ts, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(sol.y.T, xs[i], rtol=1e-7, atol=1e-8)
        x = sol.y[:, -1]


def test_rows_equal_violation(setup):
    prob, sc = setup
    rng = np.random.default_rng(1)
    B = 4
    x0 = torch.tensor(rng.uniform(*prob.x0_box, (B, 3)))
    delta = _random_delta(rng, prob, B)
    u = torch.tensor(rng.uniform(-10, 10, (B, prob.N, 1)))
    G, r = sc.rows(delta, x0)
    v = sc.violation(u, delta, x0)
    assert G.shape == (B, sc.n_rows, prob.N) and r.shape == (B, sc.n_rows)
    torch.testing.assert_close((G @ u.reshape(B, -1, 1)).squeeze(-1) - r, v, rtol=0, atol=1e-10)


def _dense_x2(prob, u, delta, x0, per_phase=400):
    A, B = prob.A[0], prob.B[0]
    x, vals, curv = x0.copy(), [], []
    for i in range(prob.N):
        ts = np.linspace(0, delta[i], per_phase)
        for t in ts:
            M = sl.expm(np.block([[A, B], [np.zeros((1, 4))]]) * t)
            xt = M[:3, :3] @ x + M[:3, 3] * u[i]
            vals.append(xt[1])
            curv.append((A @ (A @ xt + B[:, 0] * u[i]))[1])
        M = sl.expm(np.block([[A, B], [np.zeros((1, 4))]]) * delta[i])
        x = M[:3, :3] @ x + M[:3, 3] * u[i]
    return np.array(vals), np.array(curv)


def test_plans_meeting_rows_meet_limits_at_every_instant(setup):
    """Vertex plans of {rows, |u| <= 10} (constraints active) checked densely: |x2(t)| <= 3.5 for all t."""
    prob, sc = setup
    rng = np.random.default_rng(2)
    worst, n_done = -np.inf, 0
    while n_done < 6:
        x0 = rng.uniform(*prob.x0_box)
        if abs(x0[1]) > 3.0:
            continue
        delta = _random_delta(rng, prob, 1)
        G, r = sc.rows(delta, torch.tensor(x0[None]))
        G, r = G[0].numpy(), r[0].numpy()
        res = linprog(rng.normal(size=prob.N), A_ub=G, b_ub=r, bounds=[(-10, 10)] * prob.N, method="highs")
        if res.status != 0:
            continue
        vals, curv = _dense_x2(prob, res.x, delta[0].numpy(), x0)
        assert np.abs(vals).max() <= 3.5 + 1e-9
        assert np.abs(curv).max() <= sc.M[0]          # curvature bound with the self-consistent Y
        worst = max(worst, np.abs(vals).max())
        n_done += 1
    assert worst > 3.0                                  # the plans really press against the limit


def test_rows_gradients_match_finite_differences(setup):
    prob, _ = setup
    sc = StateConstraints(prob, n_check=4)
    rng = np.random.default_rng(3)
    x0 = torch.tensor(rng.uniform(*prob.x0_box, (1, 3)), requires_grad=True)
    delta = _random_delta(rng, prob, 1).requires_grad_(True)
    WG = torch.tensor(rng.normal(size=(1, sc.n_rows, prob.N)))
    Wr = torch.tensor(rng.normal(size=(1, sc.n_rows)))

    def f(d, x):
        G, r = sc.rows(d, x)
        return (G * WG).sum() + (r * Wr).sum()

    assert torch.autograd.gradcheck(f, (delta, x0), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_feasible_on_grid_examples(setup):
    from src.constraints import feasible_on_grid
    prob, sc = setup
    ok = feasible_on_grid(sc, np.array([[0.0, 0.0, 0.0], [0.0, 4.0, 0.0], [2.0, 3.4, 6.0], [1.0, -1.0, 1.0]]))
    # origin: yes; x2 = 4 > 3.5 at t = 0: no; corner pushing x2 up hard: no; mild state: yes
    assert ok.tolist() == [True, False, False, True]


@pytest.mark.parametrize("n_check", [4, 10])
def test_analytic_jacobians_match_autograd(n_check):
    from torch.func import jacfwd
    prob = pannocchia_problem(40, delta_min=0.01, terminal="lyapunov", u_max=10, x2_limit=3.5)
    sc = StateConstraints(prob, n_check=n_check)
    rng = np.random.default_rng(4)
    B = 2
    x0 = torch.tensor(rng.uniform(*prob.x0_box, (B, 3)))
    # no clipping: equal neighbouring durations make max(m_i, m_i+1) a tie (autograd splits it 50/50 there)
    delta = torch.tensor(prob.delta_min + (prob.T - prob.N * prob.delta_min) * rng.dirichlet(np.ones(prob.N) * 5, B))
    assert float(delta.max()) < prob.delta_max
    u = torch.tensor(rng.uniform(-10, 10, (B, prob.N, 1)))
    v, Ju, Jd = sc.violation_and_jacobians(u, delta, x0)
    torch.testing.assert_close(v, sc.violation(u, delta, x0), rtol=0, atol=1e-12)
    torch.testing.assert_close(Ju, sc.rows(delta, x0)[0], rtol=0, atol=1e-12)
    for b in range(B):
        Jf = jacfwd(lambda dd: sc.violation(u[b:b + 1], dd[None], x0[b:b + 1])[0])(delta[b])
        torch.testing.assert_close(Jd[b], Jf, rtol=0, atol=1e-10)
