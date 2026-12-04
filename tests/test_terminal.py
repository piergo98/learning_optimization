"""Tests for src/terminal.py (Working note, Sec. 3) and the new problem options of pannocchia_problem."""
import numpy as np
import pytest
import scipy.linalg

from src.optimal_control import pannocchia_problem, phase_matrices_numpy, rollout_numpy
from src import terminal as tm

DELTAS = np.linspace(0.01, 1.0, 50)


def test_default_problem_is_unchanged():
    p = pannocchia_problem(40)
    A, B = p.A[0], p.B[0]
    assert p.delta_min == 1e-8 and p.delta_max == 1.0 and p.terminal == "care"
    assert np.allclose(p.E, scipy.linalg.solve_continuous_are(A, B, p.Q, p.R))


def test_lyapunov_terminal_satisfies_condition_exactly():
    p = pannocchia_problem(40, delta_min=0.01, terminal="lyapunov")
    assert tm.lyapunov_terminal_is_exact(p)
    assert np.abs(tm.terminal_condition_eigs(p, DELTAS)).max() < 1e-10   # equality, not just <= 0


def test_care_terminal_violates_condition():
    p = pannocchia_problem(40, delta_min=0.01, terminal="care")
    assert np.all(tm.terminal_condition_eigs(p, DELTAS) > 0)


def test_stage_matrix_is_one_interval_cost():
    """1/2 [x;u]'Tt[x;u] equals the cost of one interval computed by integrating the ODE."""
    p = pannocchia_problem(40)
    A, B = p.A[0], p.B[0]
    rng = np.random.default_rng(0)
    x, u, d = rng.normal(size=3), rng.normal(size=1), 0.37
    ts = np.linspace(0, d, 4001)
    xs = np.array([phase_matrices_numpy(A, B, p.Q, t)[0] @ x + phase_matrices_numpy(A, B, p.Q, t)[1] @ u
                   if t > 0 else x for t in ts])
    integrand = 0.5 * (np.einsum('ti,ij,tj->t', xs, p.Q, xs) + u @ p.R @ u)
    ref = scipy.integrate.simpson(integrand, x=ts)
    z = np.concatenate([x, u])
    assert np.isclose(0.5 * z @ tm.stage_matrix(p, d) @ z, ref, rtol=1e-8)


def test_decrease_rate_is_min_over_u_and_attained_at_delta_min():
    p = pannocchia_problem(40, delta_min=0.01, terminal="lyapunov")
    c = tm.decrease_rate(p)
    # monotone in delta: lambda_min(S(delta)) >= c on a grid
    assert min(np.linalg.eigvalsh(tm.schur_stage(p, d)).min() for d in DELTAS) >= c - 1e-12
    # S is the minimum over u of the stage cost
    rng = np.random.default_rng(1)
    Tt = tm.stage_matrix(p, 0.2)
    S = tm.schur_stage(p, 0.2)
    for _ in range(20):
        x = rng.normal(size=3)
        u_opt = -np.linalg.solve(Tt[3:, 3:], Tt[3:, :3] @ x)
        z = np.concatenate([x, u_opt])
        assert np.isclose(z @ Tt @ z, x @ S @ x)
        z2 = np.concatenate([x, u_opt + rng.normal(size=1)])
        assert z2 @ Tt @ z2 >= x @ S @ x
    # O(delta_min)
    assert tm.decrease_rate(pannocchia_problem(40)) < 1e-7


def test_reachable_set_bound_holds_on_random_plans():
    p = pannocchia_problem(40, delta_min=0.01, terminal="lyapunov")
    r = tm.reachable_E_radius(p)["radius"]
    assert r ** 2 <= tm.terminal_level_max(p)                  # terminal set contains all reachable states
    rng = np.random.default_rng(2)
    lo, hi = p.x0_box
    worst = 0.0
    for _ in range(200):
        x0 = lo + (hi - lo) * rng.random(3)
        u = rng.choice([-1.0, 1.0], size=(p.N, 1))
        d = rng.dirichlet(np.ones(p.N)) * (p.T - p.N * p.delta_min) + p.delta_min
        X = rollout_numpy(p, u, d, x0)
        worst = max(worst, np.sqrt(np.einsum('ti,ij,tj->t', X, p.E, X)).max())
    assert worst <= r


def test_problem_rejects_unknown_terminal():
    with pytest.raises(ValueError):
        pannocchia_problem(40, terminal="foo")


# ---------------------------------------------------------------- step 5.2: sampled terminal ingredients
FINE = np.linspace(0.01, 1.0, 2000)


@pytest.fixture(scope="module")
def sampled():
    return pannocchia_problem(40, delta_min=0.01, terminal="sampled", u_max=10, x2_limit=3.5)


def test_sampled_terminal_condition_on_fine_grid(sampled):
    eigs = tm.terminal_condition_eigs(sampled, FINE)
    assert eigs.max() < 0                                            # strict, on 2000 holding times
    assert not np.allclose(sampled.K_term, 0)
    assert np.trace(sampled.E) < np.trace(pannocchia_problem(40, delta_min=0.01, terminal="lyapunov").E)


def test_sampled_design_works_for_unstable_system():
    import dataclasses
    p = pannocchia_problem(40, delta_min=0.01, terminal="lyapunov", u_max=10, x2_limit=3.5)
    A = p.A[0].copy()
    A[0, 0] = 0.3                                                    # x1 unstable
    pu = dataclasses.replace(p, A=[A])
    r = tm.design_sampled_terminal(pu, n_grid=30)
    assert tm.terminal_condition_eigs(pu, FINE, E=r["E"], K=r["K"]).max() < 0


def test_terminal_set_invariant_and_inside_limits(sampled):
    """From points on the boundary of X_f, the terminal law with random holding times keeps x'Ex <= alpha at the
    phase ends and |x2(t)| <= 3.5, |u| <= 10 at every t (dense check)."""
    p = sampled
    A, B, E, K, alpha = p.A[0], p.B[0], p.E, p.K_term, p.terminal_alpha
    rng = np.random.default_rng(0)
    L = np.linalg.cholesky(np.linalg.inv(E))
    for _ in range(30):
        z = rng.normal(size=3)
        x = np.sqrt(alpha) * L @ (z / np.linalg.norm(z))            # on the boundary x'Ex = alpha
        for _ in range(5):
            d = rng.uniform(p.delta_min, p.delta_max)
            u = K @ x
            assert np.abs(u).max() <= 10 + 1e-9
            for t in np.linspace(0, d, 200):
                xt = phase_matrices_numpy(A, B, p.Q, t)[0] @ x + phase_matrices_numpy(A, B, p.Q, t)[1] @ u if t > 0 else x
                assert abs(xt[1]) <= 3.5 + 1e-9
            x = xt
            assert x @ E @ x <= alpha * (1 + 1e-9)


def test_terminal_plan_matches_numpy_rollout(sampled):
    import torch
    from src.closed_loop import terminal_plan
    from src.optimal_control import CLQRTorch
    p = sampled
    ocp = CLQRTorch(p)
    x = torch.tensor([[0.5, -1.0, 2.0]], dtype=torch.float64)
    d = torch.full((1, p.N), p.T / p.N, dtype=torch.float64)
    u, _ = terminal_plan(p, ocp, x, d)
    xs = rollout_numpy(p, u[0].numpy(), d[0].numpy(), x[0].numpy())
    np.testing.assert_allclose(u[0].numpy(), xs[:-1] @ p.K_term.T, atol=1e-12)
