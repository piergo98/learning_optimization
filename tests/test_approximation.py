"""Tests for src/approximation.py: the lemmas of the approximation proposition (report.tex), checked numerically."""
import warnings

import numpy as np
import pytest
import torch

from src.approximation import constraint_data, normalized_values, perturbation_modulus, slater_slack
from src.constrained_solver import ConstrainedSolver
from src.constraints import StateConstraints, uniform_grid
from src.optimal_control import pannocchia_problem
from src.step5_layers import SliceData, project

warnings.filterwarnings('ignore')
X = np.array([[0.55, -2.76, -5.51], [-0.8, -0.93, -5.66], [1.0, 1.0, 1.0]])


@pytest.fixture(scope="module")
def setup():
    p = pannocchia_problem(40, delta_min=0.01, terminal='sampled', u_max=10, x2_limit=3.5)
    sc = StateConstraints(p, n_check=10, cost_level=25.0)
    return p, sc, ConstrainedSolver(p, n_check=10, sc=sc)


def test_slater_point_has_reported_slack(setup):
    p, sc, cs = setup
    for x in X:
        s, u0 = slater_slack(sc, x, uniform_grid(p))
        assert s > 0
        assert normalized_values(constraint_data(sc, x, uniform_grid(p)), u0).max() <= -s + 1e-9


def test_normalized_values_match_independent_check(setup):
    """g(u) <= 0 iff the solver's independent plan check accepts the plan (rows, box, terminal)."""
    p, sc, cs = setup
    d = uniform_grid(p)
    for x in X:
        u, _, ok = cs.uniform_qp(x)
        assert ok
        assert normalized_values(constraint_data(sc, x, d), u).max() <= 1e-9
        assert cs.check_plan(u, d, x, tol=1e-8)['ok']
        bad = u.reshape(-1) * 0 + 10.5                        # outside the input box
        assert normalized_values(constraint_data(sc, x, d), bad).max() > 0


@pytest.mark.parametrize("eps", [1e-7, 1e-6])
def test_perturbed_set_contains_the_mixed_point(setup, eps):
    """Lemma (perturbation of S): v = (1 - lam) u* + lam u_slater with lam = omega / s lies in S(x, delta')."""
    p, sc, cs = setup
    rng = np.random.default_rng(3)
    d = uniform_grid(p)
    for x in X:
        u_star, _, _ = cs.uniform_qp(x)
        u_star = u_star.reshape(-1)
        s, u0 = slater_slack(sc, x, d)
        d2 = d + eps * rng.normal(size=p.N)
        d2 = d2 - d2.mean() + d.mean()
        om = perturbation_modulus(sc, x, d, d2)
        lam = om / s
        assert lam < 1
        v = (1 - lam) * u_star + lam * u0
        assert normalized_values(constraint_data(sc, x, d2), v).max() <= 1e-12
        # projection estimate: ||P(a) - u*|| <= ||a - u*|| + 2 ||v - u*||
        a = u_star + rng.normal(size=u_star.shape) * 2.0
        sd = SliceData(sc, torch.tensor(d2[None]), torch.tensor(x[None]))
        u, info = project(torch.tensor(a[None]), sd)
        lhs = np.linalg.norm(u[0].numpy() - u_star)
        assert lhs <= np.linalg.norm(a - u_star) + 2 * np.linalg.norm(v - u_star) + 1e-8
        # moving-set lemma: ||P_C(a) - P_D(a)|| <= sqrt(h (d(a, C) + d(a, D))), h >= Hausdorff distance,
        # with h = D_u omega / (s - omega) (D_u = diameter of the input box)
        sd0 = SliceData(sc, torch.tensor(d[None]), torch.tensor(x[None]))
        u_c, _ = project(torch.tensor(a[None]), sd0)
        assert om < s / 2                                     # hypothesis of the Hausdorff bound
        h = 2 * 10 * np.sqrt(p.N) * om / (s - om)
        bound = np.sqrt(h * (np.linalg.norm(a - u_c[0].numpy()) + np.linalg.norm(a - u[0].numpy())))
        assert np.linalg.norm(u_c[0].numpy() - u[0].numpy()) <= bound + 1e-8


def test_projection_is_identity_on_valid_plans(setup):
    p, sc, cs = setup
    d = uniform_grid(p)
    for x in X:
        u_star, _, _ = cs.uniform_qp(x)
        sd = SliceData(sc, torch.tensor(d[None]), torch.tensor(x[None]))
        u, _ = project(torch.tensor(u_star.reshape(1, -1)), sd)
        np.testing.assert_allclose(u[0].numpy(), u_star.reshape(-1), atol=1e-7)
