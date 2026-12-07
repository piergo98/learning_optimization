"""Tests for src/certify.py (terminal ingredients over the continuum of phase lengths)."""
import numpy as np
import pytest

from src.certify import (_d2_bound, cost_bound_certificate, terminal_condition_certificate, terminal_level_certificate,
                         terminal_matrix, terminal_matrix_d2)
from src.constraints import StateConstraints
from src.optimal_control import pannocchia_problem
from src.terminal import terminal_condition_eigs


@pytest.fixture(scope="module")
def prob():
    return pannocchia_problem(40, delta_min=0.01, terminal="sampled", u_max=10, x2_limit=3.5)


def test_terminal_matrix_matches_terminal_module(prob):
    for d in (0.01, 0.13, 0.7, 1.0):
        lm = np.linalg.eigvalsh(terminal_matrix(prob, prob.E, prob.K_term, d)).max()
        assert lm == pytest.approx(terminal_condition_eigs(prob, [d])[0], abs=1e-12)


def test_second_derivative_closed_form_and_bound(prob):
    E, K = prob.E, prob.K_term
    A, B = prob.A[0], prob.B[0]
    nA = np.linalg.norm(A, 2)
    for d in (0.02, 0.3, 0.9):
        h = 1e-4
        fd = (terminal_matrix(prob, E, K, d + h) - 2 * terminal_matrix(prob, E, K, d)
              + terminal_matrix(prob, E, K, d - h)) / h ** 2
        D2 = terminal_matrix_d2(prob, E, K, d)
        np.testing.assert_allclose(0.5 * (D2 + D2.T), fd, atol=1e-5 * max(1, np.abs(fd).max()))
    for a, b in ((0.01, 0.02), (0.2, 0.5), (0.9, 1.0)):
        bnd = _d2_bound(A, B, prob.Q, E, K, a, b, nA)
        for t in np.linspace(a, b, 7):
            assert np.linalg.norm(terminal_matrix_d2(prob, E, K, t), 2) <= bnd


def test_terminal_condition_certified_and_dense_check(prob):
    r = terminal_condition_certificate(prob)
    assert r["ok"] and r["certified_max"] < 0
    dense = terminal_condition_eigs(prob, np.linspace(prob.delta_min, prob.delta_max, 3001))
    assert dense.max() <= r["certified_max"] + 1e-15


def test_terminal_condition_not_certified_when_false(prob):
    r = terminal_condition_certificate(prob, E=0.3 * prob.E)
    assert not r["ok"]


def test_terminal_level_certified(prob):
    sc = StateConstraints(prob, n_check=10, cost_level=25.0)
    r = terminal_level_certificate(sc)
    assert r["ok"] and r["alpha_certified"] >= sc.terminal_alpha
    assert r["alpha_certified"] <= sc.terminal_alpha / 0.99 * (1 + 1e-9)     # never above the grid value


def test_cost_bound_hypothesis(prob):
    assert cost_bound_certificate(prob)["ok"]
