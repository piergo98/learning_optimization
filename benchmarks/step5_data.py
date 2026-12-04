"""Step 5 datasets: starting states in box ∩ X0 (a valid plan exists on the uniform grid, same rows/margins as the
network), and solver reference solutions for (part of) the test set.

    env -u PYTHONPATH venv/bin/python -m benchmarks.step5_data states        # train/val/test states
    env -u PYTHONPATH venv/bin/python -m benchmarks.step5_data solve --n 100 # solver on the first 100 test states
Output: data/step5/{states.npz, solver_test.npz}.
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import numpy as np

from src.constraints import sample_feasible_states
from src.constrained_solver import ConstrainedSolver
from src.optimal_control import pannocchia_problem

OUT = 'data/step5'


def step5_problem():
    return pannocchia_problem(40, delta_min=0.01, terminal='sampled', u_max=10, x2_limit=3.5)


def make_states(n_check: int):
    prob = step5_problem()
    cs = ConstrainedSolver(prob, n_check=n_check)
    out = {}
    for name, n, seed in (('train', 20000, 1), ('val', 2000, 2), ('test', 500, 3)):
        t0 = time.perf_counter()
        X, acc = sample_feasible_states(cs.sc, n, np.random.default_rng(seed))
        out[name] = X
        out[f'{name}_acceptance'] = acc
        print(f'{name}: {n} states, acceptance {acc:.3f}, {time.perf_counter() - t0:.0f} s', flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, 'states.npz'), n_check=n_check, **out)


def solve_test(n: int, n_check: int):
    warnings.filterwarnings('ignore')
    prob = step5_problem()
    cs = ConstrainedSolver(prob, n_check=n_check)
    X = np.load(os.path.join(OUT, 'states.npz'))['test'][:n]
    rec = {k: [] for k in ('x0', 'u', 'delta', 'J', 'J_uniform', 'ok', 'success', 'time', 'nit')}
    for i, x0 in enumerate(X):
        r = cs.solve(x0)
        for k, v in (('x0', x0), ('u', r['u']), ('delta', r['delta']), ('J', r['J']), ('J_uniform', r['J_start']),
                     ('ok', r['check']['ok']), ('success', r['success']), ('time', r['time']), ('nit', r['nit'])):
            rec[k].append(v)
        if i % 10 == 0:
            print(i, f"J={r['J']:.4f} ok={r['check']['ok']} success={r['success']} {r['time']:.1f}s", flush=True)
    np.savez(os.path.join(OUT, 'solver_test.npz'), n_check=n_check, **{k: np.array(v) for k, v in rec.items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['states', 'solve'])
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--n-check', type=int, default=10)
    a = ap.parse_args()
    make_states(a.n_check) if a.what == 'states' else solve_test(a.n, a.n_check)
