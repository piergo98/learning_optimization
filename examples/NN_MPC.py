"""
Closed-loop receding-horizon control of the Paper Sec. V-C system with a trained network.

At every update (dt) the network maps the measured state to a full (u, delta) schedule over T = 10 s; the
simulator applies the schedule for dt and replans. Usage:

    env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m examples.NN_MPC --model models/<name>.pt
"""
import argparse
import os
import time

import numpy as np
import torch

from src.training import load_trained
from src.switched_system_simulator import SwitchedSystemSimulator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='checkpoint saved by src.training (with .json metadata)')
    ap.add_argument('--x0', type=float, nargs='+', default=[2.0, -1.0, 5.0])
    ap.add_argument('--dt', type=float, default=0.1)
    ap.add_argument('--nsim', type=int, default=100)
    a = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, meta = load_trained(a.model, device)

    sim = SwitchedSystemSimulator(A=model.sys.A, B=model.sys.B, dtype=np.float32)
    x0 = np.array(a.x0).reshape(-1, 1)
    start = time.time()
    result = sim.simulate_mpc(x0, model, a.dt, a.nsim)
    print(f"Simulation completed with status: {result['message']}")
    print(f"Final state: {result['x'][:, -1]}")
    print(f"Total execution time: {time.time() - start:.3f} s")

    name = os.path.splitext(os.path.basename(a.model))[0]
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'images'))
    os.makedirs(path, exist_ok=True)
    sim.plot_trajectory(result, save_path=os.path.join(path, f'nn_mpc_trajectory_{name}.png'), show=False)
    sim.plot_phase_portrait(result, save_path=os.path.join(path, f'nn_mpc_phase_{name}.png'), show=False)
    print("Plots saved!")


if __name__ == "__main__":
    main()
