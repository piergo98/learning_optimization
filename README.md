# learning_optimization

A neural network that solves, online, the continuous-time constrained LQR with **non-uniform time sampling** of
Gori, De Benedittis, Pierallini, Angelini, Pannocchia, Garabini, *Optimal Non-Uniform Time Sampling in
Continuous-Time Constrained LQR*. Given the initial state x0, the network returns the whole schedule: the
piecewise-constant inputs u_i and the interval durations δ_i (with |u| ≤ 1, δ_i ∈ [1e-8, T/10], Σδ_i = T).

The network is trained without labels: the loss is the exact cost of the decoded schedule, and its gradient
with respect to (u, δ) is computed **analytically** (discrete adjoint, equivalent to Theorem 2 of the paper),
about 3× faster than automatic differentiation. The model-based reference is the paper's solver
[OCSLC](https://github.com/piergo98/OCSLC) (CasADi + IPOPT).

See `decisions.md` for every design decision, the bugs that were fixed, and the benchmark protocol.

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -e .[dev,all]          # installs torch, casadi, OCSLC (pinned to the paper's commit), pytest
```

On machines where ROS is on `PYTHONPATH`, prefix every command with `env -u PYTHONPATH`.

## Usage

```bash
python -m pytest --no-cov                                         # tests (cost vs ODE integral, gradients)
python -m src.training --hidden 256 256 256 --activation tanh     # train on the paper's problem
python -m src.validation --model models/<name>.pt                 # network vs solver at the paper's x0
python -m benchmarks.benchmark_nn_vs_ocslc --models models/<name>.pt --n-test 50
python -m benchmarks.plot_results benchmarks/results/<run>
python -m examples.NN_MPC --model models/<name>.pt                # closed-loop receding horizon
```

```python
import torch
from src.training import load_trained

net, meta = load_trained('models/pannocchia_N40_tanh_256x256x256.pt')
u, delta = net.policy(torch.tensor([[1.344, -4.585, 5.647]]))   # feasible schedule, float64
cost = net.ocp.cost(u, delta, torch.tensor([[1.344, -4.585, 5.647]]))
```

## Layout

| Path | Content |
|---|---|
| `src/optimal_control.py` | Problem definition, exact cost, analytic gradient, feasible decoder |
| `src/training.py` | `SwiLinNN`, training loop, `train_pannocchia`, `load_trained` |
| `src/ocslc_baseline.py` | The paper's solver (OCSLC + IPOPT) with timing |
| `src/validation.py` | Network vs solver at one initial state |
| `src/switched_system_simulator.py` | Simulation and closed-loop receding-horizon control |
| `benchmarks/` | Benchmark, plots, network-size study; results in `benchmarks/results/` |
| `models/` | Trained networks: `<name>.pt` + `<name>.json` (architecture and problem) |
| `dump/` | Exploratory notebooks (explainability); written for the old decoder, need updating |

## Current results (paper problem, 51 initial states)

The 3×256 tanh network is on average **0.072 % above** the best solution found by the solver (median 0.040 %,
worst 0.60 %), always feasible, and takes **1.4 ms** per state on one CPU thread (0.08 ms per state in a GPU
batch), against **3.3 s** for the paper's solver (0.34 s for the solve alone). Details and plots:
`benchmarks/results/main/` and `decisions.md`.
