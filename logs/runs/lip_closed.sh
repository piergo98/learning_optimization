#!/bin/bash
# Part B: closed loop (100 test states x 8 s, rigorous rows) then robustness, each job pinned to its own fast core.
cl() { systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 taskset -c $1 env -u PYTHONPATH OMP_NUM_THREADS=1 venv/bin/python -m benchmarks.step5_eval --models models/$2.pt --skip-open --n-closed 100 --cost-level 25 --threads 1 --out benchmarks/results/step5_lip/closed_$2 2>&1 | grep -v -E "qpOASES|Copyright|Christian|GNU|useful|MERCHANT|See the|^\s*$|Ferreau"; }
rb() { systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 taskset -c $1 env -u PYTHONPATH OMP_NUM_THREADS=1 venv/bin/python -m benchmarks.step5_robust --model models/$2.pt --n 50 2>&1 | grep -v -E "qpOASES|Copyright|Christian|GNU|useful|MERCHANT|See the|^\s*$|Ferreau"; }
case $1 in
  a) cl 2 s5_proj_lip10_rev01; rb 2 s5_proj_rev01; rb 2 s5_proj_lip10 ;;
  b) cl 4 s5_proj_lip20_rev01; rb 4 s5_proj_lip20_rev01 ;;
  c) cl 6 s5_proj_lip30_rev01; rb 6 s5_proj_lip30_rev01; cl 6 s5_proj_lip10; rb 6 s5_proj_lip10_rev01 ;;
esac
echo DONE
