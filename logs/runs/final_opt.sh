#!/bin/bash
# Best known optimum with the final rows (cost level 25), test states [$1, $2), core $3.
a=$1; b=$2; core=$3
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 taskset -c $core env -u PYTHONPATH OMP_NUM_THREADS=1 venv/bin/python -m benchmarks.step5_optimum --test-range $a $b --models models/s5_proj_rev01.pt --cost-level 25 --extra-starts benchmarks/results/step5_eval_rev/optimum_test_${4:-${a}_${b}}.npz --out benchmarks/results/final_eval/optimum 2>&1 | grep --line-buffered -v -E "qpOASES|Copyright|Christian|GNU|useful|MERCHANT|See the|^\s*$|Ferreau"
echo DONE
