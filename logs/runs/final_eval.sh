#!/bin/bash
# Final validation: solver and fixed-sampling controllers, part $1 of 3, pinned to core $2.
i=$1; core=$2
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 taskset -c $core env -u PYTHONPATH OMP_NUM_THREADS=1 venv/bin/python -m benchmarks.final_eval --controllers solver uniform --part $i --n-parts 3 2>&1 | grep --line-buffered -v -E "qpOASES|Copyright|Christian|GNU|useful|MERCHANT|See the|^\s*$|Ferreau"
echo DONE
