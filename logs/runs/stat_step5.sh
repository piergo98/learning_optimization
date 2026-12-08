#!/bin/bash
# Point 4b: statistical validation of the network alone, 3 parts x 5000 starting states (seeds differ by part).
i=$1; core=$2
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 taskset -c $core env -u PYTHONPATH OMP_NUM_THREADS=1 venv/bin/python -m benchmarks.step5_stat --model models/s5_proj_rev01.pt --K 5000 --part $i 2>&1 | grep -v -E "qpOASES|Copyright|Christian|GNU|useful|MERCHANT|See the|^\s*$|Ferreau"
echo DONE
