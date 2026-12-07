#!/bin/bash
# Three-stage recipe of s5_proj_rev01 (pretrain -> projection -> projection + revival) with a Lipschitz bound g.
g=$1
run() { OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 env -u PYTHONPATH venv/bin/python -m src.train_step5 --threads 3 --lipschitz $g --batch 256 --slack-weight 10 --seed 0 "$@"; }
run --layer penalty --pen-weight 0 --epochs 1500 --per-epoch 20000 --lr 1e-3 --name s5_pre_lip$g || exit 1
run --layer projection --pen-weight 10 --epochs 150 --per-epoch 4000 --lr 3e-4 --init-from models/s5_pre_lip$g.pt --name s5_proj_lip$g || exit 1
run --layer projection --pen-weight 10 --epochs 150 --per-epoch 4000 --lr 3e-4 --revive-weight 0.1 --init-from models/s5_proj_lip$g.pt --name s5_proj_lip${g}_rev01 || exit 1
echo DONE
