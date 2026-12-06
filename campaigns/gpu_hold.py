"""Placeholder that keeps one of our GPUs between campaign jobs (Henry 2026-12-02: hold the GPU so it isn't
taken mid-transition). Holds only a CUDA context (~0.5 GB), computes nothing. Exits on SIGTERM, or by itself when the
scheduler's heartbeat file is older than 5 minutes (scheduler gone), so it can never sit on a GPU orphaned.
usage: CUDA_VISIBLE_DEVICES=g python gpu_hold.py HEARTBEAT_FILE"""
import os, sys, time
import torch

hb = sys.argv[1]
torch.zeros(1, device="cuda")
while True:
    time.sleep(20)
    try:
        if time.time() - os.path.getmtime(hb) > 300:
            break
    except OSError:
        break
