"""Read the Lightning epoch/global_step of the MegaSeg checkpoints (CPU; needs torch).

Usage (any env with torch, e.g. the bfs2 conda env):
    CUDA_VISIBLE_DEVICES="" python -I <this file>
"""

import torch

for path in ("/mnt/c/dev/megaseg_checkpoint/last.ckpt", "/mnt/c/dev/megaseg_checkpoint/epoch_650.ckpt"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    print(path, "epoch", ckpt["epoch"], "global_step", ckpt["global_step"])
