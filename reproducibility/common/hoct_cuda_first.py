"""Run the unmodified HOCT CLI after creating the CUDA context.

On this WSL2 workstation (RTX PRO 5000 Blackwell, driver 610.47), importing the
``hoct`` package before PyTorch has touched the GPU makes every later CUDA model
load fail with "CUDA driver error: unknown error". Initialising CUDA first avoids
it. Nothing else about HOCT is changed. At exit it prints PyTorch's peak allocated
and reserved GPU memory (the memory HOCT actually needed vs what the caching
allocator held), which the scaling benchmark reads.
"""
import atexit
import sys

import torch

if torch.cuda.is_available():
    torch.zeros(1, device="cuda")

    @atexit.register
    def _report_gpu_memory() -> None:
        print(
            f"HOCT_GPU_PEAK allocated_gb={torch.cuda.max_memory_allocated() / 2**30:.3f} "
            f"reserved_gb={torch.cuda.max_memory_reserved() / 2**30:.3f}",
            flush=True,
        )


from hoct.cli import app  # noqa: E402

sys.argv[0] = "hoct"
sys.exit(app())
