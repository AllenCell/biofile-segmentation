# Training lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## CuPy ↔ PyTorch cuBLAS conflict on Windows (CRITICAL - `bfs train`)
**Not Blackwell-only:** the same `CUBLAS_STATUS_NOT_INITIALIZED` broke GUI segmentation on an RTX 4090
(Ada, sm_89, torch 2.15.0+cu134) in 2.44.1, and warming before the CuPy import fixed it (see
`bfs2/segmentation/CLAUDE.md`). A minimal load-order probe passed on that 4090, so a passing probe does
not rule it out. First found on a real Windows + Blackwell (sm_120) GPU with `torch …+cu132`; trains fine on Linux/WSL with the identical code, so unit tests and WSL runs never catch it. Symptom: `bfs train` fine-tuning dies right after `>>> saving model to …` with `CUDA error: CUBLAS_STATUS_NOT_INITIALIZED when calling cublasSgemm(...)` — even with tens of GB free VRAM (it is **NOT** OOM, and **NOT** a torch/CUDA mismatch; the warmup matmul and 3 min of GPU flow-gen succeed first).
- **Root cause:** importing CuPy (`cupy-cuda13x`, bundles its own cuBLAS) into the training process poisons PyTorch's *batched* `cublasSgemm`. The first failing op is Cellpose **4.2.x**'s torchvision data augmentation `random_rotate_and_resize` → `_gen_affine_grid` → `Tensor.bmm` (4.1.1 used a numpy path and never hit it). Isolation: no-CuPy → trains; CuPy imported (even without `.use()`) → crashes.
- **Fix:** initialize PyTorch's cuBLAS handles (a small `matmul` **and** `bmm`) on every visible GPU **before the first CuPy import**. `warmup_cublas_before_cupy()` (`bfs2/training/trainer.py`) does this; it is called at the very top of `bfs2.cli.main()` (the parity console transitively imports the preprocessing pipeline → CuPy) for the `train`/`train_sweep` subcommands, and again in `run_training()` as a secondary guard. **Warming AFTER CuPy is already imported does NOT work** (the handle gets dislodged by the model load), so the call must precede the CuPy import — placement matters.
- `finetune()` also binds the GPU with **PyTorch only** (no `bfs2.utils.gpu_scheduler`, which imports CuPy) and `_warn_if_gpu_unavailable()` probes via `torch.cuda`, to avoid *adding* CuPy imports to the train path.
