"""Build one Figure 3 TensorRT engine with BFS main defadd9e6 (TensorRT 11.4, TRT_ENGINE_VERSION 5).

The v4 republish copied plans built by main f30b1d277 (seed_engines.py). #864 changed the engine export, so the
v5 plans are built here, once per checkpoint, with the exact compile_model_trt call republish_case.load_model makes
(fp16, batch_size from the pinned CSV = 32, in_channels 1 for nuclei and 2 for cells, bsize from the backbone).
Plans land in /mnt/d/BFS_repro_main_20261027/republish_v5/engines/<weights basename>/trt_engines_<gpu>_<sm>/, the
folder Figure 2 and Figure 4 share; a plan already there is loaded, never rebuilt. pin_engines_v5.py then writes
engines.json. Run from the tree root with PYTHONPATH=<tree> and CUDA_VISIBLE_DEVICES set by the scheduler.

usage: python build_engine_v5.py --role cell:cpsam
"""

import argparse
import fcntl
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pin_engines_v5 import DST, MODELS, digest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=sorted(MODELS))
    a = ap.parse_args()
    weights, channels = MODELS[a.role]

    import torch
    from cellpose import models

    import bfs2
    from bfs2.segmentation.trt_compile import TRTEngineModule, compile_model_trt

    print("bfs2", bfs2.__file__, "torch", torch.__version__, flush=True)
    folder = DST / Path(weights).name
    folder.mkdir(parents=True, exist_ok=True)
    side = folder / "weights.sha256"
    wsha = digest(weights)
    if side.exists():
        assert side.read_text().split()[0] == wsha, f"{folder} holds engines of other weights"
    else:
        side.write_text(f"{wsha}  {weights}\n")
    model = models.CellposeModel(
        gpu=True, pretrained_model=str(weights), device=torch.device("cuda:0"), use_bfloat16=False
    )
    assert Path(model.pretrained_model).resolve() == Path(weights).resolve(), model.pretrained_model
    lock = os.open(folder / ".compile.lock", os.O_CREAT | os.O_RDWR)
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        compile_model_trt(
            model,
            cache_dir=folder,
            device_id=0,
            use_bfloat16=False,
            batch_size=32,
            model_name=Path(weights).name,
            in_channels=channels,
        )
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        os.close(lock)
    assert isinstance(model.net, TRTEngineModule), "Refusing silent TensorRT fallback"
    print("built or loaded", a.role, folder, flush=True)


if __name__ == "__main__":
    main()
