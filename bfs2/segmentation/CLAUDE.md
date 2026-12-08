# Segmentation lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## Cellpose 4 Model Selection — `pretrained_model=`, never `model_type=` (CRITICAL)
CI has no cellpose, so this ships green and only shows up in a real run's log.
- **`CellposeModel(model_type=...)` is ignored in v4.0.1+** (it logs `model_type argument is not used in v4.0.1+. Ignoring this argument...`) and the constructor falls back to its `pretrained_model` default (`cpsam_v2` in 4.2.x). The orchestrator passed built-in names (`cpdino`, `cpsam`, …) as `model_type=` and only custom weights paths as `pretrained_model=`, so **every built-in selection silently ran cpsam_v2** while every log line claimed the selected model. Built-in names and weights paths both go through the same kwarg: `pretrained_model=`.
- **Cellpose substitutes its default for any name it doesn't recognize** (`pretrained_model not found, using default model` — a warning, not a raise), so a typo or a legacy CP3 name (`nuclei`, `cyto2`) mislabels a whole run. `_assert_loaded_model_matches` compares `model.pretrained_model` against the request after construction and raises `ModelDependencyError`. Keep that check next to every `CellposeModel(...)` call. **File**: `bfs2/segmentation/orchestrator.py`
- The UI label prefixes are cosmetic only: `built-in: <name>` options store a bare name, `<role>: <file>` options store an absolute weights path (`bfs2/ui/streamlit_app/model_discovery.py`). They are not what selects the model.

## Segmentation: four silent defects found by running one real lattice series (CRITICAL)
None of these raises on its own and CI sees none of them (no GPU, no cellpose). Three change
*which* path runs, so the stage reports success with the wrong result.
- **`seg_method` is a migrate-DELETED duplicate of `seg_nuclei_method`** and three call sites read
  it as `params.get("seg_method", "2d_stitched")`. A migrated project CSV carries only the canonical
  key, so every project configured `3d_flows` silently ran **2D+stitching** — different
  preprocessing, different inference dispatch, different object counts (150 vs 168 on one real
  timepoint) — while the CSV, the UI and the log line all said 3d_flows. `select_compartment_preproc_prefix(params, "nuclei")`
  already encodes the precedence; use it and never read the deleted key. A test greps the module
  for `params.get("seg_method"`.
- **`seg_use_bfloat16=True` silently DISABLED TensorRT, and broke the fallback it fell back to.**
  Cellpose ViT backbones keep precision in a plain `_dtype` attribute that `nn.Module.to()` never
  converts, and emit a placeholder style vector as `torch.randn(..., dtype=self._dtype)`
  (`cellpose/vit.py:229`, commented "for backwards compatibility"). The ONNX export therefore traced
  a **bf16** `RandomNormal` → `INVALID_VALUE: Unsupported data type in randomNormal` → WARNING and
  eager fallback. Worse, `_CPNetWrapper(net).to(dtype=fp32)` mutates the CALLER's net in place and
  nothing restored it, so the eager fallback then died with `Input type (struct c10::BFloat16) and
  bias type (float) should be the same` — the attempt to optimize broke the path it fell back to.
  `_net_export_dtype` now holds the net at the export dtype via Cellpose's own `dtype` property
  (which converts params AND `_dtype`) and restores it.
  **A bf16 TRT build failure is NOT missing hardware support.** Blackwell runs bf16
  ConvTranspose natively (cuDNN/CUTLASS map it to a dgrad matmul on the Tensor Cores). The failure
  is a known TensorRT 10.x/11.x **Myelin** bug: the Cast nodes TRT inserts to convert a fp32 ONNX
  graph to bf16 land either side of the ConvTranspose and type inference gives up --
  `Error Code 9: ... deconv: y_castOut-(bf16[...]) ... No matching rules found for input operand
  types`, then `Error Code 10: Could not find any implementation for node
  {ForeignNode[input_cast...y_castOut]}`. The code shipped a warning *guessing* "GPU may lack bf16
  ConvTranspose support" while `except RuntimeError:` threw the real message away, so nobody had
  ever seen it. **Log the exception, never a guess about the cause.** NVIDIA's documented workaround
  -- separate the ConvTranspose from the adjacent Casts -- is implemented as
  `_pin_deconv_layers_to_fp32` (`PREFER_PRECISION_CONSTRAINTS` + `layer.precision = float32`);
  measured on sm_120 / TensorRT 10.14 it turns an empty-blob build into a working bf16 engine.
  Strongly-typed bf16 is NOT the alternative -- it is reported to segfault in Myelin on sm_120.
- **Cellpose's ViT style output is `torch.randn(...)`** (`cellpose/vit.py`, commented "for backwards
  compatibility") -- pure noise nothing reads. It traces as ONNX `RandomNormalLike`, which TRT
  rejects in bf16 and cannot assign a tactic to in fp16. `_CPNetWrapper` exports it as
  `zeros_like` when a runtime probe (run the net twice, compare) shows the style is
  non-deterministic; a real computed style (the CP3 denoise CPnet's `make_style`) passes through.
- **Look the property up on the TYPE, not `type(net).__dict__`** — `dtype` is declared on the CPSAM
  base and CPDINO inherits it, so a `__dict__` lookup misses it and the fix silently no-ops. The
  first version of both the fix and its unit test had this bug: the fixture declared `dtype` on the
  concrete class, so the test passed while the real model still failed. **Verify a TRT fix by
  building an engine against the real model**, not only through a fake net.
- **The cuBLAS warmup was missing from the Streamlit entrypoint.** `bfs2.cli.main` warms for
  `train/train_sweep/batch/pipeline/segment`, but `BFS.py` did not, and `streamlit_app/app.py`
  imports CuPy — so a GUI segmentation run could never build a TRT engine on Windows + Blackwell
  (`CUBLAS_STATUS_NOT_INITIALIZED` from `cublasLtMatmulAlgoGetHeuristic` during the ONNX export).
  **Measured: warming AFTER the CuPy import does not work** — import the orchestrator, then warm,
  then `a @ a` still raises on both devices. It must run at process start, before the first bfs2
  import that pulls CuPy.
- **…and fixing `BFS.py` never reached installed users.** The installed launchers (`bfs2-ui.bat`,
  `bfs2-ui.ps1`, the `bfs2-ui` command) run `bfs2/ui/streamlit_entrypoint.py`, not `BFS.py`, and the
  installer's fallback wrapper is a third entry script. 2.44.1 shipped the warmup in `BFS.py` only, so
  the GUI on an RTX 4090 failed every segmentation: the model-pool preload logs `could not measure the
  per-tile GPU cost`, the TRT build falls back, and eager inference then fails in
  `cublasLtMatmulAlgoGetHeuristic`. The failed build is also recorded, so later runs skip TensorRT
  until `BFS2_TRT_RETRY=1`. The warmup now lives in `bfs2.utils.cublas_warmup` (never import CuPy
  there) and every entry script calls it before importing `bfs2.ui.streamlit_app`; it includes an
  `F.linear` with bias because plain matmul/bmm never reach cuBLASLt.
- **A flat preprocessed layout resolved to zero scenes.** `_resolve_batch_scene_inputs` only accepted
  `{file_stem}_S*` subdirectories, but the TIFF-folder + crop chain writes stage folders flat with
  the scene folded into the filename, and the denoise stage renames the stem to its *input folder*
  (`AttenuationCorrected_Crop_C1_T0100.tif`), so neither the subdirectory nor the original stem
  survives — `FileNotFoundError: Could not resolve segmentation input source` on data that is
  present and readable. It now treats a folder holding TIFFs directly as one scene. Related:
  `seg_nuclei_input_source` labels map to a *chain* name, and the denoise stage names its output
  after the chain it actually ran — a fixed-offset black reference yields
  `Raw_AttenuationCorrected_Denoised`, not the `BROffsetCorrected_...` the "Black Ref + …" label
  maps to — so an absent mapped folder now falls back to the **sole** denoised folder (two or zero
  stay an error; never guess between them).

## TensorRT 11 is strongly typed only — precision is chosen at ONNX export (CRITICAL)
torch-tensorrt 2.14 requires `tensorrt>=11.1,<11.2`, and TensorRT 11's Python bindings no longer have
`BuilderFlag.FP16/BF16/INT8`, `OBEY/PREFER_PRECISION_CONSTRAINTS`, `NetworkDefinitionCreationFlag.EXPLICIT_BATCH`,
`ILayer.precision` or `set_output_type` (verified in NVIDIA/TensorRT v11.1 `python/src`). A builder that probes
those with `getattr` does not fail; it silently builds an **FP32/TF32** engine. The CP3 env resolved 11.1
under a `<11.2` pin while the main env sat on 10.16, so it was already on that path.
- **The engine runs in the ONNX graph's dtypes.** Export the net in fp16 (bf16 only on request), and keep
  sensitive ops fp32 with `KeepOpsInFp32` (`bfs2/segmentation/trt_compile.py`), which writes the
  `Cast -> Op(fp32) -> Cast` islands into the graph. Engine I/O is then fp16/bf16, so callers must cast
  (`TRTEngineModule.forward` does).
- **Engine plans do not cross TensorRT versions.** The `TRT_ENGINE_VERSION` / `LF_TRT_ENGINE_VERSION` cache keys
  bump with every such change, and a plan that fails to deserialize is deleted and rebuilt, not treated
  as "TensorRT unavailable".
- **An fp16 export overflows any reduction whose sum can pass 65504 -- keep it in fp32 in the graph.**
  The CP3 denoise style vector is `x / sqrt(sum(x**2))` over 256 channels: a bright tile with mean
  activation ~16 overflows, the style becomes 0, and the whole tile is predicted with the wrong style.
  On a real lattice stack the v2 fp16 denoise engine matched eager in its float stats (max 1.5981 vs
  1.5972) yet bright tile-shaped regions over z 8-37 were off by up to ~20000/65535. Global stats and
  correlation (0.999) hid it; only the per-voxel diff distribution (p99.99, count over 5000, the
  z-range of large diffs) showed it. `_export_friendly_make_style` now upcasts the norm (`TRT_ENGINE_VERSION` 3).
  The Cellpose 4 ViT segmentation nets do not compute a style, which is why their masks matched (IoU 0.997).
- **An fp32 norm island can build into a pathologically slow kernel -- profile the engine, not the pipeline.**
  The v6 label-free engines (InstanceNorm -> GroupNorm, kept fp32 by `KeepOpsInFp32`) were correct but
  ~8x slower than eager (31 s vs 4 s per stack): Myelin fused each norm into one single-pass kernel, and the
  five full-resolution ones took 355 of 441 ms per batch. An `IProfiler` on the execution context named them
  at once. Writing the statistics as explicit fp32 two-stage `mean`s (`_SplitStatInstanceNorm`) built a 27 ms
  engine (eager 79 ms); an fp16 norm did not build at all (NVRTC failure). A verification pass says nothing
  about speed -- time the engine against eager before calling a TRT port done.
- **fp16 engine errors changed published masks (Figs 2/4) and none raised (v5).**
  - **cpsam: SAM's neck `LayerNorm2d` overflows in fp16, on TensorRT 11.1 AND 11.4.** It is hand-written
    `mean`/`pow(2)`/`sqrt`, not `F.layer_norm`, so pinning LayerNorm did nothing. Raw dim tokens deviate by 434
    and 434^2 = 188k > 65504, so the token collapsed to the bias: 66 nuclei where fp32 finds 9 (cpsam_v2 on 11.4:
    118 where it finds 20). 11.4's builder logs "Forcing Reduce or Pow Layers in FP32" and still overflows. v4's
    "residual stream peaks at 78, so not an overflow" was wrong (a norm squares deviations); autocast only fixed it
    because `pow` is on its fp32 list. `_keep_layernorm2d_in_fp32` plus `FP32_ISLAND_FUNCS` (norms, softmax, GELU)
    make it explicit; GELU in fp16 alone left a one-sided +0.015-logit shift.
  - **cpdino-vitb on TensorRT 10: an fp16 attention softmax.** DINOv3 activations reach 1842; pinning only the 12
    softmax layers took 28 nuclei back to fp32's 20.
  - **dino fp16 engines still shift 1-2 borderline nuclei on dim raw stacks** on any TensorRT (fp16 rounding of a
    residual stream at 1842; no island fixes it; denoised stacks match). `seg_tensorrt_exact` builds an fp32 graph
    with fp16 attention matmuls that matches eager fp32, at +69% (cpdino) / +23% (vitb) per stack.
  - `CellposeModel(use_bfloat16=True)` casts the net, so an engine exported from it carried bf16-rounded weights
    under the same plan name; `_fp32_export_source` reloads the checkpoint.
  **Judge an engine by the mean cellprob shift just below 0 on raw dim stacks against eager fp32, next to eager
  fp32 with TF32 off.** A shift whose flips all go one way is a defect even when object counts match and the
  flip rate is small. Locate it by running parts of the net in fp16 in PyTorch, then by pinning TensorRT layer
  kinds. **When comparing export variants, export each one from a tree that does not already contain the fix**:
  an "old export" run through the patched `_export_onnx` silently carried the new islands and made TensorRT 11.4
  look like it had fixed cpsam. Harness and evidence: `D:\BFS_repro_main_20261027\fig2\netprobe\`.
- **Dependabot can edit a COMMENT instead of the pin.** #790 changed `<2.13` to `<2.15` inside a
  `pyproject.toml` comment and left the real `torch-tensorrt` requirement untouched. Read the diff, not the title.
- **triton-windows moves with torch, never alone**: each minor pairs with one torch minor (3.7 <-> 2.12,
  3.8 <-> 2.14). Dependabot ignores its minor bumps.
