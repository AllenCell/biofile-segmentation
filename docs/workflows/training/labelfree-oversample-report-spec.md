# Spec: Label-Free Training — Mitotic Oversampling, Run Report, Snapshots, Early-Stop

Implementation spec for the next PR on `feat/labelfree-training-cli`. Drives a parallel
implementation workflow. Adds five capabilities to the GPU-resident tiled label-free trainer
(`bfs2/training/labelfree_trainer.py`), mirroring the cellpose fine-tune's class-oversampling.

## Decisions (from the user)
- Oversample API: **BOTH** a convenience non-interphase fraction AND flexible cellpose-style
  `class_fraction_rules`.
- Predictions source: **explicit `--predictions-csv`, fallback to newest**
  `classifier_predictions/*/predictions.csv`.
- Early-stop: **optional, default OFF** (always runs to n_epochs unless `--early-stop-patience>0`).
- Oversample fraction applies to **crops per epoch** (rare phenotypes are seen often enough to
  learn their shape; fraction-of-stacks is too coarse).

## Reuse (already in the repo)
`bfs2/training/class_filter.py`: `discover_predictions_csv`, `load_label_class_map(csv, timepoint,
scene, min_confidence)`, `count_classes`, `ClassRule`, `parse_class_rules`, `matches_any`.
`bfs2/training/sampling.py`: `parse_class_fraction_rule("mitotic>=1:0.3") -> (ClassRule, float)`,
`parse_class_fraction_rules`. Gold mask resolver: `labelfree_seg_eval.resolve_gold_mask_path`.
Classifier CSV columns: `scene_id,object_id,timepoint,predicted_class,confidence,prob_*`.

## WI-1 — Request fields + CLI + recipe  (`requests.py`, `cli.py`, `labelfree_recipe.py`)
Add to `LabelFreeTrainingRequest` (validate in `__post_init__`):
```python
# Mitotic / phenotype oversampling (crop-level; needs the project gold masks + classifier).
oversample_fraction: float = 0.0          # 0 = off; target fraction of crops/epoch with a non-interphase object
interphase_class: str = "interphase"      # the "common" class; every OTHER class is oversampled
class_fraction_rules: list[str] = field(default_factory=list)  # e.g. ["mitotic>=1:0.3"] (cellpose-style)
class_min_confidence: float = 0.0
predictions_csv: Path | None = None       # explicit classifier predictions.csv; else newest under classifier_predictions/
# Early stop (default off) + snapshots
early_stop_patience: int = 0              # 0 = off; stop if test loss hasn't improved for N epochs
early_stop_min_delta: float = 0.0         # min test-loss improvement to reset patience
snapshot_every_n_epochs: int = 0          # 0 = off; save a timestamped model snapshot every N epochs
```
Validate: `0 <= oversample_fraction <= 1`; `early_stop_patience >= 0`; `snapshot_every_n_epochs >= 0`;
`class_min_confidence in [0,1]`; coerce `predictions_csv` str→Path. Each `class_fraction_rules`
entry must parse via `parse_class_fraction_rule` (raise on bad spec). Wire ALL fields through
`train_labelfree` (+`train_labelfree_select`) CLI params (`class_fraction_rules` as comma- or
semicolon-separated string → list) + the request build + docstrings, and emit them in
`build_train_labelfree_command`. Tests: request validation (bad fraction/patience/rule), recipe
contains the new flags (and omits oversample flags when off, to keep recipes clean).

## WI-2 — Phenotype oversampling  (NEW `bfs2/training/labelfree_oversample.py`)
Pure, unit-tested logic + a thin per-stack resolver. The trainer (WI-4) calls these.
```python
def resolve_predictions_csv(project_dir, explicit) -> Path | None:
    """explicit if it exists, else newest classifier_predictions/*/predictions.csv (by mtime), else None."""

def tile_class_counts(centroids: dict[int, tuple[float,float,float]], label_class_map: dict[int,str],
                      start: tuple[int,int,int], roi: tuple[int,int,int]) -> Counter:
    """Count phenotype classes whose object CENTROID falls within the tile [start, start+roi)."""

def object_centroids(mask: np.ndarray) -> dict[int, tuple[float,float,float]]:
    """3D (z,y,x) centroid per nonzero label (vectorized bincount). Pure/testable."""

def is_oversample_tile(counts: Counter, interphase_class: str, rules: list[tuple[ClassRule,float]]) -> bool:
    """True if the tile has >=1 non-interphase object (interphase_class excluded) OR satisfies any class rule."""

def build_oversampled_order(tile_flags: list[bool], target_fraction: float, rng) -> list[int]:
    """Return a per-epoch tile-index order whose expected fraction of oversample-tiles == target_fraction,
    by DUPLICATING oversample tiles (or down-weighting common tiles) to hit the fraction. If there are no
    oversample tiles, return the plain shuffled order (and the caller logs that oversampling was a no-op)."""
```
Notes: centroid-in-tile assignment (an object belongs to exactly one tile region for counting).
`class_fraction_rules` parsed via `sampling.parse_class_fraction_rules`; the per-class target
fractions and the convenience `oversample_fraction` (non-interphase) combine — document the
precedence (explicit rules win for their class; `oversample_fraction` covers all non-interphase).
Tests (`@pytest.mark.unit`, numpy/Counter only): centroid math, tile-containment, fraction hit
within tolerance over many draws, no-oversample-tiles fallback, interphase excluded.

## WI-3 — Training run report  (NEW `bfs2/training/labelfree_report.py`)
Pure builders + writers; the trainer feeds it accumulated stats.
```python
@dataclass
class StackStat: stem: str; n_z_slices: int; n_tiles: int; n_oversample_tiles: int
@dataclass
class LFRunReport:
    n_stacks: int; stacks: list[StackStat]; roi: tuple[int,int,int]; tile_overlap: float
    crops_per_epoch: int; oversample_fraction_target: float; oversample_fraction_achieved: float
    n_epochs_run: int; early_stopped: bool; plateau_epoch: int | None
    crops_seen_total: int; crops_seen_at_plateau: int; stacks_seen_per_epoch: int
    train_losses: list[float]; test_losses: list[float]
def write_run_report(report, out_dir) -> tuple[Path, Path]:  # training_report.md + training_report.json
```
`training_report.md` must clearly state: how many **stacks** were used, the **z-slices and tiles
(crops) per stack**, total crops/epoch, the oversampling target vs achieved non-interphase fraction,
the **plateau epoch** and **how many crops/stacks the model had seen at plateau**, whether it
early-stopped, and the final epoch. Tests: report builders + the markdown contains the stack/crop/
plateau lines + JSON round-trips + LF line endings.

## WI-4 — Trainer integration  (`bfs2/training/labelfree_trainer.py`)  [depends on WI-1/2/3]
- **Oversampling**: when `oversample_fraction>0` or `class_fraction_rules`, resolve the predictions
  csv (`resolve_predictions_csv`), and for each training stack load its gold mask
  (`resolve_gold_mask_path`) + `object_centroids` + `load_label_class_map(csv, timepoint, scene)`
  (timepoint/scene parsed from the stem). Per stack compute `tile_class_counts` → `is_oversample_tile`
  flags, then `build_oversampled_order` to set the per-epoch tile order. Skip gracefully (log) when
  no gold mask / no predictions / no oversample tiles — training still runs unweighted.
- **Plateau / early-stop**: track best test loss + patience. `_should_early_stop(test_losses,
  patience, min_delta) -> bool` (pure, tested). When `early_stop_patience>0` and triggered, break the
  epoch loop. Record `plateau_epoch` = best-test-loss epoch regardless of early-stop.
- **Snapshots**: when `snapshot_every_n_epochs>0`, every Nth epoch save the *unwrapped* backbone to
  `snapshots/model_epoch{e:03d}_{YYYYMMDD-HHMMSS}.ckpt` (timestamp from a passed-in clock, NOT a bare
  `datetime.now()` inside a pure helper — use a `_snapshot_name(epoch, ts)` pure tested helper and
  stamp `ts` at the call site). Never overwrite.
- **Counts/report**: accumulate per-stack tiles/oversample-tiles + crops-seen; after training, build
  `LFRunReport` and `write_run_report(output_root)`. Register `training_report.md/json` as artifacts
  in `api._run_labelfree_*` (and add `snapshots/` if present).
- Extract pure helpers (`_should_early_stop`, `_snapshot_name`) for CPU unit tests; the GPU loop stays
  `# pragma: no cover`.

## WI-5 — Verify
`ruff check bfs2/`, `mypy` on changed modules, `pytest -m "not slow and not gpu" tests/training
tests/test_cli*` all green.

## Conventions
Typed request fields (no dicts), validated in `__post_init__`; raw-torch (no `xp`) in the trainer;
LF line endings; every NEW pure function gets a `@pytest.mark.unit` test; no `Date.now()` inside pure
helpers (stamp at call site); GPU loop `# pragma: no cover`; recipe stays reproducible; do not break
the `LFTrainOutcome` contract or the existing seg-eval call.
