# Label-Free Data-Scaling — how many z-stacks until the model plateaus

Answers "how many training stacks does a label-free model need before held-out accuracy stops
improving" with a **learning curve**, not a guess. Trains identical models on N = 1, 2, 4, 8, … stacks
(K random replicate subsets each), **all evaluated on one fixed held-out set**, then fits a saturating
curve and reports `N*` = the stacks needed to reach 95% of the asymptote.

## Two axes people conflate

- **Epochs to converge** — training dynamics at *fixed* data (read off the loss curve; early-stop /
  plateau). Not this experiment.
- **Stacks to plateau** — *data sufficiency*: does adding stacks still raise held-out accuracy. **This
  experiment.** Each point is trained to convergence (`--n-epochs 30`, early-stop off) so the curve is
  data-limited, not epoch-limited.

## Why a fixed held-out set is mandatory

If the test set changes as N grows, the curve is meaningless. The trainer's default split is a random
fraction, so this experiment uses two new flags together:

- **`--include-stems`** restricts the discovered pool to the stacks a run may use at all.
- **`--holdout-stems`** pins which of those are the test set (the rest train).

Per (N, replicate), `run_data_scaling.sh` passes `--include-stems = {fixed holdout} + {N training
stacks}` and `--holdout-stems = {fixed holdout}`. So the trainer only ever *sees* those stacks, the
holdout is always the test set, and the (pool − N) excluded stacks are in **neither** train nor eval.
The evaluated set is therefore byte-identical at every N and replicate — the learning-curve invariant.
(Using `--holdout-stems` alone would leak the excluded stacks into the eval set, since the trainer has
only train/test buckets; `--include-stems` is what removes them entirely.)

## Reporting (what the fit gives you)

Per metric (global AP@0.5, and per-phenotype recall@0.5 from the classifier eval):

- **Per-N mean ± std** across replicate subsets — stack-to-stack variance is large (plates differ in
  contrast), so a single draw at each N is noise; the spread is the signal.
- **Fitted curve** `metric(N) = A − B·N^(−α)` (saturating power law). `A` is the pipeline's ceiling.
- **`N*`** = smallest N reaching 95% of `A` — the defensible "you need ≈N stacks" number.

**The per-class split is the key result for mitotics:** interphase plateaus early (many examples per
stack); **mitotic plateaus much later** (few mitotic objects per stack). The gap between the two `N*`
values quantifies the rare-class data need — and mitotic oversampling shifts the mitotic curve left.

## Run it

Fill the config block at the top of `run_data_scaling.sh` with the **winning loss + oversample config**
from the loss sweep and the mitotic-oversampling scan (that's why this is run last), then:

```bash
bash run_data_scaling.sh
```

Cost scales with `len(N_LIST) × REPLICATES` fine-tunes (e.g. 5 × 3 = 15). Two arms run per GPU wave.

## Files

- `run_data_scaling.sh` — the 2-GPU orchestration (fixed holdout, vary N, K replicates).
- `fit_learning_curve.py` — reads each run's `accuracy_vs_iou.csv` / `recall_vs_iou_by_class.csv`,
  fits the curve, and reports `N*` per metric. Degrades gracefully (< 3 N or no scipy → per-N means
  only).
