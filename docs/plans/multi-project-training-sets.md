# Pooling Classifier Training Data Across Projects

**Date:** 2026-08-13
**Branch:** `fix/pyside6-palette-and-dock-drag`
**Status:** Stages 1-4 implemented. §4 is the measurement that decides whether
Stage 3 should be *switched on* for a given set of plates — the machinery now
exists, but nothing enables it by default, and the number has still not been
run on real data. See "Implementation" below.
**Motivation:** build more robust classifiers by combining annotated examples from several
plates, acquired on different days with the same microscope settings, whose feature tables
live under different project roots.

---

## 1. Method and limits

> **Status.** §2-§9 are the pre-implementation analysis, written before any of this existed,
> and are kept as the record of why the design is what it is. They describe the branch as it
> was — most importantly, that there was no `dataset_id` anywhere in `bfs2/classification/`.
> That is no longer true: the annotation key is now the four-part
> `(dataset_id, scene_id, object_id, timepoint)`, the annotation↔feature join carries
> `dataset_id`, and the batch-effect threshold defaults to `0.05` and is configurable
> (`batch_effect_threshold`, surfaced as "Auto threshold" in the Classify page).
> **§10 is what shipped.** Read it first if you want the current behaviour.

Every claim in §2 was read directly out of the source on this branch and is cited by
`file:line`. Where a conclusion is inference rather than observation, it says so.

**What was verified.** The annotation key and the annotation↔feature join key; the absence of
any batch/plate/project identifier in `bfs2/classification/`; where `cls_normalize` is
consumed and what it does; that the fitted scaler is persisted with the model and re-applied
at inference.

**What was NOT verified.** Nothing was executed. No classifier was trained, no feature table
was loaded, and no cross-plate comparison was run. In particular **the central question —
whether BFS2's features are robust enough to pool across plates — is not answered here.**
§4 gives the measurement that answers it; this document deliberately does not guess at the
result.

**Deliberately out of scope.** Changing the feature set, changing segmentation, and any
"harmonisation" method heavier than per-batch rescaling (ComBat, Harmony, domain
adaptation). §7 says why.

---

## 2. Current state, as built

**F1 — Annotations are keyed `(scene_id, object_id, timepoint)`.**
`annotations.py:270-271` (`_make_key`), mirrored in `annotation_manager.py:301-302`.

**F2 — Features join to annotations on that same triple.**
`annotations.py:merge_with_features` joins on `(scene_id, timepoint, object_id)` when the
feature table carries `scene_id`, and falls back to `(timepoint, object_id)` when it does not.
The docstring is explicit that scene is included to stop cross-scene collisions.

**F3 — There is no project, plate, batch, or dataset identifier anywhere in
`bfs2/classification/`.** A case-insensitive search for `batch_id|plate_id|project_id|
dataset_id|barcode` across that package returns nothing.

*Consequence.* Pooling two project roots is safe **only if `scene_id` is globally unique
across them**. If two projects share a scene id, feature rows from one plate silently acquire
the other plate's labels. That is data corruption, not a model-quality issue, and it fails
silently. Scene ids in the reference dataset look like
`284_3500008816_20260624_F3_284_S0` — barcode and date embedded, so probably unique — but
that is a property of one naming convention, not a guarantee the code enforces.

**F4 — `cls_normalize` fits a single scaler over the whole loaded table.**
`run_training` in `pages/classification.py` calls `loader.normalize(method=...)`;
`FeatureLoader.normalize` instantiates `StandardScaler` / `RobustScaler` / `MinMaxScaler`
and calls `fit_transform` on `self.data[self.feature_columns]`.

*Consequence.* Pooling N plates and z-scoring the union **centres the mixture**. It does not
remove per-plate offsets. Whatever `cls_normalize` is set to, it is not batch correction.

**F5 — The fitted scaler is carried into inference.** `run_training` assigns
`gpu_classifier.scaler = loader.scaler`; it is persisted by `ClassifierTrainer.save` /
`LabelClassifier.save` and applied at predict time in `BatchClassifier.predict`. The
top-N-features path in `run_training` clones and slices the scaler rather than dropping it.

*(Symbols rather than line numbers: the line references above went stale within a day of
being written, and a citation that points at the wrong line is worse than none.)*

*Note.* This was checked because a scaler fitted at training but absent at inference is a
common and invisible failure. It is not present on the path audited. Other training entry
points were not audited.

---

## 3. Which features should travel, and which should not

This split is domain reasoning, not a measurement — treat it as the hypothesis §4 tests.

| Group | Examples | Expected cross-plate behaviour |
| --- | --- | --- |
| Morphology / shape | volume, `sizeshape`, Zernike, Feret (`cp_enable_ferret`), neighbour counts | **Robust.** Same optics and voxel size make these physically comparable |
| Intensity / texture | `int_mean`, `int_std`, GLCM texture | **Fragile.** Move with staining batch, exposure, photobleaching, cell density, day |

"Same microscope settings" constrains the optics. It does not constrain the staining batch,
the seeding density, or the day. BFS2's black-reference, Z-attenuation and denoise stages
remove part of the offset — but each is fitted per dataset, so they normalise *within* a
project and give no guarantee *between* projects.

---

## 4. The measurement that decides Stage 3 (§6)

Do this **before** building any normalisation machinery.

**Leave-one-plate-out cross-validation.** Train on plates {A, B}, test on C; rotate. Compare
against ordinary random-split CV over the pooled set.

- **LOPO ≈ random-split** → features already travel. Pool them, skip Stage 3 entirely.
- **LOPO materially worse** → the batch effect is real, and now quantified rather than
  assumed.

Run it twice more to localise the cause: once with morphology features only, once with
intensity features only. If morphology-only LOPO holds up while intensity-only collapses,
the cheapest fix is feature selection, not normalisation.

This is a day of work and it converts the whole question from opinion into a number. It is
the highest-value item in this document.

---

## 5. Prerequisites to confirm before any code

1. **Scene-id uniqueness** across the projects to be pooled:
   `set(a.scene_id) & set(b.scene_id)` must be empty.
2. **Same feature configuration.** Projects processed with different `cp_enable_*` flags
   produce different columns. Pooling then silently reduces to the intersection.
3. **Same segmentation model and thresholds.** A different `seg_cell_min_size` shifts the
   object-size distribution independently of biology and is indistinguishable from a batch
   effect downstream.

If (2) or (3) differ, that difference is a confound and no amount of normalisation removes it.

---

## 6. Staged plan

### Stage 1 — provenance (prerequisite, no ML change)

Add an explicit `dataset_id` — plate barcode, or the project-root name — to annotations at
creation and at CSV import, and include it in the annotation key and the feature join.

Do this *even if* scene ids turn out to be unique. Uniqueness today is an accident of naming;
an explicit column is a guarantee. It is also what makes §4 possible at all — leave-one-plate-out
requires knowing which plate a row came from — and what makes a pooled model auditable
afterwards.

Touches `annotations.py` (`_make_key`, `add_annotation`, `to_dataframe`),
`annotation_csv.py` (carry the column through), and `merge_with_features`.

**Back-compatibility:** existing annotation files have no `dataset_id`. Treat missing as `""`
and keep the current behaviour, exactly as `scene_id` is already handled.

### Stage 2 — multi-project assembly

A training-set **manifest**: a list of `(project_root, features_csv, annotations_file)`
entries, saved next to the model so a pooled model records what it was built from.

A loader that reads each entry, tags every row with its `dataset_id`, and concatenates.

The real work is **feature-column reconciliation**. Take the intersection, and report what was
dropped loudly — a silent intersection changes what the model sees while looking like success,
which is the same failure mode as importing 12 of 400 CSV rows.

### Stage 3 — per-batch normalisation *(only if §4 says so)*

Per-`dataset_id` robust z-score (median / MAD) applied **before** the existing global scaler.

The subtle part is inference. Classifying a *new* plate requires that plate's own median and
MAD, so:

- the model must persist "normalise per batch" as part of its contract, not just a scaler;
- the new plate needs enough unlabelled cells to estimate from (in practice it has thousands);
- per-batch statistics must be computed from the plate being predicted, never from the
  training plates — using training statistics would reintroduce exactly the offset this
  removes.

That asymmetry with F5's single fitted scaler is why this is a contract change and not a
parameter.

### Stage 4 — validation as a first-class output

LOPO CV and per-plate confusion matrices in the training report. Once a model is pooled, "how
does it do on a plate it never saw" is the only number that matters, and it should not require
a bespoke script to obtain.

---

## 7. What this plan does not propose

**No ComBat / Harmony / domain adaptation.** Those correct for batch structure that per-batch
rescaling cannot, at the cost of a much heavier dependency and a model that is far harder to
reason about. Nothing measured so far justifies them. If Stage 3's robust z-score proves
insufficient *and* §4 shows a large residual effect, revisit — with the numbers in hand.

**No change to the feature set.** If §4 shows intensity features do not travel, dropping them
is a configuration change, not new machinery.

---

## 8. Relationship to the CSV round-trip

`bfs2/classification/annotation_csv.py` (this branch) already provides the mechanism for
moving examples between projects: export contact sheets, correct labels in a spreadsheet,
**Append from CSV**. What it does not do is record *which project* an appended row came from —
that is precisely the Stage 1 gap. Stage 1 should extend the same importer rather than add a
parallel path.

---

## 9. Recommended order

1. §5 prerequisite checks (minutes).
2. Stage 1 — `dataset_id` provenance.
3. §4 leave-one-plate-out measurement.
4. Stage 2, and Stage 3 **only if** the measurement calls for it.
5. Stage 4.

Steps 1-3 are cheap and answer the question that determines whether the expensive half of
this plan needs to exist at all.

---

## 10. Implementation

| Stage | Module | Status |
| --- | --- | --- |
| 1 — provenance | `annotations.py`, `annotation_manager.py` | `dataset_id` leads the annotation key `(dataset_id, scene_id, object_id, timepoint)` and is joined on in `merge_with_features` when both sides carry it. Defaults to `""`, so every file written before this keys and joins exactly as it did. |
| 2 — assembly | `training_manifest.py` | `TrainingManifest` / `TrainingSource` persist what a pooled model was built from. `assemble_training_table` tags every row with its `dataset_id` and reports the feature-column intersection instead of silently taking it. |
| 3 — normalisation | `batch_normalization.py` | Per-batch robust z-score (median / MAD). `normalize_new_batch` enforces the inference asymmetry: a new plate is normalised against its own statistics, never the training plates'. |
| 4 — validation | `cross_validation.py` | `leave_one_batch_out`, `random_split_baseline`, `batch_effect_report` (the §4 gap), and `feature_group_comparison` for the morphology-vs-intensity split in §3. |

**What is still not answered.** Whether *these* plates need Stage 3. That is
`batch_effect_report`'s output on real feature tables, and it has not been run.
The gate in §6 stands: build the pooled set, measure, and only switch per-batch
normalisation on if the gap says to.

**Surfaces.** `bfs classify_multi` and a **Pool Projects** tab in the Classify
page, both calling `multi_project.run_multi_project_training` — one
implementation of what pooling means, rather than two that drift. Pooling is a
distinct, explicit action rather than a checkbox on Train Model, because it
changes what a model *means*: it is no longer "the model for this plate".

`--measure-only` (CLI) and "Measure only" (UI) answer "can these plates be
pooled at all?" without committing to a model. A §5 prerequisite problem is a
**non-zero CLI exit** even though a model was produced: it is a confound, and a
script must not record the run as clean.

**Inference is the half that fails silently.** A model trained on per-batch
normalised features carries `batch_normalized` in its bundle, and
`BatchClassifier.predict` re-derives the statistics from the plate being
predicted — never the training plates. Predicting several plates at once
normalises each separately. Using training statistics here would reintroduce
the offset with nothing raising: the inputs would just be shifted and the
predictions wrong in a way that reads as a mediocre model.

**No threshold is hard-coded** for "materially worse". What counts as material
depends on how the model is used; a constant would present a judgement as a
fact.
