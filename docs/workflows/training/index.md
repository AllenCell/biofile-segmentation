# Training recipes

[Open the interactive training board](board.html) to record progress. The board stores progress in the current browser and can export a training record; moving a card does not run BFS or verify results.

Ten recipes cover acquisition preparation, segmentation, tracking, classification, label-free model training, plugin analysis, and parameter tuning. Each includes a starter processing preset, a GUI walkthrough, a CLI path, output checks, and troubleshooting. The spheroid guide also includes an illustrated/narrated example; the two model-training guides retain their detailed measured experiments.

## Recipes at a glance

| Recipe | Training result | Prerequisite |
|---|---|---|
| [40x spinning-disk segmentation and tracking](40x-spinning-disk-seg-track.md) | Reviewed nuclear masks, features, and trajectories | Calibrated fluorescence time series |
| [Mitotic classification](mitotic-classification.md) | Annotations, trained classifier, held-out predictions | Reviewed nuclear masks/features and phase examples |
| [Zeiss 20x label-free epithelium](zeiss-20x-labelfree-epithelium.md) | Nuclear counts and axial tissue-thickness maps with QC | Compatible validated nuclei/cell predictors and filled tissue masks |
| [Label-free fine-tuning: nuclei](labelfree-finetune-nuclei.md) | Checkpoint, training record, held-out evaluation | Paired transmitted-light/nuclear fluorescence and initialization checkpoint |
| [Label-free fine-tuning: cell/membrane](labelfree-finetune-cell.md) | Checkpoint, training record, held-out evaluation | Paired transmitted-light/cell fluorescence and initialization checkpoint |
| [Lattice light sheet segmentation and tracking](lls-seg-track.md) | Geometry-checked masks, features, and trajectories | Reconstructed/deskewed calibrated time series |
| [Fixed-cell immunostain](fixed-cell-immunostain.md) | Compartment-specific intensity/morphology table | Nuclear stain, marker channels, and experiment controls |
| [Cell Sorting Kinetics](seg-cell-sorting-plugin.md) | Per-timepoint spatial mixing metrics and plots | Two validated classes and matching centroids from one scene |
| [Spheroid thickness and VAST export](3d-spheroid-thickness-pipeline.md) | Shell/lumen geometry, interface QC, and image export | Reviewed cell/tissue shell masks; network destination optional |
| [Segmentation parameter sweep](tune-grid-search.md) | Ranked candidates and a held-out-validated configuration | A working baseline and reusable preprocessing |

Runtime labels on the board describe rough workload classes, not measured guarantees for your data. Time a representative ROI and record stack dimensions, selected stages, model, and hardware before estimating a full dataset.

## Run the follow-along examples

Every recipe has a small, self-contained **synthetic example dataset**, a file list and a calibrated parameter CSV. BFS generates the packs locally, so their absolute paths work on your computer without editing someone else’s drive letters. Use a BFS installation containing the `examples` command; if an older installer does not list it under `bfs --help`, update to a build containing these recipe changes.

From a BFS terminal, these two single-line commands prepare and check all ten:

```bash
bfs examples prepare bfs-examples
bfs examples dry-run bfs-examples
```

On the Windows standalone installation, use its BFS command terminal. If that installation exposes `bfs2-cli` instead of `bfs`, substitute `bfs2-cli` in both commands. Quote an output path containing spaces. To choose one recipe, append `--recipe` and its identifier from the table below to each command.

Preparation refuses to overwrite an existing recipe project. A dry run repeats the CPU checks in the generated project and replaces its derived outputs, bypassing old batch checkpoints. Keep the source images, file list and parameter CSV unchanged for the reproducibility check. Generate another pack in a fresh directory when experimenting with settings or moving to another computer.

Each project contains:

| Path inside the recipe project | What it provides |
|---|---|
| `input/example_00/example_00.tif` | OME-TIFF microscopy-like data; training examples include three more volumes |
| `paths_csv/file_list.csv` | Existing local source paths, scene selections, channel selections and frame ranges |
| `configs/processing_parameters.csv` | Full BFS defaults plus calibrated example controls and reference-mask paths |
| `reference_masks/nuclei/` and `reference_masks/cell/` | Known integer labels, kept separately from predictions |
| `reference/annotations.csv` | Explicit scene, timepoint, object ID and synthetic class labels |
| `README.md` and `example.json` | Follow-along instructions, dimensions, provenance and SHA-256 asset checksums |
| `dry_run/` | Logs containing the exact commands and stage results |

All volumes have Z=24, Y=64, X=64 and four channels: **0 nuclei, 1 cell/tissue, 2 schematic brightfield, 3 marker**. XY spacing is **0.5 µm**, Z spacing **1 µm**. Live examples have five frames, with a nominal one-minute acquisition interval; label-free training packs have four separate volumes. The examples do not need a GPU, network downloads or private model weights. Their sizes and signals are teaching fixtures, not measurements from the named microscopes.

| Recipe identifier | Executed checks / expected result |
|---|---|
| `40x-spinning-disk-seg-track` | 20 feature rows; four uninterrupted five-frame tracks |
| `mitotic-classification` | 20 rows, four tracks, fitted classifier and predictions for two synthetic marker classes |
| `zeiss-20x-labelfree-epithelium` | Four nuclear objects; epithelial axial thickness 8 µm across 2,304 columns |
| `labelfree-finetune-nuclei` | 16 feature rows; C2→C0 pairs; three training volumes with the fourth held out |
| `labelfree-finetune-cell` | 16 feature rows; C2→C1 pairs; three training volumes with the fourth held out |
| `lls-seg-track` | 20 feature rows; four uninterrupted five-frame tracks |
| `fixed-cell-immunostain` | Four objects; source-verified means in all four channels and calibrated volumes |
| `seg-cell-sorting-plugin` | Classifier plus five sorting frames, two cells per class and physical-coordinate neighbor graphs |
| `3d-spheroid-thickness-pipeline` | One closed shell, positive lumen, known shell volume, approximately 3.5 µm wall; verified OME-Zarr export |
| `tune-grid-search` | Four measured objects; nine validated candidate parameter CSVs, no fabricated scores |

The [recorded CPU validation results](example-validation.csv) include all ten completed examples from this implementation. They are a recorded run, not a promise of identical runtimes or a substitute for running the checks on your installation. Native Windows execution remains to be checked on a build containing these changes.

The parent folder receives `dry_run_all.json` and `dry_run_all.csv` (or a recipe-specific filename). Each record includes commands, elapsed time, verified outputs, errors and **not-run** items. A nonzero command exit signals failure; read the named stage log. The report never treats an ID-only feature table, missing output or failed subprocess as success.

The CPU exercise uses reference masks, so **Cellpose segmentation, label-free inference and neural model fitting are not executed**. Label-free preflight uses the real `train_labelfree --init scratch --dry-run=True` path, writes its training list and exported recipe, and checks that `example_03` is excluded from training. No checkpoint or training-quality claim is produced. The simple classifier demonstration uses its teaching labels again for prediction; its result is not a held-out accuracy estimate or a validated mitosis detector. Tuning produces candidate configurations without choosing a model or winner.

For the GUI, select a generated recipe project, import its completed parameter CSV and load its file list. Features and Track already point to the reference masks. Run the dry run first for the sorting exercise, then import its generated `configs/sorting_parameters.csv` to use the real predictions and selected nuclear centroids in Plugins. The spheroid preset explicitly selects extracted images, reference masks and plugin label outputs for local export; original multi-axis source TIFFs remain in `input/`.

### Shipped recipes bound to real example data

Separately from the synthetic packs, BFS ships recipes under `bfs2/recipe_library/<recipe>/`: a guide's processing settings bound to a real example dataset read from `s3://` or `https://` URLs, with the evidence its author recorded. Each recipe ships two file lists: `file_list.csv` holds one scene, to test the settings, and `file_list_full.csv` holds every scene and timepoint of the example files. `bfs recipes list` shows each one's status, run evidence and example data; `bfs recipes check <recipe>` reads the metadata of every input of the one-scene list, and with `--full` of every file of the full list (exit 1 when one cannot be read); `bfs recipes prepare <recipe> <project>` writes `configs/processing_parameters.csv`, `paths_csv/file_list.csv` and `paths_csv/file_list_full.csv` into a new project and prints the `bfs batch` command for each list.

```bash
bfs recipes list
bfs recipes check 40x-spinning-disk-seg-track
bfs recipes check 40x-spinning-disk-seg-track --full
bfs recipes prepare 40x-spinning-disk-seg-track my-40x
```

Today the library holds ten recipes. Four have status **validated**: each was run on its example data on 2026-10-29 (BFS2 2.38.0), and its `recipe.json` records the run, the environment and the expected QC; their test lists were re-run on BFS2 2.41 on 2026-11-18 and came within 1% of it. `40x-spinning-disk-seg-track` is bound to scene 0, timepoints 1–30 of a 120-timepoint 40x Nikon time series; `3d-spheroid-thickness-pipeline` and `tune-grid-search` to scene 0 of a 25-scene lumenoid plate; and `lls-seg-track` to scene 0, timepoints 1–30 of a 300-timepoint lattice light-sheet series. Three are **drafts**, re-authored to reproduce the published processing, until their author validates them: `seg-cell-sorting-plugin`, bound to frames 1–8 of a 24-frame 40x 96-well time series, and the two `labelfree-finetune-*` recipes, bound to one of the paired brightfield/fluorescence wells their guides' experiments used. Those are the test lists; the full lists cover every scene and timepoint of the same files, and for the label-free recipes the volumes the published models trained on: the nuclei recipe's 19 paired wells (15 trained, 4 held out), and the cell recipe's 43-volume pool of 18 of those wells and the 25 scenes of plate 3500008161. `mitotic-classification` is also a **draft**, bound to the 199 annotated positions (in 37 wells) of the Figure 7 training set (one of them in its test list). It carries the exact Figure 7 settings, but segments with the built-in `cpsam` until the Figure 7 models have public URLs, and it has no classify stage, because the Figure 7 classifier and labels are not published yet. `zeiss-20x-labelfree-epithelium` and `fixed-cell-immunostain` are **drafts** bound to the public data of the hiPS cell EMT study ([Hookway et al., *Nature Methods* 2026](https://www.nature.com/articles/s41592-026-03096-9)): its live 2D-colony time-lapses and its fixed immunofluorescence images. Some recipes also carry named examples, each prepared as its own project under `examples/<name>/`: `40x-spinning-disk-seg-track` has a laser-power series (phototoxicity at too-high laser power; its `laser-power-12p6-20p3` example needs BFS2 2.42.0 or later to read that file's three stage positions) and a biliverdin titration, `fixed-cell-immunostain` one whole stained plate with its controls, and `zeiss-20x-labelfree-epithelium` the study's 2D PLF colonies. `bfs recipes check <recipe> --example <name>` reads an example's files. The inputs are read from the Allen Institute's S3 buckets. The guide of each validated recipe has a **Run the published example** section with the commands and the results to expect, and each draft a **Run the … example data** section. See [the CLI reference](../../cli.md#shipped-recipes-training-guide-examples) for `bfs recipes draft` and `bfs recipes export`, which guide authors use to add or validate recipes.

### Moving from examples to real data

The acquisition guides below use their general starter presets, whose channels and calibration must be filled from your own data. Keep the generated example CSVs specific to the example images. For public microscopy, [Allen Cell downloads](https://www.allencell.org/data-downloading.html) and the [Cell Feature Explorer](https://cfe.allencell.org/) provide source data and access instructions. [Cell Tracking Challenge datasets](https://celltrackingchallenge.net/datasets/) provide their own access and usage terms; they are not copied into these packs. Record the dataset version and license, verify axes and channels, and follow each recipe’s real-data verification checklist.

## How to use a recipe

1. If new to BFS, complete [GUI to Headless Batch](../gui-to-batch.md) first.
2. Create a new training project and import the recipe's linked CSV **before Load Data**. Presets are processing overrides; BFS fills registered defaults. Channel indices and calibration are intentionally blank until checked on your acquisition.
3. Load a small representative subset, assign channels, verify sampling and axes, and select real models/input paths where the recipe requires them. A model-dependent recipe needs those weights; a preset is not a dataset or model bundle.
4. Follow the GUI walkthrough and inspect the stated outputs. Save the **effective project CSV** and selected file list. Use those saved files for CLI runs, rather than the unconfigured repository preset.
5. For model-training recipes, use the processing preset to prepare data and the documented `bfs train_labelfree` commands to train. Hyperparameters are CLI arguments, not processing-CSV keys.
6. Complete the recipe's verification checklist on your outputs, including a held-out scene when tuning or training. Preserve baseline results before a deliberate rerun.
7. Record BFS/model versions, inputs, effective parameters, elapsed time, reviewed overlays, error counts, and unresolved limitations. Export the board record when reporting completion.

Since 2.36.0, segmentation defaults to `seg_tile_grid=anchored`, which changes the masks. The recipe presets carry no `seg_tile_grid` row, so they get the new default; loading a CSV that has segmentation rows but no `seg_tile_grid` row logs a warning saying so. Measured results recorded in a guide before that release were segmented with Cellpose's own tiling; set `seg_tile_grid=cellpose` in the project CSV to reproduce them.

The guides are implemented workflows. Dataset-specific performance remains something to measure: successful execution, a populated table, or a high object count does not by itself establish biological accuracy. New plugin measurements have analytic regression tests; real-data validation still uses the evidence described in each recipe.

## Contributing a recipe

Follow [the workflow contribution guide](https://github.com/AllenCell/biofile-segmentation/blob/main/CONTRIBUTING-WORKFLOWS.md) in the repository. Edit Markdown and presets, validate parameter names and commands, regenerate the sibling HTML and board with `python scripts/build_workflow_html.py`, and commit source and generated files together.
