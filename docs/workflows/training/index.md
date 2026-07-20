# Training recipes

<!-- bfs:md-only-banner-start -->
> 🌐 **Try the interactive board.** This page ships as both Markdown (here) and an interactive HTML page with a drag-and-drop progress board — view it rendered: [training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html).
<!-- bfs:md-only-banner-end -->

Eight BFS2 recipes: seven pinned to one acquisition setup and one analysis goal, plus a cross-cutting tuning recipe. An interactive [progress board](board.html) lives alongside this page — drag a recipe between columns as you complete training; the board persists in `localStorage` and exports a markdown record on demand.

If you're new to BFS2, follow [GUI to Headless Batch](../gui-to-batch.md) first — it covers the GUI fundamentals every recipe builds on.

## Recipes at a glance

| Recipe | Modality | Runtime |
|---|---|---|
| [40x 3D spinning-disk confocal — segmentation and tracking](40x-spinning-disk-seg-track.md) | confocal · 3D + time | medium |
| [Cell mitotic classification](mitotic-classification.md) | classify · 3D + time | long |
| [Zeiss 20x label-free — segmentation, count, epithelium thickness](zeiss-20x-labelfree-epithelium.md) | label-free · plugin | medium |
| [Lattice light sheet — segmentation and tracking](lls-seg-track.md) | LLS · 3D + time | long |
| [3D fixed-cell immunostain analysis](fixed-cell-immunostain.md) | fixed · multi-channel | short |
| [3D segmentation and cell sorting plugin](seg-cell-sorting-plugin.md) | plugin · sorting | medium |
| [3D spheroid thickness pipeline with VAST export](3d-spheroid-thickness-pipeline.md) | spheroid · plugin | medium |
| [Pipeline tuning — grid-search any parameter](tune-grid-search.md) | tuning · any stage | medium |

Each recipe ships with a starter `processing_parameters.csv` under `configs/` so you can bootstrap a run without re-tuning every parameter.

## How to use a recipe

1. Pick the recipe matching your acquisition modality.
2. Open the bundled CSV in the GUI sidebar (Import Parameters CSV).
3. Run on a small ROI to verify outputs.
4. Copy the CSV into your project's `configs/` folder, edit any fields specific to your dataset.
5. Run the full dataset via `bfs batch <your-csv> <file_list.csv> --output-dir <project>`.
6. Tick off the verification checklist in the recipe page.
7. On the HTML training board, drag the recipe card to the next column to record progress.

## Contributing a new recipe

If your imaging setup isn't covered, see `CONTRIBUTING-WORKFLOWS.md` at the repo root for how to propose a new recipe — it's a small MD file plus a starter CSV.
