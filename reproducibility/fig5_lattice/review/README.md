# Figure 5 lattice manual review (track-ID keyed)

> **Paths.** `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026` is the paper's VAST archive (on Windows `\\allen\aics\bfs\BFS_paper_2026`). Recorded outputs cited under `reproduction_guide_records/BFS_PR841_4074fbfcf/` are the records moved out of this repository; a path that still begins with a drive letter is a workstation folder that was not archived.

These are the completed human reviews behind the v33 Figure 5. Every row names a case by a track
ID of the run that was reviewed:

| Tracker | Reviewed run (`tracking_data.json` sha256, also in `review_run.json`) |
|---|---|
| BFS | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/exp/pr777_lattice/stitched_with_metadata_S0` (`e89811f9…0aa67`, code 96dde40f8; 372 tracks) |
| HOCT | `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released/CTC_Tracking_Data/BFS_tracking_figure/lattice_hoct/beadfilt/hoct/stitched_with_metadata_S0` (`6a761e3c…74a`; hoct 0.2.0, then the bead filter; 516 tracks) |

Case ids: `T<daughter birth>:parent<P>:children<A>,<B>` (division candidate; its `timepoint`
column is the mother frame, birth − 1), `T<t>:unlinked<X>` (a later track start with no parent),
`T<t>:terminal<X>` (a track ending). **For any other tracking output, run `../map_review.py`
first.** `compute_fig5_numbers.py` refuses a review whose `review_run.json` hash differs from the
run being scored.

| File | sha256 | Origin (bfs-paper-figures) | What it encodes |
|---|---|---|---|
| `bfs/annotations.csv` | `73bcfdfb…253b` | `reviews/lattice-annotations-2026-10-06/user_annotations/ANNOTATE_BFS_DIVISIONS_AND_PARENTLESS.csv` (= bundle `completed_bfs_review/annotations.csv`) | 76 BFS cases with author verdicts: 58 division candidates (57 good, 1 bad: T278 parent347 segmentation fragment) and 18 later parentless starts (11 bead, 5 apoptotic_debris, 2 segmentation_fragment). A good division with a blank class means real_division (abbreviated protocol). |
| `bfs/template.csv` | `0b6974b0…8fc3` | `reviews/…/ANNOTATE_BFS_DIVISIONS_AND_PARENTLESS.csv` | The same 76 cases before review. The identity fields must match the annotations. |
| `bfs/coverage_audit.csv` | `614ed693…1052` | `reviews/…/coverage_audit.csv` | Every BFS and HOCT binary division and later parentless start, each with a disposition. The 47 BFS divisions labelled `already_scored_curated_event` and the 1 labelled `already_annotated_reference_event` were confirmed by earlier scored truth instead of the queue. |
| `bfs/reviewed_noncell_exclusions.csv` | `7bb2dd88…fa53` | bundle `completed_bfs_review/reviewed_noncell_exclusions.csv` (derived) | The 16 whole-track noncell exclusions (372 − 5 fiducials − 16 = 351). It is reproduced by `compute_fig5_numbers.py`, for reference only. |
| `hoct/annotations.csv` | `a6052b21…722f` | `reviews/…/user_annotations/ANNOTATE_HOCT_UNREVIEWED_AFTER_BFS.csv` | 96 HOCT cases: 1 good division, 47 rejected divisions and 48 rejected parentless starts. |
| `hoct/template.csv` | `41dc0dcb…0545` | `reviews/…/ANNOTATE_HOCT_UNREVIEWED_AFTER_BFS.csv` | The template for those 96 cases. |
| `hoct/prior_hoct_annotations.csv` | `5fdd6142…af8ea` | `reviews/…/user_annotations/ANNOTATE_HOCT_DIVISIONS_AND_PARENTLESS.csv` | The earlier HOCT sheet. Only 8 parentless rows carry verdicts. |
| `hoct/prior_hoct_template.csv` | `6475c479…e2f7` | `reviews/…/ANNOTATE_HOCT_DIVISIONS_AND_PARENTLESS.csv` | The template for that sheet. |
| `hoct/deduplication.csv` | `3df801e8…3744` | `reviews/…/hoct-deduplicated-review/case_dispositions.csv` | 150 HOCT cases. 46 of them reuse a BFS biological label for the same object, a reciprocal unambiguous transfer: 4 of these remove noncell tracks. These transfers never certify HOCT links. |
| `hoct/deduplication_receipt.json` | `14c6ccf3…c34bf` | `…/hoct-deduplicated-review/receipt.json` | Provenance of the deduplication. |
| `remaining/annotations.csv` | `e6bd20d1…5ee8` | `reviews/lattice-remaining-review-2026-10-09/user_annotations/ANNOTATE_HOCT_LINKS_AND_APOPTOSIS.csv` | 28 HOCT link verdicts (all rejected) and 6 BFS terminal tracks: 2 apoptosis (BFS218 and BFS219), plus the BFS69 bead split, the BFS128 mitotic fragment and the BFS440/469 merges. |
| `remaining/template.csv` | `14eb8ae6…ded` | `reviews/lattice-remaining-review-2026-10-09/ANNOTATE_HOCT_LINKS_AND_APOPTOSIS.csv` | The template for those 34 cases. |
| `review_run.json` | — | written here | Binds each tracker's rows to its reviewed run by sha256. |

The hashes equal the bundle's `completed_*_review/receipt.json` entries. The `user_annotations`
sources are not committed in bfs-paper-figures; they were compared byte for byte against the working tree.

## Interpretation rules (from the figure build)

- **Divisions.** A good division confirms the displayed mother, daughters and timing. Supplied
  corrected ids that conflict are kept but not applied (`figure_review_field_warnings.csv`).
- **Noncells.** A noncell exclusion removes the whole track. It applies only to a later start with
  class `bead`/`apoptotic_debris`, no descendants, and (HOCT) no "merged" in the notes. Fragments,
  false splits and identity breaks are never repaired, so they stay counted.
- **Terminal tracks.** A terminal `good` with class `apoptosis` or `apoptotic_debris`, and notes
  that say apoptosis, counts as one dying cell. It is not a track exclusion.
