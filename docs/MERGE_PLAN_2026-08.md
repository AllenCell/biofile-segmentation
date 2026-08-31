# Merge Safety Assessment and Plan

**Date:** 2026-08-07 · **PRs assessed:** 14 · **Method:** adversarial multi-agent
audit (per-PR + full 91-pair merge matrix), plus direct verification of the
highest-severity claims.

**Nothing was merged.** This is an assessment and a plan.

---

## 1. Headline

**Only one PR (#609) is unconditionally safe to merge today.** Six are blocked on
their own merits, and **8 of 14 have no genuine CodeRabbit review** — their check
reads "pass / Review completed" while the bot was rate-limited.

| Verdict | Count | PRs |
|---|---|---|
| Safe to merge | 1 | #609 |
| Safe with caveat | 3 | #602, #604, #607 |
| Needs human verification | 3 | #617, #618, #619 |
| Do not merge yet | 7 | #605, #606, #608, #610, #612, #616, #620 |

---

## 2. The finding that matters most: #605 × #618

**Two PRs independently fix the same vulnerability with mutually incompatible
remedies, and the resolution that yields green CI is the insecure one.**

Both change `bfs service`'s default bind from `0.0.0.0` to `127.0.0.1`:

- **#605** — hard enforcement: a non-loopback bind without `BFS_API_KEY` exits 1,
  plus real auth in `service/app.py`.
- **#618** — warning only, with a docstring asserting *"The service has no
  authentication, authorization or rate limiting"* — which #605 makes **false**.

Each is green alone. The audit built both resolutions:

```
preserve both        -> 3 failed, 60 passed
drop #605's CLI gate -> 63 passed          <- the tempting, green, INSECURE one
```

`#605`'s tests call `require_api_key_for_host()` as a bare function; **nothing
exercises it through `BFS2CLI().service()`**. So deleting the enforcement breaks
no test. This is verbatim the project's recurring failure: *a test that passes
while never executing the branch it claims to cover.*

**Rule: merge #618 BEFORE #605.** Then #605's rebase turns three of #618's tests
red and forces the warning-vs-enforce decision into the open. The reverse order
resolves silently and greenly by deleting the auth gate.

---

## 3. Blockers by category

### CI is red or absent
- **#616** — red on Linux **and** Windows. CI has no torch, so no cellpose;
  `normalize_then_filter` swallows the ImportError and returns the input
  unchanged, so a percentile-difference assertion fails.
- **#610** — red on Windows. `run_export` compares `st_mtime_ns >= started_ns`,
  but Windows mtimes come from the ~15.6 ms system tick while `time.time_ns()` is
  high precision, so a file written milliseconds later carries a *lower* mtime.
- **#606, #607** — **no CI at all**; their only check is CodeRabbit.
- **#608** — fails `codecov/patch`.

### Code defects found by audit
- **#605** — the pipeline repair does not work: `masks_dir` points at
  `output_dir/"masks"` while segmentation writes to `output_dir`, and
  `FeatureRequest` gets no `raw_dir`, silently defaulting to the service CWD. It
  also turns a loud TypeError into `status="completed", error=null` with
  `result.success=false`.
- **#620** — the N27 fix reintroduces the mis-registration it claims to remove
  for the common case (primary stack uses `align_timepoints=False`).
- **#612** — rewrites Manders/RWC (published coefficients) and **no test in the
  repo drives those functions numerically**; CI green is worthless here.
- **#604** — the "genuine function allowlist" claim is false: a double-quoted
  identifier (`"read_csv"(...)`) is not seen as a call, and DuckDB honours quoted
  function names. Not currently exploitable (the keyword half still blocks
  SELECT/FROM), but the stated invariant does not hold.
- **#606** — three unresolved **Major** CodeRabbit inline threads.

### Process
8 PRs have no genuine CodeRabbit review: **#602, #605, #606, #607, #617, #618,
`#619`, `#620`**. Confirm by reading the **live body** of the earliest
`coderabbitai[bot]` issue comment for "Review limit reached" — that comment is
edited in place, so a stale sighting proves nothing.

---

## 4. Testing strategy

The recurring failure in this work is **green CI on unverified behaviour**. Match
the method to the risk:

| Risk class | PRs | What CI proves | What you must run |
|---|---|---|---|
| Published numbers change | #612, #619 | nothing | old-vs-new numerical equality on a real dataset, quiet GPU |
| GPU/CPU divergence | #619 (N03), #609 | little | same volume through both paths, compare masks |
| UI/napari | #610, #620 | nothing | `/verify-app` + napari on a real `preprocessed/` tree |
| Silent success → hard failure | #608 (3 `strict=True`), #617 (`SystemExit`), #602 (exit codes) | partial | one full `bfs batch` on real data |
| ~~Large-volume/OOM~~ **misfiled** | #608 (`z_attenuation`) | **all of it** | nothing further — see below |
| Pure logic/config | #604, #616, #618, #617 | most of it | CI is sufficient |

**GPU/real-data verification is now done** — see `GPU_VERIFICATION_RUNBOOK_2026-08.md`.
Every correctness item that can be verified on this machine has been, against
`F:\Test_AdversarialVerify_GPU`: `#606` (N15, N16, N17, N19), `#609` (M01/M02, on GPU),
`#612` (C23), `#619` (N03, N04, N09, N10, N32). The "you must run" column above is
satisfied for those rows.

**Three of `#619`'s items are REFUSALS, not corrected behaviour — counted separately.**
N01, N07 and N08 make the code raise on input it previously mishandled. The probes
confirm the refusal is safe and legible; they do NOT show a 3D radial measurement
being computed correctly, because it is not computed at all. Disabling a
measurement is not fixing it, so these must not be read as verified correctness:

| Item | What the probe actually shows |
|---|---|
| N01 | `norm3D=False` + `percentile_values` on a 4D volume now raises instead of being silently ignored |
| N07 | 3D radial Zernikes refuse rather than returning axis-swapped numbers |
| N08 | 3D radial distribution refuses rather than raising a swallowed `IndexError` |

N08's refusal is superseded by `#626`, which implements 3D radial distribution for
real. N07 remains a refusal: Zernikes are a basis on the unit disk and the 3D
analogue is a different feature family with no reference to validate against.

**`z_attenuation` was misfiled as an OOM item.** The `strict=True` site is a *list-length
invariant*, not a memory path: a short cached gains array left trailing files on a fallback
gain of 1.0 — uncorrected — while the run reported success. That is reproducible with four
8x8 TIFFs. It is now covered by a unit test verified in both directions, so **no large
acquisition is required and the hold is released**. The separate, genuine z-attenuation OOM
issue on >10 GB volumes is a pre-existing item in `CLAUDE.md` and is not what #608 touches.

**N17/N19 needed no timing.** Both are I/O-reduction fixes, and read counts are exact
integers even where wall-clock is not: main 16 reads / 109.1 MB → branch 8 / 54.5 MB.
Prefer counting operations wherever a "performance" item is really an operation-count item.

**Three rules earned the hard way this session:**

1. **Vary every parameter the new logic keys on.** Four real bugs hid behind
   tests that never executed the changed branch (`factor=2`, `use_gpu=False`,
   asserting column names instead of label values, `--select` forcing a lint rule
   on).
2. **Never verify a lint/type gate with a command-line override.**
   `ruff check --select X` passes against a config where X is disabled.
3. **GPU wall-clock is not measurable on this box.** Both cards carry memory from
   processes `nvidia-smi` cannot enumerate under WSL2; a body profiling at 4 ms
   measures 3.9 s. Verify exactness; never claim a speedup.

---

## 5. Merge order

Clear each PR's own blockers first. Then:

| # | PR | Why here |
|---|---|---|
| 1 | **#609** | Zero collisions, genuine review, green. Repairs the fake-CuPy shim that makes GPU-machine runs fail — land first so the GPU signal for #612/#616/#619 is trustworthy at all |
| 2 | **#604** | Genuine review, green; collides only with #608 |
| 3 | **#602** | Prerequisite for #618; tiny, unshared file |
| 4 | **#618** | After #602 (its own note), **before #605** so the security conflict fails loudly |
| 5 | **#605** | Its rebase reds three of #618's bind tests — that is the forcing function. Resolve toward enforcement, delete #618's now-false docstring, collapse the duplicate loopback predicates |
| 6 | **#616** | Before #608, so #608 can drop `bfs2.segmentation.steps` from the `call-arg` grandfather |
| 7 | **#608** *(split)* | Config + the 92 mechanical `strict=False`, **plus `z_attenuation`** — its `strict=True` site is now unit-tested in both directions (raises on unfixed code, passes fixed), and #608 also fixes M03 in the same file. **Hold the remaining two `strict=True` sites** (`omezarr_converter`, `report_generator`) for real-data verification |
| 8 | **#619** | Resolve `iou_matching.py`: keep #619's `cost_np` hoist **and** #608's three `strict=False` |
| 9 | **#620** | Must give `dask_loaders.py:234` an explicit, deliberate `strict=` |
| 10 | **#617**, then **#610, #612, #606, #607** | Once their own blockers clear |

### Notes

- **#608 is the hub**, colliding with 7 of 13 others — but only 2 of 91 pairs
  conflict textually (#605×#618 on `cli.py`, #608×#619 on `iou_matching.py`).
  The dangerous interactions are all in the **auto-merging** set.
- **#608's config and its source sweep cannot be reverted independently** — the
  config is only clean because of #608's own fixes to `classifier_trainer.py`,
  `black_reference.py`, `segmentation/orchestrator.py` and `pages/visualize.py`.
- **Land #608 early, not late.** Early, its `B905` gate catches #620's bare `zip`
  as a deliberate CI failure. Late, that `zip` is already on main and #608's own
  rebase papers over it with `strict=False`.
- **One inconsistent window**, between positions 4 and 5: `bfs service` warns but
  does not enforce while `service/app.py` is unauthenticated. Unavoidable while
  the two PRs exist separately, and strictly safer than the reverse, whose failure
  is silent. To remove it, reconcile #605 and #618's `service` command into one PR
  before merging either.
