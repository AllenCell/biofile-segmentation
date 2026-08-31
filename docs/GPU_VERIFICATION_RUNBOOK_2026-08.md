# GPU verification runbook — adversarial validation of the GPU fix items

**Created:** 2026-08-07 · **Companion to:** `MASTER_FIX_REGISTER.md`, `MERGE_PLAN_2026-08.md`
**Harness:** `scripts/gpu_ab_verify.py` · **Run from:** WSL, `conda activate bfs2`

This runbook exists because the merge plan says *what* to verify but nothing about *how*,
and because every performance number quoted during this work so far has been wrong.

---

## 0. Read this before trusting any number here

Three facts about this machine, established by measurement, not assumption:

1. **Both GPUs carry memory from processes `nvidia-smi` cannot enumerate under WSL2**
   (4.5 GB on GPU 0, 7.6 GB on GPU 1 at the time of writing, with no owning PID listed).
2. **Naive GPU timing on this box is worthless.** A call that profiled at 4 ms actually
   took 3.9 s. Speedups of 1.5x, 1.90x and 1.59x were each quoted during this work and
   each was a measurement artifact, not a real effect.
3. **Therefore: exactness is provable here; absolute throughput is not.** The harness is
   built to be honest about that boundary rather than to paper over it.

The timing half of this runbook does *not* try to measure how fast the code is. It tries
to answer one narrower and actually answerable question: **is the branch materially slower
than `main`?** It does that with interleaved paired rounds and a null A/A calibration, and
it refuses to report an effect smaller than the measured noise floor.

---

## 1. What the harness does

Two variants, two subprocesses, one comparison.

```
parent ── spawns ── child(PYTHONPATH=<main worktree>)   → result A
       └─ spawns ── child(PYTHONPATH=<branch worktree>) → result B
```

**The path guard is load-bearing.** `bfs2` is installed editable, so without an explicit
check both children can silently resolve to the *same* tree and the comparison becomes a
no-op that reports a perfect match. Each child asserts `bfs2.__file__` lives under the
worktree it was asked for and aborts otherwise. Every run prints the resolved path — if
those two lines are ever the same path, **the run is void**.

### `expect` — the direction of the correct answer

A diff is not automatically a regression. Several of these items *fix a wrong answer*, so
identical output means the fix was never reached. Each probe declares which it is:

| `expect` | Meaning | PASS when |
|---|---|---|
| `same` | Refactor/optimisation; numbers must not move | outputs match within tolerance |
| `differ` | Fixes a wrong answer | outputs **differ** |
| `branch-refuses` | Branch **disables** an unsupported case that `main` answered wrongly | `main` returns a value, branch raises |
| `both-refuse` | Both sides refuse; only the *message* improved | both raise (the improvement is **not** machine-checkable) |
| `branch-only` | `main` raises or is meaningless | branch produces a result — **no probe currently uses this**; the code path exists but is unexercised |

An `expect: differ` probe that reports *identical* is the single most important failure
this harness detects — it means the test does not execute the changed branch. **This
happened on the very first run** (`n32_detect_gpus`, see §3), which is why the guard exists.

`branch-refuses` and `both-refuse` are weaker evidence than `same`/`differ`, and §6 gates
them differently. They establish that a code path now raises; they say nothing about
whether raising is the *right* product behaviour. See §6a.

---

## 2. Commands

```bash
conda activate bfs2
cd /mnt/c/dev/BFS2_main_source/BFS

python scripts/gpu_ab_verify.py --list                    # probes, items, PRs, expectations

# correctness (fast — run all of these)
python scripts/gpu_ab_verify.py --probe <name> --branch <worktree> --mode exact

# noise floor FIRST, then A/B — never the other way round
python scripts/gpu_ab_verify.py --probe <name> --mode time --null --rounds 9
python scripts/gpu_ab_verify.py --probe <name> --branch <worktree> --mode time --rounds 11
```

Useful flags: `--gpu N` (pin to the idler card), `--repeats` (calls per round),
`--atol/--rtol` (float tolerance — GPU reductions reorder, so bit-exactness is the wrong
bar for `expect: same`), `--json <path>` (machine-readable result).

---

## 3. Probe → item → PR map

**Fourteen probes**, listed in `PROBES` order (`scripts/gpu_ab_verify.py`). This table and
the results table in §6a must be read together — they cover the same fourteen probes, and
`python scripts/gpu_ab_verify.py --list` is the authority for `item`/`pr`/`expect`.

| Probe | Item | PR | Worktree | Expect | Verifies |
|---|---|---|---|---|---|
| `n32_detect_gpus` | N32 | #619 | `bfs-group-D` | differ | torch fallback reports real name + memory |
| `c23_manders` | C23 | #612 | `bfs-perf-object-scans` | same | Manders coefficients unmoved by de-looping |
| `c23_rwc` | C23 | #612 | `bfs-perf-object-scans` | same | RWC unmoved |
| `c23_costes` | C23 | #612 | `bfs-perf-object-scans` | same | Costes unmoved (**and not slower** — it was reverted once for that) |
| `n07_radial_zernikes` | N07 | #619 | `bfs-group-D` | branch-refuses | 3D Zernikes are **disabled** — `main` returned wrong numbers, branch raises `NotImplementedError` |
| `n08_radial_distribution` | N08 | #619 | `bfs-group-D` | both-refuse | 3D still refused on both sides; only the message improved (`IndexError` → `NotImplementedError`) |
| `n0304_neighbor_labels` | N03,N04 | #619 | `bfs-group-D` | same | 18 `cp.roll` → 6 preserves the label set |
| `n01_norm3d` | N01 | #619 | `bfs-group-D` | branch-refuses | branch rejects the contradictory 4D + `norm3D=False` + `percentile_values` case `main` accepted silently |
| `n15_zarr_zero_chunks` | N15 | #606 | `bfs-omezarr-converter` | differ | a zero-filled chunk is no longer published as success (real data) |
| `n10_hungarian` | N10 | #619 | `bfs-group-D` | same | hoisting `cost_np` out of the matching loop does not move assignments (real data) |
| `n16_thin_z_pyramid` | N16 | #606 | `bfs-omezarr-converter` | differ | thin-Z pyramid level no longer trimmed to zero length (real data, derived) |
| `n1719_io_counts` | N17,N19 | #606 | `bfs-omezarr-converter` | differ | reads/bytes **counted**, not timed (real data) |
| `n19_mask_prescan_io` | N19 | #606 | `bfs-omezarr-converter` | differ | mask dtype pre-scan reads counted (real data, masks) |
| `n09_track_stats` | N09 | #619 | `bfs-group-D` | same | batched `(N,3)` preserves statistics |

### `n32_detect_gpus` — worked example of the trap

First run reported **identical, VERDICT: FAIL**. That was the probe's fault, not the fix's:
N32 lives in `detect_gpus`'s *torch fallback*, and the CuPy path returns first and is
already correct — so the changed lines never executed. The probe now forces
`_HAVE_CUPY = False` before calling.

With the fallback actually reached, on this hardware:

- `main` → `"CUDA Device 0"`, **0 bytes**
- `bfs-group-D` → real device name, **51.3 GB**

`main` reads `.total_mem`; the attribute is `.total_memory`. **N32 confirmed on hardware.**

Generalise this: *before* believing any `expect: same` PASS, confirm the probe reaches the
changed code — flip the gating parameter and check the result moves.

---

## 4. Items this runbook does NOT cover

Stated explicitly so absence is not read as coverage.

| Item(s) | PR | Why not | What it needs |
|---|---|---|---|
| M01, M02 | #609 | Test-shim bugs, not production code | `pytest tests/test_features/test_features_oom_phase3.py` on a GPU box |
| UI/napari items | #610, #620 | Not GPU; needs `/verify-app` and a napari launch | a real project tree |

**N15 is now verified on real data** (§6a) — it was the largest gap. What remains uncovered
is genuinely small.

### `z_attenuation` (#608) does NOT need a large volume

The merge plan filed this under "Large-volume/OOM", conflating it with the separate,
pre-existing z-attenuation OOM issue in `CLAUDE.md`. The actual `strict=True` change is a
**list-length invariant**, not a memory path:

```python
if len(gains_t_raw) != len(lst):
    raise ValueError(...)                      # explicit guard added
for pth, g_raw, g in zip(lst, gains_t_raw, gains_t, strict=True):
```

A short gains array previously left later files on a fallback gain of 1.0 (uncorrected)
while reporting success. That is reproducible with a handful of small files — **a unit test
is the right instrument, not a >10 GB acquisition**. No large dataset is required to
validate it, and stacking a lattice volume to fake one would exercise memory behaviour
that this change does not touch.

---

## 5. Performance: what can and cannot be concluded

**Measured noise floor (2026-08-07, `c23_manders`, 9 rounds, GPU 0):**

```
median speedup (A/B) : 1.041x   [0.974 .. 3.309]
canary skew A vs B   : 0.4%
round-to-round spread: 224.4% of median
→ treat any |speedup - 1| below 112% as UNMEASURABLE
```

That is `main` against **itself**. The machine reported `main` as up to **3.3x faster than
main**. Read the consequence plainly — it is stronger than "this box can only see large
effects":

Speedup is reported as **A/B** (`main` ÷ branch), so *any* slowdown lands in `0 < speedup < 1`
and therefore has `|speedup − 1| < 100%` no matter how severe — a 2x slowdown is 50%, a 10x
slowdown is 90%, a 100x slowdown is 99%. The measured floor is **112%**. So on this box the
floor swallows **every possible regression, at every magnitude**. There is no slowdown large
enough to clear it. (Only a *speedup* can clear it, and only above about **2.12x**.)

The question "do these PRs introduce a performance regression?" therefore cannot be answered
on this machine at all — not merely for small effects.

Note also that the canary read clean (0.4%) across that same run — so the contention
detector did **not** catch whatever produced the spread. Do not treat a clean canary as
evidence that a timing result is trustworthy; it is necessary, not sufficient.

### Count I/O instead of timing it

N17 and N19 are pure I/O-reduction fixes, and this box cannot time them. But **the number
of reads and the bytes pulled are exact integers** — a deterministic proxy that measures
precisely what the fix changes. Patch `tifffile.imread`/`TiffFile` with a counter and run
the real conversion: main 16 reads / 109.1 MB, branch 8 / 54.5 MB.

Prefer this wherever a "performance" item is really an operation-count item. It converts an
unmeasurable claim into a provable one. Two traps met while building it:

- `pyramid_levels` defaults to **0**, so the first run never generated a pyramid and both
  variants read each file once — identical counts, proving nothing.
- Mask TIFFs are 0.1 MB on disk but **6.8 MB in memory** (52x256x256 uint16). Identical
  byte counts between the N17 and N19 runs are expected, not evidence of a mis-wired probe.

**Procedure.** Run `--null` first. That is `main` against *itself* through identical
machinery; whatever spread it shows is this machine's noise floor. Then run the real A/B.

**Interpretation.**

| Observation | Conclusion |
|---|---|
| canary skew > 15% | Box was contended. Timing unusable. Re-run. |
| \|speedup − 1\| < noise floor | **Unmeasurable.** Not a speedup, not a regression. |
| harness prints `POSSIBLE REGRESSION` (median speedup < 0.9, canary clean) | A *hint only*. The harness fires this on the median alone and does **not** consult the null run. Against a 112% floor no slowdown can ever clear it, so on this box this line is never corroborated — treat it as a prompt to re-measure elsewhere, not as evidence |
| speedup > 1 + noise floor, canary clean | Directionally real; still do not quote a precise multiplier |

With the floor as measured, the fourth row needs better than a 2.12x speedup to fire, and
the third row can print but can never be confirmed — every slowdown sits inside the floor.

**What this cannot do.** It cannot establish that C23, N04, N09, N10, N17 or N19 actually
made anything faster in production. Those items exist *only* to be faster. This runbook can
confirm they **did not change results**; it can confirm nothing at all about their speed in
either direction — neither that they helped, nor that they did not regress (the floor above
hides regressions of every size). N17/N19 are the exception, and only because they were
converted to exact read/byte counts rather than timed. Any speed claim needs a machine with
exclusive GPU access — native Linux, or this box with the unenumerable processes stopped.

Treat every performance figure in the register as **unproven** until measured somewhere else.

---

## 6. How this feeds merge order

The merge plan orders PRs by *conflict risk*. This runbook supplies the *correctness*
evidence that plan assumes. Gate accordingly:

| Result | Merge implication |
|---|---|
| all `expect: same` / `expect: differ` verdicts PASS for a PR's items | GPU-correctness gate satisfied for those items; merge on the plan's ordering |
| any `expect: differ` reports identical | **Blocker** — the fix is unreached or ineffective |
| any `expect: same` reports a diff | **Blocker** — published numbers move; needs a decision, not a merge |
| `expect: branch-refuses` / `both-refuse` PASSes (N07, N08, N01) | **Not a correctness pass.** It shows a code path now raises. Whether raising is acceptable is a *product* decision — see below |
| perf regression | **Cannot be gated on this box.** §5 shows the noise floor hides slowdowns of every size. Not a clean bill of health for C23, N04, N09, N10 — an absence of measurement |
| item is in §4 | **Not verified.** Do not count it as evidence either way |

**Refusal probes do not satisfy a correctness gate.** N07 and N08 do not compute 3D radial
measures; they **disable** them (§6a). Disabling a measurement is not fixing it. Counting
those two PASSes toward "#619's correctness gate is satisfied" would record a capability
that does not exist. They belong under *behaviour verification*: the refusal is reached, is
explicit, and replaces a silently-wrong or cryptic outcome. Whether losing the measurement
is acceptable needs product acceptance, and the downstream handling in
`bfs2/features/cp_measure_wrapper.py` needs to be stated wherever this is signed off:
`NotImplementedError` is caught, logged at **INFO** as "skipped (unsupported input)", and
the run continues — so on 3D data the radial-distribution and radial-Zernike **columns are
simply absent** from the feature table and the run still reports success.

N01 is the same class of evidence (`branch-refuses`) but a narrower question: it rejects a
combination that is self-contradictory rather than one that was being used, and §6a records
that the guard is unreachable unless `percentile_values` is supplied.

The runbook does **not** change the plan's ordering constraints, which are about textual
and semantic collision, not numerics. In particular **#618 still merges before #605**,
independent of every result here.

---

## 6a. Results — 2026-08-07 (RTX PRO 5000 Blackwell, GPU 0, all worktrees in-sync)

All **fourteen** probes report **PASS** — the same fourteen listed in §3. Every run confirmed
both variants resolved `bfs2` from distinct worktrees, and all worktrees matched their pushed
branches. Read the three `branch-refuses`/`both-refuse` rows with §6: a PASS there means the
refusal was reached, not that a measurement was corrected.

| Probe | Item | PR | Verdict | Evidence |
|---|---|---|---|---|
| `n32_detect_gpus` | N32 | #619 | **PASS** | main: `"CUDA Device 0"`, **0 bytes** → branch: real name, **51.3 GB** |
| `c23_manders` | C23 | #612 | **PASS** | 140 objects, `max\|delta\| = 0` |
| `c23_rwc` | C23 | #612 | **PASS** | identical |
| `c23_costes` | C23 | #612 | **PASS** | 140 objects × 2 outputs, `max\|delta\| = 0` |
| `n0304_neighbor_labels` | N03,N04 | #619 | **PASS** | 47 labels, identical set |
| `n09_track_stats` | N09 | #619 | **PASS** | 219 tracks × 6 fields = **1314 values**, identical |
| `n07_radial_zernikes` | N07 | #619 | **PASS (behaviour, not correctness)** | main returns wrong numbers; branch raises `NotImplementedError` — the 3D measure is **disabled**, not computed |
| `n08_radial_distribution` | N08 | #619 | **PASS (behaviour, not correctness)** | 3D refused on **both** sides; only the message changed (cryptic `IndexError` → legible `NotImplementedError`). Still disabled |
| `n01_norm3d` | N01 | #619 | **PASS (behaviour, not correctness)** | main silently accepts; branch raises `ValueError` on the contradictory 4D combination |
| `n15_zarr_zero_chunks` | N15 | #606 | **PASS** | **real data**: main `success=1 failed=0` with a zero-filled timepoint published; branch `success=0 failed=1` |
| `n10_hungarian` | N10 | #619 | **PASS** | **real data**: 61236 cost values + 243+243 matched ids, identical |
| `n16_thin_z_pyramid` | N16 | #606 | **PASS** | **real data (derived)**: main returns Z=0 (sum 0); branch returns Z=1 (sum 89511) |
| `n1719_io_counts` | N17,N19 | #606 | **PASS** | **real data**: 16 → **8** reads, 109.1 → **54.5 MB** (exactly 2x) |
| `n19_mask_prescan_io` | N19 | #606 | **PASS** | **real data (masks)**: 16 → **8** reads, 109.1 → **54.5 MB** |

**Coverage, stated precisely:**

- **#612 (C23)** — correctness gate satisfied. Three `expect: same` probes, non-empty
  comparisons, `max|delta| = 0`.
- **#619** — correctness gate satisfied for **N32, N03/N04, N09, N10**. **Not** satisfied for
  **N07, N08, N01**: those are refusal probes (§6), evidence of behaviour, not of a corrected
  measurement.
- **#606 (N15, N16, N17, N19)** — covered here on real data, all four PASS. An earlier version
  of this runbook said "nothing here speaks to #606"; that was written before the real-data
  probes existed and is wrong. #606 items are **not** in §4.

### Which remedy was taken — three items offered two options each

Each of these register rows offered **two** acceptable fix directions. All three
implementations chose the second. The register was not wrong; it simply did not record
which branch of the choice was taken, and the headline summaries read like the first.

- **N07** — register: *"branch on `ndim` … **or** raise `NotImplementedError` for 3D."*
  Implemented as the **refusal**. `cp_measure` has no 3D Zernike definition, so the branch
  raises rather than inventing one. **The 3D radial Zernikes are disabled, not corrected.**
  A pipeline that consumed them on 3D data no longer receives them at all: the wrapper
  catches `NotImplementedError`, logs `Radial Zernikes skipped (unsupported input)` at
  **INFO**, and the run finishes reporting success with those columns missing. Replacing
  silent garbage with a silent gap is defensible, but it is a **capability removal** and
  needs product acceptance before it is counted as a fix.
- **N08** — register: *"add a 3D path **or** raise `NotImplementedError`."* Implemented as
  the refusal. Note the narrower scope: 3D radial distribution **never worked** — `main`
  raised `IndexError` and the wrapper swallowed it to a warning. The change is the
  *message*, from cryptic to legible, plus INFO-level "skipped" instead of WARNING-level
  "failed". No measurement was gained. It too stays disabled.

  Both are queued for a real 3D implementation on `fix/radial-3d-measures` (register lane
  13), attempted separately from #619. That lane is **not started** as of this writing, and
  its own register row records that `cp_measure` has no 3D reference to match against — so
  it may well come back **not feasible**. Do not treat the existence of that branch as a
  plan of record that the measures will return.
- **N01** — register: *"honour `norm3D=False` … **or** reject the combination."*
  Implemented as the rejection. Established while probing: `norm3D` is *genuinely inert*
  on 3D input — cellpose 4.2.1.1's `normalize_img` treats a 3D array as YXC and normalizes
  it as one block regardless — so there was nothing to honour on 3D. The guard fires only
  on the contradictory case (4D + `norm3D=False` + pre-computed `percentile_values`) and
  is **unreachable unless `percentile_values` is supplied**.

### Three probes were wrong before they were right

Recorded because the pattern is the recurring failure of this whole effort:

1. `n32` first reported *identical* — the CuPy path returns before the torch fallback that
   holds the bug, so the changed lines never ran. Fixed by forcing `_HAVE_CUPY = False`.
2. `n09` first reported *PASS* while comparing a **(219, 0)** matrix — zero columns. The
   real return is `{'per_frame': list, 'track_summary': dict}`, so the scalar extractor
   found nothing and the comparison was vacuous. A false PASS.
3. `n01` failed twice against a probe that never triggered the guard.

Only (1) and (3) announced themselves, because both carry a *directional* expectation
(`differ` for `n32`, `branch-refuses` for `n01`) that a no-op cannot satisfy. (2) was a
silent false PASS that looked exactly like a real one. **The lesson: an `expect: same` PASS
means nothing until you confirm the comparison had non-empty content** — check the reported
element counts in every row, not the verdict line.

---

## 6b. Post-merge: `expect: differ` probes invert

**Once a PR merges, its `expect: differ` probes necessarily report `identical`
and therefore FAIL.** Both sides now carry the fix, so there is nothing left to
differ. Re-running the suite on 2026-08-08, after all 16 PRs merged, `N32` failed
for exactly this reason — verified by reading `bfs2/utils/gpu_scheduler.py` on
`main`, which now contains the corrected `.total_memory` at line 137.

A post-merge FAIL on a `differ` probe is therefore **confirmation the fix landed**,
not a regression. The `same` probes (`N03`/`N04`, `N09`, `C23`) keep their meaning
after merge and continued to pass.

To re-verify a merged fix, compare against a worktree checked out at a commit that predates
it, not against current `main` — the harness takes a worktree (`--branch <dir>`), so this
means creating one at the older commit; there is no flag for a bare commit-ish. Do not "fix"
a post-merge FAIL by flipping its `expect` — that discards the record of what the fix changed.

---

## 7. Recording results

Append verdicts to `MASTER_FIX_REGISTER.md`. Note the register's status column currently
conflates "this bug is real" with "this bug is fixed" — both read `CONFIRMED`. When
recording GPU verdicts, use a distinct marker (`VERIFIED-GPU <date>`) so the two cannot be
confused later.
