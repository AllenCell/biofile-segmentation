# I/O and metadata lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## A folder of TIFFs whose filenames no preset matches becomes ONE timepoint, silently (CRITICAL)
`scan_tiff_folder` keeps files that the regex does not match when `kind == "single_scene"` (t/c/z all
`None`), and `_summarize_scene` then reports `n_timepoints = len(t_vals) or 1`. A 200-file externally
stitched lattice export (`stitched_TP100_stitched.ome.tif`) matched **none** of the four shipped
presets, so BFS read it as a single frame — no error, no warning, and segmentation/tracking/exports
all inherited it. The project CSV looked fine; `tiff_filename_regex` held the `named_groups_STC`
preset, which is what a fresh project gets.
- **`TiffFolderLayout.regex` now defaults to `AUTO_REGEX` ("auto")**, resolved by
  `infer_timepoint_regex(names)` against the filenames actually present, falling back to the old
  preset when it declines. `_reject_collapsed_timelapse` raises when >1 file resolves no T/C/Z and the
  files carry no time axis, and the message includes the inferred pattern.
- **Inference must refuse a digit run the filename labels as another axis.** The first version read
  `T001_C0_Z00.tif` … (only the Z run varies) as a 3-timepoint series — it turned one z-stack into a
  timelapse and broke a passing test. `_NON_TIME_HINTS` guards this; a *positive* `t`/`tp`/`time` hint
  only disambiguates when several runs vary.
- **Verify against the real folder, not a fixture.** `tiff_folder_to_image_metadata` on the network
  path is a filename listing plus one header read (~7 s for 200 files); the collapse is invisible in
  any test that writes files matching the default preset.

## A "sensible default" for a measured quantity is indistinguishable from a measurement
`interval_min_from_metadata` returned `1.0` when a file carried no interval. That is a legal value —
a genuine one-minute acquisition — so nothing downstream could tell a measured cadence from a
fabricated one, and every rate, velocity and "Time (min)" axis inherited it. It returns `None` now and
the widget renders empty. The old test file asserted the 1.0 fallback in four tests: **a test that
pins a silent default is pinning the defect**, and rewriting it is part of the fix.

## CZI metadata — two parser bugs that only a real file exposes
Both fed `omero.channels[]` provenance and were found by running `parse_czi_xml_metadata` on an actual
lattice file, not by reading the code.
- **`Information/Image/Channel/ExposureTime` is NANOseconds.** The `/1000` (commented "microseconds")
  turned 10000000 into 10 s. ZEN's UI shows 10 ms, the `CameraFrameSetup` blocks in the same file
  record 12.43 / 19.555 on a 1–600000 ms range, and 951 planes x 2 channels at 10 s is 5.3 hours
  against a *measured* 309 s cadence. Divide by 1e6.
- **`_parse_objective` took the first `<Objective>`.** A lattice file declares the illumination
  objective (13.3x NA 0.44) before the detection objective (44.83x NA 1.0), plus an empty
  `<Objective Id="Objective:2" />` placeholder. `select_detection_objective` follows
  `Information/Image/ObjectiveSettings/ObjectiveRef` — **scoped narrowly on purpose**, because each
  channel also carries `SPIMIlluminationSettings/IlluminationObjectiveSettings/ObjectiveRef` naming
  the illumination optics, which a `.//ObjectiveRef` search finds first.

## Timing lives in the RAW per-timepoint CZIs, not the concatenated one
A concatenated lattice CZI can carry no usable timing at all: `TimeSeriesSetup IsActivated="false"`,
`Interval/TimeSpan = 0` (ZEN "as fast as possible"), a `CZTIMS` attachment holding **one** stamp, and
no `METADATA/Tags/AcquisitionTime` in any subblock — `bfs profile-timing` reports nothing for it. The
raw `volumestack_position01_TP<t><tile>_*.czi` files each carry
`Information/Image/AcquisitionDateAndTime`; 200 header reads (via `czi_timing.read_file_metadata_xml`,
no subblock directory) reconstruct the real cadence in 0.5 s. On the 2026-06-26 dataset the run was
configured for 300 s and held **309.487 s ± 7.13 s** across all 199 intervals — the nominal value
would have been 3.2% wrong everywhere. Never take the configured interval when the measured one exists.

## Patching a huge OME-TIFF: `TiffTag.overwrite` appends, it does not rewrite
`tifffile.TiffTag.overwrite(value)` writes a longer packed value at the end of the file and repoints
the tag, so replacing the OME-XML of a 3.8 GB timepoint costs **~3.6 KB** and leaves pixel data
byte-identical (verified page-by-page against the source). `scripts/embed_czi_metadata_in_tiffs.py`
does this for a whole folder; it is dry-run by default and `--out-dir` patches a copy.
- **A TIFF ASCII tag is 7-bit.** Emit the XML with `.encode("ascii", "xmlcharrefreplace")` so
  `PhysicalSizeXUnit="µm"` becomes `&#181;m` and still parses back to µm.
- **Never overwrite an existing backup file.** A second `--apply` over an already-patched folder would
  replace the original stitcher XML with the script's own output and destroy the only copy.
- Externally stitched lattice TIFFs are **already zstd** (`compression=50000`, ~2.0x). Re-encoding at
  level 6–12 buys 8–10%; measure before offering "add compression".

## Supported-format lists — curate them, and mind the multi-suffix trap
**File**: `bfs2/io/formats.py` is the single source of truth for input extensions. Don't reintroduce per-module extension tuples.
- **Never derive the scanner allowlist from `bioio.plugins.get_plugins()`.** `bioio-bioformats` declares **162** extensions including `.csv`, `.txt`, `.xml`, `.cfg`, `.dat`, `.png`, `.avi`. A dynamic list makes a `bfs2[bioformats]` install treat BFS2's own `processing_parameters.csv`, `manifest.json` and `.parquet` feature tables as image inputs. `NEVER_IMAGE_EXTENSIONS` encodes this and is checked *before* the allowlist; a test asserts the two sets stay disjoint. `get_plugins()` is for `bfs formats` output only.
- **`.ome.tif` ends with `.tif` — set-difference is the wrong tool.** Deriving "non-TIFF raw formats" as `SUPPORTED_EXTENSIONS - {".tif", ".tiff"}` leaves `.ome.tif`/`.ome.tiff` in the result, because neither string is literally in that set. `_directory_is_tiff_folder` tests that list first, so a folder of OME-TIFFs silently stopped being a TIFF folder. Exclude the family with `not ext.endswith((".tif", ".tiff"))`, and order any endswith-matched tuple longest-suffix-first. Caught only by diffing behaviour against the parent commit — unit tests covered `.tif` and `.nd2`, not `.ome.tif`.
- **A new reader plugin touches five places**, not one: `pyproject.toml`, the *hardcoded* plugin-name lines in `scripts/sync_deps.py`'s conda templates (a pyproject-only edit never reaches the YAMLs), the hand-curated `install/requirements/requirements-ci.txt`, `PLUGIN_EXTENSIONS`, and the docs. `sync_deps.py --check --skip-locks` catches only the second.
- **Check the licence of a reader's TRANSITIVE deps, not just its own.** A plugin's own metadata is not the answer. `bioio-lif` is MIT but requires **`readlif`, which is GPLv3** — shipping it by default put GPL code in a BSD-3 install, and the PyPI page for `bioio-lif` says nothing about it. Caught in review on PR #657, not by any test. Walk the whole chain: `curl -s https://pypi.org/pypi/<dep>/json | jq -r '.info.license'` for each entry in `requires_dist`. Copyleft anywhere in the chain ⇒ opt-in extra, excluded from `all`, both the plugin **and** the offending transitive dep added to `GPL_FORBIDDEN_IN_INSTALLERS`, kept out of every generated env. Current opt-in-for-licensing extras: `czi` (aicspylibczi), `lif` (readlif), `bioformats` (bffile + Bio-Formats jars). `bioio-dv` is clean all the way down (mrc, resource-backed-dask-array are BSD-3) and ships by default.
- **A stale `numpy<2` cap is not necessarily a real incompatibility.** `bioio-sldy` 1.4.1 caps `numpy<2`, but its whole numpy surface is `np.ndarray/dtype/uint16/array/load` and upstream already fixed it on main (PR #47, unreleased). Pin the git SHA in an opt-in extra rather than adding a blanket `numpy` entry to `[tool.uv] override-dependencies` — a global override silences *every* package's numpy constraint across the torch/cupy stack. Verify by installing and importing, not by reading the spec.
- **A registry-derived glob list multiplies discovery cost.** `omezarr_converter` globs once per pattern, and once per pattern *per subdirectory* for position discovery. Expanding its default from 4 patterns to every registered extension made that ~9x on network mounts. Scope discovery defaults to what a **default install can actually read** (`_DEFAULT_INSTALL_EXTENSIONS`), not to every extension the registry knows.
- **Tests that build paths must not assume `/`.** `iter_supported_files` uses `os.path.join`, so `p.rsplit("/", 1)[-1]` returns the whole path on Windows and the assertion fails there while passing on Linux. Use `Path(p).name`. Test (Linux) green + Test (Windows) red on a path-handling change is this bug until proven otherwise.
- Unresolvable against current pins, don't retry: `bioio-sldy` released (numpy<2), `bioio-ome-tiled-tiff` (`tifffile<2022.4.22` vs our `>=2026.2`).

## Per-plane acquisition times: nominal interval is NOT what the run did
The interval in file metadata (ND2 `TimeLoop.dPeriod`, CZI `Interval/Increment`) is what the acquisition was *configured* with. When a stack takes longer than the period, the software starts the next timepoint late and keeps advertising the configured value — so `time_interval_ms` overstates temporal resolution on any run that fell behind. Measure instead: `bfs profile-timing <file|dir>`.
- **ND2** per-frame times live in `CustomData|AcqTimesCache!` (float64 ms, one per frame, trim to `sequence_count` — the tail is zeroed on a run stopped early). `RemoteND2Reader.frame_times_ms()`.
- **CZI** carries two records: the `TimeStamps` (`CZTIMS`) attachment (one read at any file size) and `METADATA/Tags/AcquisitionTime` in each subblock. **Read the attachment first** — a stamp per subblock costs a range request each (398,898 for a 929 GB lattice file, which never finished a single file in 11 min over S3) and is only the fallback for a stamp count that maps onto nothing. **The fallback samples the first subblock of each timepoint**, not all of them: intervals need each stack's start, not every plane's time, which took that file to 7.7 s at the cost of stack durations (reported zero). **`pylibczirw` cannot reach either** — it exposes subblock *coordinates* (`EnumerateSubBlocks`) but no subblock metadata and no attachments, and `aicspylibczi` (which can) is the GPL opt-in extra. `bfs2/io/czi_timing.py` therefore walks the ZISRAW segments directly.
- The CZTIMS attachment is a bare array of seconds with **no coordinates**, so only two counts map unambiguously: one stamp per subblock (file order = acquisition order) or one per timepoint in a single-scene file. Refuse any other count — a wrong mapping produces plausible intervals attributed to the wrong timepoints, which nothing downstream can detect.
- A wrong offset in that walk does **not** raise, it returns neighbouring bytes. Test against a file libCZI itself wrote (`pylibCZIrw.czi.create_czi`) and assert the computed metadata offset + `metadata_size` lands exactly on the pixel data — `tests/test_io_czi_timing.py`.

## libCZI's curl stream resets SIGPIPE to "terminate" on every open and read (Linux)
pylibCZIrw 6.1.0's curl stream leaves SIGPIPE at its default action after each open and each read.
Python ignores SIGPIPE from startup, so nothing notices until some thread writes to a socket or pipe
whose reader has gone: the process then dies with no traceback. In the test suite it showed as an
xdist worker that "crashed" at the end of `test_model_urls.py` (a local server writing to a client
that hung up), on any run where that worker had read a remote CZI earlier; in the app it is a page
or server that vanishes after a remote CZI was opened.
- **`czi_reader._ignore_sigpipe_again()` runs after every call into the curl stream** (open, metadata,
  frame read, XML). A new call site that reaches libCZI on a remote reader needs it too.
- **It goes through libc, not `signal.signal`**: reads run on worker threads, and `signal.signal`
  raises off the main thread. `signal.getsignal` reports Python's own record, not the kernel's, so
  it still says "ignored" after libCZI changed it: read `SigIgn` in `/proc/self/status` (bit 12).
- **A silent worker death is blamed on the last test that reported**, not on the cause. Find the
  cause with a `-p` plugin that reads `SigIgn` in `pytest_runtest_logfinish` and logs the first
  test after which the bit is clear.
