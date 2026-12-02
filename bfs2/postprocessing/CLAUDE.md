# Postprocessing (OME-Zarr / nvCOMP) lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## nvCOMP rejects any buffer >= 2 GiB — and CI can never see it (CRITICAL)
CI installs no nvcomp and has no GPU, so this ships green and only appears in a real run's log
as a *warning*: output stays correct, it just silently runs on the CPU.
- **The limit is on the total input, not the chunk size.** `configure_compression` fails at
  exactly 2^31 bytes (2^31-1 encodes fine) for every `uncomp_chunk_size` from 64 KiB to 4 MiB.
  Verified on `nvidia-nvcomp-cu13==5.3.0.16`. **Bumping nvcomp does not help** — 5.3.0.16 is
  the current release. `NVCOMP_MAX_INPUT_BYTES` + `_split_for_nvcomp` in `bfs2/postprocessing/
  nvcomp_codec.py` split oversized buffers and concatenate the zstd frames.
- **The OME-Zarr compressed fast path guarantees oversized buffers on tall stacks.** It forces
  chunks to the full spatial extent, one chunk per volume, so 305x2048x2048 uint16 = 2440 MiB
  (2.56 GB) — every chunk over the limit. The warning's sizes are MiB despite saying MB, so
  `2 bufs, 4880 MB` is 2 x 2440 MiB.
- **The error type differs by platform, and `except RuntimeError` is not enough.** Linux raises
  `RuntimeError: Could not determine the maximum compressed chunk size. : code=18`; Windows
  raises a pybind11 **TypeError** (`Unable to cast Python instance of type <class 'int'> to C++
  type '?'`). The narrow clause let the TypeError escape the batch helper's own fallback, so the
  warning came from `omezarr_converter` instead of `nvcomp_codec` — which is the tell for
  "the fallback you are reading is not the one you think".
- **Multi-frame zstd is legal but not universally decoded.** `numcodecs.Zstd` reads across
  frames (so zarr v2 and v3 are fine), but `zstandard`'s `decompress()` defaults to
  `read_across_frames=False` and returns a **truncated** chunk without raising, and rejects
  `read_across_frames=True` outright as unimplemented (0.25.0). Use
  `stream_reader(buf, read_across_frames=True)`, passing the flag explicitly rather than
  trusting the reader's default across the versions pyproject allows.
- **`encode()` is ASYNCHRONOUS.** It returns before the GPU has done anything; the work
  completes at `.cpu()`. Timing it without `cupy.cuda.Device(d).synchronize()` reports ~8000 GB/s
  and silently charges the encode to whatever you time next. Sync around every stage.
- **Stage the frames into page-locked memory and slice it — never rebuild bytes from it.**
  `bytes(arr.cpu())` per frame plus a join copies the payload twice at ~2 GB/s. cupy staging into
  one pinned buffer runs the copy at 13-32 GB/s, but the CPU *reads* pinned memory at only
  ~1.4 GB/s, so `.tobytes()` on the result is slower than the copy it saved (measured 1.19 s ->
  1.45 s, against 0.70 s for zero-copy slices). Hand the slices to the writer: a 1096 MiB
  `write_bytes` costs 0.328 s from pinned against 0.297 s from pageable.
- **Page-locking is NOT free, and the break-even is ~10 batches.** It costs ~2.4 s per GiB and
  happens twice before the pool settles — batch N+1 allocates while batch N's payloads are still
  queued for the writers, so nothing recycles until a third batch. End-to-end on 8 volumes /
  4 batches: 16.6 s pinned against 14.8 s unpinned, i.e. a **regression** on short runs, while
  the same four batches with warm pools compress 1.47x faster (6.17 s vs 9.08 s).
  `NVCOMP_PINNED_MIN_BATCHES` gates it on the batch count, which the converter knows up front.
  The pinned pool is per-process and survives across positions, so a long multi-position run
  pays the warm-up once.
- **Benchmark with DISTINCT volumes.** Reusing one array for both slots of a batch makes the
  second upload cache-warm and reported 2.88 GB/s where the real pipeline gets 0.93 GB/s — a 3x
  error that made a regression look like a 1.75x win. Likewise, a full-size warm-up batch before
  the timed loop hides the entire page-locking cost (5.39 s first batch vs 1.53 s after).
- **Dual-GPU compression: one PROCESS per GPU, never one thread.** Two code defects hid the
  second GPU: `_direct_store_compressed` ran a single compressor thread that only alternated
  devices between sequential batches, and nvCOMP's `Array.cuda()`/`.cpu()` HOLD the GIL while
  copying (probe: 38%/43% released) where cupy's copies release it (96-100%), with ~1,800 such
  calls per volume. Fixed both -- `_encode_staged` is now ~5 GPU calls per source -- and it was
  STILL 1.03x with two in-process workers on idle GPUs, on native Windows and WSL2 alike: the
  encode kernel scaled perfectly (CUDA-event 0.445 s solo, 0.407 s concurrent) while every copy
  phase inflated ~2x, pinned or not. Both run the GPUs in WDDM, whose per-process copy scheduling
  is the leading explanation (TCC would be the test). Barrier-synced *processes* scale, so with
  two devices and the direct-write path the converter now partitions the FILES and runs the whole
  pipeline once per device in a subprocess (`sys.executable -c`, not multiprocessing -- spawn
  would re-import Streamlit's `__main__`; stderr to a file, not a pipe; the child gets the parent's
  package root on `sys.path` so it runs the same module). Real 1669 MiB lattice stacks, native
  Windows: 46.6 s in-process vs 34.5 s per-device = **1.35x**, with the target disk as the floor.
- **nvCOMP zstd needs ~5.5x the input bytes on the device, and a failed encode poisons the codec.**
  Measured on real stacks: 5.50x/5.26x/5.14x for batches of 1/2/4 -- temp space, not output. The
  saved batch 8 of 1.67 GB stacks needed ~67 GiB on a 47.8 GiB card and OOMed; then EVERY later
  encode through the cached `Codec` failed ("Encountered Cuda Error from previous asynchronous
  launches") and a whole 16-stack run went silently to CPU zstd. `cap_batch_for_device_memory`
  sizes the batch from free device memory -- AFTER `_release_device_memory` on each device,
  because cupy's pool keeps freed blocks and a previous position in the same process left tens
  of GB "in use", which collapsed the workers to one volume per batch. `_release_device_memory`
  also drops the cached codec. And run every fallback OUTSIDE the `except` block: the
  exception's traceback pins the failing frame and with it the whole failed batch's device
  buffers (observed: retry OOMed with 28 GB "allocated so far").
- **Profile the DISK before blaming the compressor -- and measure sustained, not burst.** The
  F: 4x NVMe HighPoint array writes 6.4 GB/s for the first ~6 GiB and then **0.39-0.41 GB/s** for
  everything after (40 GiB, 4 threads, fsync); the converter's 0.57 GB/s on 19.5 GB IS that
  floor. Reads of preprocessed TIFFs are CPU work: they are ZSTD-compressed on disk (1.22 GB file
  for 1.75 GB of pixels), so the reader decodes at ~3.6 GB/s raw and that is the CPU spike seen
  while the GPU sits at ~30 GB. GPU zstd-1 on real denoised data: 1.7 GB/s per GPU at 1.43x,
  identical to CPU zstd-1/3 (1.437x). Free-threaded 3.14t on the same data: 41.5 s vs 45.2 s
  with the GIL -- noise; it does not unlock the disk.
- **The "0.4 GB/s sustained" was Windows' cache manager, not the array -- write chunk files
  unbuffered.** With the physical disk at queue depth 0.2-0.5 (idle) the cached path throttled to
  0.4-1.7 GB/s, while `FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH` wrote 48 GiB at
  **25.7 GB/s** on the same F: -- from fresh pageable buffers too (24.3 GB/s), so no page-locking
  is needed. `_write_chunk_file` does this on Windows from the codec's 4 KiB-aligned staging
  buffers; the real 16-stack conversion went 46.6 s -> 25.0 s (one GPU) and 34.5 s -> 24.2 s
  (two), 0 fallbacks. Two traps: (1) a NO_BUFFERING handle cannot have its file pointer at an
  unaligned offset, so `SetFilePointerEx`+`SetEndOfFile` to the exact length fails with error 87 --
  close the handle and `os.truncate`; (2) the wrapper's cached fallback made that failure
  INVISIBLE: every chunk was written unbuffered in full, then again through the cache, the file
  was byte-exact, the round-trip test passed, and the "faster" writer measured 25% slower. A
  fallback that doubles I/O logs at WARNING, and the test calls the unbuffered function directly.
- **The zstd-strip pass-through is GONE.** #748 removed `_tiff_zstd_strips`; its GPU decode helper
  `decode_zstd_strips_on_gpu` stayed behind with no callers and was deleted later. It wrote a
  preprocessed TIFF's zstd strips straight to the chunk key, and concatenated frames are the portability trap described
  below. Nothing in `bfs2/` reads strips directly now; the converter decodes through tifffile. Its
  read-path measurements still apply to any new reader of these files (native Windows, real
  1.22 GB zstd stacks: 996 pages x 7 strips of 136 rows, no predictor):
  - **Read contiguous runs, never strip by strip from threads.** 6,972 strip reads per file from
    eight threads took 30 s for 16 files where one thread took 6 s: each small read drops and
    re-takes the GIL while other threads parse IFDs. tifffile writes a page's strips back to back
    with only the next IFD between pages, so coalesced `(dataoffsets, databytecounts)` runs read
    through `open(path, "rb", buffering=0)` took 1.8 s.
  - **Cold reads on Windows: unbuffered, large blocks, IFDs parsed from memory.** Buffered ~4 MB
    reads from eight threads ran 2.4 GB/s against 8.5 GB/s with `FILE_FLAG_NO_BUFFERING`; walking
    996 IFDs through the cache cost 0.27 s per cold file against 0.02 s from memory; 1 MiB blocks
    4.0 GB/s, 16 MiB 7.8, 64 MiB 8.1. A NO_BUFFERING read at end of file returns short and the
    next call at the unaligned offset fails with error 87.
  - **tifffile traps:** after page 0 `series.pages` yields `TiffFrame`s, which carry
    `dataoffsets`/`databytecounts` but NOT `compression`/`predictor` -- read layout from
    `frame.keyframe`; a stack whose leading dim is <= 4 is written as ONE RGBA-style page unless
    `photometric="minisblack"` is given.
  - **"Cold" files often are not:** 274 GB of RAM holds most of a 366 GB dataset, so probe with one
    buffered single-thread read (cached ~4 GB/s, disk <1) before calling a benchmark cold.
- **Chunk shape decides READ speed, and one chunk per volume is the worst choice.** A reader
  turns each zarr chunk into one dask task, so the "compressed fast path" layout -- chunks forced
  to the full spatial extent so the direct writer can put one buffer at one key -- gives ONE task
  per timepoint and no parallelism at all. Measured through `napari-ome-zarr` on a real 1.75 GB
  lattice volume, reading one full-resolution timepoint:

      chunk 0.26 MB (a TIFF strip)   13944 tasks    123 MB/s
      chunk 1.8 MB                    1992 tasks    554 MB/s
      chunk 3.5 MB                     996 tasks   1069 MB/s
      chunk 7.0 MB                     498 tasks   1803 MB/s
      chunk  14 MB                     249 tasks   2147 MB/s   <- the default (target 16 MB)
      chunk  21 MB                     166 tasks   2232 MB/s
      chunk  28 MB                     124 tasks   2224 MB/s
      chunk 1750 MB (one volume)         2 tasks    219 MB/s   <- the old default

  (median of 8 interleaved passes through napari's own slicing context; the single-pass numbers
  in an earlier revision of this note were within run-to-run noise of each other below 14 MB.)

  The knee is 7-14 MB either way; sharding costs ~10-20% of read against plain chunks and buys
  one file per volume instead of hundreds. `chunk_mode="auto"` targets 16 MB and is the default;
  `nvme` still asks for the whole-volume layout. End to end on 8 real stacks: auto chunks write
  770 MB/s and read 2147, the whole-volume layout writes 180 and reads 463 -- the fine chunking
  is faster on BOTH sides, because zarr's multi-threaded zstd codec (what `blosc` resolves to
  when `zstandard` is installed) beats one giant GPU encode per volume.
- **Per-chunk GPU compression is a trap at these sizes.** `NvcompZstdCompat` re-uploads per chunk:
  0.14 GB/s at 7 MB chunks and 0.44 at 28 MB, against 1.28-1.38 GB/s for the multi-threaded CPU
  zstd codec. The GPU only wins when it gets a whole 1.75 GB volume in one call (~2.3 GB/s), which
  is exactly the layout that reads slowest. Chunked output belongs on the CPU codec.
- **A chunk of concatenated zstd frames is NOT portable.** `numcodecs` **0.16.5** reads it;
  **0.15.1** raises `Zstd decompression error: Destination buffer is too small`, and the
  `zstandard` binding returns **only the first frame with no error at all** -- silently truncated
  data. BFS2 pins `numcodecs>=0.16.4` so its own env was fine, which is why every test passed
  while a napari conda env at 0.15.1 could not open a single store. Anything written straight to
  a chunk key therefore asks the encoder for `single_frame=True`, which skips the 4 MiB
  segmentation (2.3 GB/s -> 1.0 GB/s on an idle GPU) and falls back to CPU zstd past nvCOMP's
  2 GiB input limit. Verify a store with the READER THE USER HAS: every round-trip test passed
  against `zarr.open_array` in BFS2's own environment while the published data was unreadable
  everywhere else.
- **A zstd TIFF's strips can be passed through verbatim as v3 shard inner chunks -- and it is not
  worth it.** Each strip is its own zstd frame, so a shard whose inner chunk IS a strip can be
  the file's bytes plus a 16-byte-per-chunk index: 2.9 GB/s to write against ~1.0. But a strip is
  0.26 MB, which is the slowest layout in the table above (123 MB/s), and `rowsperstrip` rarely
  divides the plane height (the real stacks are 917 rows in strips of 136), so each page's short
  last strip has to be decoded, zero-padded and re-encoded because zarr stores an edge inner
  chunk FULL. Built, measured, and removed. If it is ever revived: `array.chunks` is the INNER
  chunk of a sharded array and `array.shards` is the shard; the index is (offset, nbytes) uint64
  pairs in C order plus a crc32c, at the end, and the payload order inside a shard is arbitrary
  (zarr writes morton order), which is what lets the index point at strips where they already lie.
- **Check `nvidia-smi` BEFORE EVERY multi-GPU measurement, not once per session.** A
  `bfs train_labelfree --gpu-device 1` job sat at 98% util and its 300 W cap on GPU 1 for most
  of a session in which every dual-GPU number was taken; two early spot checks had caught it
  between phases at 1-2%. That produced a "hardware asymmetry" (GPU 1 alone 2.5x slower), a
  "GIL ceiling", and a 3.14t free-threading comparison -- all invalid. Also: two *processes*
  only prove scaling if their timed loops overlap -- use a start barrier; without one the
  "1.72x" was an artifact and the barrier-synced number was 0.52x. GPU 0 itself does not
  throttle when GPU 1 is loaded (held 2527-2550 MHz, no throttle reasons), so there is no
  PSU/thermal coupling to worry about.
- **Free-threaded 3.14t: `numcodecs` and `cupy` re-enable the GIL on import** (they have not
  declared free-threaded safety) and BFS2 imports both, so a free-threaded build gives nothing
  by default; `nvidia.nvcomp`, `numpy`, `torch`, `tifffile`, `zstandard` are clean. `-X gil=0`
  forces it off (unsupported for those two). Check `sys._is_gil_enabled()` AFTER the imports.
  The scaling figures measured on it were taken with GPU 1 busy and are not trustworthy.
- **On idle GPUs the encode KERNEL scales but the COPIES do not -- in-process, on native Windows
  and WSL2 alike (both WDDM).** CUDA-event kernel time: 0.445 s solo, 0.407 s with both GPUs
  encoding from two threads of one process -- perfect. Yet the full path with one worker per GPU
  is 1.03x (native Windows 3.13), 1.04x (WSL2), 1.10x through the converter, and the per-phase
  inflation says why: encode 1.02x, h2d 1.5x, device concat 2.3-3x, d2h 2x, with pinned
  buffers changing nothing. Barrier-synced *processes* on WSL2 (full path): **1.85x**. Leading
  explanation, untested because it needs TCC mode (admin, and a GPU with no display): WDDM
  schedules copy/paging work per process context, so two devices' copies inside one process
  queue behind each other while already-submitted kernels run free. Segmentation scales because
  it moves far fewer bytes per unit of compute. Net: one compressor worker per GPU is the right
  shape and costs nothing, but in-process it is capped at ~1.1x here; the measured route to the
  second GPU is one *process* per GPU.
- nvCOMP's headline 150-200 GB/s figures are *decompression* — and Blackwell's hardware engine
  (`NVCOMP_DECOMPRESS_BACKEND_HARDWARE`, for LZ4/Snappy/Deflate/GZip) is decompression-only, so
  it never runs on a write path. GPU zstd *compression* is a few GB/s.
- **Zstd is the only algorithm whose output a normal reader can decode.** Measured, same GPU:
  Zstd RAW 2.34x at 0.219 GB/s (`numcodecs.Zstd` reads it); LZ4 RAW 1.44x at 0.007 GB/s and
  LZ4 NVCOMP_NATIVE 1.43x at 1.430 GB/s -- both undecodable by `numcodecs.LZ4` (nvCOMP's own
  container; RAW starts `f1 1c 6e 00`, not the LZ4 frame magic) and capped at 16 MiB of input;
  Deflate/GDeflate ~0.003 GB/s; Snappy/ANS/Bitcomp/Cascaded have no CPU decoder anywhere.
  numcodecs ships no snappy at all, and zarr v3's core codecs are only zstd/gzip/blosc/crc32c.
  Do not add them as backend options: the store would only open in BFS2, on a GPU.
