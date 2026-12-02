"""F2-H: compare stage-image mtimes with the preprocessing runs logged in the producer project.

The F2-H stage images are copies (same bytes, same mtime) of files written in
F:/Project_3.13_WinInstaller_allscenes_gui. That project's ProcessingLogs hold 14 GUI preprocessing
runs on 2026-03-28/29; only some logs record a duration, so a run's end is known only for those.
usage: python -I f2h_prep_windows.py
"""

import datetime as dt
import glob
import os
import re

G = "/mnt/f/Project_3.13_WinInstaller_allscenes_gui/performance_reports/ProcessingLogs"
H = "/mnt/f/Project_3.13_single tp_25%_488_40.6%_640/preprocessed"
stem = "3500008161_20251118_Nikon1_25.23_40.6"
runs = []
for log in sorted(glob.glob(f"{G}/preprocessing_2026032[89]*.log")):
    text = open(log, encoding="utf-8", errors="replace").read()
    start = dt.datetime.fromisoformat(re.search(r"^Timestamp: (\S+)", text, re.M).group(1))
    dur = re.search(r"^Duration:\s+(?:(\d+)m )?([\d.]+)s", text, re.M)
    end = start + dt.timedelta(minutes=int(dur.group(1) or 0), seconds=float(dur.group(2))) if dur else None
    get = lambda k: (re.search(rf"^{k} = (.*)$", text, re.M) or [None, "?"])[1]
    runs.append((start, end, re.search(r"^Run ID:\s+(\S+)", text, re.M).group(1),
                 dict(bfs_br=get("black_reference"), zatt=get("z_attenuation"), denoise=get("denoise"),
                      denoise_model=get("denoise_model"), br_mode=get("black_reference_mode"),
                      input=os.path.basename(get("input_path")))))
for s, e, rid, p in runs:
    print("RUN", rid, s.strftime("%m-%d %H:%M:%S"), "->", e.strftime("%H:%M:%S") if e else "end not logged", p)
for st in ["Raw_Crop", "BROffsetCorrected_Crop", "BROffsetCorrected_AttenuationCorrected_Crop",
           "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"]:
    times = sorted(dt.datetime.fromtimestamp(os.stat(f).st_mtime) for f in glob.glob(f"{H}/{st}/{stem}_S*/{stem}_S*_C1_T0001.tif"))
    lo, hi = times[0], times[-1]
    inside = [rid for s, e, rid, _ in runs if e and s <= lo and hi <= e]
    after = [rid for s, e, rid, _ in runs if s <= lo]
    print(f"{st}: n={len(times)} {lo:%m-%d %H:%M:%S} -> {hi:%m-%d %H:%M:%S}; whole range inside a logged run window: "
          f"{inside or 'none'}; last run started before the first image: {after[-1] if after else 'none'}")
