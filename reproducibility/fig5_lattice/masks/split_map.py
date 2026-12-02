import csv, sys, os
import numpy as np, tifffile
import bfs2
assert os.path.abspath(bfs2.__file__).startswith(os.getcwd()), bfs2.__file__
from bfs2.segmentation import orchestrator as orch
from bfs2.config.voxel_sampling import resolve_voxel_sampling
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
import repro_settings  # noqa: E402

CSV=str(repro_settings.to_vast("D:\\BFS_tracking_figure\\paper_params\\fig5\\lattice_20260626_ruleE_bridgefix_merged.csv"))
params={r["Parameter"].strip():(r.get("Value") or "").strip() for r in csv.DictReader(open(CSV,newline="",encoding="utf-8-sig")) if r.get("Parameter")}
xy,z,_=resolve_voxel_sampling(params); vv=xy*xy*z
L="/mnt/f/Lattice_20260626_AICS61_H2B_2.34_3.13/testing"  # read from the archive copies below
PUB=repro_settings.to_vast(f"{L}/ruleE_bridgefix_merged")  # the published masks: sha256-identical archive copy
SRC=repro_settings.to_vast(f"{L}/full_smooth2/_S0")  # the published segmentation (archived 2026-11-25)
for tp in sys.argv[1:]:
    n=f"stitched_with_metadata_S0_C1_T{tp}_cp_masks.tif"
    out=orch.apply_fragment_merge(tifffile.imread(SRC/n),params); ref=tifffile.imread(PUB/n)
    d=out!=ref
    for pl in np.unique(ref[d]):
        if pl==0: continue
        ml,c=np.unique(out[ref==pl],return_counts=True)
        print(f"T{tp}: published label {pl} ({(ref==pl).sum()*vv:.0f} um3) -> main labels",
              {int(a):round(float(b*vv)) for a,b in zip(ml,c)}, "um3")
    print(f"T{tp}: voxels outside those labels that differ:", int((d & ~np.isin(ref, np.unique(ref[d][ref[d]>0]))).sum()))
