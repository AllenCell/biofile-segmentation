"""Derive the Figure 6 caption from the scored CSVs and record the analysis code."""
import sys,re,shutil,csv,hashlib,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import BASE,ROOT,DATA
import pandas as pd
truth=pd.read_csv(DATA/'truth_summary.csv').iloc[0]
coverage=pd.read_csv(DATA/'founder_reference_coverage.csv').iloc[-1]
fa=pd.read_csv(DATA/'founder_accuracy_evaluable.csv');last=fa[fa.t==coverage.t].set_index('arm')
for r in csv.DictReader((DATA/'source_manifest.csv').open()):
 assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256'],f'Sources changed; rescore before publishing: {r["path"]}'
end=int(truth.last_frame);start=int(truth.first_frame)
gd=pd.read_csv(DATA/'gold_divisions.csv');fr=pd.read_csv(DATA/'founder_reviewed.csv')
def g(arm,scope):
 r=gd[(gd.arm==arm)&(gd.scope==scope)].iloc[0];return f"{int(r.tp)}/{int(r.n_gold)} found, {int(r.fp)} false, F1 {r.f1:.2f}"
def fo(arm,ref):
 r=fr[(fr.arm==arm)&(fr.reference==ref)].iloc[0];return f"{int(r.n_correct)}/{int(r.n_truth)}"
n_corr=int(fr.n_corrected.iloc[0])
gm=pd.read_csv(DATA/'goldmask_summary.csv').set_index('arm');cost=pd.read_csv(DATA/'cost.csv');cost=cost[cost.stage=='tracking'].set_index('arm')
LAB={'bfs_dn':'BFS denoised','bfs_raw':'BFS raw','hoct_dn':'HOCT denoised','hoct_raw':'HOCT raw'}
def scores(arm):
 return (f"{LAB[arm]}: divisions {g(arm,'gold_masks')} (T13–T272) and {g(arm,'held_out')} held out "
         f"(hidden-daughter reading {gd[(gd.arm==arm)&(gd.scope=='gold_masks_hidden')].f1.iloc[0]:.2f} and "
         f"{gd[(gd.arm==arm)&(gd.scope=='held_out_hidden')].f1.iloc[0]:.2f}); founders at T300 {fo(arm,'reviewed')}; "
         f"detection F1 {gm.loc[arm,'f1']:.3f} against the gold masks.")
lo,hi=int(gm['first'].iloc[0]),int(gm['last'].iloc[0])
idle=(cost[cost.stage=='tracking'].status=='measured_gpu_idle_at_start').all()
timing=' with the GPU idle at the start of each run' if idle else '; other jobs shared the machine, so the times are descriptive rather than a controlled comparison'
pf=pd.read_csv(DATA/'goldmask_per_frame.csv');low=[]
for arm,q in pf.groupby('arm'):
 q=q.sort_values('t');m=q.f1.rolling(10,min_periods=1).mean();low+=[(v,int(t)) for t,v in zip(q.t,m) if v<.9]
ts=[t for _,t in low];dip=(f" (T{ts[0]}, the first frame, is {min(low)[0]:.0%})" if len(set(ts))==1 else f" (T{min(ts)}–T{max(ts)} fall below it, lowest {min(low)[0]:.0%})") if low else ''
gs=pd.read_csv(DATA/'gold_lineage_summary.csv').iloc[0];gf=pd.read_csv(DATA/'gold_founders.csv');ng=gf[gf.arm=='bfs_dn'].set_index('t').n_gold
nflag=int(sum(v for k,v in gs.items() if str(k).startswith('flag: ') and ('appears' in k or 'ends' in k)))
caption=f'''# Figure 6. Preprocessing, division calling and lineage reconstruction in a single-cell-derived mouse organoid

Raw and denoised z stacks of one organoid (C0 nuclei; C1 membrane, raw in the raw arms) were segmented with the same fine-tuned Cellpose-SAM model and BFS's mitotic mask correction, and the masks were tracked with BFS (mouse_organoid_mitotic profile) or with HOCT. Every main panel is scored against hand annotation: gold masks painted for T{lo}–T{hi}, hand-clicked gold divisions for T13–T400, a gold lineage that links the gold masks, and founder ancestry at T300 reviewed against the images. The gold lineage joins each gold nucleus to the next frame by mask overlap and uses the gold divisions as its only mother–daughter links ({int(gs.tracks)} tracks and all {int(gs.divisions)} gold divisions of T{lo}–T{hi}; {nflag} track starts or ends have no partner). The gold masks were painted starting from the denoised fine-tuned masks, so where they were not repainted their boundaries are that arm's; detection (centroid matching) is reported, segmentation overlap is in the supplementary tables. Results describe one organoid.

**(a)** The 2 × 2 preprocessing–tracking comparison. **(b)** Paired XY/XZ segmentation examples from the fine-tuned model; display contrast is normalized separately for raw and denoised images, and outline colours identify masks. **(c)** Left: per-frame detection F1 of every arm's tracked output against the gold masks, as a trailing 10-frame mean; the axis starts at 90%{dip}. Right: CTC metrics (DET, TRA, LNK, CT, TF, BC(2), CCA) against the gold lineage, and detection precision, recall and F1 against the gold masks (centroids within 4 µm, objects of at least 100 µm³), all over T{lo}–T{hi}. CTC matching takes a predicted mask as a detection when it covers more than half of a gold mask. **(d)** Left: division F1 against the gold divisions, each with a mother and two daughters, in four windows (T13–T100, T101–T200, T201–T272 and the held-out T273–T400) at the window midpoints; each dot is labelled with its number of false calls. A division counts only when both predicted daughters lie within 6 µm of the gold daughters, its birth within 3 frames, and the predicted mother is the nucleus at the gold mother. T13–T272 is the interval with complete gold masks; T273–T400 is held out from the fine-tuning (the tracking settings were chosen against all of T13–T400) and leaves out divisions born within 2 frames of the fine-tune's training frames (T316, T323, T350). The windows split one assignment per interval, so they add up to the scores below. Right: founder accuracy, the fraction of reference nuclei whose matched nucleus descends through the arm's own links from the same T7 founder: against the gold lineage at {', '.join(f'T{t} ({int(n)} nuclei)' for t,n in ng.items())}, and at T300 against the reviewed founders, for which a reviewer resolved from the images and the gold masks every T300 nucleus where the fine-tuned BFS denoised tracking and the earlier curated lineage gave different founders ({n_corr} corrected). Nuclei on which those two agreed were not reviewed.

**Scores.** {scores('bfs_dn')} {scores('bfs_raw')} {scores('hoct_dn')} {scores('hoct_raw')} The hidden-daughter reading reads a daughter missing at the gold frame at her first detection within the next 10 frames; the headline scores use the strict reading.

**(e)** Full lineage trees: the gold lineage on the left of each row (hand-annotated T{lo}–T{hi}; after T{hi}, shaded, the BFS denoised tracking of the matched gold nuclei, shown as a visual reference only: not hand-corrected and not scored), then each arm's own tracking, BFS denoised and raw above, HOCT denoised and raw below. On each arm's tree, divisions matching a gold division are filled and false divisions open (T13–T400). Founder families keep a common order and band sizes. The grey T1–T7 segment is shared context for display, not automated recovery; after T7 each arm's tree follows its own parent links. **(f)** Cumulative orphan starts, and the fraction of tracks lasting at most 10 frames by the 100-frame window in which each track starts; tracks starting after T590 are left out, because they cannot last longer inside the movie. Short tracks are descriptive, not necessarily errors. **(g)** Tracking time, peak RAM and GPU memory above idle (the peak device memory during tracking minus the memory in use just before it started) over the full 600-frame timelapse, each run under the same resource monitor{timing}; BFS built large frames' overlap costs on the GPU and solved assignments on the CPU, HOCT ran on the GPU.

Every number is read from the scored files. Metric definitions and validation results are in `captions.md`, `checks.md` and the supplementary tables. Reproduction from the raw OME-Zarr: BFS `reproducibility/fig6_liberali/`.
'''
(BASE/'figure6_caption.md').write_text(caption)
files=[p for p in BASE.rglob('*.py') if 'vendor' not in p.parts]
pd.DataFrame([dict(file=str(p.relative_to(BASE)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]).to_csv(DATA/'code_manifest.csv',index=False)
print('Figure 6 caption derived from the scored CSVs; plot and scores unchanged.')
