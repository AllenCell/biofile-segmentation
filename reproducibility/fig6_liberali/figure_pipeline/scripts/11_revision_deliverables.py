import sys,hashlib,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.plotting_revision import *
from matplotlib.backends.backend_pdf import PdfPages
co=csv('comparison.csv').set_index('arm')
tr=csv('trees.csv');tr=tr[tr.arm=='truth']
truth_tracks=len(tr);truth_scored_tracks=int((tr['last']>=7).sum());truth_observations=int(csv('ctc_summary.csv').query("arm == 'truth'").n_truth_nodes.iloc[0])
rows=[('Total tracks · T1–600','tracks_T1_600','count'),('Tracks present · T7–600','tracks_T7_600','count'),('Input segmented objects · T7–600','input_segmented_detections_T7_600','count'),('Input objects ≥100 µm³','input_segmented_detections_ge100','count'),('Tracked detections · T7–600','tracked_detections_T7_600','count'),('Input segmentation F1 · centroid','input_segmentation_f1','pct'),('Output detection precision · centroid','detection_precision','pct'),('Output detection recall · centroid','detection_recall','pct'),('Output detection F1 · centroid','detection_f1','pct'),('DET · detection','DET','pct'),('SEG† · mask concordance','SEG','pct'),('TRA · tracking graph','TRA','pct'),('LNK · links','LNK','pct'),('CT · complete tracks','CT','pct'),('TF · track fractions','TF','pct'),('BC(0) · exact-frame branching','BC0','pct'),('BC(1) · ±1 frame branching','BC1','pct'),('BC(2) · ±2 frame branching','BC2','pct'),('CCA · cell-cycle distribution','CCA','pct'),('BIO(2) · CT, TF, BC(2), CCA mean','BIO2','pct'),('OP_CSB† · (SEG + DET)/2','OP_CSB','pct'),('OP_CTB† · (SEG + TRA)/2','OP_CTB','pct'),('OP_CLB(2) · (LNK + BIO(2))/2','OP_CLB2','pct'),('Division precision · centroid','division_precision','pct'),('Division recall · centroid','division_recall','pct'),('Division F1 · centroid','division_f1','pct'),('Correct divisions · centroid','division_tp_recall','count'),('Predicted eligible divisions · centroid','division_n_pred','count'),('Reference eligible divisions','division_n_truth','count')]
fig=plt.figure(figsize=(180/25.4,245/25.4));ax=axes(fig,[.05,.17,.90,.72]);ax.axis('off')
cells=[]
for label,key,fmt in rows:cells.append([label]+[f'{co.loc[a,key]:,.0f}' if fmt=='count' else f'{co.loc[a,key]:.1%}' for a in ARMS])
t=ax.table(cellText=cells,colLabels=['Measurement']+[LABELS[a] for a in ARMS],colWidths=[.40]+[.12]*len(ARMS),cellLoc='center',loc='center');t.auto_set_font_size(False);t.set_fontsize(7)
for (r,c),cell in t.get_celld().items():
 cell.set_linewidth(.3);cell.set_edgecolor('#d6dce0');cell.set_height(.032)
 if r==0:cell.set_facecolor('#e7edf2');cell.set_text_props(fontweight='bold')
 elif c==0:cell.set_text_props(ha='left');cell.set_facecolor('#f5f7f8')
 else:
  _,key,fmt=rows[r-1]
  if fmt=='pct':
   value=co.loc[ARMS[c-1],key];cell.set_facecolor(METRIC_CMAP(value));cell.set_text_props(color=metric_text_color(value))
fig.text(.05,.96,'Complete metric and count comparison',fontsize=11,fontweight='bold')
fig.text(.05,.92,'T7–600 · scores: red (0%) → yellow (50%) → green (100%); counts are uncoloured',fontsize=8)
fig.text(.05,.14,f'Counts distinguish unique tracks from objects summed across frames (detections). A segmented object is not a track.\nReference: {truth_tracks:,} tracks at T1–600; {truth_scored_tracks:,} tracks and {truth_observations:,} detections at T7–600.\nCTC metrics use >50% reference-mask overlap; centroid detection uses 4 µm and predicted volume ≥100 µm³.\nCTC BC requires matching mother and daughters; centroid division F1 requires both daughters within 6 µm and ±2 frames.\nAll curated T7–600 divisions are scored; there are no excluded families.\n† SEG uses curated B4-derived masks, not independent boundary annotations; OP_CSB/OP_CTB inherit this bias.\nAll truth-based comparisons share a reference curated from denoised BFS. These are local CTC-method scores,\nnot an official challenge evaluation. Persistent track gaps are retained; see methods for the TF self-score ceiling.',fontsize=6.5,va='top',linespacing=1.6)
save(fig,BASE/'figure/comparison_table');plt.close(fig)
# Five full, single-progenitor trees with sufficient vertical space for individual branches.
with PdfPages(BASE/'figure/full_lineages.pdf') as pdf:
 for arm in ['gold']+ARMS:
  fig=plt.figure(figsize=(180/25.4,235/25.4));ax=axes(fig,[.07,.12,.89,.78]);outside,total,_=progenitor_tree(ax,arm,600)
  lo,hi=GOLD_MASK_FRAMES
  fig.text(.07,.96,(f'Gold lineage · T{lo}–T{hi} hand-annotated; shaded after: BFS denoised, not hand-corrected' if arm=='gold' else LABELS[arm]+' · shared T1 initialization to T600'),fontsize=10)
  if arm=='gold':
   g=csv('gold_lineage_summary.csv').iloc[0];note=f'{int(g.tracks)} gold tracks and {int(g.divisions)} gold divisions; the gold masks linked by overlap, the gold divisions as the only mother–daughter links.'
  else:
   gf=csv('gold_founders.csv').query('arm == @arm and t == @hi').iloc[0];rv=csv('founder_reviewed.csv').query("arm == @arm and reference == 'reviewed'").iloc[0]
   note=f'Correct T7-founder ancestry: {int(gf.n_correct)}/{int(gf.n_gold)} gold-lineage nuclei at T{hi}; {int(rv.n_correct)}/{int(rv.n_truth)} reviewed T300 founders.\n{outside}/{total} predicted T600 nuclei lie outside the displayed roots (a different denominator).'
  fig.text(.07,.05,note+'\nGrey T1–7: shared context on an expanded axis; automated links are used after T7.',fontsize=7)
  pdf.savefig(fig)
  fig.savefig(BASE/f'figure/full_lineage_{arm}.png',dpi=220);fig.savefig(BASE/f'figure/full_lineage_{arm}.svg');plt.close(fig)
# Preserve segmentation-context evidence, including frame-bootstrap uncertainty, away from the denser main figure.
from lib.plotting import draw_c as original_detection
fig=plt.figure(figsize=(180/25.4,60/25.4));original_detection(fig)
for ax in fig.axes:
 if ax.get_ylabel()=='Pooled score':ax.set_ylabel('F1 / precision / recall')
 if ax.get_ylim()[1]<1.1:percent(ax)
fig.text(.08,.075,'Input segmentation only: both trackers consume these same masks. F, P, R combine TP, FP and FN across the indicated frames.',fontsize=6)
save(fig,BASE/'figure/input_segmentation');plt.close(fig)
# All biological counts and statements below are generated from current analysis CSVs.
truth=csv('truth_summary.csv').iloc[0];pf=csv('output_detection_per_frame.csv');bio=csv('ctc_biological.csv');selfr=bio[bio.arm=='truth'].iloc[0]
assert len(pf)==len(ARMS)*(T_LAST-T_FIRST_SCORED+1) and (pf[['tp','fp','fn']]>=0).all().all()
assert np.all(pf.tp+pf.fn==pf.n_truth) and np.all(pf.tp+pf.fp==pf.n_pred)
for k in ['CT','BC0','BC1','BC2','CCA']:assert np.isclose(selfr[k],1),(k,selfr[k])
assert co.loc[ARMS,['DET','TRA','LNK','SEG','CT','TF','BC2','CCA','detection_f1','division_f1']].apply(lambda x:x.between(0,1)).all().all()
early=csv('early_division_events.csv');n_early=early.truth_mother.nunique();assert len(early)==len(ARMS)*n_early
assert truth.n_open_mothers==0
assert not (DATA/'excluded_divisions.csv').exists()
# Directly display the requested founder-tree metric at all specified snapshots.
fa=csv('founder_accuracy_evaluable.csv');times=sorted(fa.t.unique());fig=plt.figure(figsize=(180/25.4,75/25.4));ax=axes(fig,[.22,.24,.74,.58]);arms=['truth']+ARMS
vals=np.array([[fa[(fa.arm==a)&(fa.t==t)].iloc[0].fraction for t in times] for a in arms]);ax.imshow(vals,vmin=0,vmax=1,cmap=METRIC_CMAP,aspect='auto')
for i,a in enumerate(arms):
 for j,t in enumerate(times):
  r=fa[(fa.arm==a)&(fa.t==t)].iloc[0];ax.text(j,i,f'{int(r.n_correct)}/{int(r.n_truth)}  ({r.fraction:.1%})',ha='center',va='center',color=metric_text_color(r.fraction),fontsize=7)
ax.set(xticks=range(len(times)),xticklabels=[f'T{t}' for t in times],yticks=range(len(arms)),yticklabels=['Curated']+[LABELS[a] for a in ARMS]);ax.tick_params(length=0);ax.spines[['left','bottom']].set_visible(False)
fig.text(.07,.94,'Founder accuracy among curated nuclei with known ancestry',fontsize=9,fontweight='bold')
fig.text(.07,.06,'Matched nucleus must descend through the tracker’s own links from the same matched T7 founder.\nUnmatched nuclei with known reference ancestry remain in the denominator. Unknown reference origins are excluded.',fontsize=7)
save(fig,BASE/'figure/founder_accuracy');plt.close(fig)
checks=csv('acceptance_checks.csv')
extra=f'''\n\n## Biological scores and rendering\n\n- PASS: {len(pf):,} output-detection rows satisfy TP + FN = reference count and TP + FP = predicted count.\n- PASS: every one of the {n_early} eligible early divisions is retained in the event CSV for each of the {len(ARMS)} arms.\n- PASS: CT, BC(0/1/2) and CCA self-scores equal 1.\n- EXPLAINED: TF self-score is {selfr.TF:.6f}, because persistent curated tracks can contain missing-frame gaps; no observations are invented.\n- PASS: main and supplemental numbers are read from generated CSVs. Source counts are never asserted against a fixed biological total.\n'''
(BASE/'checks.md').write_text((BASE/'checks.md').read_text().split('## Biological scores and rendering')[0]+extra)
div=csv('division_summary.csv');early_div=div[(div.scope=='all')&(div['first']==7)&(div['last']==100)].set_index('arm')
cost=csv('cost.csv')
gd=csv('gold_divisions.csv');fr=csv('founder_reviewed.csv');gm=csv('goldmask_summary.csv').set_index('arm');gls=csv('gold_lineage_summary.csv').iloc[0]
def code_commit(name):
 return (REGEN/name).read_text().split()[0]
seg_commit=code_commit('fig6_ft_dn/code_base_preprocess_segment.txt');trk_commit=code_commit('code_base_tracking.txt')
lo,hi=GOLD_MASK_FRAMES
caption=f'''# Figure 6 methods companion: preprocessing, division calling and lineage reconstruction in a mouse organoid

## Design

A 2 × 2 comparison on one single-cell-derived mouse organoid (Liberali lab, W1-P11 roi00, T1–T600): raw versus denoised z stacks, tracked by BFS or by HOCT. Both inputs come from one `bfs batch` preprocessing run each, starting from the raw OME-Zarr (crop z 24–92, y 0–448, x 32–480). Preprocessing is a fixed black-reference offset and the crop; the denoised arm adds Cellpose 3 `denoise_cyto3` with constant normalisation (C0 raw maximum 3200, C1 raw maximum 16000). Both inputs are segmented by the same fine-tuned Cellpose-SAM model (`liberali_cpsam_v5_epoch_0070`: cpsam fine-tuned on 18 hand-corrected whole frames, epoch-70 checkpoint), 3-D flows, TensorRT FP16, followed by BFS's mitotic mask correction (`seg_mitotic_correction`; its membrane image is the run's own C1, raw in the raw arm). BFS tracks each arm's masks with the `mouse_organoid_mitotic` profile and `track_merge_split_backward`. HOCT tracks the same images and masks (default model `general_v1`, SCIP solver). Code: preprocessing at BFS `e0babdffa` plus the membrane-folder change committed unchanged in `172e3ef74` (PR #848; `bfs2/preprocessing` is identical between the two); segmentation of those images on BFS main `{seg_commit[:9]}` (TensorRT engine built by PR #864's export, TensorRT 11.4); tracking at BFS `{trk_commit[:9]}` (PR #903). Reproduction from the raw OME-Zarr, headless or in the GUI: BFS `reproducibility/fig6_liberali/`.

## References

Every main panel is scored against hand annotation:

- **Gold masks**, T{lo}–T{hi} ({int(gm.frames.iloc[0])} frames, {int(gm.n_gold.iloc[0]):,} nuclei summed over frames), painted by hand starting from the denoised fine-tuned masks. Where a nucleus was not repainted its boundary is that arm's, so segmentation overlap (SEG) favours that arm; panel c therefore reports centroid detection, and SEG is given only in the tables below.
- **Gold divisions**, T13–T400: each division clicked as a mother and two daughters. T13–T272 is the interval with complete gold masks. T273–T400 is held out from the fine-tuning (the tracking settings were chosen against all of T13–T400); divisions born within 2 frames of the fine-tune's training frames ({', '.join('T'+str(t) for t in GOLD_EXCL)}) are left out of it.
- **Gold lineage**, T{lo}–T{hi}: the gold masks linked frame to frame by mask overlap, with the gold divisions as the only mother–daughter links ({int(gls.tracks)} tracks, all {int(gls.divisions)} gold divisions of the interval). Every link the rule could have made differently is listed in `data/gold_lineage_flags.csv`; founders come from matching the four T12 gold nuclei to the four T7 founders.
- **Reviewed founders at T300**: a reviewer resolved, from the images and the gold masks, every T300 nucleus where the fine-tuned BFS denoised tracking and the earlier curated lineage gave different founders ({int(fr.n_corrected.iloc[0])} founders corrected, none pending). Nuclei on which the two agreed were not reviewed.

The **curated reference lineage** (`sweeps/seg/B4_op/lineage_edits/final/`: {int(truth.n_tracks)} tracks and {int(truth.n_divisions_total)} divisions over T{int(truth.first_frame)}–T{int(truth.last_frame)}) was built earlier from stock-model denoised BFS tracking plus reviewer edits. No main panel uses it; it remains in the supplementary tables below, the stability and continuity tables, and as the T7 founder anchors and the shared T1–T7 display context. B7 reproduces it through lineage override as a consistency check.

## Panels

(a) The 2 × 2 design. (b) Paired XY/XZ segmentation examples from the fine-tuned model; display contrast is normalised separately for raw and denoised images, and outline colours identify masks. (c) Detection F1 of each arm's tracked output against the gold masks as a trailing 10-frame mean (axis from 90%), the CTC metrics against the gold lineage, and precision, recall and F1 against the gold masks, all over T{lo}–T{hi}. (d) Division F1 against the gold divisions (strict reading) in four windows, T13–T100, T101–T200, T201–T272 and the held-out T273–T400, each dot labelled with its false calls; founder accuracy against the gold lineage (T100, T200, T262) and the reviewed founders (T300). (e) Full lineage trees: the gold lineage (hand-annotated T{lo}–T{hi}; after T{hi}, shaded, the BFS denoised tracking of the matched gold nuclei, a visual reference that is neither hand-corrected nor scored), then each arm's own tracking (T1–T600), BFS above and HOCT below, with predicted divisions that match a gold division filled and false divisions open. Founder families keep a common order and band sizes. The grey T1–T7 segment is the same starting topology in every tree, for alignment only. (f) Cumulative orphan starts and the fraction of tracks lasting at most 10 frames, by the 100-frame window each track starts in (tracks starting after T590 left out); short tracks are not necessarily errors. (g) Tracking time, peak RAM and GPU memory above idle (peak device memory during tracking minus the memory in use just before it) over the full 600-frame timelapse, each run under the same resource monitor; BFS built large frames' overlap costs on the GPU and solved assignments on the CPU, HOCT ran on the GPU.

T1–T6 is a separate acquisition block with unknown z spacing and interval; it supplies display context only. These results describe one organoid.

## Scoring

Voxel sizes are ({SCALE_UM[0]:g}, {SCALE_UM[1]:g}, {SCALE_UM[2]:g}) µm in z/y/x; voxel volume is {SCALE_UM.prod():g} µm³. BFS same-frame pieces are folded by summed volume and volume-weighted centroids; HOCT single-child CTC gap links are merged into persistent tracks.

**Detection** matches centroids one to one (Hungarian) within {MATCH_UM:g} µm, with objects below {MIN_VOL_UM3:g} µm³ removed on both sides. Precision is TP/(TP+FP), recall TP/(TP+FN), F1 2TP/(2TP+FP+FN); pooled scores sum the counts over frames before applying these formulas. Each arm is scored on the masks its tracking wrote (BFS tracked masks, HOCT RES masks).

**Gold divisions** (strict reading) count a predicted division only when both predicted daughters lie within {DIV_MATCH_UM:g} µm of the gold daughters (read at the gold frame, or at the prediction's own first frame when later), its birth is within 3 frames of the gold birth, and the predicted mother is the object nearest the gold mother click. Assignment is one to one (Hungarian). False calls are predicted divisions born inside the window that match no gold division. The hidden-daughter reading, a sensitivity check, reads a daughter missing at the gold frame at her first detection within the next 10 frames.

**Founder accuracy** at T300 requires that the matched predicted nucleus descends through the arm's own parent links from the arm track matched to the same reference T7 founder. The denominator holds only nuclei with a known reference founder; unmatched nuclei in it count as incorrect.

**CTC metrics** (panel c against the gold lineage; supplementary against the curated reference) use the uncensored observation graphs with >50% reference-mask overlap (traccuracy 0.4.3). Strict skip-edge scoring is retained. CT, TF, BC and CCA use pinned, unmodified CellTrackingChallenge Python functions. The curated reference's boundaries are BFS-derived, so its SEG is mask concordance, not boundary accuracy.

## Results

### Against the gold annotation (main panels)

| Arm | Detection F1 vs gold masks | Gold SEG (favours BFS DN) | Divisions T13–T272 found / gold, false, F1 | Held out T273–T400 | Founders at T300 |
|---|---:|---:|---|---|---:|
'''
for a in ARMS:
 g=lambda s:gd[(gd.arm==a)&(gd.scope==s)].iloc[0]
 r1,r2=g('gold_masks'),g('held_out');f=fr[(fr.arm==a)&(fr.reference=='reviewed')].iloc[0]
 caption+=(f'| {LABELS[a]} | {gm.loc[a,"f1"]:.3f} | {gm.loc[a,"seg"]:.3f} | {int(r1.tp)}/{int(r1.n_gold)}, {int(r1.fp)}, {r1.f1:.2f} | '
           f'{int(r2.tp)}/{int(r2.n_gold)}, {int(r2.fp)}, {r2.f1:.2f} | {int(f.n_correct)}/{int(f.n_truth)} |\n')
caption+='\nHidden-daughter reading, division F1 (T13–T272 / held out): '+'; '.join(
 f"{LABELS[a]} {gd[(gd.arm==a)&(gd.scope=='gold_masks_hidden')].f1.iloc[0]:.2f} / {gd[(gd.arm==a)&(gd.scope=='held_out_hidden')].f1.iloc[0]:.2f}" for a in ARMS)+'.\n'
caption+='\n### Against the curated reference (supplementary)\n\n| Arm | Detection F1 | TRA | CT | BC(2) | Division F1 | TP / FP / FN |\n|---|---:|---:|---:|---:|---:|---|\n'
for a in ARMS:
 r=co.loc[a];tp=int(r.division_tp_recall);fp=int(r.division_n_pred-tp);fn=int(r.division_n_truth-tp)
 caption+=f'| {LABELS[a]} | {r.detection_f1:.3f} | {r.TRA:.4f} | {r.CT:.3f} | {r.BC2:.3f} | {r.division_f1:.3f} | {tp} / {fp} / {fn} |\n'
caption+='\n### Founder ancestry against the curated reference\n\n| Arm | '+' | '.join('T'+str(t) for t in times)+' |\n|---|'+'---:|'*len(times)+'\n'
for a in ['truth']+ARMS:
 caption+='| '+('Curated' if a=='truth' else LABELS[a])+' | '+' | '.join(f"{int(r.n_correct)}/{int(r.n_truth)}" for r in [fa[(fa.arm==a)&(fa.t==t)].iloc[0] for t in times])+' |\n'
caption+='\n### Reference reproduction\n\n'
for r in csv('override_reproduction.csv').itertuples():caption+=f'- {r.check}: {r.value}.\n'
caption+='''
Definitions: [CTC evaluation methodology](https://celltrackingchallenge.net/evaluation-methodology/). Biological routines: [CellTrackingChallenge/py-ctcmetrics](https://github.com/CellTrackingChallenge/py-ctcmetrics); pinned revision and licence are in vendor/ctc_reference. Every number above is read from the scored CSVs at build time. No source image or existing run was modified.
'''
gc=csv('gold_ctc.csv').set_index('arm');gfo=csv('gold_founders.csv')
caption+='\n### Against the gold lineage (panels c and d)\n\n| Arm | DET | TRA | LNK | CT | TF | BC(2) | CCA | '+' | '.join(f'Founders T{t}' for t in GOLD_FOUNDER_FRAMES)+' |\n|---|'+'---:|'*(7+len(GOLD_FOUNDER_FRAMES))+'\n'
for a in ARMS:
 r=gc.loc[a];caption+=f'| {LABELS[a]} | '+' | '.join(f'{r[k]:.4f}' for k in ['DET','TRA','LNK','CT','TF','BC2','CCA'])+' | '+' | '.join(f"{int(x.n_correct)}/{int(x.n_gold)}" for x in [gfo[(gfo.arm==a)&(gfo.t==t)].iloc[0] for t in GOLD_FOUNDER_FRAMES])+' |\n'
(BASE/'captions.md').write_text(caption)
arm_sources=', '.join(f'`{p.relative_to(ROOT).as_posix()}`' for p in ARM_RUN.values())
readme=f'''# Figure 6: preprocessing, division calling and lineage reconstruction in a mouse organoid — {BASE.name}

The final Figure 6: the 2 × 2 raw/denoised × BFS/HOCT comparison on the fine-tuned segmentation, every main panel scored against the gold annotation. Design, references, scoring rules and every result are in `captions.md`; build-stopping validations in `checks.md`.

- Main figure: `figure/fig.pdf`, `.svg`, `.png`; caption `figure6_caption.md`.
- Gold scores: `data/goldmask_summary.csv`, `data/goldmask_per_frame.csv`, `data/gold_divisions.csv`, `data/gold_division_calls.csv`, `data/gold_division_windows.csv`, `data/founder_reviewed.csv`, `data/gold_ctc.csv`, `data/gold_founders.csv`; the gold lineage `data/gold_lineage_summary.csv`, `data/gold_lineage_flags.csv`, `data/gold_trees.csv`; short tracks by window `data/stability_short_windows.csv`.
- Supplementary (curated reference): `figure/comparison_table.pdf` and `data/comparison.csv`; founder snapshots `figure/founder_accuracy.pdf` and `data/founder_accuracy_evaluable.csv`; full trees `figure/full_lineages.pdf`.
- Inputs and their sha256: `data/source_manifest.csv`, `data/gold_inputs.csv`, `data/gold_mask_inputs.csv`; code versions `data/source_code_versions.csv`; analysis code `data/code_manifest.csv`.

Main figure dimensions are 180 × {sum(HEIGHTS.values())} mm; Arial text is 7 pt, tick labels 6 pt, axes 0.5 pt, PDF/SVG vector output and PNG 300 dpi.

## Rebuild

    CUDA_VISIBLE_DEVICES= {PYTHON} figure_preprocessing_ablation/{BASE.name}/run_all.py

The runner creates the next unused vN and rebuilds from live sources: input checks, centroid and mask extraction, gold and curated-reference scoring, B7 reproduction, determinism and rendering. The four arms come from {arm_sources}, each made from the raw OME-Zarr as described in BFS `reproducibility/fig6_liberali/README.md`. Source images on F: and the run outputs are read-only here.
'''
(BASE/'README.md').write_text(readme)
import importlib.metadata as metadata
write(pd.DataFrame([dict(package=n,version=metadata.version(n)) for n in ['numpy','pandas','scipy','scikit-image','tifffile','matplotlib','pyarrow','networkx']]),'runtime_versions.csv')
write(pd.DataFrame([dict(component='BFS_preprocess_segment',commit=seg_commit,note='segmentation on BFS main (PR #864 TensorRT engines) of the published preprocessing (e0babdffa plus the membrane-folder change in 172e3ef74, PR #848)'),dict(component='BFS_tracking',commit=trk_commit,note='PR #903 merged on main: the main-segmented masks tracked with track_reclaim_lag_frames=1')]),'source_code_versions.csv')
files=[p for p in BASE.rglob('*.py') if 'vendor' not in p.parts]
write(pd.DataFrame([dict(file=str(p.relative_to(BASE)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]),'code_manifest.csv')
print('Resolved-reference deliverables complete; all captions and counts derived from current CSVs.')
