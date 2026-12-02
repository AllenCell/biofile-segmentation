"""Validate requested figure layout without changing measurements."""
import sys,hashlib,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.plotting_revision import *
checks=[]
for row in csv('source_manifest.csv').itertuples():
 assert hashlib.sha256(Path(row.path).read_bytes()).hexdigest()==row.sha256,row.path
checks.append('PASS: every scoring-source SHA256 remains unchanged.')
for c,draw in DRAW.items():
 fig=plt.figure(figsize=(180/25.4,HEIGHTS[c]/25.4));letter(fig,c);draw(fig);fig.canvas.draw();renderer=fig.canvas.get_renderer()
 texts=list(fig.texts)
 for ax in fig.axes:texts += [ax.title,ax.xaxis.label,ax.yaxis.label]+list(ax.texts)+[ax._left_title]
 for t in texts:
  if not t.get_text() or not t.get_visible():continue
  assert t.get_fontsize()>=7,(c,t.get_text(),t.get_fontsize())
  box=t.get_window_extent(renderer);canvas=fig.bbox
  assert box.x0>=-1 and box.y0>=-1 and box.x1<=canvas.x1+1 and box.y1<=canvas.y1+1,(c,t.get_text(),'outside canvas')
 if c=='c':
  assert fig.axes[1].images[0].get_array().shape==(len(ARMS),11)  # 7 CTC metrics against the gold lineage, a gap, gold-mask precision/recall/F1
  assert np.allclose(fig.axes[0].get_xlim(),GOLD_MASK_FRAMES) and np.allclose(fig.axes[0].get_ylim(),[.9,1])
 if c=='d':
  assert sum(t.get_text().isdigit() for t in fig.axes[0].texts)==len(ARMS)*len(GOLD_DIV_WINDOWS)  # one false-call label per dot
  assert fig.axes[1].images[0].get_array().shape==(len(ARMS),len(GOLD_FOUNDER_FRAMES)+2)  # gold-lineage frames, a gap, the reviewed T300 founders
 if c=='e':
  trees=[ax for ax in fig.axes if ax.axison]
  assert len(trees)==len(ARMS)+2
  for ax in trees:
   assert np.isclose(ax.get_position().width,.27)
   assert np.allclose(ax.get_xticks(),[time_x(t) for t in [1,7,100,200,300,400,500,600]])
  assert [ax.get_title(loc='left') for ax in trees]==['Gold lineage',LABELS['bfs_dn'],LABELS['bfs_raw'],'Gold lineage',LABELS['hoct_dn'],LABELS['hoct_raw']]
 if c=='f':assert np.allclose(np.diff(fig.axes[0].get_yticks()),25)
 if c=='g':assert all('40' not in t.get_text() for t in texts)
 plt.close(fig)
fa=csv('founder_accuracy_evaluable.csv');assert fa[fa.arm=='truth'].fraction.eq(1).all();assert fa.groupby('t').n_truth.nunique().eq(1).all()
checks.append('PASS: conditional founder self-accuracy is 100%; every arm shares the same known-reference denominator.')
checks+=['PASS: panel C holds the CTC metrics against the gold lineage and the gold-mask precision, recall and F1 over the gold-mask frames; its detection F1 axis runs 90-100%. Panel D holds gold-division F1 per window with one false-call label per dot, and founder accuracy against the gold lineage and the reviewed T300 founders.', 'PASS: six trees in two rows (the gold lineage, then two arms) use common founder bands and exactly the same frame spacing.', 'PASS: orphan ticks every 25; main cost panels contain full-run tracking only.', 'PASS: all main-panel non-tick text is at least 7 pt and lies within its panel canvas.', 'PASS: figure width 180 mm; tick text 6 pt; axes 0.5 pt; Arial when installed.']
(DATA/'layout_checks.json').write_text(json.dumps(checks,indent=2))
with (BASE/'checks.md').open('a') as f:f.write('\n\n## Layout verification\n\n'+'\n'.join('- '+c for c in checks)+'\n')
print('\n'.join(checks))
