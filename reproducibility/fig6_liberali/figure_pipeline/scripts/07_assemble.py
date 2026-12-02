import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.plotting_revision import *
# Draw directly into SubFigures to retain vector text, axes and lineage edges.
height=sum(HEIGHTS.values())
fig=plt.figure(figsize=(180/25.4,height/25.4),layout=None)
subfigs=fig.subfigures(7,1,height_ratios=list(HEIGHTS.values()),hspace=0)
for (c,draw),sf in zip(DRAW.items(),subfigs):letter(sf,c);draw(sf)

save(fig,BASE/'figure/fig');plt.close(fig)
if '--main-only' in sys.argv:sys.exit(0)
# S1: Full curated tree, open points marked, frame-based because T1–T6 spacing unknown.
fig=plt.figure(figsize=(180/25.4,210/25.4));ax=axes(fig,[.06,.08,.92,.84]);tree(ax,'truth',True);ax.set_title('Resolved curated lineage · T1–600 · all divisions retained',loc='left');ax.axvspan(1,6,color='.9');fig.text(.06,.025,'T1–T6: separate acquisition, interval unknown. From T7: 5 min/frame. Curated on denoised BFS masks.',fontsize=7);save(fig,BASE/'figure/supp_S1');plt.close(fig)
# S2: actual calibration CSVs, not copied approximate values.
fig=plt.figure(figsize=(180/25.4,70/25.4));ax=axes(fig,[.09,.25,.36,.6]);r=csv('roi_calibration.csv');ax.plot(r.t,r.raw_equivalent,'o-',color=COLORS['bfs_raw']);ax.axhline(75,color='.3',ls='--',lw=.7);ax.set(xlabel='Frame',ylabel='Equivalent raw ROI threshold',ylim=(0,100),title='Matched foreground fraction (denoised threshold 1500)')
ax=axes(fig,[.59,.25,.36,.6]);r=csv('cellprob_calibration.csv')
for cp,q in r.groupby('cellprob'):ax.plot(q.t,q.f1,marker=['o','s','^'][int(cp)],ls=['-','--',':'][int(cp)],label=f'cellprob {cp}')
ax.set(xlabel='Frame',ylabel='Centroid F1',ylim=(0,1.03),title='Raw cell-probability calibration');legend(ax,1);fig.text(.08,.06,'Current curated lineage; centroid matching at 4 µm; minimum predicted volume 100 µm³.',fontsize=7);save(fig,BASE/'figure/supp_S2');plt.close(fig)
# S3: every summary value as multi-page PDF plus pagewise SVG/PNG.
from matplotlib.backends.backend_pdf import PdfPages
summaries=['goldmask_summary.csv','gold_divisions.csv','seg_summary.csv','seg_difference.csv','ctc_summary.csv','track_summary.csv','division_summary.csv','stability_summary.csv','cost.csv','continuity_summary.csv','founder_accuracy_evaluable.csv','founder_reference_coverage.csv']
with PdfPages(BASE/'figure/supp_S3_tables.pdf') as pdf:
    page=0
    for name in summaries:
        d=csv(name);d=d.drop(columns=['source'],errors='ignore')
        # All columns, split across pages to avoid illegible wide tables.
        ids=[x for x in ['arm','input','scope','first','last'] if x in d.columns];other=[x for x in d.columns if x not in ids]
        for start in range(0,len(other),7):
            cols=ids+other[start:start+7]
            for i in range(0,len(d),25):
                x=d.iloc[i:i+25][cols].copy()
                for col in x:
                    if pd.api.types.is_float_dtype(x[col]):x[col]=x[col].map(lambda v:f'{v:.4f}' if pd.notna(v) else 'NA')
                fig=plt.figure(figsize=(11.7,8.3));ax=fig.add_axes([.035,.08,.93,.81]);ax.axis('off')
                table=ax.table(cellText=x.astype(str).values,colLabels=[s.replace('_','\n') for s in x.columns],loc='upper center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(6);table.scale(1,1.5)
                for (rr,cc),cell in table.get_celld().items():cell.set_linewidth(.3);cell.set_facecolor('#eef1f2' if rr==0 else 'white');cell.set_height(.10 if rr==0 else .027)
                fig.suptitle(name+' · rows '+str(i+1)+'–'+str(i+len(x)),fontsize=10);pdf.savefig(fig);page+=1
                for ext in ['png','svg']:fig.savefig(BASE/f'figure/supp_S3_page{page:02d}.{ext}',dpi=200)
                plt.close(fig)
# S4: reproduction check from fresh CSV verification.
r=csv('override_reproduction.csv');fig=plt.figure(figsize=(180/25.4,65/25.4));ax=axes(fig,[.07,.08,.88,.80]);ax.axis('off');txt='Curated-lineage reproduction in BFS\n\n'+'\n'.join(f'{row.check}: {row.value}' for row in r.itertuples())+'\n\nThis is a reference reproduction, not an automated tracking arm.';ax.text(0,1,txt,va='top',fontsize=8);save(fig,BASE/'figure/supp_S4');plt.close(fig)
# S5: extra ground-truth-free distributions required by the brief.
fig=plt.figure(figsize=(180/25.4,65/25.4));dv=csv('stability_divisions.csv');tr=csv('stability_tracks.csv')
for j,(name,source,col,xlabel,lim) in enumerate([('balance',dv,'balance','Daughter min/max birth volume',(0,1)),('conservation',dv,'conservation','Daughters / preceding mother volume',(0,3)),('cycle',tr,'cycle_frames','Birth-to-division span (frames)',(0,250))]):
    ax=axes(fig,[.08+j*.32,.23,.26,.59])
    for a in ARMS:
        x=np.sort(source.loc[source.arm==a,col].dropna());ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',**armstyle(a),label=LABELS[a])
    ax.set(xlabel=xlabel,ylabel='Cumulative fraction',xlim=(0,max(lim[1],float(source[col].max())*1.02)),ylim=(0,1.02))
fig.text(.08,.97,'Additional stability distributions · no curated truth used',va='top');handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=len(ARMS),frameon=False);save(fig,BASE/'figure/supp_S5');plt.close(fig)
# S6: division accumulation plotted alongside each arm's nucleus count.
f=csv('stability.csv');fig=plt.figure(figsize=(180/25.4,85/25.4))
for i,a in enumerate(ARMS):
    ax=axes(fig,[.09+(i%2)*.48,.57-(i//2)*.45,.37,.29]);q=f[f.arm==a]
    ax.plot(q.t,q.nuclei,color=COLORS[a],label='Nuclei');ax.plot(q.t,q.cumulative_divisions,color=COLORS[a],ls=':',label='Cumulative divisions')
    ax.set(xlim=(7,600),ylim=(0,230),xlabel='Frame',ylabel='Count',title=LABELS[a]);legend(ax,1)
save(fig,BASE/'figure/supp_S6');plt.close(fig)
