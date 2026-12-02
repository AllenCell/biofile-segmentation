import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch,Rectangle
from matplotlib.ticker import PercentFormatter
from config import *
from lib.core import write
import pandas as pd
import numpy as np
# Load Arial from Windows read-only, if installed.
font=Path('/mnt/c/Windows/Fonts/arial.ttf')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    bold=font.with_name('arialbd.ttf')
    if bold.exists():font_manager.fontManager.addfont(str(bold))
plt.rcParams.update({'font.family':'Arial' if font.exists() else 'Liberation Sans','font.size':7,'axes.titlesize':7,'axes.labelsize':7,'xtick.labelsize':6,'ytick.labelsize':6,'legend.fontsize':7,'axes.linewidth':.5,'lines.linewidth':.8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.dpi':300})
def csv(n):return pd.read_csv(DATA/n)
def axes(fig,rect):return fig.add_axes(rect)
def save(fig,path):
    for ext in ['pdf','svg','png']:fig.savefig(str(path)+'.'+ext,dpi=300,facecolor='white')
def percent(ax):ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
def legend(ax,ncol=2):
    if ax.get_legend_handles_labels()[0]:ax.legend(frameon=False,ncol=ncol,handlelength=1.8,columnspacing=.8,loc='best')
def armstyle(a):return {'color':COLORS[a],'ls':'--' if a.endswith('raw') else '-'}
def letter(fig,label):fig.text(.002,.98,label,fontsize=10,fontweight='bold',va='top')

def draw_a(fig):
    ax=fig.add_axes([.045,.07,.95,.80]);ax.axis('off')
    for y,lab,col in [(.73,'Raw C0, C1',COLORS['bfs_raw']),(.22,'Denoised C0, C1',COLORS['bfs_dn'])]:
        ax.add_patch(Rectangle((.01,y-.15),.17,.3,ec=col,fc='white',lw=1));ax.text(.095,y,lab,ha='center',va='center')
        ax.annotate('',(.29,y),(.18,y),arrowprops=dict(arrowstyle='->',lw=.6))
    ax.add_patch(Rectangle((.29,.06),.25,.84,ec='.3',fc='white',lw=.6));ax.text(.415,.48,'Fine-tuned cpsam\n+ mitotic correction\nsame model / settings',ha='center',va='center')
    for y,lab,col in [(.73,'BFS',COLORS['bfs_dn']),(.22,'HOCT',COLORS['hoct_dn'])]:
        ax.annotate('',(.66,y),(.54,.48),arrowprops=dict(arrowstyle='->',lw=.6))
        ax.add_patch(Rectangle((.66,y-.15),.12,.3,ec=col,fc='white',lw=.8));ax.text(.72,y,lab,ha='center',va='center')
        ax.annotate('',(.85,.48),(.78,y),arrowprops=dict(arrowstyle='->',lw=.6))
    ax.text(.93,.48,'Gold standard\n(hand-annotated)',ha='center',va='center')
    fig.text(.05,.97,'One single-cell-derived mouse organoid  |  2 × 2 preprocessing–tracking ablation',va='top',fontsize=7)

def draw_b(fig):
    man=csv('example_manifest.csv');out=csv('example_outlines.csv');con=csv('example_contrast.csv');ts=list(man.t.unique())
    rows=[('raw','Raw'),('dn','DN')]
    for col,t in enumerate(ts):
        x=.07+col*.233;w=.103
        for row,(inp,rowlabel) in enumerate(rows):
            base=.44 if row==0 else .08
            for plane,yy,hh in [('xy',base,.29),('xz',base,.29)]:
                ax=axes(fig,[x+(0 if plane=='xy' else .109),yy,w,hh]);r=man[(man.input==inp)&(man.t==t)&(man.plane==plane)].iloc[0]
                im=pd.read_csv(DATA/r.csv,header=None).to_numpy();c=con[(con.input==inp)&(con.t==t)].iloc[0]
                ax.imshow(im,cmap='gray',vmin=c.vmin,vmax=c.vmax,extent=[r.x0,r.x1,r.y1,r.y0],aspect='equal')
                oo=out[(out.input==inp)&(out.t==t)&(out.plane==plane)]
                palette=['#66c2a5','#fc8d62','#8da0cb','#e78ac3','#a6d854','#ffd92f']
                for (k,co),q in oo.groupby(['label','contour']):ax.plot(q.x,q.y,lw=.5,color=palette[int(k)%len(palette)])
                ax.set_xticks([]);ax.set_yticks([]);ax.set_xlim(r.x0,r.x1);ax.set_ylim(r.y1,r.y0)
                if plane=='xy':
                    if row==0:ax.set_title(f'T{t} · XY',pad=2,fontsize=7)
                    if col==0:ax.set_ylabel(rowlabel,labelpad=8)
                    if col==3 and row==len(rows)-1:
                        ax.plot([r.x1-13,r.x1-3],[r.y1-4]*2,color='white',lw=1.5);ax.text((r.x0+r.x1)/2,r.y1-12,'10 µm',color='white',ha='center',fontsize=7)
                elif row==0:ax.set_title('XZ'+(' · late' if col==3 else ''),pad=2,fontsize=7)
    fig.text(.07,.985,'Mitosis and late segmentation examples · XY slices with XZ reslices · fine-tuned model + mitotic correction',va='top')

def draw_c(fig):
    pf=csv('seg_per_frame.csv');su=csv('seg_summary.csv')
    ax=axes(fig,[.08,.40,.39,.43]);err=axes(fig,[.08,.22,.39,.12]);bar=axes(fig,[.57,.22,.40,.60])
    for inp in ['dn','raw']:
        col=COLORS['bfs_'+inp];ls='-' if inp=='dn' else '--';q=pf[pf.input==inp]
        ax.plot(q.t,q.f1.rolling(10,min_periods=1).mean(),color=col,ls=ls,label='Denoised' if inp=='dn' else 'Raw')
        err.plot(q.t,q.fp.rolling(10,min_periods=1).mean(),color=col,ls=ls,label='FP')
        err.plot(q.t,-q.fn.rolling(10,min_periods=1).mean(),color=col,ls=ls,alpha=.6)
    ax.set(xlim=(7,600),ylim=(0,1.02),ylabel='Detection F1');ax.set_xticklabels([]);legend(ax);ax.set_title('Centroid matching · 10-frame mean',loc='left')
    err.axhline(0,color='.5',lw=.4);err.set(xlim=(7,600),xticks=[7,100,200,300,400,500,600],xlabel='Frame',ylabel='+FP / −FN');err.set_yticks([-10,0,20]);percent(ax)
    scopes=['interphase','mitotic','late'];width=.12
    for i,inp in enumerate(['dn','raw']):
        for j,metric in enumerate(['f1','precision','recall']):
            vals=[];low=[];high=[]
            for s in scopes:
                r=su[(su.input==inp)&(su.scope==s)].iloc[0];vals.append(r[metric]);low.append(r[metric]-r[metric+'_lo']);high.append(r[metric+'_hi']-r[metric])
            xx=np.arange(3)+(j-1)*.26+(i-.5)*width
            bar.bar(xx,vals,width,color=COLORS['bfs_'+inp],hatch='//' if inp=='raw' else None,linewidth=.3,edgecolor='white')
            bar.errorbar(xx,vals,yerr=[low,high],fmt='none',ecolor='.2',lw=.45,capsize=1)
            for x,v in zip(xx,vals):bar.text(x,.08,['F','P','R'][j],ha='center',fontsize=5,rotation=0)
    bar.set(xticks=np.arange(3),xticklabels=['Interphase','Mitotic','T401–600'],ylim=(0,1.03),ylabel='Pooled score');percent(bar);bar.set_title('Frame-bootstrap 95% CI',loc='left')
    fig.text(.08,.98,'Detection against the curated lineage',va='top')

def draw_d(fig):
    ct=csv('ctc_summary.csv');tr=csv('track_summary.csv');dv=csv('division_summary.csv')
    axs=[axes(fig,r) for r in [[.07,.32,.27,.50],[.43,.32,.32,.50],[.84,.32,.145,.50]]]
    ax=axs[0]
    for i,a in enumerate(ARMS):
        q=ct[(ct.arm==a)&(ct['first']==7)&(ct['last']==600)].iloc[0]
        ax.bar(np.arange(3)+(i-(len(ARMS)-1)/2)*(.76/len(ARMS)),[q.DET,q.TRA,q.LNK],.72/len(ARMS),color=COLORS[a],hatch='//' if a.endswith('raw') else None,label=LABELS[a])
    ax.set(xticks=range(3),xticklabels=['DET','TRA','LNK'],ylim=(0,1.02),ylabel='CTC score');percent(ax);ax.set_title('CTC majority-overlap matching',loc='left')
    ax=axs[1]
    for i,a in enumerate(ARMS):
        q=tr[(tr.arm==a)&tr['first'].isin([x[0] for x in WINDOWS])&tr['last'].isin([x[1] for x in WINDOWS])];q=q[q['last']-q['first']<100].sort_values('first')
        ax.bar(np.arange(6)+(i-(len(ARMS)-1)/2)*(.72/len(ARMS)),q.founder_generation_accuracy,.7/len(ARMS),color=COLORS[a],hatch='//' if a.endswith('raw') else None)
    ax.set(xticks=range(6),xticklabels=['7–100','101–\n200','201–\n300','301–\n400','401–\n500','501–\n600'],ylim=(0,1.02),ylabel='Correct founder\nand generation',xlabel='');percent(ax);ax.set_title('Centroid-based ancestry',loc='left')
    ax=axs[2]
    for i,a in enumerate(ARMS):
        q=dv[(dv.arm==a)&(dv['first']==7)&(dv['last']==600)&(dv.scope=='all')].iloc[0]
        ax.bar(np.arange(2)+(i-(len(ARMS)-1)/2)*(.72/len(ARMS)),[q.precision,q.recall],.7/len(ARMS),color=COLORS[a],hatch='//' if a.endswith('raw') else None)
    ax.set(xticks=[0,1],xticklabels=['P','R'],ylim=(0,1.02),ylabel='Division score');percent(ax);ax.set_title('Divisions',loc='left')
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=len(ARMS),frameon=False,bbox_to_anchor=(.5,-.005))
    fig.text(.07,.98,'Tracking against the resolved curated lineage',va='top')

def tree(ax,arm,full=False):
    df=csv('trees.csv');d=df[df.arm==arm].copy();info=d.set_index('track');kids={}
    for r in d.itertuples():
        if r.parent:kids.setdefault(int(r.parent),[]).append(int(r.track))
    if full:
        # Resolve full truth root from parent links; progenitor begins at T1.
        roots=[int(d.loc[d['first']==1,'track'].iloc[0])]
    else:roots=sorted(d.loc[(d.root_T7!=0)&(d.track==d.root_T7),'track'].astype(int),key=lambda k:(int(info.loc[k,'founder']) or 99,k))
    y={};leaves=[]
    def place(k):
        if k in y:return y[k]
        ch=sorted(kids.get(k,[]),key=lambda v:(info.loc[v,'first'],v))
        if ch:y[k]=np.mean([place(c) for c in ch])
        else:y[k]=len(leaves);leaves.append(k)
        return y[k]
    for r in roots:place(r)
    for k,v in y.items():
        r=info.loc[k];col=FOUNDER_COLORS.get(int(r.founder),'#888888') if full or r.founder else '#888888';start=max(1 if full else 7,r['first']);end=min(600,r['last'])
        ax.plot([start,end],[v,v],color=col,lw=.4)
        ch=kids.get(k,[])
        if ch:
            ax.plot([end,end],[min(y[c] for c in ch),max(y[c] for c in ch)],color=col,lw=.35)
            for c in ch:ax.plot([end,info.loc[c,'first']],[y[c],y[c]],color=FOUNDER_COLORS.get(int(info.loc[c,'founder']),'#888888'),lw=.35)
        elif end<600:ax.plot([end,end],[v-.4,v+.4],color=col,lw=.4)
        if full and r.open_point:ax.plot(end,v,'o',ms=4,mfc='none',mec='#b000b0',mew=.7)
    ax.set(xlim=(1 if full else 7,600),xticks=[1 if full else 7,100,200,300,400,500,600],ylim=(-2,len(leaves)+1),yticks=[],xlabel='Frame');ax.invert_yaxis();ax.spines['left'].set_visible(False)
    alive=d[(d['first']<=600)&(d['last']>=600)];drawn=sum(int(k) in y for k in alive.track)
    ax.set_title(('Curated reference' if arm=='truth' else LABELS[arm]+' · automated')+f'\n{len(alive)-drawn}/{len(alive)} T600 nuclei outside tree',loc='left')

def draw_e(fig):
    for i,a in enumerate(['truth','bfs_dn','hoct_raw']):tree(axes(fig,[.065+i*.32,.22,.28,.53]),a)
    fig.text(.065,.99,'Ancestry from T7 roots',va='top')
    for i,k in enumerate([1,2,3,4]):fig.text(.38+i*.12,.99,f'Founder {k}',color=FOUNDER_COLORS[k],va='top',fontsize=6)
    fig.text(.88,.99,'Unassigned',color='#888888',va='top',fontsize=6)

def draw_f(fig):
    pf=csv('stability.csv');dist=csv('stability_tracks.csv');su=csv('stability_summary.csv');axs=[axes(fig,r) for r in [[.07,.32,.27,.50],[.42,.32,.25,.50],[.76,.32,.22,.50]]]
    for i,a in enumerate(ARMS):
        q=pf[pf.arm==a];axs[0].plot(q.t,q.cumulative_orphans,**armstyle(a),label=LABELS[a]);x=np.sort(dist[dist.arm==a].length)
        axs[1].step(x,np.arange(1,len(x)+1)/len(x),where='post',**armstyle(a))
        v=su[su.arm==a].iloc[0];axs[2].bar(i,v.reach_fraction,color=COLORS[a],hatch='//' if a.endswith('raw') else None);axs[2].text(i,v.reach_fraction+.025,f'{v.reach_fraction:.0%}',ha='center',fontsize=6)
    axs[0].set(xlim=(7,600),xticks=[7,100,200,300,400,500,600],xlabel='Frame',ylabel='Orphan starts');axs[1].set(xlabel='Track span (frames)',ylabel='Cumulative fraction',xlim=(0,np.ceil(dist.length.max()/50)*50),ylim=(0,1.02));percent(axs[1]);axs[2].set(xticks=range(len(ARMS)),xticklabels=[SHORT[a] for a in ARMS],ylim=(0,1),ylabel='T600 nuclei\nreaching T7');percent(axs[2])
    fig.text(.07,.99,'Tracking stability · independent of curated truth',va='top')

def draw_g(fig):
    c=csv('cost.csv');ax=axes(fig,[.07,.27,.25,.54]);mem=axes(fig,[.43,.27,.23,.54]);sample=axes(fig,[.76,.27,.22,.54])
    for i,a in enumerate(ARMS):
        r=c[(c.arm==a)&(c.stage=='tracking')].iloc[0];ax.bar(i,r.wall_s/60,color=COLORS[a],hatch='//' if a.endswith('raw') else None)
        mem.bar(i-.17,r.peak_ram_gb,.3,color=COLORS[a]);mem.bar(i+.17,r.gpu_gb,.3,color=COLORS[a],hatch='...')
    labs=[SHORT[a] for a in ARMS];ax.set(xticks=range(len(ARMS)),xticklabels=labs,ylabel='Tracking time (min)',ylim=(0,8));mem.set(xticks=range(len(ARMS)),xticklabels=labs,ylabel='Peak memory (GiB)');mem.set_title('Solid: RAM · dotted: GPU',fontsize=6,loc='left')
    for i,inp in enumerate(['raw','dn']):
        r=c[(c.arm=='bfs_'+inp)&(c.stage=='segmentation_sample')].iloc[0];d=c[(c.arm=='bfs_dn')&(c.stage=='denoise_sample')].iloc[0]
        if np.isfinite(r.wall_s):sample.bar(i,r.wall_s/60,color=COLORS['bfs_'+inp])
        if inp=='dn' and np.isfinite(d.wall_s):sample.bar(i,d.wall_s/60,bottom=r.wall_s/60 if np.isfinite(r.wall_s) else 0,color='.65',label='Denoise')
    sample.set(xticks=[0,1],xticklabels=['Raw','Denoised'],ylabel='40-frame sample (min)');sample.set_title('T1–20 + T581–600',fontsize=6,loc='left');legend(sample,1)
    if not np.isfinite(c.loc[c.stage=='denoise_sample','wall_s']).all():sample.text(.5,.8,'Denoise cost\nnot measured',transform=sample.transAxes,ha='center',fontsize=6)
    fig.text(.07,.99,'Measured computational cost · 600-frame tracking and separate 40-frame preprocessing sample',va='top')
    fig.text(.07,.035,'BFS re-runs lacked idle-GPU waits; full-run timings are descriptive. Controlled preprocessing samples are not extrapolated.',fontsize=6)
DRAW={c:globals()['draw_'+c] for c in 'abcdefg'}
HEIGHTS={'a':16,'b':50,'c':39,'d':39,'e':40,'f':30,'g':31}
