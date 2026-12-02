"""Division-focused revision. All plotted measurements come from data/*.csv."""
from lib.plotting import *
from matplotlib.ticker import MultipleLocator

def percent(ax):
 ax.set_yticks(np.arange(0,1.01,.1));ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.tick_params(axis='y',pad=2)

METRIC_CMAP = plt.get_cmap('RdYlGn')
def metric_text_color(value):
 r,g,b,_=METRIC_CMAP(float(value))
 channels=np.array([r,g,b]);linear=np.where(channels<=.04045,channels/12.92,((channels+.055)/1.055)**2.4)
 luminance=float(linear @ np.array([.2126,.7152,.0722]))
 return '#111111' if luminance>.179 else 'white'

def score_grid(ax):
 ax.set_axisbelow(True)
 ax.grid(axis='y',which='major',linestyle='--',linewidth=.5,color='#777777',alpha=.65)

def draw_c(fig):
 pf=csv('goldmask_per_frame.csv');gc=csv('gold_ctc.csv').set_index('arm');su=csv('goldmask_summary.csv').set_index('arm');lo,hi=GOLD_MASK_FRAMES;floor=.9
 ax=axes(fig,[.075,.35,.33,.47]);low=[]
 for a in ARMS:
  q=pf[pf.arm==a].sort_values('t');m=q.f1.rolling(10,min_periods=1).mean();ax.plot(q.t,m,**armstyle(a),label=LABELS[a]);low+=[(v,int(t),a) for t,v in zip(q.t,m) if v<floor]
 ax.set(xlim=(lo,hi),xlabel='Frame',ylabel='Detection F1',xticks=[lo,50,100,150,200,hi]);percent(ax);ax.set_yticks(np.arange(floor,1.001,.02));ax.set_ylim(floor,1);score_grid(ax)
 if low:
  v,t,a=min(low);ts=[x[1] for x in low]
  text=f'T{t} below 90% ({v:.0%})' if min(ts)==max(ts) else f'T{min(ts)}–{max(ts)} below 90%; lowest {v:.0%}'
  ax.annotate(text,xy=(t,floor),xytext=(t+12,floor+.008),ha='left',va='bottom',arrowprops=dict(arrowstyle='->',lw=.4,color='.3'))
 ax.set_title('Tracking outputs · gold masks · 10-frame mean',loc='left')
 ax=axes(fig,[.50,.35,.48,.47]);ctc=['DET','TRA','LNK','CT','TF','BC2','CCA'];det=['precision','recall','f1']
 vals=np.hstack([gc.loc[ARMS,ctc].to_numpy(float),np.full((len(ARMS),1),np.nan),su.loc[ARMS,det].to_numpy(float)])
 cmap=METRIC_CMAP.copy();cmap.set_bad('white');ax.imshow(np.ma.masked_invalid(vals),vmin=0,vmax=1,cmap=cmap,aspect='auto')
 for i in range(len(ARMS)):
  for j in range(vals.shape[1]):
   if np.isfinite(vals[i,j]):ax.text(j,i,f'{vals[i,j]*100:.1f}',ha='center',va='center',fontsize=7,color=metric_text_color(vals[i,j]))
 labels=['DET','TRA','LNK','CT','TF','BC(2)','CCA','','Prec.','Recall','F1']
 ax.set(xticks=range(len(labels)),xticklabels=labels,yticks=range(len(ARMS)),yticklabels=[ROWLABEL[a] for a in ARMS]);ax.tick_params(length=0,pad=3)
 for x0,x1,text in [(-.5,len(ctc)-.5,'CTC metrics · gold lineage'),(len(ctc)+.5,vals.shape[1]-.5,'Detection · gold masks')]:
  ax.text((x0+x1)/2,-.62,text,ha='center',va='bottom')
 ax.spines[['left','bottom']].set_visible(False)
 handles,labels=fig.axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.51,.01),ncol=len(ARMS),frameon=False)
 fig.text(.075,.98,f'Detection and tracking against the gold annotation, T{lo}–{hi} · heatmap scores in %, red: low, green: high',va='top')

def stacked_labels(values,gap):
 """Label heights at least `gap` apart, in the order of the values, kept inside 0-1.05."""
 order=np.argsort(values);ys=np.array(values,float)[order]
 for k in range(1,len(ys)):ys[k]=max(ys[k],ys[k-1]+gap)
 ys-=max(0,ys[-1]-1.05);out=np.empty(len(ys));out[order]=ys
 return out

# V5 presentation: shared curated initialization is display-only. Scoring unchanged.
def draw_d(fig):
 wd=csv('gold_division_windows.csv');end=GOLD_DIV_WINDOWS[-1][1];held=[w for w in GOLD_DIV_WINDOWS if w[2]=='held_out'][0]
 ax=axes(fig,[.075,.30,.42,.50])
 ax.axvspan(time_x(held[0],end),time_x(held[1],end),color='#f6f6f6',zorder=-2.5);ax.text(time_x(held[1],end)-.01,1.095,'held out\nfrom fine-tuning',ha='right',va='top',linespacing=.95)
 for a in ARMS:
  q=wd[wd.arm==a].sort_values('first');ax.plot([time_x((r['first']+r['last'])/2,end) for _,r in q.iterrows()],q.f1,marker='o',ms=2.5,**armstyle(a),label=LABELS[a])
 for lo,hi,_ in GOLD_DIV_WINDOWS:
  q=wd[(wd['first']==lo)&(wd['last']==hi)].set_index('arm').loc[ARMS];x=time_x((lo+hi)/2,end);ys=stacked_labels(q.f1.to_numpy(),.125)
  for a,y in zip(ARMS,ys):
   ax.plot([x,x+.028],[q.loc[a,'f1'],y],color=COLORS[a],lw=.3)
   ax.text(x+.031,y,f'{int(q.loc[a,"fp"])}',color=COLORS[a],ha='left',va='center')
 ax.set(ylim=(0,1.1),ylabel='Division F1 (gold)');time_axis(ax,end);percent(ax);ax.set_yticks(np.arange(0,1.01,.2));score_grid(ax)
 ax.set_title('Division F1 · window midpoints · labels: false calls',loc='left')
 gf=csv('gold_founders.csv');rv=csv('founder_reviewed.csv');rv=rv[rv.reference=='reviewed'].set_index('arm');ts=GOLD_FOUNDER_FRAMES
 ax=axes(fig,[.62,.30,.36,.50])
 vals=np.array([[gf[(gf.arm==a)&(gf.t==t)].fraction.iloc[0] for t in ts]+[np.nan,rv.loc[a,'fraction']] for a in ARMS])
 cmap=METRIC_CMAP.copy();cmap.set_bad('white');ax.imshow(np.ma.masked_invalid(vals),vmin=0,vmax=1,cmap=cmap,aspect='auto')
 for i in range(len(ARMS)):
  for j in range(vals.shape[1]):
   if np.isfinite(vals[i,j]):ax.text(j,i,f'{100*vals[i,j]:.1f}%',ha='center',va='center',fontsize=7,color=metric_text_color(vals[i,j]))
 n_gold=gf[gf.arm==ARMS[0]].set_index('t').n_gold;n_rev=int(rv.n_truth.iloc[0])
 ax.set(xticks=range(vals.shape[1]),xticklabels=[f'T{t}\n{int(n_gold[t])}' for t in ts]+['',f'T300\n{n_rev}'],yticks=range(len(ARMS)),yticklabels=[ROWLABEL[a] for a in ARMS],xlabel='Frame · reference nuclei');ax.tick_params(length=0,pad=3);ax.spines[['left','bottom']].set_visible(False)
 for x0,x1,text in [(-.5,len(ts)-.5,'Gold lineage'),(len(ts)+.5,len(ts)+1.5,'Reviewed')]:ax.text((x0+x1)/2,-.62,text,ha='center',va='bottom')
 ax.set_title('Founder accuracy',loc='left',pad=11)
 fig.text(.075,.98,'Division calling against the gold divisions, founder ancestry against the gold lineage and the reviewed T300 founders',va='top')

def time_x(t,end=600):
 return (float(t)-1)/6*.12 if t<=7 else .12+(float(t)-7)/(end-7)*.88

def time_axis(ax,end=600):
 ticks=[1,7]+list(range(100,end+1,100))
 ax.set(xlim=(0,1),xticks=[time_x(t,end) for t in ticks],xticklabels=ticks,xlabel='Frame')
 for t in range(100,end+1,100):ax.axvline(time_x(t,end),color='.85',lw=.4,ls=':',zorder=-3)
 ax.axvspan(0,.12,color='#eeeeee',zorder=-2)

from functools import lru_cache
@lru_cache(None)
def tree_tables():
 return pd.concat([csv('trees.csv'),csv('gold_trees_display.csv')],ignore_index=True),pd.concat([csv('founder_anchors.csv'),csv('gold_founder_anchors.csv')],ignore_index=True)

@lru_cache(None)
def family_bands():
 trees,aa=tree_tables();sizes={f:1 for f in founder_order()}
 for arm in ['gold']+ARMS:
  d=trees[trees.arm==arm].set_index('track');kids={}
  roots=aa[(aa.arm==arm)&aa.matched]
  for k,r in d.iterrows():kids.setdefault(int(r.parent),[]).append(int(k))
  def count(k):return sum(count(c) for c in kids.get(k,[])) if kids.get(k) else 1
  for r in roots.itertuples():sizes[r.founder]=max(sizes[r.founder],count(int(r.arm_track)))
 bands={};start=0
 for f in founder_order():
  height=sizes[f]+6;bands[f]=(start,height);start+=height+5
 return bands,start

def founder_order():
 d=csv('trees.csv');d=d[d.arm=='truth'].set_index('track');aa=csv('founder_anchors.csv');aa=aa[aa.arm=='truth'];anchors=dict(zip(aa.arm_track.astype(int),aa.founder.astype(int)))
 kids={}
 for k,r in d.iterrows():kids.setdefault(int(r.parent),[]).append(int(k))
 def descendants(k):
  if k in anchors:return [anchors[k]]
  groups=[descendants(c) for c in kids.get(k,[])];groups=[g for g in groups if g]
  return [f for g in sorted(groups,key=min) for f in g]
 return descendants(int(csv('progenitor_roots.csv').iloc[0].root))

def progenitor_tree(ax,arm,end=600,calls=None):
 alltrees,anchors=tree_tables();d=alltrees[(alltrees.arm==arm)&(alltrees['first']<=end)].set_index('track');truth=alltrees[alltrees.arm=='truth'].set_index('track')
 aa=anchors[(anchors.arm==arm)&anchors.matched];roots=dict(zip(aa.founder.astype(int),aa.arm_track.astype(int)));order=founder_order();bands,total_height=family_bands();positions={f:bands[f][0]+bands[f][1]/2 for f in order}
 kids={}
 for k,r in d.iterrows():
  if r.parent in d.index and k not in roots.values():kids.setdefault(int(r.parent),[]).append(int(k))
 y={}
 for f in order:
  if f not in roots:continue
  local={};leaves=[]
  def place(k):
   ch=sorted(kids.get(k,[]),key=lambda c:(d.loc[c,'first'],c))
   if ch:local[k]=float(np.mean([place(c) for c in ch]))
   else:local[k]=len(leaves);leaves.append(k)
   return local[k]
  root=roots[f];place(root)
  start,height=bands[f]
  for k,v in local.items():y[k]=start+3+(v+.5)/max(len(leaves),1)*(height-6)
  positions[f]=y[root]
 def tx(t):return time_x(t,end)
 for k,v in y.items():
  r=d.loc[k];stop=min(end,int(r['last']));birth=max(7,int(r['first']));col=FOUNDER_COLORS.get(int(r.founder),'#888888')
  if stop<7:continue
  ax.plot([tx(birth),tx(stop)],[v,v],color=col,lw=.25)
  ch=kids.get(k,[])
  if ch:
   ax.plot([tx(stop)]*2,[min(y[c] for c in ch),max(y[c] for c in ch)],color=col,lw=.30)
   for c in ch:ax.plot([tx(stop),tx(d.loc[c,'first'])],[y[c]]*2,color=col,lw=.30)
  elif stop<end:ax.plot(tx(stop),v,'|',color=col,ms=.5)
 # Exact curated T1–7 topology, shared for visual alignment, never added to scores.
 ta=anchors[anchors.arm=='truth'];tk=dict(zip(ta.arm_track.astype(int),ta.founder.astype(int)));skids={};sy={k:positions[f] for k,f in tk.items()}
 for k in tk:
  while int(truth.loc[k,'parent']) in truth.index:
   parent=int(truth.loc[k,'parent']);skids.setdefault(parent,set()).add(k);k=parent
 def scaffold_y(k):
  if k not in sy:sy[k]=float(np.mean([scaffold_y(c) for c in skids[k]]))
  return sy[k]
 root=int(csv('progenitor_roots.csv').iloc[0].root);scaffold_y(root)
 ax.axvline(.12,color='.65',lw=.4,ls=':')
 for k,v in sy.items():
  r=truth.loc[k];stop=min(7,int(r['last']));col=FOUNDER_COLORS.get(tk.get(k,0),'black')
  ax.plot([tx(r['first']),tx(stop)],[v,v],color=col,lw=.7)
  ch=list(skids.get(k,[]))
  if ch:
   ax.plot([tx(stop)]*2,[min(sy[c] for c in ch),max(sy[c] for c in ch)],color=col,lw=.6)
   for c in ch:ax.plot([tx(stop),tx(truth.loc[c,'first'])],[sy[c]]*2,color=FOUNDER_COLORS.get(tk.get(c,0),'black'),lw=.6)
 ax.plot(0,sy[root],'o',color='black',ms=2,clip_on=False)
 if calls is not None:
  for c in calls.itertuples():
   if c.mother in y and c.mother in d.index:
    x=tx(min(end,int(d.loc[c.mother,'last'])))
    if c.kind=='missed':ax.plot(tx(min(end,int(c.birth))),y[c.mother],'x',ms=2.6,color='#d62728',mew=.7,zorder=6)
    elif c.kind=='matched':ax.plot(x,y[c.mother],'o',ms=2.2,mfc='black',mec='black',mew=.4,zorder=5)
    else:ax.plot(x,y[c.mother],'o',ms=2.4,mfc='white',mec='#d62728',mew=.6,zorder=5)
 ax.set(ylim=(total_height,-3),yticks=[]);time_axis(ax,end);ax.spines['left'].set_visible(False)
 ax.set_title('Gold lineage' if arm=='gold' else LABELS[arm],loc='left',fontsize=7)
 if arm=='gold':
  gx=time_x(GOLD_MASK_FRAMES[1],end);ax.axvspan(gx,1,color='#e6e6e6',zorder=-2.5)
 alive=d[(d['first']<=end)&(d['last']>=end)];outside=sum(k not in y for k in alive.index)
 return outside,len(alive),len(y)

def draw_e(fig):
 calls=csv('gold_division_calls.csv')
 for row,arms in enumerate([['gold','bfs_dn','bfs_raw'],['gold','hoct_dn','hoct_raw']]):
  for col,arm in enumerate(arms):
   ax=axes(fig,[.075+col*.315,.57 if row==0 else .155,.27,.31]);progenitor_tree(ax,arm,600,None if arm=='gold' else calls[calls.arm==arm])
 key=axes(fig,[.075,.004,.92,.03]);key.axis('off');key.set(xlim=(0,1),ylim=(0,1))
 key.plot([.004],[.5],'o',ms=3,mfc='black',mec='black');key.text(.014,.5,'Division matching a gold division',va='center')
 key.plot([.255],[.5],'o',ms=3,mfc='white',mec='#d62728',mew=.7);key.text(.265,.5,'False division (no gold division)',va='center')
 key.plot([.50],[.5],'x',ms=3.4,color='#d62728',mew=.8);key.text(.51,.5,'Gold division missed',va='center')
 key.text(.665,.5,'Scored T13–400 · colour: founder at T7',va='center')
 key2=axes(fig,[.075,.034,.92,.03]);key2.axis('off');key2.set(xlim=(0,1),ylim=(0,1))
 key2.add_patch(Rectangle((.004,.2),.012,.6,color='#e6e6e6'));key2.text(.022,.5,f'Gold lineage after T{GOLD_MASK_FRAMES[1]}: BFS denoised tracking of the matched gold nuclei; not hand-corrected, a visual reference, not scored',va='center')
 fig.text(.075,.99,'Full lineage · gold lineage and each arm\'s own tracking · matched time axes and founder-family order',va='top')
 fig.text(.075,.955,'Grey: shared T1–7 context for display only; tracking links from T7, gold links from T12. Family space follows branching complexity.',fontsize=7)

def draw_f(fig):
 pf=csv('stability.csv');sw=csv('stability_short_windows.csv');ax=axes(fig,[.09,.29,.40,.49]);ln=axes(fig,[.61,.29,.37,.49])
 for a in ARMS:
  q=pf[pf.arm==a];ax.plot(q.t,q.cumulative_orphans,**armstyle(a))
  w=sw[sw.arm==a].sort_values('first');ln.plot((w['first']+w['last'])/2,w.short_fraction,marker='o',ms=2.5,**armstyle(a))
 ax.set(xlim=(7,600),xticks=[7,200,400,600],xlabel='Frame',ylabel='Cumulative orphan starts',ylim=(0,None));ax.yaxis.set_major_locator(MultipleLocator(25));score_grid(ax)
 ln.set(xlim=(7,600),xticks=[7,100,200,300,400,500,600],ylim=(0,.6),xlabel='Frame the track starts in (100-frame windows)',ylabel='Tracks lasting ≤10 frames');ln.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));score_grid(ln)
 fig.text(.075,.98,'Track fragmentation · T7–600',va='top')

def draw_g(fig):
 c=csv('cost.csv');labs=[SHORT[a] for a in ARMS]
 for j,(col,scale,label) in enumerate([('wall_s',60,'Tracking time (min)'),('peak_ram_gb',1,'Peak RAM (GiB)'),('gpu_gb',1,'GPU memory above\nidle (GiB)')]):
  ax=axes(fig,[.09+j*.32,.29,.24,.49])
  for i,a in enumerate(ARMS):
   r=c[(c.arm==a)&(c.stage=='tracking')].iloc[0];v=r[col]/scale
   if not np.isfinite(v):ax.text(i,0,'n/a',ha='center',va='bottom',fontsize=7,color='.4');continue
   ax.bar(i,v,color=COLORS[a],hatch='//' if a.endswith('raw') else None);ax.text(i,v,f'{v:.1f}',ha='center',va='bottom',fontsize=7)
  ax.set(xticks=range(len(ARMS)),xticklabels=labs,ylabel=label);ax.margins(y=.25)
 fig.text(.075,.98,'Recorded tracking resources · full 600-frame timelapse',va='top')

DRAW=dict(a=draw_a,b=draw_b,c=draw_c,d=draw_d,e=draw_e,f=draw_f,g=draw_g)
HEIGHTS={'a':16,'b':26,'c':40,'d':44,'e':124,'f':36,'g':34}
