import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
rows=[];tracks=[];divs=[];summary=[]
for arm in ARMS:
    f,l=cached(arm);p=parent_dict(l);kids=children(p)
    # Unfiltered tracks for ground-truth-free stability; no minimum-volume gate.
    f=f[f.t.between(7,600)];anchors={int(k):int(k) for k in f.loc[f.t==7,'track']}
    active=set(f.track);births=f.sort_values('t').groupby('track').first();spans=make_lineage(f,p)
    for r in spans.itertuples():
        ks=kids.get(r.track,[]);original=l[l.track==r.track].iloc[0]
        cycle=original['last']-original['first']+1 if p[r.track] and len(kids.get(p[r.track],[]))>=2 and len(ks)>=2 and original['first']>=7 else np.nan
        tracks.append(dict(arm=arm,track=r.track,first=r.first,last=r.last,length=r.last-r.first+1,observed_frames=int((f.track==r.track).sum()),left_censored=original['first']<=7,right_censored=r.last==600,orphan=original['first']>7 and not p[r.track],cycle_frames=cycle))
    events=division_events(f,l)
    for e in events:
        vols=births.loc[e['children'],'volume_um3'];mother=f[(f.track==e['mother'])&(f.t<e['birth'])&(f.t>=e['birth']-3)]
        divs.append(dict(arm=arm,mother=e['mother'],birth=e['birth'],daughters=len(e['children']),balance=vols.min()/vols.max(),conservation=vols.sum()/mother.volume_um3.median() if len(mother) else np.nan))
    orphan_starts=l[(l['first']>7)&(l.parent==0)]['first'].value_counts()
    for t in range(7,601):
        rows.append(dict(arm=arm,t=t,nuclei=int((f.t==t).sum()),orphans=int(orphan_starts.get(t,0)),cumulative_orphans=int(orphan_starts[orphan_starts.index<=t].sum()),divisions=sum(e['birth']==t for e in events),cumulative_divisions=sum(e['birth']<=t for e in events)))
    at=f[f.t==600];reaching=sum(bool(ancestry(k,p,anchors)[2]) for k in at.track);x=pd.DataFrame(tracks).query('arm==@arm')
    summary.append(dict(arm=arm,n_tracks=len(x),orphan_total=int(x.orphan.sum()),median_length=x.length.median(),short_track_fraction=(x.length<=10).mean(),n_T600=len(at),reaching_T7=reaching,reach_fraction=reaching/len(at),divisions=len(events),median_cycle_frames=x.cycle_frames.median()))
# Panel f (v9): short tracks by the window they start in; a track starting after T590 cannot last more than 10 frames
# inside the movie, so it is left out.
st=pd.DataFrame(tracks);win=[dict(arm=a,first=lo,last=hi,n_tracks=len(q),n_short=int((q.length<=10).sum()),short_fraction=(q.length<=10).mean()) for a in ARMS for lo,hi in SHORT_WINDOWS for q in [st[(st.arm==a)&st['first'].between(lo,hi)]]]
write(pd.DataFrame(win),'stability_short_windows.csv')
write(pd.DataFrame(rows),'stability.csv');write(pd.DataFrame(tracks),'stability_tracks.csv');write(pd.DataFrame(divs),'stability_divisions.csv');write(pd.DataFrame(summary),'stability_summary.csv')
print(pd.DataFrame(summary).to_string(index=False))
