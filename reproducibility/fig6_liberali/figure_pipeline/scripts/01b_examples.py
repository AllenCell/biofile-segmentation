import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
from skimage.measure import find_contours
f=pd.read_csv(DATA/'seg_per_frame.csv');pv=f.pivot(index='t',columns='input',values='fragments');diff=pv.raw-pv.dn
# Inspect specified late interval first, and use objectively maximal late difference if equal.
late=int(diff.loc[414:416].abs().idxmax())
if diff.loc[414:416].abs().max()==0:late=int(diff.loc[401:600].idxmax())
centres={12:(16,250,190),13:(16,250,190),14:(16,250,190),late:(13,304,255)}
if late not in [414,415,416]:
    tr,_=cached('truth');a=tr[tr.t==late].reset_index(drop=True)
    pr=pd.read_parquet(DATA/'cache/seg_raw.parquet');pr=pr[(pr.t==late)&(pr.volume_um3>=100)].reset_index(drop=True)
    pairs=assign_points(a[XYZ],pr[XYZ]);matched={j for i,j,d in pairs};fps=pr.loc[~pr.index.isin(matched)]
    if len(fps):
        dd=cdist(fps[XYZ],a[XYZ]);j=dd.min(axis=1).argmin();centre=a.iloc[dd[j].argmin()][XYZ].to_numpy(float)/SCALE_UM
        centres[late]=tuple(centre)
manifest=[];norm=[];outline=[]
for t,c in centres.items():
    z,y,x=c;zz=int(round(z));yy=int(round(y));half=32
    for inp in ['raw','dn']:
        im=tifffile.imread(image_path(inp,t));mask=tifffile.imread(seg_path(inp,t))
        x0=max(0,int(round(x-half/.26)));x1=min(im.shape[2],int(round(x+half/.26)))
        y0=max(0,int(round(y-half/.26)));y1=min(im.shape[1],int(round(y+half/.26)))
        z0=max(0,int(round(z-half/2)));z1=min(im.shape[0],int(round(z+half/2)))
        for plane,img,lab,ext in [('xy',im[zz,y0:y1,x0:x1],mask[zz,y0:y1,x0:x1],(x0*.26,x1*.26,y1*.26,y0*.26)),('xz',im[z0:z1,yy,x0:x1],mask[z0:z1,yy,x0:x1],(x0*.26,x1*.26,z1*2,z0*2))]:
            name=f'crop_{inp}_T{t}_{plane}.csv';pd.DataFrame(img).to_csv(DATA/name,index=False,header=False)
            for k in np.unique(lab):
                if not k:continue
                for ci,poly in enumerate(find_contours(lab==k,.5)):
                    for n,(v,u) in enumerate(poly):outline.append(dict(input=inp,t=t,plane=plane,label=int(k),contour=ci,n=n,x=ext[0]+(u+.5)*.26,y=ext[3]+(v+.5)*(.26 if plane=='xy' else 2)))
            manifest.append(dict(input=inp,t=t,plane=plane,csv=name,x0=ext[0],x1=ext[1],y1=ext[2],y0=ext[3],centre_z=z,centre_y=y,centre_x=x,source_image=str(image_path(inp,t)),source_mask=str(seg_path(inp,t))))
        norm.append(dict(input=inp,t=t,vmin=float(np.percentile(im,1)),vmax=float(np.percentile(im,99.9))))
write(pd.DataFrame(manifest),'example_manifest.csv');write(pd.DataFrame(norm),'example_contrast.csv');write(pd.DataFrame(outline),'example_outlines.csv')
# ROI calibration recomputed from source volumes, with no source writes.
roi=[]
for t in [10,100,200,300,400,500,600]:
    a=tifffile.imread(image_path('dn',t));b=tifffile.imread(image_path('raw',t));frac=(a>=1500).mean()
    roi.append(dict(t=t,denoised_threshold=1500,foreground_fraction=frac,raw_equivalent=np.quantile(b,1-frac),raw_selected=75))
write(pd.DataFrame(roi),'roi_calibration.csv')
cal=[];truth,_=cached('truth')
for cp in [0,1,2]:
    for t in [150,350,550]:
        path=ABL/f'cal_raw_cp{cp}_t{t}'/SEG_SUFFIX/f'fused.ome_S0_C0_T{t:04d}_cp_masks.tif'
        if not path.exists():continue
        b=mask_stats(path,t);b=b[b.volume_um3>=100];a=truth[truth.t==t];tp=len(match_frame(a,b));fp=len(b)-tp;fn=len(a)-tp
        cal.append(dict(input='raw',cellprob=cp,t=t,tp=tp,fp=fp,fn=fn,**prf(tp,fp,fn)))
write(pd.DataFrame(cal),'cellprob_calibration.csv')
print('late example',late,'centre',centres[late],flush=True)
