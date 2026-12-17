"""REAL02 with the stored reference (A) and with a reference estimated from the other object frames, without vh (B). See ANALYSIS_PLAN.md.  python 61_w9_real02.py"""
import sys, json, importlib.util, numpy as np, pandas as pd, h5py; from pathlib import Path
from scipy.io import loadmat; from scipy.ndimage import label; from scipy.stats import spearmanr
sys.argv=['52']; H=Path(__file__).resolve(); sp=importlib.util.spec_from_file_location('m',H.with_name('52_w9_own_tank.py')); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
ROOT=H.parents[1]; OUT=ROOT/'04_runs/EAG_W9_real02'; R=m.R; st=json.load(open(m.OUT/'settings.json')); rng=np.random.default_rng(20261214)
with h5py.File(ROOT/'04_runs/EAG_X1/protocol16.mat') as f: inj=np.asarray(f['inj_pairs']).T.astype(int); meas=np.asarray(f['meas_pairs']).transpose(2,1,0).astype(int)
def pair(a,b): a,b=sorted((a-1,b-1)); return a if b==a+1 else 15
IX={(pair(*inj[i]),pair(*meas[i,j])):13*i+j for i in range(16) for j in range(13)}; order=np.array([IX[(a,b)] for a,b in zip(m.ci,m.cj)]); assert len(set(order))==208
def load(n):
    C=[]
    if n=='REAL01':
        for c in range(1,23):
            with h5py.File(ROOT/f'01_data_real/REAL01_TBD/{c:02d}.mat') as f: vh,vi=(np.asarray(f[k]).ravel() for k in('vh','vi_clean'))
            C.append((c,vh,vi,np.loadtxt(ROOT/f'01_data_real/REAL01_TBD/_debug_manual_gt/case_{c:02d}/gt_mask_64.csv',delimiter=',')>.5,'n/a'))
    else:
        for c in range(1,80): d=loadmat(ROOT/f'01_data_real/REAL02_Deng_79/eit_real_{c:02d}.mat'); C.append((c,d['vh_clean'].ravel().astype(float),d['vi_clean'].ravel().astype(float),d['gt_mask_64']>.5,str(d['material_group'][0])))
    return C
g=(np.arange(64)+.5)/64*2*R-R
def comps(gt):
    L,n=label(gt,np.ones((3,3))); out=[]
    for q in range(1,n+1):
        i,j=np.where(L==q)
        if len(i)>=8: out.append(np.c_[g[j],-g[i]])
    return out
def T(p,k,fl): a=2*np.pi*k/16; p=p*[-1,1] if fl else p; return p@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
PX=m.PX; D2=lambda P:((PX[:,None]-P[None])**2).sum(-1).min(1)
class Obj:
    def __init__(s,cs,img):
        d=np.array([D2(c) for c in cs]); near=d.argmin(0); s.o=[]
        for q,c in enumerate(cs):
            ins=d[q]<.13**2*2
            s.o.append((c.mean(0),near==q,np.sign(img[ins].mean()) or 1.,ins))
    def loc(s,img):
        r=[]
        for c,reg,sg,_ in s.o:
            v=np.where(reg,sg*img,-np.inf); pk=v.max(); q=v>=.5*pk if pk>0 else reg; w=np.where(pk>0,v[q],1.); r.append((PX[q]*np.asarray(w).reshape(-1,1)).sum(0)/np.sum(w))
        return np.array(r)
    def err(s,img): return np.array([np.hypot(*(p-o[0])) for p,o in zip(s.loc(img),s.o)])
fem=m.FEM(.25); V0=fem.V()[m.ci,m.cj]; Jp=m.setup(fem); im=m.Imager(Jp,st['prior_length_cm'],st['prior_sd']); full=np.ones(208,bool); vf=im.var(full); MK=[(f,k,e,m.keep(e)) for f,k,e in m.MASKS]; VM=[im.var(q[3]) for q in MK]
def sim(gt,q):
    c=fem.c; j=np.clip(((c[:,0]+R)/(2*R)*64).astype(int),0,63); i=np.clip(((R-c[:,1])/(2*R)*64).astype(int),0,63); sg=np.ones(len(c)); sg[gt[i,j]]=q; return np.log(np.abs((fem.D@fem.u(sg)[fem.n:]).T)[m.ci,m.cj]/V0)
def noref(C):
    L={c:np.log(vi[order])-sim(gt,1e4 if 'metal_c' in mt else 1e-4) for c,_,vi,gt,mt in C if 'mixed' not in mt}; L={c:v-np.median(v) for c,v in L.items()}; out=[]
    for c,vh,vi,gt,mt in C: r=np.empty(208); r[order]=np.exp(np.median([v for q,v in L.items() if q!=c],0)); out.append((c,r,vi,gt,mt))
    return out
D0=load('REAL02'); SETS={'A stored vh':D0,'B without vh':noref(D0)}; load=lambda n:SETS[n]
h=D0[0][1][order]; b=np.array([c[1][order] for c in SETS['B without vh']]); lr=np.log(b/h); lr-=np.median(lr,1)[:,None]; print('estimated reference vs stored vh, SD of log ratio %',round(100*lr.std(1).mean(),2))
rows=[]; res=[]; info={}; keepimg={}
for ds,rad in (('A stored vh',105.),('B without vh',105.)):
    C=load(ds); mm=rad/R; dat={}
    for c,vh,vi,gt,mt in C:
        a,b=vh[order],vi[order]; good=(np.abs(a)>0)&(b/a>0); dat[c]=(np.where(good,np.log(np.where(good,b/a,1.)),0.),good)
    vh0=np.abs(C[0][1][order]); info[ds]={'corr_log_vh_model':float(np.corrcoef(np.log(vh0),np.log(V0))[0,1]),'channels_excluded':int(sum((~dat[c][1]).sum() for c in dat))}
    I={c:im.image(*dat[c]) for c in dat}; cs={c:comps(gt) for c,_,_,gt,_ in C}
    S=[(np.mean([Obj([T(p,k,fl) for p in cs[c]],I[c]).err(I[c]).mean() for c in cs])*mm,k,fl) for k in range(16) for fl in(0,1)]; S.sort(); _,k0,f0=S[0]; info[ds]['registration_best3_mm']=[(round(float(a),2),int(b),int(c)) for a,b,c in S[:3]]
    ob={c:Obj([T(p,k0,f0) for p in cs[c]],I[c]) for c in cs}; ctl={c:float(np.mean([Obj([T(p,k0,f0) for p in cs[q]],I[c]).err(I[c]).mean() for q in cs if q!=c])*mm) for c in cs}; keepimg[ds]=np.array([I[c] for c in I])
    for c,_,_,_,mt in C:
        d,ok=dat[c]; e0=ob[c].err(I[c])*mm
        for q,(p,_,sg,ins) in enumerate(ob[c].o): rows.append((ds,c,q,mt,sg,*p,'full',0,'',np.nan,1.,e0[q],0.))
        for (fa,k,e,kp),v in zip(MK,VM):
            e1=ob[c].err(im.image(d,ok&kp))*mm
            for q,(p,_,sg,ins) in enumerate(ob[c].o): rows.append((ds,c,q,mt,sg,*p,fa,k,'-'.join(str(x+1) for x in e),m.steps(e,*p),v[ins].mean()/vf[ins].mean(),e1[q],e1[q]-e0[q]))
    A=pd.DataFrame([r for r in rows if r[0]==ds],columns='dataset,case,object,material,polarity,x,y,family,k,lost_electrodes,steps,var_ratio,error_mm,delta_mm'.split(',')); ids=list(cs); B=[rng.integers(0,len(ids),len(ids)) for _ in range(10000)]
    def add(n,s): v=s.reindex(ids).values.astype(float); lo,hi=np.percentile([np.nanmean(v[b]) for b in B],[2.5,97.5]); res.append((ds,n,np.nanmean(v),lo,hi,int(np.isfinite(v).sum()))); print(f'{ds} {n:34s}{np.nanmean(v):8.3f} [{lo:.3f}, {hi:.3f}] n={res[-1][-1]}')
    F=A[A.family=='full']; info[ds]['n_objects']=len(F); add('full error mm',F.groupby('case').error_mm.mean()); add('full error % radius',F.groupby('case').error_mm.mean()/rad*100); add('control other labels mm',pd.Series(ctl)); bl=A[A.family=='block']
    for k in (1,2,3,4):
        q=bl[bl.k==k]; a=q[q.steps<=1].groupby('case').delta_mm.mean(); b=q[q.steps>=4].groupby('case').delta_mm.mean(); add(f'k={k} near',a); add(f'k={k} far',b); add(f'k={k} near minus far',a-b)
        add(f'k={k} Spearman',q.groupby('case').apply(lambda z:np.nanmean([spearmanr(u.var_ratio,u.delta_mm)[0] for _,u in z.groupby('object')]),include_groups=False))
    for k in (1,2,3,4):
        q=bl[(bl.k==k)&(bl.steps<=1)].groupby('case').delta_mm.mean(); add(f'k={k} near % radius',q/rad*100)
    sm=[c for c in ids if 'mixed' not in dict((x[0],x[4]) for x in C)[c]]; add('single material: full error mm',F.groupby('case').error_mm.mean()[lambda v:v.index.isin(sm)]); q=bl[(bl.k==3)&bl.case.isin(sm)]; add('single material: k=3 near minus far',q[q.steps<=1].groupby('case').delta_mm.mean()-q[q.steps>=4].groupby('case').delta_mm.mean())
    a=bl[bl.k==4].groupby('case').delta_mm.mean(); b=A[A.family=='spread'].query('k==4').groupby('case').delta_mm.mean(); add('k=4 block minus spread',a-b)
    q=bl[bl.k==3].copy(); q['rr']=np.hypot(q.x,q.y)/R
    for lo,hi in ((0,.5),(.5,1)): u=q[(q.rr>=lo)&(q.rr<hi)]; add(f'k=3 near minus far r/R {lo}-{hi}',u[u.steps<=1].groupby('case').delta_mm.mean()-u[u.steps>=4].groupby('case').delta_mm.mean())
print(json.dumps(info)); A=pd.DataFrame(rows,columns=A.columns); A.to_csv(OUT/'errors.csv',index=False); pd.DataFrame(res,columns='dataset,quantity,mean,lo95,hi95,n_cases'.split(',')).to_csv(OUT/'summary.csv',index=False); json.dump({'settings_from':st,'info':info},open(OUT/'info.json','w'),indent=1); np.savez_compressed(OUT/'images.npz',px=PX,**keepimg)
