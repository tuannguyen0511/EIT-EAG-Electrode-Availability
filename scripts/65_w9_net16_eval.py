"""E3 of W9_EXTRA_PLAN.md: the three trained 16-electrode networks on the three tanks, same loss sets, objects and centroid rule as the one-step method.
python 65_w9_net16_eval.py      (needs EAG_W9_net16_s42, _s43, _s44 complete)"""
import sys, json, hashlib, datetime, importlib.util, numpy as np, pandas as pd, torch; from pathlib import Path; from scipy.stats import spearmanr; from scipy.ndimage import map_coordinates
H=Path(__file__).resolve(); ROOT=H.parents[1]; OUT=ROOT/'04_runs/EAG_W9_net16_eval'; RUN=ROOT/'04_runs'; SEEDS=(42,43,44)
st8={s:json.load(open(RUN/f'EAG_W9_net16_s{s}/status.json')) for s in SEEDS}; assert all(v['status']=='COMPLETE' for v in st8.values()); OUT.mkdir()
sys.argv=['x']; q_=importlib.util.spec_from_file_location('n',H.with_name('64_w9_net16_train.py')); n=importlib.util.module_from_spec(q_); q_.loader.exec_module(n)
exec(compile(H.with_name('61_w9_real02.py').read_text(encoding='utf-8').split("SETS={")[0],'61_head','exec'))   # loader, Obj, masks, variance, noref, D0
OUT=ROOT/'04_runs/EAG_W9_net16_eval'; assert OUT.name=='EAG_W9_net16_eval'   # the executed head of script 61 sets its own OUT
own=np.load(RUN/'EAG_W9_own_tank/images.npz'); one=pd.read_csv(RUN/'EAG_W9_own_tank/errors.csv')
TK={}
D={str(a):(d,o) for a,d,o in zip(own['names'],own['data'],own['ok'])}; objs={a:[(np.array([x,y]),(PX[:,0]<0)==(x<0) if len(z)>1 else np.ones(len(PX),bool),-1. if mt=='PK' else 1.) for x,y,mt in z] for a in D for z in [m.meta(a)[1]]}; TK['own']=(80.,D,objs)
def open_tank(C,rad,reg):
    dat={}; ob={}
    for c,a,b,gt,mt in C: a,b=a[order],b[order]; good=(np.abs(a)>0)&(b/a>0); dat[c]=(np.where(good,np.log(np.where(good,b/a,1.)),0.),good); O=Obj([T(p,*reg) for p in comps(gt)],im.image(*dat[c])); ob[c]=[(c0,nr,sg) for c0,nr,sg,_ in O.o]
    return rad,dat,ob
r1=json.load(open(RUN/'EAG_W9_open16_final/info.json'))['info']['REAL01']['registration_best3_mm'][0][1:]; r2=json.load(open(RUN/'EAG_W9_real02/info.json'))['info']['B without vh']['registration_best3_mm'][0][1:]
TK['KIT4']=open_tank([(c,vi,vh,gt,mt) for c,vh,vi,gt,mt in load('REAL01')],140.,r1); TK['Deng']=open_tank(noref(D0),105.,r2)
nets=[]
for s in SEEDS: w=n.Net().cuda().eval(); w.load_state_dict(torch.load(RUN/f'EAG_W9_net16_s{s}/best.pt',weights_only=True)['model']); nets.append(w)
XI=((PX[:,1]+R)/(2*R)*64-.5,(PX[:,0]+R)/(2*R)*64-.5); KP=np.array([full]+[q[3] for q in MK])
def loc(img,o):
    c,reg,sg=o; v=np.where(reg,sg*img,-np.inf); pk=v.max(); miss=pk<=0; q=reg if miss else v>=.5*pk; w=np.ones(q.sum()) if miss else v[q]; return np.hypot(*((PX[q]*w[:,None]).sum(0)/w.sum()-c)),miss
rows=[]; gal={}
for tk,(rad,dat,ob) in TK.items():
    mm=rad/R
    for c,(d,ok) in dat.items():
        K=KP&ok; x=n.features(torch.tensor(np.where(np.isfinite(d),d,0.)*K,dtype=torch.float32).cuda(),torch.tensor(K,dtype=torch.float32).cuda())
        for s,w in zip(SEEDS,nets):
            with torch.inference_mode(): p=torch.softmax(w(x),1).cpu().numpy().astype(float)
            A=np.array([map_coordinates(z,XI,order=1,mode='nearest') for z in p[:,1]-p[:,2]]); gal[f'{tk}|{c}|{s}']=A[0].astype(np.float32)
            for j,o in enumerate(ob[c]):
                e0,m0=loc(A[0],o); rows.append((tk,c,s,j,'full',0,np.nan,1.,e0*mm,0.,m0))
                for a,(fa,k,e,_) in enumerate(MK): e1,m1=loc(A[a+1],o); rows.append((tk,c,s,j,fa,k,m.steps(e,*o[0]),VM[a][np.hypot(*(PX-o[0]).T)<=1].mean()/vf[np.hypot(*(PX-o[0]).T)<=1].mean(),e1*mm,(e1-e0)*mm,m1))
A=pd.DataFrame(rows,columns='tank,case,seed,object,family,k,steps,var_ratio,error_mm,delta_mm,missed'.split(',')); A['case']=A.case.astype(str); A.to_csv(OUT/'errors.csv',index=False); np.savez_compressed(OUT/'images_full.npz',px=PX,**gal)
# one-step results already on file
o1=one.rename(columns={'sheet':'case','steps_to_lost':'steps','delta_error_mm':'delta_mm'}).assign(tank='own'); o2=pd.read_csv(RUN/'EAG_W9_open16_final/errors.csv').assign(tank='KIT4'); o3=pd.read_csv(RUN/'EAG_W9_real02/errors.csv').query("dataset=='B without vh'").assign(tank='Deng'); O=pd.concat([o1,o2,o3])[['tank','case','object','family','k','steps','error_mm','delta_mm']]; O['case']=O.case.astype(str)
res=[]; rng=np.random.default_rng(20261214)
def stats(Z,by):
    """case-level values of every quantity"""
    f=Z[Z.family=='full'].groupby(by).error_mm.mean(); q={'full error mm':f}; b=Z[Z.family=='block'].copy(); b['steps']=b.steps.astype(float)
    for k in (1,2,3,4):
        u=b[b.k==k]; a=u[u.steps<=1].groupby(by).delta_mm.mean(); z=u[u.steps>=4].groupby(by).delta_mm.mean(); q[f'k={k} near']=a; q[f'k={k} far']=z; q[f'k={k} near minus far']=a-z
        if 'var_ratio' in u: q[f'k={k} Spearman']=u.groupby(['case','seed','object']).apply(lambda t:spearmanr(t.var_ratio,t.delta_mm)[0],include_groups=False).groupby('case').mean()
    q['k=4 block minus spread']=b[b.k==4].groupby(by).delta_mm.mean()-Z[(Z.family=='spread')&(Z.k==4)].groupby(by).delta_mm.mean(); return q
for tk in TK:
    ids=list(map(str,TK[tk][1])); B=rng.integers(0,len(ids),(10000,len(ids))); N_=stats(A[A.tank==tk],'case'); S_=stats(O[O.tank==tk],'case'); P_={s:stats(A[(A.tank==tk)&(A.seed==s)],'case') for s in SEEDS}
    def add(kind,nm,v): v=v.reindex(ids).values.astype(float); bs=np.nanmean(v[B],1); lo,hi=np.percentile(bs,[2.5,97.5]); sd=[np.nanmean(P_[s][nm]) for s in SEEDS] if kind=='network' else []; res.append((tk,kind,nm,np.nanmean(v),lo,hi,len(ids),*(sd or [np.nan]*3))); return f'{np.nanmean(v):7.2f} [{lo:.2f}, {hi:.2f}]'
    for nm in N_: print(f'{tk:5s}{nm:24s} net',add('network',nm,N_[nm]),*(('| one-step',add('one-step',nm,S_[nm]),'| net-one',add('network minus one-step',nm,N_[nm]-S_[nm])) if nm in S_ else ()))
    z=A[A.tank==tk]; print(tk,'missed (no signal of the expected sign): full',z[z.family=='full'].missed.mean().round(3),'loss',z[z.family!='full'].missed.mean().round(3))
pd.DataFrame(res,columns='tank,method,quantity,mean,lo95,hi95,n_cases,s42,s43,s44'.split(',')).to_csv(OUT/'summary.csv',index=False)
json.dump({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':hashlib.sha256(H.read_bytes()).hexdigest(),'networks':st8,'status':'COMPLETE'},open(OUT/'provenance.json','w'),indent=1)
