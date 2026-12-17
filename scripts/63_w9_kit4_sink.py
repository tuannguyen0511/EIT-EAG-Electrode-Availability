"""E1 of 06_prereg/W9_EXTRA_PLAN.md: common-sink effect with measured KIT4 data.  python 63_w9_kit4_sink.py [floor]"""
import sys, json, importlib.util, hashlib, datetime, numpy as np, pandas as pd; from pathlib import Path; from scipy.io import loadmat
H=Path(__file__).resolve(); ROOT=H.parents[1]; FLOOR=float(sys.argv[1]) if len(sys.argv)>1 else .003
OUT=ROOT/'04_runs/EAG_W9_kit4_sink'/('' if FLOOR==.003 else f'sensitivity_floor_{FLOOR}'); OUT.mkdir(parents=True,exist_ok=False)
src=H.with_name('57_w9_open16_final.py').read_text(encoding='utf-8').split("rows=[]; res=[]")[0]   # loader, Obj, FEM and registration helpers
exec(compile(src.replace("OUT=ROOT/'04_runs/EAG_W9_open16_final'","OUT_=None"),'57_head','exec'))
D=ROOT/'01_data_real/REAL01_KIT4_original_zenodo1203914/mat/data_mat_files'; mm=140./R
names=['1_1','1_2','1_3','1_4']+[f'2_{i}' for i in range(1,7)]+[f'3_{i}' for i in range(1,7)]+[f'4_{i}' for i in range(1,5)]+['5_1','5_2']; assert len(names)==22
rd=lambda n:loadmat(D/f'datamat_{n}.mat'); e0=rd('1_0'); C,M,U0=e0['CurrentPattern']/np.sqrt(2),e0['MeasPattern'].astype(float),e0['Uel']; UO=[rd(n)['Uel'] for n in names]
gt=load('REAL01')
# the local case files must be the same recordings (adjacent patterns)
for (c,ref,ob,_,_),u in zip(gt,UO):
    z=np.array([ (u[cj_,ci_]) for ci_,cj_ in zip(m.ci,m.cj)]); assert np.corrcoef(np.abs(z),np.abs(ob[order]))[0,1]>.99999 or print('case order check',c,np.corrcoef(np.abs(z),np.abs(ob[order]))[0,1])
def proto(s): S=[(s+4*i)%16 for i in range(4)]; return [(a,b) for b in S for a in range(s%2,16,2) if a!=b],set(S)
uu=fem.u(np.ones(len(fem.T)))   # unit adjacent fields e -> e+1 and their electrode voltages
Dm=fem.D; Ddrive=fem.D.T
def fields(P): # nodal fields for the patterns from adjacent ones (exact in the model)
    I=np.zeros((16,len(P)))
    for j,(a,b) in enumerate(P): I[a,j]=1; I[b,j]=-1
    X=np.linalg.lstsq(Ddrive,I,rcond=None)[0]; assert np.allclose(Ddrive@X,I); return I,uu@X
near=np.argmin(((fem.c[:,None]-PX[None])**2).sum(-1),1) if False else np.array([((PX-c)**2).sum(1).argmin() for c in fem.c]); gm=np.einsum('eki,eid->ekd',fem.G,uu[fem.T])
class Prot:
    def __init__(s,s0):
        s.P,s.S=proto(s0); s.n0=s0; I,F=fields(s.P); X=np.linalg.pinv(C)@I; assert np.allclose(C@X,I); s.X=X
        V=(Dm@F[fem.n:]); gp=np.einsum('eki,eid->ekd',fem.G,F[fem.T]); J=-np.einsum('eki,ekj,e->ije',gp,gm,fem.A) # pattern x meas x element, d/d log sigma
        s.off=np.array([[not({j,(j+1)%16}&{a,b}) for j in range(16)] for a,b in s.P]); s.idx=np.argwhere(s.off)
        s.v=V.T[s.off]; Jc=J[s.off]; s.J=np.zeros((len(s.v),len(PX))); np.add.at(s.J.T,near,Jc.T); s.sd=.03*np.abs(s.v)+FLOOR*np.abs(s.v).max()
        s.CJ=im.C@s.J.T; s.Sg=s.J@s.CJ+4*np.outer(s.v,s.v); s.memo={}
        r=(U0@X).T[s.off]; s.gain=float(s.v@r/(s.v@s.v)); s.corr=float(np.corrcoef(r,s.v)[0,1]); s.data=[(((u-U0)@X).T[s.off])/s.gain for u in UO]
    def keep(s,E): return np.array([not((set(s.P[i])|{j,(j+1)%16})&set(E)) for i,j in s.idx])
    def op(s,E):
        k=s.keep(E); key=tuple(E)
        if key not in s.memo: A=s.Sg[np.ix_(k,k)]+np.diag(s.sd[k]**2); s.memo[key]=s.CJ[:,k]@np.linalg.inv(A)
        return k,s.memo[key]
    def info(s,E): # 0.5 logdet of posterior gain in nats, plus rank of injections left
        k=s.keep(E); n=k.sum(); JJ=s.J[k]/s.sd[k,None]; q=.5*np.linalg.slogdet(np.eye(n)+JJ@im.C@JJ.T)[1]; L=[p for p in s.P if not set(p)&set(E)]; B=np.zeros((16,len(L)))
        for j,(a,b) in enumerate(L): B[a,j]=1;B[b,j]=-1
        return q,int(np.linalg.matrix_rank(B)) if L else 0,len(L)
assert np.allclose(M[:,0],np.r_[1,-1,np.zeros(14)])
Q=[Prot(s) for s in range(4)]; print('model fit of the empty frame, r:',[round(q.corr,5) for q in Q],'channels',[len(q.v) for q in Q])
assert all(q.corr>.99 for q in Q),'model check failed'
k0,f0=json.load(open(ROOT/'04_runs/EAG_W9_open16_final/info.json'))['info']['REAL01']['registration_best3_mm'][0][1:]
rows=[]
for q in Q:
    i0=q.info(()); W0=q.op(())[1]
    for ic,(c,_,_,g_,_) in enumerate(gt):
        img=W0@q.data[ic]; ob=Obj([T(p,k0,f0) for p in comps(g_)],img); b=ob.err(img)*mm; rows.append((c,q.n0,0,'full','',b.mean(),0.,0.,0.,i0[1],i0[2],np.nan))
        q.__dict__.setdefault('ref',{})[ic]=(img,ob,b)
    for k,off in ((1,(0,)),(2,(0,8)),(3,(0,4,8))):
        for e in range(16):
            E=tuple(sorted((e+o)%16 for o in off)); role='sink' if e in q.S else 'injector' if e%2==q.n0%2 else 'measuring'
            if role=='measuring' and False: continue
            kp,W=q.op(E); ii=q.info(E)
            for ic,(c,*_) in enumerate(gt):
                img0,ob,b=q.ref[ic]; img=W@q.data[ic][kp]; er=ob.err(img)*mm; st_=np.mean([m.steps(E,*o[0]) for o in ob.o]); rows.append((c,q.n0,k,role,'-'.join(str(x+1) for x in E),er.mean(),(er-b).mean(),np.linalg.norm(img-img0)/np.linalg.norm(img0),i0[0]-ii[0],ii[1],ii[2],st_))
A=pd.DataFrame(rows,columns='case,protocol,k,role,lost,error_mm,delta_mm,image_change,info_loss_nats,rank_left,patterns_left,steps'.split(',')); A.to_csv(OUT/'errors.csv',index=False)
rng=np.random.default_rng(20261214); B=[rng.integers(0,22,22) for _ in range(10000)]; res=[]
def add(n,s): v=s.values; lo,hi=np.percentile([v[b].mean() for b in B],[2.5,97.5]); res.append((n,v.mean(),lo,hi)); print(f'{n:46s}{v.mean():8.3f} [{lo:.3f}, {hi:.3f}]')
add('full error mm',A[A.k==0].groupby('case').error_mm.mean())
for k in (1,2,3):
    for col in ('delta_mm','image_change'):
        G=A[A.k==k].pivot_table(index='case',columns='role',values=col)
        for r in ('sink','injector','measuring'): add(f'k={k} {col} {r}',G[r])
        add(f'k={k} {col} sink minus injector',G.sink-G.injector)
    print('   info loss (nats), rank, patterns:',A[A.k==k].groupby('role')[['info_loss_nats','rank_left','patterns_left']].mean().round(2).to_dict('index'))
pd.DataFrame(res,columns=['quantity','mean','lo95','hi95']).to_csv(OUT/'summary.csv',index=False); A[A.k>0].groupby(['k','role'])[['info_loss_nats','rank_left','patterns_left']].mean().to_csv(OUT/'information.csv')
json.dump({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':hashlib.sha256(H.read_bytes()).hexdigest(),'plan_sha256':hashlib.sha256((ROOT/'06_prereg/W9_EXTRA_PLAN.md').read_bytes()).hexdigest(),'floor':FLOOR,'model_corr':[q.corr for q in Q],'status':'COMPLETE'},open(OUT/'provenance.json','w'),indent=1)
