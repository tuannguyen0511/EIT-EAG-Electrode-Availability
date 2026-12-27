"""The 16-electrode networks of script 70 (frozen weights and voltage scale) on the MEASURED Deng voltages; no training. CPU or GPU.
Same localization, masks and bootstrap draws as script 70. See 04_runs/EAG_MEAS_deng79/ANALYSIS_PLAN.md. Needs script 77 first.
python 03_scripts/78_meas_deng79_networks.py           -> 04_runs/EAG_MEAS_deng79_networks/
python 03_scripts/78_meas_deng79_networks.py --old DIR -> regression check: simulated files, variant B, against EAG_W9_net16_vs_eval"""
import sys, json, hashlib, importlib.util, numpy as np, pandas as pd, torch; from pathlib import Path; from scipy.ndimage import map_coordinates; from scipy.stats import spearmanr
H=Path(__file__).resolve(); ROOT=H.parents[1]; RUN=ROOT/'04_runs'; old=len(sys.argv)>1; OUTD=Path(sys.argv[2]) if old else RUN/'EAG_MEAS_deng79_networks'; OUTD.mkdir(); SEEDS=(42,43,44); dev='cuda' if torch.cuda.is_available() else 'cpu'
S61=H.with_name('61_w9_real02.py'); s=S61.read_text(encoding='utf-8').split('SETS={')[0]
if not old:
    for a,b in (('01_data_real/REAL02_Deng_79/','01_data_real/REAL02_Deng_79_MEASURED/'),("d['vh_clean']","d['vh_raw']"),("d['vi_clean']","d['vi_raw']"),("'metal_c' in mt","mt=='metal'")): assert s.count(a)==1; s=s.replace(a,b)
__file__=str(S61); exec(compile(s,'61_head','exec')); m61=m
sys.argv=['x']; sp=importlib.util.spec_from_file_location('n',H.with_name('64_w9_net16_train.py')); n=importlib.util.module_from_spec(sp); sp.loader.exec_module(n)
a=np.load(RUN/'EAG_W9_net16_vs_scale/voltage_scale.npz'); MEAN,STD=(torch.tensor(a[k],dtype=torch.float32,device=dev) for k in('mean','std')); assert float(a['clip'])==8
def features(d,k):
    md=torch.nanmedian(torch.where(k>0,d,torch.nan),1,keepdim=True).values.nan_to_num(0.); return torch.cat((((d-md-MEAN)/STD).clamp(-8,8)*k,k),1)
nets=[]
for sd in SEEDS: w=n.Net().to(dev).eval(); w.load_state_dict(torch.load(RUN/f'EAG_W9_net16_vs_s{sd}/best.pt',weights_only=True,map_location=dev)['model']); nets.append(w)
XI=((PX[:,1]+R)/(2*R)*64-.5,(PX[:,0]+R)/(2*R)*64-.5); KP=np.array([full]+[q[3] for q in MK]); mm=105/R
def loc(img,o):
    c,reg,sg=o; v=np.where(reg,sg*img,-np.inf); pk=v.max(); miss=pk<=0; q=reg if miss else v>=.5*pk; w=np.ones(q.sum()) if miss else v[q]; return np.hypot(*((PX[q]*w[:,None]).sum(0)/w.sum()-c)),miss
VAR={'B without vh':noref(D0)} if old else {'A measured vh':D0,'B without vh':noref(D0)}
one=pd.read_csv(RUN/('EAG_W9_real02' if old else 'EAG_MEAS_deng79')/'errors.csv'); info=json.load(open(RUN/('EAG_W9_real02' if old else 'EAG_MEAS_deng79')/'info.json'))['info']; rows=[]; inp=[]
for ds,CC in VAR.items():
    reg=info[ds]['registration_best3_mm'][0][1:]
    for c,a0,b0,gt,mt in CC:
        a0,b0=a0[order],b0[order]; ok=(np.abs(a0)>0)&(b0/a0>0); d=np.where(ok,np.log(np.where(ok,b0/a0,1.)),0.); O=Obj([T(p,*reg) for p in comps(gt)],im.image(d,ok)); obs=[(q[0],q[1],q[2]) for q in O.o]
        K=KP&ok; x=features(torch.tensor(np.where(np.isfinite(d),d,0.)*K,dtype=torch.float32,device=dev),torch.tensor(K,dtype=torch.float32,device=dev)); inp.append((ds,c,float((x[0,:208].abs()>=8).float().mean())))
        for sd,w in zip(SEEDS,nets):
            with torch.inference_mode(): p=torch.softmax(w(x),1).cpu().numpy().astype(float)
            A=np.array([map_coordinates(z,XI,order=1,mode='nearest') for z in p[:,1]-p[:,2]])
            for j,o in enumerate(obs):
                e0,m0=loc(A[0],o); rows.append((ds,c,sd,j,'full',0,np.nan,1.,e0*mm,0.,m0)); nr=np.hypot(*(PX-o[0]).T)<=1
                for i,(fa,k,e,_) in enumerate(MK): e1,m1=loc(A[i+1],o); rows.append((ds,c,sd,j,fa,k,m61.steps(e,*o[0]),VM[i][nr].mean()/vf[nr].mean(),e1*mm,(e1-e0)*mm,m1))
A=pd.DataFrame(rows,columns='dataset,case,seed,object,family,k,steps,var_ratio,error_mm,delta_mm,missed'.split(',')); A.to_csv(OUTD/'errors.csv',index=False)
rng=np.random.default_rng(20261214); [rng.integers(0,q,(10000,q)) for q in (56,22)]; ids=list(range(1,80)); B=rng.integers(0,79,(10000,79)); res=[]
def stats(Z):
    q={'full error mm':Z[Z.family=='full'].groupby('case').error_mm.mean()}; b=Z[Z.family=='block']
    for k in (1,2,3,4):
        u=b[b.k==k]; x=u[u.steps<=1].groupby('case').delta_mm.mean(); z=u[u.steps>=4].groupby('case').delta_mm.mean(); q.update({f'k={k} near':x,f'k={k} far':z,f'k={k} near minus far':x-z})
    q['k=4 block minus spread']=b[b.k==4].groupby('case').delta_mm.mean()-Z[(Z.family=='spread')&(Z.k==4)].groupby('case').delta_mm.mean(); return q
for ds in VAR:
    N=stats(A[A.dataset==ds]); S=stats(one[one.dataset==ds])
    for nm in N:
        for kind,v in (('network',N[nm]),('one-step',S[nm]),('network minus one-step',N[nm]-S[nm])):
            v=v.reindex(ids).values.astype(float); lo,hi=np.percentile(np.nanmean(v[B],1),[2.5,97.5]); res.append((ds,kind,nm,np.nanmean(v),lo,hi)); 
        print(ds,nm,*[f'{r[1]} {r[3]:.2f} [{r[4]:.2f}, {r[5]:.2f}] |' for r in res[-3:]])
Q=pd.DataFrame(res,columns='dataset,method,quantity,mean,lo95,hi95'.split(',')); Q.to_csv(OUTD/'summary.csv',index=False)
print('clipped inputs',pd.DataFrame(inp,columns=['ds','c','f']).groupby('ds').f.mean().to_dict(),'missed',A.groupby(['dataset',A.family=='full']).missed.mean().round(3).to_dict())
if old:
    z=pd.read_csv(RUN/'EAG_W9_net16_vs_eval/summary.csv').query("tank=='Deng'").merge(Q,on=['method','quantity']); print('REGRESSION rows',len(z),'max abs difference mm',max(np.abs(z[c+'_x']-z[c+'_y']).max() for c in('mean','lo95','hi95')))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest(); json.dump({'script_sha256':sha(H),'device':dev,'source_61_sha256':sha(S61),'scale_sha256':sha(RUN/'EAG_W9_net16_vs_scale/voltage_scale.npz'),'weights':{x:sha(RUN/f'EAG_W9_net16_vs_s{x}/best.pt') for x in SEEDS},'output_sha256':{p.name:sha(p) for p in OUTD.iterdir()}},open(OUTD/'provenance.json','w'),indent=1)
