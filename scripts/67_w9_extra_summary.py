"""Combined table for E2 and E4: all pairs, all 21 phantoms and the 14 without an inclusion shared with a training phantom; errors in mm on the level cases."""
import json, hashlib, importlib.util, numpy as np, pandas as pd; from pathlib import Path; from scipy.stats import bootstrap
H=Path(__file__).resolve(); ROOT=H.parents[1]; R=ROOT/'04_runs'; OUT=R/'EAG_W9_extra_summary'; OUT.mkdir()
s_=importlib.util.spec_from_file_location('mt',H.with_name('37_rev3_metric_protocol.py')); mt=importlib.util.module_from_spec(s_); s_.loader.exec_module(mt)
ri=pd.read_csv(R/'EAG_REV3_A2_gain/reused_inclusions.csv').query("setting=='S'"); SH=sorted({c for x in ri.cases if 'DEV' in x for c in x.split(';') if 'DEV' not in c}); print('shared with training phantoms:',SH); assert len(SH)==7
M={}; C=R/'EAG_REV3_C_eval/scores'
for nm,ms in {'linearized':['classical'],'S-CA':[f'S-CA_s{s}' for s in (42,43,44)],'GA':[f'GA_s{s}' for s in (42,43,44)]}.items():
    for sc in ('level','mask'): d=pd.concat([pd.read_csv(C/m/f'{sc}_scores.csv') for m in ms]); M.update({(nm,sc,v):d[d.variant==v].groupby(['key','mask_id']).official_ktc_score.mean() for v in ('N0','N1')})
t=pd.read_csv(R/'EAG_W9_TV_eval/scores.csv'); f=pd.read_csv(R/'EAG_W9_ft4/scores.csv')
for sc in ('level','mask'):
    for v in ('N0','N1'):
        M['TV',sc,v]=t[(t.scope==sc)&(t.variant==v)].groupby(['key','mask_id']).score.mean()
        for a in ('S-CA','GA'): M[a+' fine-tuned',sc,v]=f[(f.arm==a)&(f.scope==sc)&(f.variant==v)].groupby(['key','mask_id']).score.mean()
def ci(d): r=np.random.default_rng(42); b=bootstrap((d,),np.mean,n_resamples=10000,method='BCa',random_state=42).confidence_interval; return (d.mean(),*np.percentile(d[r.integers(0,len(d),(10000,len(d)))].mean(1),[2.5,97.5]),*b)
P=[('TV','linearized'),('S-CA','linearized'),('GA','linearized'),('S-CA','TV'),('GA','TV'),('S-CA fine-tuned','linearized'),('GA fine-tuned','linearized'),('S-CA fine-tuned','TV'),('GA fine-tuned','TV'),('S-CA fine-tuned','S-CA'),('GA fine-tuned','GA')]; rows=[]
for a,b in P:
    for sc in ('level','mask'):
        for v in ('N0','N1'):
            j=pd.concat([M[a,sc,v],M[b,sc,v]],axis=1,join='inner'); q=j.groupby('key').mean()
            for sub,z in (('all 21',q),('14 without shared inclusions',q[~q.index.isin(SH)])): rows.append((a,b,sc,v,sub,len(z),z.iloc[:,0].mean(),z.iloc[:,1].mean(),*ci((z.iloc[:,0]-z.iloc[:,1]).values)))
T=pd.DataFrame(rows,columns='a,b,scope,variant,phantoms,n,score_a,score_b,difference,lo95,hi95,bca_lo,bca_hi'.split(',')); T.to_csv(OUT/'pairs.csv',index=False); print(T[T.variant=='N0'].round(3).to_string(index=False))
# mm errors, union of both classes, level cases, N0
ev=mt; old=pd.read_csv(R/'EAG_REV3_A3_metric/per_prediction_per_class.csv'); old=old[old['class']=='union']; E={}
for fam in ('classical','S-CA'): E[fam]=old[old.family==fam].groupby('case')[['centroid_error_mm','chamfer_mm']].mean()
s_=importlib.util.spec_from_file_location('ev',H.with_name('39a_rev3_evaluate.py')); ev=importlib.util.module_from_spec(s_); s_.loader.exec_module(ev); r={}
for l in range(1,8):
    for p in range(1,4): g=ev.label_image(ev.sealed_mat(f'EvaluationData/EvaluationData/GroundTruths/level_{l}/{p}_true.mat',('truth',))['truth'],'gt')>0; z=np.load(R/f'EAG_W9_TV_eval/units/L{l}_P{p}.npz')['pred'][0,0]>0; r[f'L{l}_P{p}']=(mt.centroid_dist(z,g),mt.chamfer_mm(z,g))
E['TV']=pd.DataFrame(r,index=['centroid_error_mm','chamfer_mm']).T.astype(float); out=[]
for c in ('centroid_error_mm','chamfer_mm'):
    X=pd.DataFrame({k:v[c] for k,v in E.items()}); print(c,X.mean().round(2).to_dict(),'defined',X.notna().sum().to_dict())
    for a,b in (('TV','classical'),('S-CA','TV'),('S-CA','classical')): d=(X[a]-X[b]).dropna(); out.append((c,a,b,X[a].mean(),X[b].mean(),len(d),*ci(d.values))); print('   ',a,'-',b,np.round(out[-1][5:],2))
pd.DataFrame(out,columns='measure,a,b,mean_a,mean_b,n,difference,lo95,hi95,bca_lo,bca_hi'.split(',')).to_csv(OUT/'mm_errors.csv',index=False); json.dump({'script_sha256':hashlib.sha256(H.read_bytes()).hexdigest(),'shared':SH,'status':'COMPLETE'},open(OUT/'provenance.json','w'),indent=1)
