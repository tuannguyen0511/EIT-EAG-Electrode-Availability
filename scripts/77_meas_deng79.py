"""Script 61 (and the binning of 62) on the MEASURED Deng voltages. Only the voltage source changes. See 04_runs/EAG_MEAS_deng79/ANALYSIS_PLAN.md.
python 03_scripts/77_meas_deng79.py            -> 04_runs/EAG_MEAS_deng79/
python 03_scripts/77_meas_deng79.py --old DIR  -> regression check on the simulated files, written to DIR"""
import sys, hashlib, json; from pathlib import Path
H=Path(__file__).resolve(); ROOT=H.parents[1]; old=len(sys.argv)>1; O=Path(sys.argv[2]) if old else ROOT/'04_runs/EAG_MEAS_deng79'; O.mkdir(exist_ok=True); assert not (O/'summary.csv').exists()
SRC=H.with_name('61_w9_real02.py'); s=SRC.read_text(encoding='utf-8')
def rep(a,b,n): 
    global s; assert s.count(a)==n,(a,s.count(a)); s=s.replace(a,b)
rep("OUT=ROOT/'04_runs/EAG_W9_real02'","OUT=O",1)
if not old:
    rep('01_data_real/REAL02_Deng_79/','01_data_real/REAL02_Deng_79_MEASURED/',1); rep("d['vh_clean']","d['vh_raw']",1); rep("d['vi_clean']","d['vi_raw']",1); rep("'metal_c' in mt","mt=='metal'",1); rep('A stored vh','A measured vh',2)
exec(compile(s,str(SRC),'exec'),{'__name__':'__main__','__file__':str(SRC),'O':O})
import numpy as np, pandas as pd
E=pd.read_csv(O/'errors.csv'); rec=[]
for ds,B in E[E.family=='block'].groupby('dataset'):
    B=B.copy(); B['bin']=np.clip(np.floor(B.steps.astype(float)+1e-6),0,5).astype(int); u=B.case.unique(); rng=np.random.default_rng(20261214)
    for k in (1,2,3,4):
        q=B[B.k==k].groupby(['case','bin']).delta_mm.mean().unstack().reindex(u); lo,hi=np.percentile([np.nanmean(q.values[rng.integers(0,len(q),len(q))],0) for _ in range(5000)],[2.5,97.5],0); rec+=[(ds,k,b,q.mean()[b],lo[i],hi[i],int(q[b].notna().sum())) for i,b in enumerate(q.columns)]
pd.DataFrame(rec,columns='dataset,k,bin_lower_step,mean_mm,lo95,hi95,n_cases'.split(',')).to_csv(O/'distance.csv',index=False)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest(); D=ROOT/('01_data_real/REAL02_Deng_79' if old else '01_data_real/REAL02_Deng_79_MEASURED')
json.dump({'script_sha256':sha(H),'source_61_sha256':sha(SRC),'data':{p.name:sha(p) for p in sorted(D.glob('eit_real_*.mat'))},'output_sha256':{p.name:sha(p) for p in O.iterdir() if p.is_file()}},open(O/'provenance.json','w'),indent=1); print('DONE')
