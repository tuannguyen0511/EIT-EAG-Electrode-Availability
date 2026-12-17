"""Added error against distance to the nearest lost electrode, REAL02 variant B (same binning as 57).  python 62_w9_real02_distance.py"""
import numpy as np, pandas as pd; from pathlib import Path
O=Path(__file__).resolve().parents[1]/'04_runs/EAG_W9_real02'; B=pd.read_csv(O/'errors.csv'); B=B[B.dataset.str.startswith('B')&(B.family=='block')].copy(); rng=np.random.default_rng(20261214)
B['bin']=np.clip(np.floor(B.steps.astype(float)+1e-6),0,5).astype(int); u=B.case.unique(); rec=[]
for k in (1,2,3,4):
    q=B[B.k==k].groupby(['case','bin']).delta_mm.mean().unstack().reindex(u); lo,hi=np.percentile([np.nanmean(q.values[rng.integers(0,len(q),len(q))],0) for _ in range(5000)],[2.5,97.5],0); rec+=[(k,b,q.mean()[b],lo[i],hi[i],int(q[b].notna().sum())) for i,b in enumerate(q.columns)]
d=pd.DataFrame(rec,columns='k,bin_lower_step,mean_mm,lo95,hi95,n_cases'.split(',')); d.to_csv(O/'distance.csv',index=False); print(d[d.k==3].round(2))
