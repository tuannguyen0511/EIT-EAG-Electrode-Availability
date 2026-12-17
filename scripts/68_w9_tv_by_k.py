"""Subset table of the TV comparator (by k, seen and unseen families) from EAG_W9_TV_eval/scores.csv; the same step in the locked script 51 failed on a pandas query after the scores had been written."""
import json, hashlib, numpy as np, pandas as pd; from pathlib import Path
R=Path(__file__).resolve().parents[1]/'04_runs'; C=R/'EAG_REV3_C_eval/scores'; t=pd.read_csv(R/'EAG_W9_TV_eval/scores.csv'); t=t[t.scope=='mask']; rows=[]
O={n:pd.concat([pd.read_csv(C/m/'mask_scores.csv') for m in ms]) for n,ms in {'linearized':['classical'],'S-CA':[f'S-CA_s{s}' for s in (42,43,44)],'GA':[f'GA_s{s}' for s in (42,43,44)]}.items()}
for v in ('N0','N1'):
    a=t[t.variant==v]
    for nm,u in [('seen C,R',a[a.family.isin(['C','R'])]),('unseen D,P',a[a.family.isin(['D','P'])])]+[(f'k={k}',a[a.k==k]) for k in sorted(a.k.unique())]:
        for n,o in O.items():
            j=pd.concat([u.set_index(['key','mask_id']).score,o[o.variant==v].groupby(['key','mask_id']).official_ktc_score.mean()],axis=1,join='inner'); assert len(j)==len(u); d=(j.iloc[:,1]-j.iloc[:,0]).groupby('key').mean().values; r=np.random.default_rng(42); rows.append((v,nm,n,len(j),j.iloc[:,0].mean(),j.iloc[:,1].mean(),d.mean(),*np.percentile(d[r.integers(0,21,(10000,21))].mean(1),[2.5,97.5])))
T=pd.DataFrame(rows,columns='variant,subset,other,n_cases,tv,other_score,other_minus_tv,lo95,hi95'.split(',')); f=R/'EAG_W9_TV_eval/summary_subsets.csv'; assert not f.exists(); T.to_csv(f,index=False); print(T[T.variant=='N0'].round(3).to_string(index=False))
json.dump({'status':'COMPLETE','lock_sha256':hashlib.sha256((R/'EAG_W9_TV_dev/LOCK.json').read_bytes()).hexdigest(),'scores_sha256':hashlib.sha256((R/'EAG_W9_TV_eval/scores.csv').read_bytes()).hexdigest(),'note':'scores by script 51; tables by scripts 67 and 68'},open(R/'EAG_W9_TV_eval/provenance.json','w'),indent=1)
