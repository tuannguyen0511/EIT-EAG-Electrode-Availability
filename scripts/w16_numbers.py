"""W16 text numbers recomputed from saved runs only (no reconstruction, no training).
python 03_scripts/w16_numbers.py   ->  04_runs/EAG_W16_numbers/ (must not exist)
1. Localization in the 16-electrode tanks: mean, median, P90, share of estimates outside the object radius, scaled by tank radius.
2. GUM budget of D with the jackknife standard error for the calibration component."""
import hashlib, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import t as T
R=Path(__file__).resolve().parents[1]; RUN=R/'04_runs'; O=RUN/'EAG_W16_numbers'; O.mkdir(); USED={}
def rd(p,**k): f=RUN/p; USED[p]=hashlib.sha256(f.read_bytes()).hexdigest(); return pd.read_csv(f,low_memory=False,**k)
# ---- 1 localization
a=rd('EAG_W9_own_tank/errors.csv').rename(columns={'sheet':'case','steps_to_lost':'steps','delta_error_mm':'delta_mm','x_cm':'x','y_cm':'y'}).assign(tank='A',R=80)
k=rd('EAG_W9_open16_final/errors.csv').assign(tank='KIT4',R=140); d=rd('EAG_W9_real02/errors.csv'); d=d[d.dataset=='B without vh'].assign(tank='Deng',R=105)
A=pd.concat([a,k,d]); A['case']=A.case.astype(str); rng=np.random.default_rng(16); rows=[]
def mean_ci(q):
    v=q.groupby('case').delta_mm.mean().to_numpy(); b=v[rng.integers(0,len(v),(10000,len(v)))].mean(1); return v.mean(),*np.percentile(b,[2.5,97.5])
def share_ci(q):
    g=q.assign(m=q.error_mm>10).groupby('case').m.agg(['sum','size']).to_numpy(float); i=rng.integers(0,len(g),(10000,len(g))); b=g[i].sum(1); return g[:,0].sum()/g[:,1].sum(),*np.percentile(b[:,0]/b[:,1],[2.5,97.5])
def add(t,n,grp,q):
    m=mean_ci(q); s=share_ci(q); r=q.R.iloc[0]; rows.append([t,n,grp,len(q),q.case.nunique(),*m,m[0]/r,q.delta_mm.median(),q.error_mm.median(),q.error_mm.quantile(.9),*s])
for t,g in A.groupby('tank'):
    add(t,0,'full',g[g.family=='full'])
    for n in (1,2,3,4):
        q=g[(g.family=='block')&(g.k==n)]; add(t,n,'near (<=1 step)',q[q.steps<=1]); add(t,n,'far (>=4 steps)',q[q.steps>=4])
q=A[(A.tank=='A')&(A.family=='block')&(A.k==3)&(A.steps<=1)].copy(); q['rho']=np.hypot(q.x,q.y)/8
for lo,hi in ((0,.5),(.5,.7),(.7,1)): add('A',3,f'near, rho/R in ({lo},{hi}]',q[(q.rho>lo)&(q.rho<=hi)])
L=pd.DataFrame(rows,columns='tank,n_lost,group,n_objects_masks,n_arrangements,mean_added_mm,lo95,hi95,mean_added_over_R,median_added_mm,median_error_mm,p90_error_mm,share_error_gt_10mm,share_lo95,share_hi95'.split(',')); L.to_csv(O/'localization.csv',index=False); print(L.round(3).to_string())
chk=L[(L.tank=='A')&(L.n_lost==3)&(L.group=='near (<=1 step)')].mean_added_mm.iloc[0]; assert abs(chk-20.342)<.01
# ---- 2 budget
loo=rd('EAG_REV3_D_uncertainty_HF2/calibration_loo.csv').D.to_numpy(); b=rd('EAG_REV3_D_uncertainty_HF2/uncertainty_budget.csv').set_index('component').u; n=len(loo); jk=np.sqrt((n-1)/n*((loo-loo.mean())**2).sum())
sd=[]
for s in (42,43,44):
    x=rd(f'EAG_REV3_C_eval/scores/S-CA_s{s}/level_scores.csv'); sd.append(x[(x.variant=='N0')&(x.scope=='level')].official_ktc_score.mean())
seed=np.std(sd,ddof=1)/np.sqrt(3); assert abs(np.mean(sd)-.5572)<.0005
C=[('phantom sampling',b.phantom_sampling,14),('calibration, jackknife',jk,n-1),('gain handling',b.gain_N0_N1,np.inf),('ground truth',b.ground_truth,np.inf),('training seeds, SD/sqrt(3)',seed,2),('added noise',b.repeatability_primary,np.inf)]
def comb(c): u=np.array([x[1] for x in c]); v=np.array([x[2] for x in c]); uc=np.sqrt((u**2).sum()); nu=uc**4/(u**4/v).sum(); kp=T.ppf(.975,nu); return dict(u_c=uc,nu_eff=nu,k_p=kp,U=kp*uc)
B={'components':[(c,float(u),None if np.isinf(v) else v) for c,u,v in C],'budget':comb(C),'stress: plus gain offset row of W14':comb(C+[('gain offset',b.gain_bias,np.inf)]),'loo_D':loo.tolist(),'old u calibration (population SD)':float(b.calibration)}
# ---- 3 added-noise levels against the random noise of the chain
s=json.loads((RUN/'EAG_REV3_A1_chain/summary.json').read_text())['sigma_difference']['median']
for f in sorted((RUN/'EAG_REV_D_eval').glob('*.csv')):
    h=pd.read_csv(f,nrows=1)
    if {'snr_db','std_volts'}<=set(h.columns):
        z=rd(f'EAG_REV_D_eval/{f.name}'); B['noise multiples of measured noise, '+f.name]=(z[z.snr_db.astype(str)!='clean'].groupby('snr_db').std_volts.median()/s).round(1).to_dict(); break
print(json.dumps(B,indent=1,default=float)); (O/'budget.json').write_text(json.dumps(B,indent=1,default=float))
json.dump({'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'inputs':USED,'note':'exploratory; localization uses the saved per-object errors and the original search regions'},open(O/'provenance.json','w'),indent=1)
