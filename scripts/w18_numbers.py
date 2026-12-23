"""W18 numbers, see 06_prereg/W18_NUMBERS_PLAN.md (exploratory, saved runs only except the position shifts, which rerun script 52).
python 03_scripts/w18_numbers.py <tank A data folder>  ->  04_runs/EAG_W18_numbers/ (must not exist)"""
import sys,json,hashlib,subprocess,numpy as np,pandas as pd,scipy.io as sio
from pathlib import Path
from scipy.stats import t as T
R=Path(__file__).resolve().parents[1]; RUN=R/'04_runs'; O=RUN/'EAG_W18_numbers'; SRC=R/'03_scripts/52_w9_own_tank.py'
def shifted(data,out,dx,dy):
    s=SRC.read_text(encoding='utf-8'); a="OUT=Path(__file__).resolve().parents[1]/'04_runs'/'EAG_W9_own_tank'"; b="M={n:meta(n) for n in D}"; assert s.count(a)==1==s.count(b)
    s=s.replace(a,f"OUT=Path(r'{out}')").replace(b,f"M={{n:(meta(n)[0],[(x+{dx}*(1 if x>0 else -1),y+{dy},c) for x,y,c in meta(n)[1]]) for n in D}}")
    sys.argv=['52',data]; exec(compile(s,'s52','exec'),{'__name__':'__main__','__file__':str(SRC)})
if len(sys.argv)>3: shifted(sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4])); sys.exit()
O.mkdir(); USED={}; res={}
def rd(p,**k): f=RUN/p; USED[p]=hashlib.sha256(f.read_bytes()).hexdigest(); return pd.read_csv(f,low_memory=False,**k)
def comb(c): u=np.array([x[1] for x in c]); v=np.array([x[2] for x in c],float); uc=np.sqrt((u**2).sum()); nu=uc**4/(u**4/v).sum(); k=T.ppf(.975,nu); return dict(u_c=uc,nu_eff=nu,k_p=k,U=k*uc)
# 1
def ph(n,kind='level'):
    d=rd(f'EAG_REV3_C_eval/scores/{n}/{kind}_scores.csv'); return d[(d.variant=='N0')&(d.scope==kind)].groupby('key').official_ktc_score.mean()
net=pd.concat([ph(f'S-CA_s{s}') for s in (42,43,44)],axis=1).mean(axis=1); lin=ph('classical'); nop=pd.concat([ph(f'S-B_s{s}') for s in (42,43,44)],axis=1).mean(axis=1)
def med(d): return dict(mean=d.mean(),median=d.median(),n_pos=int((d>0).sum()),n=len(d),without_two_largest=d.sort_values()[:-2].mean(),largest=d.sort_values()[-2:].round(3).to_dict())
d=net-lin; assert len(d)==21 and abs(d.mean()-.066)<.0006; L=d.index.str[1]; uph=np.sqrt((d.groupby(L).var(ddof=1)/3).sum())/7
old=json.loads((RUN/'EAG_W16_numbers/budget.json').read_text()); C=[(a,b,np.inf if v is None else v) for a,b,v in old['components']]; assert C[0][0]=='phantom sampling'; C[0]=('phantom sampling, n-1',uph,14); go=rd('EAG_REV3_D_uncertainty_HF2/uncertainty_budget.csv').set_index('component').u.gain_bias
res['D']=dict(components=[(a,float(b),None if np.isinf(v) else v) for a,b,v in C],budget=comb(C),with_gain_offset=comb(C+[('g',go,np.inf)])); res['D_paired']=med(d); res['on_current_minus_none']=med(net-nop)
# 2
def E(f,full=False):
    t=pd.read_csv(f); t=t[(t.family=='block')&(t.k==3)]; s=t.steps_to_lost.astype(float); e=t[s<=1].groupby('sheet').delta_error_mm.mean()-t[s>=4].groupby('sheet').delta_error_mm.mean(); return e
B='EAG_W9_own_tank/'; rd(B+'errors.csv'); e=E(RUN/B/'errors.csv'); E0=e.mean(); assert abs(E0-20.33)<.01
t=pd.read_csv(RUN/B/'errors.csv'); lay=t.groupby('sheet').apply(lambda z:(round(abs(z.x_cm.iloc[0]),1),round(z.y_cm.iloc[0],1)),include_groups=False).reindex(e.index); G=[g.to_numpy() for _,g in e.groupby(lay)]; n=len(G); assert n==20
rng=np.random.default_rng(18); b=np.array([np.concatenate([G[i] for i in rng.integers(0,n,n)]).mean() for _ in range(10000)])
V={v:E(RUN/B/f'sensitivity_{v}/errors.csv').mean()-E0 for v in ('plainref','thr70','band20')}
P={}; procs=[]
for nm,dx,dy in (('x+1mm',.1,0),('x-1mm',-.1,0),('y+1mm',0,.1),('y-1mm',0,-.1)): (O/nm).mkdir(); procs.append((nm,subprocess.Popen([sys.executable,'-X','utf8','-W','ignore',__file__,sys.argv[1],str(O/nm),str(dx),str(dy)],stdout=open(O/nm/'log.txt','w'),stderr=subprocess.STDOUT)))
for nm,p in procs:
    assert p.wait()==0,nm; q=pd.read_csv(O/nm/'errors.csv'); P[nm]=dict(E=E(O/nm/'errors.csv').mean(),full_error=q[q.family=='full'].groupby('sheet').error_mm.mean().mean())
pos=max(abs(v['E']-E0) for v in P.values()); r3=np.sqrt(3); CE=[('position sampling',b.std(ddof=1)*np.sqrt(n/(n-1)),n-1),('channel reference',abs(V['plainref'])/r3,np.inf),('cylinder position, 1 mm',pos/r3,np.inf),('threshold',abs(V['thr70'])/r3,np.inf),('band',abs(V['band20'])/r3,np.inf)]
res['E']=dict(E=E0,n_coordinates=n,interval_over_coordinates=np.percentile(b,[2.5,97.5]).tolist(),variant_changes=V,position_shifts=P,components=[(a,float(u),None if np.isinf(v) else v) for a,u,v in CE],budget=comb(CE))
# 3
D=rd('EAG_REV3_D_stats/resume_001/mask_descriptors.csv').set_index('mask_id'); mk=lambda n:rd(f'EAG_REV3_C_eval/scores/{n}/mask_scores.csv').query("variant=='N0' and scope=='mask'").groupby('mask_id').official_ktc_score.mean()
D['net']=pd.concat([mk(f'S-CA_s{s}') for s in (42,43,44)],axis=1).mean(axis=1); D['lin']=mk('classical'); I=sio.loadmat(R/'01_data_real/REAL03_KTC2023/EvaluationData/EvaluationData/evaluation_datasets/level1/ref.mat')['Injref']
off={m['id']:[x-1 for x in m['E_off']] for m in json.loads((RUN/'EAG_S02_masks_A1/mask_battery_v1.json').read_text())['masks']}
K={m:[j for j in range(I.shape[1]) if not I[o,j].any()] for m,o in off.items()}; D['ninj']=pd.Series({m:len(k) for m,k in K.items()}); D['rank']=pd.Series({m:np.linalg.matrix_rank(I[:,k]) if k else 0 for m,k in K.items()})
w=D[(D.k>0)&(D.N_valid>0)]; res['within_nL']={'n_masks':len(w)}
for y in ('net','lin'):
    for x in ('OED_D','N_valid','ninj','rank'): z=w.groupby('k')[[x,y]].rank(); z=z-z.groupby(w.k).transform('mean'); res['within_nL'][f'{y}~{x}']=np.corrcoef(z[x],z[y])[0,1]
# 4
q=t[t.family=='block'].copy()
def dist(r): a=np.array([np.pi/2-2*np.pi*(int(m)-1)/16 for m in str(r.lost_electrodes).split('-')]); return np.hypot(8*np.cos(a)-r.x_cm,8*np.sin(a)-r.y_cm).min()/16
q['d']=q.apply(dist,axis=1); rows=[]
for k in (1,2,3,4):
    for lo,hi in ((0,.1),(.1,.2),(.2,.3),(.3,.4),(.4,1.1)):
        z=q[(q.k==k)&(q.d>lo)&(q.d<=hi)]; v=z.groupby('sheet').delta_error_mm.agg(['sum','size']).to_numpy(float); i=rng.integers(0,len(v),(10000,len(v))); bb=v[i].sum(1); rows.append((k,lo,hi,len(z),len(v),z.delta_error_mm.mean(),*np.percentile(bb[:,0]/bb[:,1],[2.5,97.5]),z.delta_error_mm.median(),(z.error_mm>10).mean()))
DT=pd.DataFrame(rows,columns='k,d_lo,d_hi,n,n_arr,mean_mm,lo95,hi95,median_mm,share_gt10'.split(',')); DT.to_csv(O/'distance_diameters.csv',index=False); print(DT.round(2).to_string())
# 6
c=rd('EAG_MEAS_E01_disconnection/channels.csv'); c=c[c.session=='S1'].dropna(subset=['signal_median_abs_pct']); c['ratio']=c.diff_median_abs_pct/c.signal_median_abs_pct; res['E01_ratio']={l:[g.ratio.min(),g.ratio.max()] for l,g in c.groupby('lost')}
print(json.dumps(res,indent=1,default=float)); (O/'numbers.json').write_text(json.dumps(res,indent=1,default=float)); D.to_csv(O/'masks.csv')
json.dump({'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'plan_sha256':hashlib.sha256((R/'06_prereg/W18_NUMBERS_PLAN.md').read_bytes()).hexdigest(),'script52_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'inputs':USED},open(O/'provenance.json','w'),indent=1)
