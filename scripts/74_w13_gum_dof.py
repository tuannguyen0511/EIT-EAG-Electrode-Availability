"""W13: effective degrees of freedom (Welch-Satterthwaite) and a fully correlated gain variant for the uncertainty budget of D.
Components = Table IV of the manuscript (EAG_REV3 uncertainty budget). Type B: infinite dof. python 74_w13_gum_dof.py"""
import math, json, hashlib; from pathlib import Path; from scipy.stats import t
H=Path(__file__).resolve(); OUT=H.parents[1]/'04_runs/EAG_W13_gum'; OUT.mkdir()
C={'phantom sampling':(0.0475,20),'calibration a,b':(0.0278,3),'uncorrected gain offset':(0.0179,math.inf),'gain handling':(0.0123,math.inf),'ground truth':(0.0070,math.inf),'training seed':(0.0014,2),'repeatability':(0.0002,199)}
def ws(c):
    uc=math.sqrt(sum(u*u for u,_ in c.values())); nu=uc**4/sum(u**4/n for u,n in c.values() if n!=math.inf); k=float(t.ppf(.975,nu)); return dict(u_c=uc,nu_eff=nu,k95=k,U=k*uc)
cor=dict(C); g=cor.pop('uncorrected gain offset')[0]+cor.pop('gain handling')[0]; cor['gain (r=1)']=(g,math.inf)
no=dict(C); no.pop('uncorrected gain offset')
res={'independent':ws(C),'gain rows fully correlated':ws(cor),'without gain offset':ws(no),'components':{k:[u,None if n==math.inf else n] for k,(u,n) in C.items()},'script_sha256':hashlib.sha256(H.read_bytes()).hexdigest()}
json.dump(res,open(OUT/'gum_dof.json','w'),indent=1); print(json.dumps({k:v for k,v in res.items() if k not in('components',)},indent=1))
