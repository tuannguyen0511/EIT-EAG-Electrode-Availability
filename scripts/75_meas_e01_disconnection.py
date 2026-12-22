"""E-01: physical electrode disconnection versus channel removal. Plan: 06_prereg/E01_PHYSICAL_DISCONNECTION_PLAN.md
python -X utf8 75_meas_e01_disconnection.py <thucnghiem_data.zip> <EIT_EAG_thucnghiemBosung.zip>"""
import sys, io, re, json, zipfile, hashlib, datetime, importlib.util, numpy as np, pandas as pd, torch
from pathlib import Path
from scipy.ndimage import map_coordinates
H=Path(__file__).resolve(); ROOT=H.parents[1]; RUN=ROOT/'04_runs'; OUT=RUN/'EAG_MEAS_E01_disconnection'; PLAN=ROOT/'06_prereg/E01_PHYSICAL_DISCONNECTION_PLAN.md'
ZIPS=[Path(a) for a in sys.argv[1:3]]; assert len(ZIPS)==2 and not OUT.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.argv=['x']; q=importlib.util.spec_from_file_location('n',H.with_name('64_w9_net16_train.py')); n=importlib.util.module_from_spec(q); q.loader.exec_module(n); m=n.m
PX,ci,cj,CH,R=m.PX,m.ci,m.cj,m.CH,m.R; SEEDS=(42,43,44)
# ---------- recordings: complex 16x16 per kHz, mean over sweeps
def rd(z,name):
    d=pd.read_csv(io.BytesIO(z.read(name)),low_memory=False).apply(pd.to_numeric,errors='coerce').dropna(subset=['inj','meas','freq_khz','real_ohm','imag_ohm']); d=d[d.freq_khz.between(40,60)]
    X=np.full((21,16,16),np.nan,complex); g=d.groupby(['freq_khz','inj','meas'])[['real_ohm','imag_ohm']].mean().reset_index()
    X[g.freq_khz.astype(int)-40,g.inj.astype(int),g.meas.astype(int)]=g.real_ohm+1j*g.imag_ohm; return X
S={}; META={}
for z in map(zipfile.ZipFile,ZIPS):
    for f in sorted(z.namelist()):
        t=re.search(r'(\d{8}_\d{6})[^/]*\.csv$',f)
        if t and t[1] not in S:
            js=[j for j in z.namelist() if t[1] in j and j.endswith('.json')][0]; mt=json.loads(z.read(js).decode('utf8'))
            if min(mt['freqs_khz'])<=60 and max(mt['freqs_khz'])>=40: S[t[1]]=rd(z,f); META[t[1]]=(Path(js).stem,mt['rtia'],mt['sweeps'])
self_z=lambda k:np.abs(np.nanmean(S[k],0)).diagonal()
def lost_seen(k): o=self_z(k)>1e3; return tuple(e for e in range(16) if o[e] and o[(e-1)%16])   # pair e = electrodes e, e+1
def ratio(k,b,hi):
    a,c=np.abs(S[k][:hi-39]),np.abs(S[b][:hi-39]); u=(np.isfinite(a).sum((1,2))>200)&(np.isfinite(c).sum((1,2))>200); assert u.sum()>=5,(k,b)
    return np.log(np.nanmean(a[u],0)/np.nanmean(c[u],0))[ci,cj]
# ---------- pairs: arrangement, objects, lost, physical, its reference, complete, its reference, band end
L45,L1213,L456,L121314,K4=(3,4),(11,12),(3,4,5),(11,12,13),(0,4,8,12); P={1:6.5,3:4.5,6:1.5}; D='20261222_'; O='202612'
one=lambda p,c:[(P[p],0.,c)]; two=lambda p,c='PK':[(P[p],0.,'Cu'),(-P[p],0.,c)]
B1,B2,B3=D+'160858',D+'164010',D+'171708'; E0,A1=O+'21_115626',D+'135555'
F={('Cu',1):D+'161436',('Cu',3):D+'162211',('PK',1):D+'162716',('PK',3):D+'163238'}
PAIR=[('S1',f'{c} P{p}',one(p,c),l,k,b,F[c,p],B1,60) for c,p,l,k,b in [('Cu',1,L45,D+'164910',B2),('Cu',3,L45,D+'165957',B2),('PK',1,L45,D+'170910',B2),('PK',3,L45,D+'190437',B2),('Cu',1,L1213,D+'172539',B3),('Cu',3,L1213,D+'173113',B3),('PK',1,L1213,D+'173855',B3),('PK',3,L1213,D+'174359',B3)]]
S1=list(PAIR)
PAIR+=[('S2',f'Cu P{p}',one(p,'Cu'),l,O+k,E0,f,fb,60 if False else 50) for p,l,k,f,fb in [(1,L456,'20_210631',F['Cu',1],B1),(1,L121314,'20_202527',F['Cu',1],B1),(3,L456,'21_192435',F['Cu',3],B1),(3,L121314,'21_171037',F['Cu',3],B1),(6,L456,'21_212728',D+'144202',A1),(6,L121314,'21_204801',D+'144202',A1)]]
PAIR+=[('S2',f'PK P{p}',one(p,'PK'),l,k,b,O+f,E0,50) for p,l,k,b,f in [(1,L456,O+'20_230612',E0,'20_214913'),(1,L121314,O+'20_222841',E0,'20_214913'),(3,L456,O+'21_011341',E0,'20_234411'),(3,L121314,O+'21_003131',E0,'20_234411'),(6,L456,D+'150044',A1,'21_122351'),(6,L121314,O+'21_124505',E0,'21_122351')]]
PAIR+=[('S2',f'Cu+PK P{p}',two(p),l,O+k,E0,O+f,E0,50) for p,l,k,f in [(1,L456,'22_001314','20_120008'),(1,L121314,'21_233413','20_120008'),(3,L456,'21_220830','20_124314'),(3,L121314,'21_225209','20_124314'),(6,L121314,'20_142327','20_133610')]]
PAIR+=[('S2','Cu+Al P1',two(1,'Al'),K4,O+'19_234455',O+'19_205710',O+'19_225039',O+'19_205710',50)]
for g,a,ob,l,k,b,f,fb,hi in PAIR:
    assert lost_seen(k)==tuple(l),(k,l,lost_seen(k)); assert lost_seen(f)==() and lost_seen(fb)==(); assert lost_seen(b) in ((),tuple(l)); assert all(META[x][1]==1000 for x in (k,b,f,fb)),(k,b,f,fb)
print('electrode states, RTIA and bands verified for',len(PAIR),'pairs')
# ---------- methods
st=json.load(open(RUN/'EAG_W9_own_tank/settings.json')); im=m.Imager(m.setup(m.FEM(.25)),st['prior_length_cm'],st['prior_sd'])
sc=np.load(RUN/'EAG_W9_net16_vs_scale/voltage_scale.npz'); MEAN,STD=[torch.tensor(sc[k],dtype=torch.float32).cuda() for k in ('mean','std')]
def features(d,k): md=torch.nanmedian(torch.where(k>0,d,torch.nan),1,keepdim=True).values.nan_to_num(0.); return torch.cat((((d-md-MEAN)/STD).clamp(-8,8)*k,k),1)
nets=[]
for s in SEEDS:
    p=RUN/f'EAG_W9_net16_vs_s{s}'; assert sha(p/'best.pt')==json.load(open(p/'status.json'))['best_sha256']; w=n.Net().cuda().eval(); w.load_state_dict(torch.load(p/'best.pt',weights_only=True)['model']); nets.append(w)
XI=((PX[:,1]+R)/(2*R)*64-.5,(PX[:,0]+R)/(2*R)*64-.5)
def nmap(d,k):
    with torch.inference_mode(): x=features(torch.tensor((np.where(np.isfinite(d),d,0.)*k)[None],dtype=torch.float32).cuda(),torch.tensor(k[None],dtype=torch.float32).cuda()); o=[torch.softmax(w(x),1)[0].cpu().numpy().astype(float) for w in nets]
    return [map_coordinates(p[1]-p[2],XI,order=1,mode='nearest') for p in o]
def loc(img,ob,j):
    x,y,c=ob[j]; reg=np.ones(len(PX),bool) if len(ob)==1 else (PX[:,0]<0)==(x<0); v=np.where(reg,(-1 if c=='PK' else 1)*img,-np.inf); pk=v.max(); miss=pk<=0; q=reg if miss else v>=.5*pk; w=np.ones(q.sum()) if miss else v[q]
    c0=(PX[q]*w[:,None]).sum(0)/w.sum(); return c0[0],c0[1],10*np.hypot(c0[0]-x,c0[1]-y),miss
# ---------- 1. images and errors
rows=[]; IMG={'px':PX}
def ev(tag,g,a,ob,l,state,d,k):
    k=k&np.isfinite(d); maps=[('linearized',0,im.image(np.nan_to_num(d),k))]+[('network',s,x) for s,x in zip(SEEDS,nmap(d,k))]
    for me,s,x in maps:
        IMG[f'{g}|{a}|{"-".join(str(e+1) for e in l)}|{state}|{me}{s or ""}']=x.astype(np.float32)
        for j,o in enumerate(ob): u=loc(x,ob,j); rows.append((g,a,'-'.join(str(e+1) for e in l),state,me,s,j,o[2],o[0],m.steps(l,o[0],o[1]) if l else np.nan,int(k.sum()),*u))
full=np.ones(208,bool); ch=[]
for g,a,ob,l,k,b,f,fb,hi in PAIR:
    kp=m.keep(l); dp,de=ratio(k,b,hi),ratio(f,fb,hi); ev(0,g,a,ob,l,'physical',dp,kp); ev(0,g,a,ob,l,'emulated',de,kp); ev(0,g,a,ob,l,'complete',de,full)
    if g=='S1': ev(0,g,a,ob,l,'physical, complete ref.',ratio(k,B1,hi),kp)
    r=(dp-de)[kp]; ch.append((g,a,'-'.join(str(e+1) for e in l),int(kp.sum()),100*np.median(abs(r-np.median(r))),100*np.sqrt(np.mean((r-r.mean())**2)),100*np.median(abs(de[kp]-np.median(de[kp]))),100*np.sqrt(np.var(de[kp])),np.corrcoef(dp[kp],de[kp])[0,1]))
B4,C4=D+'175920',D+'180654'; ev(0,'S1','Cu P3 repeat',one(3,'Cu'),(),'complete',ratio(C4,B4,60),full)
E=pd.DataFrame(rows,columns='session,arrangement,lost,state,method,seed,object,material,x_cm,steps_to_lost,n_channels,est_x_cm,est_y_cm,error_mm,missed'.split(','))
# ---------- 2. channel level
r=ratio(C4,B4,60)-ratio(F['Cu',3],B1,60); fl=[]
for l in ((),L45,L1213): k=m.keep(l) if l else full; u=r[k]; fl.append(('S1','floor: Cu P3 repeat','-'.join(str(e+1) for e in l) or 'none',int(k.sum()),100*np.median(abs(u-np.median(u))),100*np.std(u),np.nan,np.nan,np.nan))
C=pd.DataFrame(ch+fl,columns='session,arrangement,lost,n_channels,diff_median_abs_pct,diff_rms_pct,signal_median_abs_pct,signal_rms_pct,correlation'.split(','))
# ---------- 3. empty tank and 4. forward model
fe=m.FEM(.25); V0=fe.V()[ci,cj]
def off(l):
    G=m.FEM(.25); A=G.E.tolil()
    for e in l:
        nd=[j for j in A.rows[G.n+e] if j<G.n]
        for i in nd:
            for j in nd: A[i,j]=0.
            A[i,G.n+e]=0.; A[G.n+e,i]=0.
        A[G.n+e,G.n+e]=1.
    A[0,0]=max(A[0,0],1.); G.E=A.tocsc(); return G.V()[ci,cj]
em=[]; near=lambda l:np.array([min(min((e-p)%16,(p-e)%16) for e in l for p in (i,(i+1)%16,j,(j+1)%16)) for i,j in zip(ci,cj)])
EM={}
for nm,l,b in (('B2/B1',L45,B2),('B3/B1',L1213,B3),('B4/B1, on channels kept for 4-5',L45,B4),('B4/B1, on channels kept for 12-13',L1213,B4)):
    k=m.keep(l); u=ratio(b,B1,60); s_=np.log(off(l)/V0); EM[nm]=u; EM['model '+'-'.join(str(e+1) for e in l)]=s_; nr=near(l)
    for w,q_ in (('all kept',k),('next to a lost electrode',k&(nr==1)),('others',k&(nr>1))):
        v=u[q_]-np.median(u[k]); t=s_[q_]; em.append((nm,w,int(q_.sum()),100*np.median(abs(v)),100*np.sqrt(np.mean(v**2)),100*np.median(abs(t)),100*np.sqrt(np.mean(t**2)),100*abs(t).max(),np.corrcoef(u[q_],t)[0,1]))
M_=pd.DataFrame(em,columns='comparison,channels,n,measured_median_abs_pct,measured_rms_pct,model_median_abs_pct,model_rms_pct,model_max_pct,correlation_with_model'.split(','))
# ---------- pair table
key=['session','arrangement','lost','object','material','x_cm','steps_to_lost','method']; T=E[E.lost!=''].groupby(key+['state']).agg(err=('error_mm','mean'),out=('error_mm',lambda v:(v>10).mean()>.5)).unstack('state'); T.columns=[f'{a}|{b}' for a,b in T.columns]; T=T.reset_index()
T['diff_mm']=T['err|physical']-T['err|emulated']; T['same_outcome']=T['out|physical'].astype(bool)==T['out|emulated'].astype(bool)
OUT.mkdir(); E.to_csv(OUT/'errors.csv',index=False); C.to_csv(OUT/'channels.csv',index=False); M_.to_csv(OUT/'empty_tank.csv',index=False); T.to_csv(OUT/'pairs.csv',index=False); np.savez_compressed(OUT/'images.npz',**IMG); np.savez_compressed(OUT/'channel_vectors.npz',ci=ci,cj=cj,**EM)
json.dump({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':sha(H),'plan_sha256':sha(PLAN),'inputs':{str(z):sha(z) for z in ZIPS},'recordings':{x:META[x] for q in PAIR for x in (q[4],q[5],q[6],q[7])},'status':'COMPLETE'},open(OUT/'provenance.json','w',encoding='utf8'),indent=1)
pd.set_option('display.width',260,'display.max_columns',40,'display.max_rows',200,'display.float_format',lambda v:f'{v:.2f}')
print(T.drop(columns=['x_cm']).to_string()); print(C.to_string()); print(M_.to_string()); print(E[E.arrangement=='Cu P3 repeat'][['method','seed','error_mm']].to_string())
for (g,me),u in T.groupby(['session','method']): print(g,me,'n',len(u),'same outcome',int(u.same_outcome.sum()),'median |diff| %.2f'%u.diff_mm.abs().median(),'max |diff| where both inside %.2f'%u[~u['out|physical'].astype(bool)&~u['out|emulated'].astype(bool)].diff_mm.abs().max())
