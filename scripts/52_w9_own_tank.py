"""W9: electrode removal on the group's own 16-electrode tank (Appl. Sci. 2024, 14, 2141). See ANALYSIS_PLAN.md.
python 52_w9_own_tank.py <data folder> [plainref|thr70|band20]   (variants = sensitivity checks, own subfolder)"""
import sys, re, zipfile, json, hashlib, numpy as np, xml.etree.ElementTree as ET, scipy.sparse as sp, scipy.sparse.linalg as sl, csv
from pathlib import Path
from scipy.spatial import Delaunay
from scipy.stats import spearmanr, rankdata
OUT=Path(__file__).resolve().parents[1]/'04_runs'/'EAG_W9_own_tank'; NE=16; R=8.0; RO=1.0; EW=1.0; CON,INS=1e2,1e-2; NOISE=.03; BAND=slice(39,60)
rng=np.random.default_rng(20261214); VAR=sys.argv[2] if len(sys.argv)>2 else ''; THR=.7 if VAR=='thr70' else .5
if VAR=='band20': BAND=slice(19,40)
if VAR: OUT=OUT/('sensitivity_'+VAR); OUT.mkdir(exist_ok=True)
# ---------- data
NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'; RN='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
def read(f):
    z=zipfile.ZipFile(f); rel={x.get('Id'):x.get('Target') for x in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}; out={}
    for s in ET.fromstring(z.read('xl/workbook.xml')).find(NS+'sheets'):
        if s.get('name')=='Sheet1': continue
        A=np.full((600,220),np.nan)
        for _,e in ET.iterparse(z.open('xl/'+rel[s.get(RN)])):
            if e.tag==NS+'c' and e.get('t') in(None,'n') and e.find(NS+'v') is not None:
                m=re.match(r'([A-Z]+)(\d+)',e.get('r')); c=0
                for ch in m[1]: c=c*26+ord(ch)-64
                if int(m[2])<=600 and c<=220: A[int(m[2])-1,c-1]=float(e.find(NS+'v').text)
            elif e.tag==NS+'row': e.clear()
        h=np.allclose(A[0],np.arange(1,221)); X=A[1:257] if h else A[:256]; assert np.isfinite(X).all(); out[s.get('name')]=X.T.reshape(220,16,16)
    return out
def meta(n):
    """series, [(x,y,material)]"""
    q=n.lower().replace('cm',''); x=float(q[-3:])
    if q[0]=='1': s,c=(('1Cu','Cu') if 'kl' in q else ('1PK','PK') if 'pk' in q else ('1Al','Al')); return s,[(-x,0.,c)]
    y={'4':0.,'3':2.,'2':4.,'1':6.}[q[1]]
    if 'pk' in q: return '2PK',[(-x,y,'PK'),(x,y,'PK')]
    if 'mix' in q: return 'MIX',[(-x,y,'PK'),(x,y,'Al')]
    return '2metal',[(-x,y,'Cu'),(x,y,'Al')]
# ---------- 2-D complete electrode model, electrode 1 at the top, clockwise
class FEM:
    def __init__(s,h,z=1e-3):
        nb=int(round(2*np.pi*R/h/NE))*NE*2; nr=int(R/h); p=[np.zeros((1,2))]
        for i in range(1,nr+1):
            r=R*i/nr; n=nb if i==nr else max(6,int(round(2*np.pi*r/h))); t=2*np.pi*(np.arange(n)+(.5*(i%2) if i<nr else 0))/n; p.append(np.c_[r*np.cos(t),r*np.sin(t)])
        p=np.vstack(p); T=Delaunay(p).simplices; ar=lambda T:.5*((p[T[:,1],0]-p[T[:,0],0])*(p[T[:,2],1]-p[T[:,0],1])-(p[T[:,1],1]-p[T[:,0],1])*(p[T[:,2],0]-p[T[:,0],0]))
        T=T[np.abs(ar(T))>1e-9]; a=ar(T); T[a<0]=T[a<0][:,[0,2,1]]; s.T=T; s.A=ar(T); s.n=n=len(p); x,y=p[T,0],p[T,1]
        s.G=np.stack([np.stack([y[:,1]-y[:,2],y[:,2]-y[:,0],y[:,0]-y[:,1]],1),np.stack([x[:,2]-x[:,1],x[:,0]-x[:,2],x[:,1]-x[:,0]],1)],1)/(2*s.A[:,None,None])
        s.Ke=np.einsum('eki,ekj,e->eij',s.G,s.G,s.A); s.I=np.repeat(T,3,1).ravel(); s.J=np.tile(T,(1,3)).ravel(); s.c=p[T].mean(1); B=np.arange(n-nb,n); r,c,v=[],[],[]
        for e in range(NE):
            t=np.pi/2-2*np.pi*e/NE
            for k in range(nb):
                i,j=B[k],B[(k+1)%nb]; q=p[i]+p[j]
                if abs(np.angle(np.exp(1j*(np.arctan2(q[1],q[0])-t))))*R<=EW/2:
                    L=np.linalg.norm(p[i]-p[j])/z
                    for a_,b_,w in((i,i,L/3),(j,j,L/3),(i,j,L/6),(j,i,L/6),(i,n+e,-L/2),(n+e,i,-L/2),(j,n+e,-L/2),(n+e,j,-L/2),(n+e,n+e,L)): r.append(a_);c.append(b_);v.append(w)
        r.append(0);c.append(0);v.append(1.); s.E=sp.csc_matrix((v,(r,c)),shape=(n+NE,)*2); s.D=np.eye(NE)-np.roll(np.eye(NE),1,1)
    def u(s,sig):
        K=sp.csc_matrix(((s.Ke*sig[:,None,None]).ravel(),(s.I,s.J)),shape=(s.n+NE,)*2)+s.E; b=np.zeros((s.n+NE,NE)); b[s.n:]=s.D.T; return sl.splu(K.tocsc()).solve(b)
    def V(s,objs=()):
        g=np.ones(len(s.T))
        for x,y,c in objs: g[np.hypot(s.c[:,0]-x,s.c[:,1]-y)<=RO]=c
        return np.abs((s.D@s.u(g)[s.n:]).T)
    def Jlog(s):
        u=s.u(np.ones(len(s.T))); V=(s.D@u[s.n:]).T; g=np.einsum('eki,eid->ekd',s.G,u[s.T]); return np.einsum('eki,ekj,e->ije',g,g,s.A)/V[...,None]*-1
CH=np.array([[min((i-j)%16,(j-i)%16)>1 for j in range(16)] for i in range(16)]); ci,cj=np.where(CH)
SG={'Cu':CON,'Al':CON,'PK':INS}
def keep(m):
    b=np.zeros(16,bool); b[list(m)]=1; b=b|np.roll(b,-1); return ~(b[ci]|b[cj])
MASKS=[('block',k,tuple(sorted((s+i)%16 for i in range(k)))) for k in (1,2,3,4) for s in range(16)]+[('spread',2,(s,s+8)) for s in range(8)]+[('spread',4,tuple(s+4*i for i in range(4))) for s in range(4)]
# ---------- imaging
g=np.arange(-R+.125,R,.25); PX=np.array([(x,y) for x in g for y in g if np.hypot(x,y)<=R-.1])
def setup(fem):
    J=fem.Jlog()[ci,cj]; a=np.argmin(((fem.c[:,None]-PX[None])**2).sum(-1),1) if len(fem.c)*len(PX)<4e8 else None; Jp=np.zeros((208,len(PX))); np.add.at(Jp.T,a,J.T); return Jp
def prior(l,s): return s*s*np.exp(-((PX[:,None]-PX[None])**2).sum(-1)/(2*l*l))
class Imager:
    def __init__(s,Jp,l,sd): s.C=prior(l,sd); s.CJ=s.C@Jp.T; s.S=Jp@s.CJ+NOISE**2*np.eye(208)+4.; s.memo={}
    def W(s,k):
        b=k.tobytes()
        if b not in s.memo: s.memo[b]=s.CJ[:,k]@np.linalg.inv(s.S[np.ix_(k,k)])
        return s.memo[b]
    def image(s,d,k): return s.W(k)@d[k]
    def var(s,k): return np.diag(s.C)-np.einsum('ij,ij->i',s.W(k),s.CJ[:,k])
def locate(im,objs):
    out=[]
    for x,y,c in objs:
        h=np.ones(len(PX),bool) if len(objs)==1 else (PX[:,0]<0)==(x<0); v=np.where(h,im*(1 if c!='PK' else -1),-np.inf); pk=v.max()
        if pk<=0: out.append((np.nan,np.nan,np.nan)); continue
        q=v>=THR*pk; w=v[q]; cx,cy=(PX[q]*w[:,None]).sum(0)/w.sum(); out.append((cx,cy,10*np.hypot(cx-x,cy-y)))
    return out
def steps(m,x,y):
    a=((np.pi/2-np.arctan2(y,x))%(2*np.pi))/(2*np.pi/16); return min(min((e-a)%16,(a-e)%16) for e in m)
def ci95(v): return np.percentile(v,[2.5,97.5])
if __name__=='__main__':
    src=Path(sys.argv[1]); files=['Contrast_final.xlsx','Contrast_final_1VAT.xlsx']; D={}
    for f in files: D.update(read(src/f))
    M={n:meta(n) for n in D}; assert len(D)==56
    fine,coarse=FEM(.25),FEM(.30); V0=fine.V()[ci,cj]; Jp=setup(fine)
    # simulation-only choice of the prior (data from the other mesh, 3% noise)
    V0c=coarse.V()[ci,cj]; full=np.ones(208,bool); sims={n:np.log(coarse.V([(x,y,SG[c]) for x,y,c in M[n][1]])[ci,cj]/V0c) for n in D}; nz={n:rng.normal(0,NOISE,208) for n in D}; G=[]
    for l in (.5,.75,1.,1.5):
        for sd in (.3,1.,3.):
            im=Imager(Jp,l,sd); e=[q[2] for n in D for q in locate(im.image(sims[n]+nz[n],full),M[n][1])]; G.append((np.nanmean(e),int(np.isnan(e).sum()),l,sd))
    G.sort(); _,_,l,sd=G[0]; print('prior grid (mean err mm, misses, length, sd):',[tuple(round(float(z),2) for z in q) for q in G[:4]]); im=Imager(Jp,l,sd)
    json.dump({'prior_length_cm':l,'prior_sd':sd,'sim_mean_error_mm':float(G[0][0]),'noise':NOISE,'sha256':{f:hashlib.sha256((src/f).read_bytes()).hexdigest() for f in files}},open(OUT/'settings.json','w'),indent=1)
    # log data, missing channels, leave-one-out reference
    Y,ok={}, {}
    for n in D: X=D[n][BAND][:,ci,cj]; ok[n]=(X>0).all(0); Y[n]=np.log(np.where(ok[n],X.mean(0),np.nan))-np.log(V0)
    one={n:[np.log(fine.V([(x,y,SG[c])])[ci,cj]/V0) for x,y,c in M[n][1]] for n in D}; data={}; amps={}
    for n in D:
        tr=[k for k in D if k!=n and M[k][0]==M[n][0]]; Yt=np.array([Y[k] for k in tr]); no=len(one[n]); S=np.array([one[k] for k in tr])  # sheets x obj x ch
        bad=~np.isfinite(Yt).all(0); w=np.ones(no); gn=np.zeros(len(tr))
        cen=lambda A:(A-A[:,~bad].mean(1,keepdims=True)-(A-A[:,~bad].mean(1,keepdims=True)).mean(0))[:,~bad]
        w=np.linalg.lstsq(np.array([cen(S[:,o]).ravel() for o in range(no)]).T,cen(Yt).ravel(),rcond=None)[0]; res=Yt-(0 if VAR=='plainref' else 1)*np.einsum('o,koc->kc',w,S); res-=np.nanmedian(res,1)[:,None]
        ref=np.nanmean(res,0); data[n]=Y[n]-ref; amps[n]=w; ok[n]&=np.isfinite(ref)
    # images and errors
    rows=[]; imgs={}; vf=im.var(full)
    mv=[(f,k,m,keep(m)) for f,k,m in MASKS]; vm=[im.var(q[3]) for q in mv]
    for n in D:
        base=im.image(data[n],ok[n]); L0=locate(base,M[n][1]); imgs[n]=base
        for o,(x,y,c) in enumerate(M[n][1]): rows.append([n,M[n][0],o,c,x,y,'full',0,'',int(ok[n].sum()),'',1.,*L0[o],0.,np.nan])
        for (f,k,m,kp),v in zip(mv,vm):
            a=im.image(data[n],ok[n]&kp); q=locate(a,M[n][1])
            for o,(x,y,c) in enumerate(M[n][1]):
                z=np.hypot(PX[:,0]-x,PX[:,1]-y)<=RO; rows.append([n,M[n][0],o,c,x,y,f,k,'-'.join(str(e+1) for e in m),int((ok[n]&kp).sum()),round(steps(m,x,y),3),float(np.mean(v[z])/np.mean(vf[z])),*q[o],q[o][2]-L0[o][2],float(np.linalg.norm(a-base)/np.linalg.norm(base))])
    H='sheet,series,object,material,x_cm,y_cm,family,k,lost_electrodes,n_channels,steps_to_lost,local_variance_ratio,est_x_cm,est_y_cm,error_mm,delta_error_mm,image_change'.split(',')
    w=csv.writer(open(OUT/'errors.csv','w',newline='')); w.writerow(H); w.writerows(rows); np.savez_compressed(OUT/'images.npz',px=PX,names=np.array(list(imgs)),full=np.array(list(imgs.values())),jp=Jp,data=np.array([data[n] for n in imgs]),ok=np.array([ok[n] for n in imgs]),length=l,sd=sd)
    import pandas as pd
    T=pd.DataFrame(rows,columns=H); F=T[T.family=='full']; T=T[T.family!='full'].copy(); T['steps_to_lost']=T.steps_to_lost.astype(float); sh=list(D); res=[]
    bt=[rng.integers(0,len(sh),len(sh)) for _ in range(10000)]
    def boot(s): # s: per-sheet value
        v=s.reindex(sh).values; return float(np.nanmean(v)),*map(float,ci95([np.nanmean(v[b]) for b in bt])),int(np.isfinite(v).sum())
    add=lambda n,v:(res.append((n,*v)),print(f'{n:46s} {v[0]:8.3f} [{v[1]:.3f}, {v[2]:.3f}] n={v[3]}'))
    add('full montage error mm',boot(F.groupby('sheet').error_mm.mean()))
    for c in ('Cu','Al','PK'): add(f'full montage error mm, {c}',boot(F[F.material==c].groupby('sheet').error_mm.mean()))
    print('missing location: full',int(F.error_mm.isna().sum()),' with loss',int(T.error_mm.isna().sum()),'of',len(T))
    Bk=T[T.family=='block']
    ch={}  # chance level: the location rule read against the layouts of the other sheets of the same kind
    for n in D: ch[n]=np.mean([q[2] for k in D if k!=n and [o[2] for o in M[k][1]]==[o[2] for o in M[n][1]] for q in locate(imgs[n],M[k][1])])
    add('control: error against other layouts mm',boot(pd.Series(ch)))
    for k in (1,2,3,4):
        q=Bk[Bk.k==k]; a=q[q.steps_to_lost<=1].groupby('sheet').delta_error_mm.mean(); b=q[q.steps_to_lost>=4].groupby('sheet').delta_error_mm.mean()
        add(f'P1 k={k} near (<=1 step)',boot(a)); add(f'P1 k={k} far (>=4 steps)',boot(b)); add(f'P1 k={k} near minus far',boot(a-b))
        rs=q.groupby('sheet').apply(lambda z:np.mean([spearmanr(u.local_variance_ratio,u.delta_error_mm,nan_policy='omit')[0] for _,u in z.groupby('object')]),include_groups=False); add(f'P2 k={k} Spearman across positions',boot(rs))
    a=T[(T.family=='spread')&(T.k==4)].groupby('sheet'); b=Bk[Bk.k==4].groupby('sheet'); add('S1 k=4 block',boot(b.delta_error_mm.mean())); add('S1 k=4 spread',boot(a.delta_error_mm.mean())); add('S1 k=4 block minus spread',boot(b.delta_error_mm.mean()-a.delta_error_mm.mean()))
    for c in ('Cu','Al','PK'):
        q=Bk[(Bk.k==3)&(Bk.material==c)]; add(f'S2 k=3 near minus far, {c}',boot(q[q.steps_to_lost<=1].groupby('sheet').delta_error_mm.mean()-q[q.steps_to_lost>=4].groupby('sheet').delta_error_mm.mean()))
    q=Bk[Bk.k==3].copy(); q['r']=np.hypot(q.x_cm.astype(float),q.y_cm.astype(float))
    for lo,hi in ((0,4),(4,6),(6,8)): u=q[(q.r>=lo)&(q.r<hi)]; add(f'S3 k=3 near minus far, r {lo}-{hi} cm',boot(u[u.steps_to_lost<=1].groupby('sheet').delta_error_mm.mean()-u[u.steps_to_lost>=4].groupby('sheet').delta_error_mm.mean()))
    w=csv.writer(open(OUT/'summary.csv','w',newline='')); w.writerow(['quantity','mean','lo95','hi95','n_sheets']); w.writerows(res)
    pd.DataFrame([(n,M[n][0],int(ok[n].sum()),*np.r_[amps[n],np.nan][:2]) for n in D],columns=['sheet','series','channels_used','amp_left','amp_right']).to_csv(OUT/'sheets.csv',index=False)
