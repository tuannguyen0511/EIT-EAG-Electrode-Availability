"""E2 stage 50: nonlinear Gauss-Newton reconstruction with smoothed TV on the KTC2023 complete electrode model (GPU, double).
Training phantoms only.  python 50_tv_dev.py check | grid"""
import scipy.sparse.linalg as spl; import sys, json, time, hashlib, datetime, importlib.util, numpy as np, torch, pandas as pd, scipy.sparse as sps
from pathlib import Path; from scipy.io import loadmat
H=Path(__file__).resolve(); ROOT=H.parents[1]; OUT=ROOT/'04_runs/EAG_W9_TV_dev'
sp_=importlib.util.spec_from_file_location('ev',H.with_name('39a_rev3_evaluate.py')); ev=importlib.util.module_from_spec(sp_); sp_.loader.exec_module(ev)
DV,DT='cuda',torch.float64; tt=lambda a:torch.as_tensor(np.array(a,dtype=float),device=DV,dtype=DT); ti=lambda a:torch.as_tensor(np.array(a,dtype=np.int64),device=DV)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
class TV:
    def __init__(s,inj,mpat):
        Fwd,Mes,Reg,s.scorer,Aux=ev.load_vendor(); s.cl=ev.Classical(inj,mpat,Fwd,Mes,Reg,s.scorer,Aux); s.aux=Aux; so=s.cl.solver; M2=so.Mesh2
        s.ng=M2.g.shape[0]; s.ns=len(s.cl.mesh.g); s.HT=np.array([np.asarray(e.Topology).ravel() for e in M2.Element]).astype(np.int64); v=s.HT[:,[0,2,4]]; assert v.max()<s.ns
        g=M2.g; ip=np.array([[.5,0],[.5,.5],[0,.5]]); K=np.zeros((len(v),3,6,6)); s.n=s.ng+31
        for r,t in ip:
            S=np.array([1-r-t,r,t]); L=np.array([[4*(r+t)-3,-8*r-4*t+4,4*r-1,4*t,0,-4*t],[4*(r+t)-3,-4*r,0,4*r,4*t-1,-8*t-4*r+4]])
            J=np.einsum('ai,eik->eak',L,g[s.HT]); G=np.linalg.solve(J,np.broadcast_to(L,(len(v),2,6))); K+=np.einsum('i,eaj,eak,e->eijk',S,G,G,np.abs(np.linalg.det(J)))/6
        s.K=tt(K); s.v=ti(v); s.H=ti(s.HT); s.lin=(s.H[:,:,None]*s.n+s.H[:,None,:]).reshape(-1)
        so.SolveForward(np.ones((s.ns,1)),np.full((32,1),1e-6)); one=sps.coo_matrix((K.sum(1).ravel(),(np.repeat(s.HT,6,1).ravel(),np.tile(s.HT,(1,6)).ravel())),shape=(s.n,s.n)); s.S0=tt(np.asarray((so.A-one.tocsr()).todense()))
        C=np.vstack([np.ones((1,31)),-np.eye(31)]); s.Pi=tt(C.T@inj); s.Pm=tt(C.T@mpat)  # 31 x 76, 31 x 31
        s.bn=np.zeros((s.n,31)); s.bn[s.ng:]=np.eye(31); s.S0c=sps.csc_matrix(s.S0.cpu().numpy()); s.Kn=K; s.vn=v; s.I=np.repeat(s.HT,6,1).ravel(); s.Jx=np.tile(s.HT,(1,6)).ravel(); del s.S0
        # P1 gradient of the coarse sigma field, one per element (TV is element-wise constant gradient)
        x=g[v]; d=np.stack([np.stack([x[:,1,1]-x[:,2,1],x[:,2,1]-x[:,0,1],x[:,0,1]-x[:,1,1]],1),np.stack([x[:,2,0]-x[:,1,0],x[:,0,0]-x[:,2,0],x[:,1,0]-x[:,0,0]],1)],1)
        a=(x[:,1,0]-x[:,0,0])*(x[:,2,1]-x[:,0,1])-(x[:,1,1]-x[:,0,1])*(x[:,2,0]-x[:,0,0]); s.Gr=tt(d/a[:,None,None]); s.ar=tt(np.abs(a)/2); s.vl=(s.v[:,:,None]*s.ns+s.v[:,None,:]).reshape(-1)
    def field(s,sig):
        """nodal and electrode potentials for the 31 electrode basis currents (sparse direct solution)"""
        V=(s.Kn*sig.cpu().numpy()[s.vn][:,:,None,None]).sum(1).ravel(); A=sps.csc_matrix((V,(s.I,s.Jx)),shape=(s.n,s.n))+s.S0c
        return tt(spl.splu(A,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options=dict(SymmetricMode=True)).solve(s.bn))
    def jac(s,u):
        ue=u[s.H]; D=-torch.einsum('eja,eijk,ekb->eiab',ue,s.K,ue); dR=torch.zeros((s.ns,31,31),device=DV,dtype=DT); dR.index_add_(0,s.v.reshape(-1),D.reshape(-1,31,31))
        return torch.einsum('am,nab,bi->imn',s.Pm,dR,s.Pi).reshape(2356,s.ns)
    def fwd(s,sig,jac=False,field=False):
        u=s.field(sig); U=(s.Pm.T@u[s.ng:]@s.Pi).T.reshape(-1)   # injection-major, as in the files
        return (U,u) if field else (U,s.jac(u) if jac else None)
    def tv(s,x,beta,hess=False):
        g=torch.einsum('eai,ei->ea',s.Gr,x[s.v]); r=torch.sqrt((g**2).sum(1)+beta**2); val=(s.ar*(r-beta)).sum()
        if not hess: return val
        w=s.ar/r; Le=torch.einsum('e,eai,eaj->eij',w,s.Gr,s.Gr); L=torch.zeros(s.ns*s.ns,device=DV,dtype=DT); L.index_add_(0,s.vl,Le.reshape(-1)); return val,L.view(s.ns,s.ns)
    def setup(s,ref):
        """ref: measured reference; homogeneous conductivity by least squares, weights from the official noise model"""
        w=tt(s.cl.weights(ref)); h1,_=s.fwd(torch.ones(s.ns,device=DV,dtype=DT)); r=tt(ref); sg=float((h1*w*h1).sum()/(h1*w*r).sum()) 
        for _ in range(5): # contact impedance is fixed, so refine the scale
            h,_=s.fwd(torch.full((s.ns,),sg,device=DV,dtype=DT)); sg*=float((h*w*h).sum()/(h*w*r).sum())
        h,J=s.fwd(torch.full((s.ns,),sg,device=DV,dtype=DT),True); return dict(w=w,sg=sg,h=h,ref=r,J=J)
    def solve(s,c,raw,mask,lam,beta,maxit=20,tol=1e-3):
        """returns log(sigma/sigma0) on the coarse nodes"""
        k=torch.as_tensor(np.asarray(mask,bool),device=DV); y=torch.where(k,tt(np.where(mask,raw,0.))-c['ref']+c['h'],0.); w=torch.where(k,c['w'],0.); x=torch.zeros(s.ns,device=DV,dtype=DT)
        U,J=c['h'],c['J']; mis=lambda U:.5*(w*(U-y)**2).sum(); f=mis(U)+lam*s.tv(x,beta); n=0; mi=s.tv(x,beta,True)
        eye=torch.eye(s.ns,device=DV,dtype=DT)
        for n in range(1,maxit+1):
            sig=c['sg']*torch.exp(x); Jx=(J*sig[None])[k]; wk=w[k]; _,L=s.tv(x,beta,True); Hs=Jx.T@(wk[:,None]*Jx)+lam*L; gr=Jx.T@(wk*(U-y)[k])+lam*(L@x); Hs=Hs+1e-9*Hs.diagonal().mean()*eye
            dx=-torch.cholesky_solve(gr[:,None],torch.linalg.cholesky(Hs))[:,0]; t=min(1.,3./float(dx.abs().max()+1e-12)); ok=False
            for _ in range(12):
                xn=torch.clamp(x+t*dx,-7,7); Un,un=s.fwd(c['sg']*torch.exp(xn),field=True)
                if Un is not None:
                    fn=mis(Un)+lam*s.tv(xn,beta)
                    if torch.isfinite(fn) and fn<f: ok=True; break
                t/=2
            if not ok: break
            rel=float((f-fn)/f); x,f=xn,fn
            if rel<tol: break
            U,J=Un,s.jac(un)
        return x.cpu().numpy(),n,float(f)
    def segment(s,x): return ev.otsu2_official(s.aux.interpolateRecoToPixGrid(x.reshape(-1,1),s.cl.mesh),s.scorer)
def dev():
    inj,mpat,ref,raw=ev.dev_inputs(); return inj,mpat,ref,raw,ev.fixed_masks(inj,mpat)
if __name__=='__main__':
    inj,mpat,ref,raw,levels=dev(); T=TV(inj,mpat); rng=np.random.default_rng(42)
    if sys.argv[1]=='check':
        sig=np.exp(rng.normal(0,.3,T.ns)); off=np.asarray(T.cl.solver.SolveForward(sig.reshape(-1,1).copy(),np.full((32,1),1e-6))).ravel(); U,J=T.fwd(tt(sig),True); print('nodes',T.ns,T.ng,'forward vs official',np.abs(U.cpu().numpy()-off).max()/np.abs(off).max())
        Jo=np.asarray(T.cl.solver.Jacobian(sig.reshape(-1,1).copy(),np.full((32,1),1e-6))); print('Jacobian vs official',np.linalg.norm(J.cpu().numpy()-Jo)/np.linalg.norm(Jo))
        d=tt(rng.normal(0,1,T.ns)); e=1e-5; fd=(T.fwd(tt(sig)+e*d)[0]-T.fwd(tt(sig)-e*d)[0])/(2*e); print('Jacobian vs finite differences',float((J@d-fd).norm()/fd.norm()))
        c=T.setup(ref); print('sigma0',c['sg'],'reference fit r',np.corrcoef(c['h'].cpu(),ref)[0,1]); torch.cuda.synchronize(); t=time.time(); [T.fwd(tt(sig),True) for _ in range(10)]; torch.cuda.synchronize(); print('s per forward+Jacobian',(time.time()-t)/10)
        p=T.cl.mesh.g; inc=np.hypot(p[:,0]-.04,p[:,1]-.02)<.022; s1=np.where(inc,.06,c['sg']); sim=T.fwd(tt(s1))[0].cpu().numpy()-c['h'].cpu().numpy()+ref
        gt=ev.otsu2_official(T.aux.interpolateRecoToPixGrid(np.log(s1/c['sg']).reshape(-1,1),T.cl.mesh),T.scorer); eng=ev.FastKTC(); ch=eng.truth_cache(gt)
        for lam in 10.**np.arange(-2,7):
            t=time.time(); x,n,_=T.solve(c,sim,np.ones(2356,bool),lam,1.); z=T.segment(x); print(f'lam {lam:g} it {n} time {time.time()-t:.1f}s KTC score noise-free {eng.score(z,ch):.3f}  min log {x[inc].mean():.2f} (true {np.log(.06/c["sg"]):.2f})',flush=True)
    if sys.argv[1]=='grid':
        c=T.setup(ref); near=ev.load_class_flags(inj,mpat); eng=ev.FastKTC(); gd=ROOT/ev.TRAIN_REL.replace('TrainingData','GroundTruths'); tc={i:eng.truth_cache(ev.label_image(loadmat(gd/f'true{i}.mat')['truth'],'dev')) for i in range(1,5)}
        for beta in [float(b) for b in sys.argv[2].split(',')]:
            for lam in [10.**float(q) for q in sys.argv[3].split(',')]:
                f=OUT/f'grid_lam{lam:g}_beta{beta:g}.csv'
                if f.exists(): continue
                rows=[]
                for i in range(1,5):
                    for lv in range(1,8):
                        for va in ('N0','N1'):
                            r=raw[i]/(ev.gain(raw[i],ref,levels[lv],near)[0] if va=='N1' else 1.); t=time.time(); x,n,_=T.solve(c,r,levels[lv],lam,beta); z=T.segment(x); rows.append((lam,beta,va,i,lv,eng.score(z,tc[i]),n,time.time()-t))
                d=pd.DataFrame(rows,columns='lam,beta,variant,phantom,level,score,iterations,seconds'.split(',')); d.to_csv(f,index=False); print(lam,beta,d.groupby('variant').score.mean().round(4).to_dict(),'s',round(d.seconds.mean(),2),flush=True)
