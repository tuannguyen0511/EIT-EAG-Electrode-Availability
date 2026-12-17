"""E3 of W9_EXTRA_PLAN.md: FC U-Net for the 16-electrode tanks, simulated data only.  python 64_w9_net16_train.py gen | train <seed> | pilot"""
import sys, json, time, hashlib, importlib.util, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, scipy.sparse as sp, scipy.sparse.linalg as sl
from pathlib import Path
H=Path(__file__).resolve(); ROOT=H.parents[1]; DATA=ROOT/'02_data_sim/SIM_16EL_W9'; a_=sys.argv; sys.argv=['52']
q_=importlib.util.spec_from_file_location('m',H.with_name('52_w9_own_tank.py')); m=importlib.util.module_from_spec(q_); q_.loader.exec_module(m); sys.argv=a_
R,ci,cj=m.R,m.ci,m.cj; NG=64; NTR,NVA=50000,1000
g=(np.arange(NG)+.5)/NG*2*R-R; GX,GY=np.meshgrid(g,g)   # y up, row = y index
def objects(rng):
    """1-4 disjoint objects (disc, ellipse or rounded polygon), each conductive or resistive; radius 0.06-0.28 R"""
    n=int(rng.integers(1,5)); out=[]; 
    for _ in range(200):
        if len(out)==n: break
        r=R*rng.uniform(.06,.28); rho=(R-r-.2)*np.sqrt(rng.uniform()); t=rng.uniform(0,2*np.pi); x,y=rho*np.cos(t),rho*np.sin(t)
        if all(np.hypot(x-o[0],y-o[1])>r+o[2]+.4 for o in out):
            h=rng.uniform(0,.25,3)*(rng.random()<.5); ph=rng.uniform(0,2*np.pi,3); out.append((x,y,r,h,ph,1 if rng.random()<.5 else -1,np.exp(rng.uniform(np.log(5),np.log(200)))))
    return out
def inside(o,X,Y):
    x,y,r,h,ph,_,_=o; dx,dy=X-x,Y-y; t=np.arctan2(dy,dx); return np.hypot(dx,dy)<=r*(1-h.sum()*.5+sum(h[i]*np.cos((i+2)*t+ph[i]) for i in range(3)))
_f={}
def one(seed):
    rng=np.random.default_rng([20261214,seed]); k=int(rng.integers(0,2))
    if k not in _f: f=m.FEM((.25,.30)[k]); _f[k]=(f,f.V()[ci,cj])
    f,V0=_f[k]; s=np.ones(len(f.T)); G=np.zeros((NG,NG),np.int8)
    for o in objects(rng): s[inside(o,f.c[:,0],f.c[:,1])]=o[6]**o[5]; G[inside(o,GX,GY)]=o[5]
    return np.log(np.abs((f.D@f.u(s)[f.n:]).T)[ci,cj]/V0).astype(np.float32),G
class DC(nn.Sequential):
    def __init__(s,a,b): super().__init__(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(True),nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(True))
class Net(nn.Module):
    """same layout as the KTC network; two outputs (conductive, resistive) on a 64 x 64 grid"""
    def __init__(s): super().__init__(); s.fc=nn.Linear(416,4096); s.e1,s.e2,s.e3,s.e4=DC(1,32),DC(32,64),DC(64,128),DC(128,256); s.d3,s.d2,s.d1=DC(384,128),DC(192,64),DC(96,32); s.out=nn.Conv2d(32,3,1)
    def forward(s,x):
        u=lambda a:F.interpolate(a,scale_factor=2,mode='bilinear',align_corners=False); a=s.e1(s.fc(x).view(-1,1,NG,NG)); b=s.e2(F.max_pool2d(a,2)); c=s.e3(F.max_pool2d(b,2)); d=s.e4(F.max_pool2d(c,2)); return s.out(s.d1(torch.cat((u(s.d2(torch.cat((u(s.d3(torch.cat((u(d),c),1))),b),1))),a),1)))
def keepmat():
    """208 x 16: channel uses electrode e"""
    B=np.zeros((208,16),np.float32)
    for e in range(16): B[:,e]=~m.keep((e,))
    return B
def features(d,k):
    """log ratios, valid-channel median removed; d,k: B x 208"""
    z=torch.where(k>0,d,torch.nan); md=torch.nanmedian(z,1,keepdim=True).values.nan_to_num(0.); return torch.cat(((d-md)*k*5.,k),1)
def augment(d,B,g):
    n=len(d); dv=d.device; r=lambda *s:torch.rand(*s,device=dv,generator=g); rn=lambda *s:torch.randn(*s,device=dv,generator=g)
    d=d*torch.exp((r(n,1)*2-1)*.5)+rn(n,208)*(.005+.035*r(n,1))+(rn(n,16)*(.04*r(n,1)))@B.T   # response amplitude, channel noise, electrode errors
    off=torch.zeros(n,16,device=dv); k=torch.randint(1,5,(n,),device=dv,generator=g); lose=r(n)>.2; blk=r(n)<.5; st=torch.randint(0,16,(n,),device=dv,generator=g); ar=torch.arange(16,device=dv)
    off=torch.where(blk[:,None],((ar[None]-st[:,None])%16<k[:,None]).float(),(r(n,16).argsort(1).argsort(1)<k[:,None]).float())*lose[:,None]
    return d,((off@B.T)==0).float()
def train(seed,epochs,tag):
    out=ROOT/f'04_runs/EAG_W9_net16_{tag}'; out.mkdir(parents=True); torch.manual_seed(seed); z=np.load(DATA/'data.npz'); X=torch.tensor(z['d']).cuda(); Y=torch.tensor(z['g']).cuda().long(); Y=torch.where(Y==-1,2,Y); B=torch.tensor(keepmat()).cuda()
    fl=torch.arange(64).cuda(); disc=torch.tensor(np.hypot(GX,GY)<=R).cuda(); cnt=torch.bincount(Y[:NTR].view(-1),minlength=3).float(); w=torch.sqrt(cnt.sum()/cnt); w=w/w.mean(); net=Net().cuda(); opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4); BS=64; st=NTR//BS; sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*st); gen=torch.Generator('cuda').manual_seed(seed); sc=torch.amp.GradScaler('cuda'); hist=[]; best=9.
    gv=torch.Generator('cuda').manual_seed(7); dv,kv=augment(X[NTR:],B,gv); fv=features(dv,kv)
    for ep in range(epochs):
        net.train(); t=time.time(); tot=0.
        for ix in torch.randperm(NTR,device='cuda',generator=gen)[:st*BS].view(st,BS):
            d,k=augment(X[ix],B,gen); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16): l=(F.cross_entropy(net(features(d,k)),Y[ix],weight=w,reduction='none')*disc).mean()
            sc.scale(l).backward(); sc.step(opt); sc.update(); sch.step(); tot+=l.item()
        net.eval()
        with torch.inference_mode(): o=torch.cat([net(fv[i:i+200]) for i in range(0,NVA,200)]); vl=(F.cross_entropy(o,Y[NTR:],weight=w,reduction='none')*disc).mean().item(); p=o.argmax(1); dice=[float(2*((p==c)&(Y[NTR:]==c)).sum()/((p==c).sum()+(Y[NTR:]==c).sum())) for c in (1,2)]
        hist.append((ep+1,tot/st,vl,*dice,time.time()-t)); 
        if vl<best: best=vl; torch.save({'model':net.state_dict(),'seed':seed,'epoch':ep+1},out/'best.pt')
        if ep%5==4 or ep==0: print(tag,[round(v,4) for v in hist[-1]],flush=True)
    np.savetxt(out/'history.csv',hist,delimiter=',',header='epoch,train_loss,val_loss,dice_conductive,dice_resistive,seconds',comments='')
    json.dump({'seed':seed,'epochs':epochs,'best_val':best,'script_sha256':hashlib.sha256(H.read_bytes()).hexdigest(),'best_sha256':hashlib.sha256((out/'best.pt').read_bytes()).hexdigest(),'status':'COMPLETE'},open(out/'status.json','w'),indent=1)
if __name__=='__main__':
    if sys.argv[1]=='gen':
        from concurrent.futures import ProcessPoolExecutor
        DATA.mkdir(parents=True); t=time.time()
        with ProcessPoolExecutor(14) as ex: r=list(ex.map(one,range(NTR+NVA),chunksize=100))
        d=np.array([x[0] for x in r]); G=np.array([x[1] for x in r]); assert np.isfinite(d).all(); np.savez_compressed(DATA/'data.npz',d=d,g=G); json.dump({'n_train':NTR,'n_val':NVA,'seconds':time.time()-t,'script_sha256':hashlib.sha256(H.read_bytes()).hexdigest(),'npz_sha256':hashlib.sha256((DATA/'data.npz').read_bytes()).hexdigest()},open(DATA/'meta.json','w'),indent=1); print('generated',d.shape,round(time.time()-t),'s; object share',(G!=0).mean(),'|d| median',np.median(np.abs(d)))
    elif sys.argv[1]=='pilot': train(0,5,'pilot')
    else: train(int(sys.argv[2]),60,f's{sys.argv[2]}')
