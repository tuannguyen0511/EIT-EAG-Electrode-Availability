"""REAL02/REAL01: how well does a noise-free forward model of the label reproduce the stored object frames?"""
import numpy as np
from pathlib import Path
F=Path(__file__).resolve(); src=F.with_name('55_w9_open16.py').read_text(encoding='utf-8').split("rows=[]; res=[]")[0].replace("Path(__file__)","Path(r'%s')"%F.with_name('55_w9_open16.py')); exec(src)
cen=fem.c
def sim(gt,s):
    j=np.clip(((cen[:,0]+R)/(2*R)*64).astype(int),0,63); i=np.clip(((R-cen[:,1])/(2*R)*64).astype(int),0,63); sg=np.ones(len(cen)); sg[gt[i,j]]=s
    return np.abs((fem.D@fem.u(sg)[fem.n:]).T)
for n in('REAL02','REAL01'):
    out=[]
    for c,vh,vi,gt,mt in load(n):
        if n=='REAL01': vh,vi=vi,vh
        d=np.log(np.abs(vi[order]/vh[order])); best=None
        for s in((1e-4,) if 'acrylic_non' in mt else (1e4,) if 'metal_c' in mt else (1e-4,1e4)):
            L=sim(gt,s); L=L if L.shape==(16,16) else None
            p=np.log(np.abs(L[m.ci,m.cj])/V0); r=(np.corrcoef(d,p)[0,1],np.sqrt(np.mean((d-p)**2))/np.sqrt(np.mean(d**2)),s); best=r if best is None or r[1]<best[1] else best
        out.append((mt,*best))
    for g in sorted({o[0] for o in out}):
        q=np.array([o[1:3] for o in out if o[0]==g]); print(n,g,'n',len(q),'corr median %.4f min %.4f | residual/response median %.3f min %.3f max %.3f'%(np.median(q[:,0]),q[:,0].min(),np.median(q[:,1]),q[:,1].min(),q[:,1].max()))
