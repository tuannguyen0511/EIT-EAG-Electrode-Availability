"""Do the REAL01 / REAL02 voltages behave like measurements? Reciprocity, mirror symmetry, agreement with a forward model of the label."""
import numpy as np, sys
from pathlib import Path
F=Path(__file__).resolve(); src=F.with_name('55_w9_open16.py').read_text(encoding='utf-8').split("rows=[]; res=[]")[0].replace("Path(__file__)","Path(r'%s')"%F.with_name('55_w9_open16.py')); exec(src)
def M(v): L=np.full((16,16),np.nan); L[m.ci,m.cj]=np.abs(v); return L
for n in('REAL01','REAL02'):
    C=load(n); rec=[]; ex=[]; mir=[]
    for c in C:
        for ix in(1,2):
            L=M(c[ix][order]); d=np.abs(L-L.T)/(L+L.T)*2; q=np.isfinite(d)&np.triu(np.ones((16,16),bool)); rec.append(d[q].max()*100); ex.append((d[q]==0).mean()*100)
    ref=M(C[0][1 if n=='REAL02' else 2][order]); best=min(np.nanmax(np.abs(ref-ref[np.ix_((s-np.arange(16))%16,(s-np.arange(16))%16)])/ref)*100 for s in range(16))
    print(n,'| max reciprocity error over all frames %:',round(max(rec),6),'| frames min of max %:',round(min(rec),6),'| pairs exactly equal %:',round(np.mean(ex),1),'| reference best mirror deviation max %:',round(best,5),'| vh/model spread %:',round(100*np.std(np.abs(C[0][1][order])/V0)/np.mean(np.abs(C[0][1][order])/V0),2))
