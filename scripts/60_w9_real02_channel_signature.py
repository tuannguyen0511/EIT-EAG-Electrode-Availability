"""Channel errors common to all frames: a measured frame divided by a perfectly symmetric reference must keep the fixed imperfections of the electrodes."""
from pathlib import Path
F=Path(__file__).resolve(); src=F.with_name('59_w9_real02_forward_check.py').read_text(encoding='utf-8').split("for n in('REAL02'")[0]; exec(compile(src,str(F),'exec'))
def go(tag,C,ref):
    E=[]; 
    for c,vh,vi,gt,mt in C:
        b=None
        for s in(1e-4,1e4):
            e=np.log(np.abs(vi[order]))-np.log(ref)-np.log(np.abs(sim(gt,s)[m.ci,m.cj])/V0); e-=np.median(e); b=e if b is None or np.std(e)<np.std(b) else b
        E.append(b)
    E=np.array(E); A,B=E[::2],E[1::2]; print(f'{tag}: n={len(E)} | common channel error (SD of per-channel median) {100*np.std(np.median(E,0)):.2f}% | split-half correlation {np.corrcoef(np.median(A,0),np.median(B,0))[0,1]:.2f}')
R2=[c for c in load('REAL02') if 'mixed' not in c[4]]; go('REAL02 object / stored reference',R2,np.abs(R2[0][1][order])); go('REAL02 object / model',R2,V0)
R1=[(c,b,a,g,t) for c,a,b,g,t in load('REAL01')]; go('REAL01 object / measured reference',R1,np.abs(R1[0][1][order])); go('REAL01 object / model',R1,V0)
# controls: electrode-specific part only (mean of each pair distance removed); simulated "data" from labels that are dilated / shifted by one pixel
from scipy.ndimage import binary_dilation,shift
sep=np.minimum((m.ci-m.cj)%16,(m.cj-m.ci)%16)
def res(C,f):
    E=[]
    for c,vh,vi,gt,mt in C:
        s=1e4 if 'metal' in mt else 1e-4; e=f(c,vh,vi,gt,s)-np.log(np.abs(sim(gt,s)[m.ci,m.cj])/V0); e-=np.median(e); E.append(e)
    M=np.median(np.array(E),0)
    for q in np.unique(sep): M[sep==q]-=M[sep==q].mean()
    return 100*np.std(M)
lg=lambda g,s:np.log(np.abs(sim(g,s)[m.ci,m.cj])/V0)
print('electrode-specific common error, %:'); print(' REAL02 stored',round(res(R2,lambda c,vh,vi,g,s:np.log(vi[order]/vh[order])),2))
print(' control, labels dilated 1 px',round(res(R2,lambda c,vh,vi,g,s:lg(binary_dilation(g),s)),2)); print(' control, labels shifted 1 px',round(res(R2,lambda c,vh,vi,g,s:lg(shift(g.astype(float),(1,1),order=0)>.5,s)),2))
