"""Figures of EAG_W9_own_tank, drawn from the workbook values and errors.csv only.  python 53_w9_own_tank_figures.py <data folder>"""
import sys, importlib.util, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt; from pathlib import Path
src=sys.argv[1]; sys.argv=['52']
sp_=importlib.util.spec_from_file_location('m52',Path(__file__).with_name('52_w9_own_tank.py')); m=importlib.util.module_from_spec(sp_); sp_.loader.exec_module(m); O=m.OUT
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'axes.linewidth':.6,'svg.fonttype':'none','pdf.fonttype':42})
Z=np.load(O/'images.npz'); nm=list(Z['names']); T=pd.read_csv(O/'errors.csv',keep_default_na=True); PX=Z['px']; ok=Z['ok']; dat=Z['data']; im=m.Imager(Z['jp'],float(Z['length']),float(Z['sd'])); full=np.ones(208,bool)
ix=np.round((PX+m.R-.125)/.25).astype(int); th=np.linspace(0,2*np.pi,200)
def save(f,n): [f.savefig(O/f'{n}.{e}',dpi=600) for e in('png','pdf','svg')]; plt.close(f)
def draw(ax,v,objs,lost=(),vm=None,est=True,elec=True):
    A=np.full((64,64),np.nan); A[ix[:,1],ix[:,0]]=v; vm=vm or np.abs(v).max(); ax.imshow(A,origin='lower',extent=[-8,8,-8,8],cmap='RdBu_r',vmin=-vm,vmax=vm,interpolation='nearest')
    ax.plot(8*np.cos(th),8*np.sin(th),'k',lw=.5)
    for x,y,c in objs: ax.plot(x+np.cos(th),y+np.sin(th),'k-' if c!='PK' else 'k--',lw=.8)
    if est:
        for q in m.locate(v,objs): ax.plot(q[0],q[1],'+',c='k',ms=5,mew=.9)
    if elec:
        for e in range(16):
            t=np.pi/2-2*np.pi*e/16; ax.plot(8.7*np.cos(t),8.7*np.sin(t),*(('x',) if e in lost else ('s',)),c='k',ms=4.2 if e in lost else 1.8,mew=1.1 if e in lost else .3,mfc='0.6' if e not in lost else 'k')
    ax.set(xlim=(-9.6,9.6),ylim=(-9.6,9.6),aspect='equal'); ax.axis('off')
# ---- Fig. A (one column)
f=plt.figure(figsize=(3.5,4.4)); C=[('Two metals','d42kl5.5'),('Two acrylic','D42PK5.5'),('Acrylic + metal','D4MIX5.5')]; L=[(),(11,12,13),(15,0,1)]; out=[]
for i,(t,n) in enumerate(C):
    k0=nm.index(n); M=m.meta(n)[1]; vm=np.abs(Z['full'][k0]).max()
    for j,l in enumerate(L):
        a=f.add_axes([.075+j*.31,.965-.222*(i+1)+.01,.30,.205]); v=im.image(dat[k0],ok[k0]&(m.keep(l) if l else full)); draw(a,v,M,l,vm); out.append((n,j,*[round(q[2],2) for q in m.locate(v,M)]))
        if i==0: a.set_title(['All electrodes','3 lost, near left','3 lost, top'][j],fontsize=8,pad=1)
        if j==0: f.text(.012,.965-.222*(i+.5)+.005,t,rotation=90,va='center',ha='left',fontsize=8)
    f.text(.012,.965-.222*i-.012,f'({"abc"[i]})',fontsize=8,fontweight='bold')
print('example errors mm',out)
a=f.add_axes([.135,.098,.845,.17]); B=T[T.family=='block'].copy(); B['bin']=np.clip(np.floor(B.steps_to_lost.astype(float)+1e-6),0,5).astype(int); rng=np.random.default_rng(1); rec=[]; sh=T.sheet.unique()
for k,mk,ls,c in ((1,'o','-','#0072B2'),(2,'s','--','#D55E00'),(3,'^','-.','#009E73'),(4,'D',':','k')):
    g=B[B.k==k].groupby(['sheet','bin']).delta_error_mm.mean().unstack().reindex(sh); mu=g.mean(); bt=np.array([np.nanmean(g.values[rng.integers(0,len(g),len(g))],0) for _ in range(5000)]); lo,hi=np.percentile(bt,[2.5,97.5],0); x=mu.index.values+(k-2.5)*.07
    a.errorbar(x,mu,yerr=[mu-lo,hi-mu],marker=mk,ls=ls,c=c,ms=3.5,lw=1,capsize=1.5,elinewidth=.7,label=f'{k}'); rec+=[(k,b,mu[b],lo[i],hi[i],int(g[b].notna().sum())) for i,b in enumerate(mu.index)]
a.axhline(0,c='0.6',lw=.5); a.set(xlabel='Steps from object to nearest lost electrode',ylabel='Added error (mm)',xticks=range(6)); a.set_xticklabels(['0–1','1–2','2–3','3–4','4–5','≥5']); a.spines[['top','right']].set_visible(False); a.yaxis.set_label_coords(-.095,.38); a.legend(title='Lost electrodes (adjacent)',ncol=4,frameon=False,columnspacing=1,handlelength=2.2,title_fontsize=7.5); f.text(.012,.287,'(d)',fontsize=8,fontweight='bold')
pd.DataFrame(rec,columns='k,bin_lower_step,mean_mm,lo95,hi95,n_sheets'.split(',')).to_csv(O/'figA_distance.csv',index=False); f.savefig(O.parents[1]/'07_paper'/'W9'/'figures'/'fig08_second_tank_w9.png',dpi=600); save(f,'figA_own_tank_loss')
# ---- Fig. B: every layout at full montage
rowsB=[('One copper',[f'1KL{x}' for x in'abcdef']),]; S=lambda p:sorted([n for n in nm if p(n)],key=lambda n:float(n.lower().replace('cm','')[-3:])); s=lambda n:m.meta(n)[0]; y=lambda n:m.meta(n)[1][0][1]
rowsB=[('One copper',S(lambda n:s(n)=='1Cu')),('One aluminum',S(lambda n:s(n)=='1Al')),('One acrylic',S(lambda n:s(n)=='1PK'))]+[(f'Two metals\ny = {int(q)} cm',S(lambda n,q=q:s(n)=='2metal' and y(n)==q)) for q in(0,2,4,6)]+[(f'Two acrylic\ny = {int(q)} cm',S(lambda n,q=q:s(n)=='2PK' and y(n)==q)) for q in(0,6)]+[(f'Acrylic + metal\ny = {int(q)} cm',S(lambda n,q=q:s(n)=='MIX' and y(n)==q)) for q in(0,6)]
f,A=plt.subplots(len(rowsB),6,figsize=(7.16,12.2)); f.subplots_adjust(.1,.005,.995,.965,.02,.1)
for i,(t,ns) in enumerate(rowsB):
    for j in range(6):
        a=A[i,j]
        if j<len(ns): draw(a,Z['full'][nm.index(ns[j])],m.meta(ns[j])[1],elec=False); e=T[(T.sheet==ns[j])&(T.family=='full')].error_mm; a.text(0,-9.9,' / '.join(f'{q:.1f}' for q in e)+' mm',ha='center',va='center',fontsize=7)
        a.axis('off')
        if i==0: a.set_title(f'x = {j+1.5} cm',fontsize=8)
    p=A[i,0].get_position(); f.text(.012,(p.y0+p.y1)/2,t,rotation=90,va='center',ha='left',fontsize=8,linespacing=1.1)
save(f,'figB_all_layouts')
# ---- Fig. C: contrast against frequency (raw voltages; free channel factor and gain)
D={}; [D.update(m.read(Path(src)/q)) for q in('Contrast_final.xlsx','Contrast_final_1VAT.xlsx')]
fem=m.FEM(.25); V0=fem.V()[m.ci,m.cj]
def cen(Y): Y=Y-np.median(Y,1)[:,None]; return Y-Y.mean(0)
f,A=plt.subplots(3,1,figsize=(3.5,4.6),sharex=True); fr=np.arange(1,221); sel=np.unique(np.round(np.geomspace(1,220,36)).astype(int)); rec=[]; rng=np.random.default_rng(2)
for a,(t,se,lab) in zip(A,(('Two metals','2metal',('Left (copper)','Right (aluminum)')),('Two acrylic','2PK',('Left (acrylic)','Right (acrylic)')),('Acrylic + metal','MIX',('Left (acrylic)','Right (metal)')))):
    ns=[n for n in D if m.meta(n)[0]==se]; X=np.array([[np.log(fem.V([(*o[:2],m.SG[o[2]])])[m.ci,m.cj]/V0) for o in m.meta(n)[1]] for n in ns]); sg=[-1 if o[2]=='PK' else 1 for o in m.meta(ns[0])[1]]
    P_=[]
    for k in sel:
        Y=np.array([np.where(D[n][k-1][m.CH]>0,D[n][k-1][m.CH],np.nan) for n in ns]); g=np.isfinite(Y).all(0); Y=np.log(Y[:,g]); fit=lambda q:np.linalg.lstsq(np.c_[cen(X[q][:,0][:,g]).ravel(),cen(X[q][:,1][:,g]).ravel()],cen(Y[q]).ravel(),rcond=None)[0]
        b=np.array([fit(q) for q in (rng.integers(0,len(ns),len(ns)) for _ in range(300)) if len(np.unique(q))>2]); w=fit(np.arange(len(ns))); P_.append([*w,*np.percentile(b,[2.5,97.5],0).ravel()])
    P_=np.array(P_)
    for o,(c,ls) in enumerate((('#0072B2','-'),('#D55E00','--'))):
        lo,hi=P_[:,2+o]*sg[o],P_[:,4+o]*sg[o]; a.fill_between(sel,np.minimum(lo,hi),np.maximum(lo,hi),color=c,alpha=.18,lw=0); a.plot(sel,P_[:,o]*sg[o],ls,c=c,lw=1.2,label=lab[o]); rec+=[(se,lab[o],k,P_[i,o]*sg[o],min(lo[i],hi[i]),max(lo[i],hi[i])) for i,k in enumerate(sel)]
    a.axhline(0,c='0.5',lw=.5); a.axvspan(40,60,color='0.9',lw=0,zorder=0); a.set(xscale='log',ylim=(-1.45,1.9),yticks=(-1,0,1)); a.spines[['top','right']].set_visible(False); a.legend(frameon=False,ncol=2,loc='upper left',handlelength=1.8,columnspacing=1); a.set_title(f'({"abc"[list(A).index(a)]}) {t}',fontsize=8,loc='left',pad=2)
A[1].set_ylabel('Relative contrast'); A[2].set(xlabel='Frequency (kHz)',xticks=(1,10,40,60,220)); A[2].set_xticks((1,10,50,220)); A[2].set_xticklabels(('1','10','50','220')); A[2].minorticks_off(); f.subplots_adjust(.13,.085,.98,.96,hspace=.25); save(f,'figC_contrast_frequency')
pd.DataFrame(rec,columns='series,object,f_kHz,contrast,lo95,hi95'.split(',')).to_csv(O/'figC_contrast.csv',index=False)
# ---- post hoc descriptor (not in the plan): share of objects located more than 10 mm (one cylinder radius) from the true centre
B['dist']=pd.cut(B.steps_to_lost.astype(float),[-1,.999999,1.999999,3.999999,9],labels=['0-1','1-2','2-4','>=4']); B['missed']=B.error_mm>10
B.groupby(['k','dist'],observed=True).agg(share_missed=('missed','mean'),median_added_mm=('delta_error_mm','median'),n=('missed','size')).to_csv(O/'posthoc_missed.csv')
