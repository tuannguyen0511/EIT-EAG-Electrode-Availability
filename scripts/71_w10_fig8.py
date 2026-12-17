"""W10 Fig. 8: script 58 plus the 16-electrode networks (E5 run EAG_W9_net16_vs_eval), second tank, three adjacent lost electrodes, in panel (d).  python 71_w10_fig8.py"""
import sys, importlib.util, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt; from pathlib import Path
sys.argv=['52']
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
f=plt.figure(figsize=(3.5,4.05)); C=[('Two metals','d42kl5.5'),('Two acrylic','D42PK5.5'),('Acrylic + metal','D4MIX5.5')]; L=[(),(11,12,13),(15,0,1)]; out=[]
for i,(t,n) in enumerate(C):
    k0=nm.index(n); M=m.meta(n)[1]; vm=np.abs(Z['full'][k0]).max()
    for j,l in enumerate(L):
        a=f.add_axes([.075+j*.31,.965-.222*(i+1)+.01,.30,.205]); v=im.image(dat[k0],ok[k0]&(m.keep(l) if l else full)); draw(a,v,M,l,vm); out.append((n,j,*[round(q[2],2) for q in m.locate(v,M)]))
        if i==0: a.set_title(['All electrodes','3 lost, near left','3 lost, top'][j],fontsize=8,pad=1)
        if j==0: f.text(.012,.965-.222*(i+.5)+.005,t,rotation=90,va='center',ha='left',fontsize=8)
    f.text(.085,.965-.222*i-.012,f'({"abc"[i]})',fontsize=8,fontweight='bold')
print('example errors mm',out)
a=f.add_axes([.135,.098,.845,.17]); B=T[T.family=='block'].copy(); B['bin']=np.clip(np.floor(B.steps_to_lost.astype(float)+1e-6),0,5).astype(int); rng=np.random.default_rng(1); rec=[]; sh=T.sheet.unique()
for k,mk,ls,c in ((1,'o','-','#0072B2'),(2,'s','--','#D55E00'),(3,'^','-.','#009E73'),(4,'D',':','k')):
    g=B[B.k==k].groupby(['sheet','bin']).delta_error_mm.mean().unstack().reindex(sh); mu=g.mean(); bt=np.array([np.nanmean(g.values[rng.integers(0,len(g),len(g))],0) for _ in range(5000)]); lo,hi=np.percentile(bt,[2.5,97.5],0); x=mu.index.values+(k-3.4)*.08
    a.errorbar(x,mu,yerr=[mu-lo,hi-mu],marker=mk,ls=ls,c=c,ms=3.5,lw=1,capsize=1.5,elinewidth=.7,label=f'{k}'); rec+=[(k,b,mu[b],lo[i],hi[i],int(g[b].notna().sum())) for i,b in enumerate(mu.index)]

Q=pd.read_csv(O.parent/'EAG_W9_net16_vs_eval'/'errors.csv',dtype={'case':str}); Q=Q[(Q.tank=='own')&(Q.family=='block')&(Q.k==3)].copy(); Q['bin']=np.clip(np.floor(Q.steps.astype(float)+1e-6),0,5).astype(int)
g=Q.groupby(['case','bin']).delta_mm.mean().unstack(); mu=g.mean(); bt=np.array([np.nanmean(g.values[rng.integers(0,len(g),len(g))],0) for _ in range(5000)]); lo,hi=np.percentile(bt,[2.5,97.5],0)
a.errorbar(mu.index.values+.34,mu,yerr=[mu-lo,hi-mu],marker='^',ls=(0,(1,1)),c='#009E73',mfc='w',ms=3.8,lw=1,capsize=1.5,elinewidth=.7,label='3, network'); netrec=[(b,mu[b],lo[i],hi[i],int(g[b].notna().sum())) for i,b in enumerate(mu.index)]
for run,mk,c,dx,lb in (('EAG_W9_open16_final','v','#7F3C8D',.16,'3, KIT4'),('EAG_W9_real02','o','0.35',.25,'3, Deng')):
    q=pd.read_csv(O.parent/run/'distance.csv').query('k==3'); a.errorbar(q.bin_lower_step+dx,q.mean_mm,yerr=[q.mean_mm-q.lo95,q.hi95-q.mean_mm],marker=mk,ls='-' if mk=='v' else '--',c=c,mfc='w',ms=3.8,lw=1,capsize=1.5,elinewidth=.7,label=lb)
a.axhline(0,c='0.6',lw=.5); a.set_ylim(-3,60); a.set_yticks([0,20,40]); a.set(xlabel='Steps from object to nearest lost electrode',ylabel='Added error (mm)',xticks=range(6)); a.set_xticklabels(['0–1','1–2','2–3','3–4','4–5','≥5']); a.spines[['top','right']].set_visible(False); a.yaxis.set_label_coords(-.095,.38); h_,l_=a.get_legend_handles_labels(); a.legend(h_,l_,title='Lost electrodes (adjacent)',ncol=4,frameon=False,columnspacing=.5,loc='upper right',borderaxespad=0,handlelength=1.7,title_fontsize=7.5); f.text(.012,.287,'(d)',fontsize=8,fontweight='bold')
N=O.parent/'EAG_W10_fig8'; N.mkdir(); [f.savefig(N/f'fig08_second_tank_w10.{e}',dpi=600) for e in('png','pdf','svg')]; f.savefig(O.parents[1]/'07_paper'/'W10'/'figures'/'fig08_second_tank_w10.png',dpi=600)
pd.DataFrame(rec,columns=['k','bin','mean_mm','lo95','hi95','n']).assign(method='one-step').to_csv(N/'fig08_panel_d.csv',index=False); pd.DataFrame(netrec,columns=['bin','mean_mm','lo95','hi95','n']).assign(k=3,method='network').to_csv(N/'fig08_panel_d.csv',mode='a',index=False)
import hashlib,json; json.dump({'script_sha256':hashlib.sha256(open(__file__,'rb').read()).hexdigest(),'source_runs':['EAG_W9_own_tank','EAG_W9_open16_final','EAG_W9_real02','EAG_W9_net16_vs_eval']},open(N/'provenance.json','w'),indent=1)
