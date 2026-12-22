"""W16 figures: new terms, TV added to Figs. 2 and 4, identical distance groups in Fig. 6(d) and text. Saved runs only.
python 03_scripts/w16_figures.py  ->  04_runs/EAG_W16_figures/ (must not exist)"""
import sys, json, hashlib, importlib.util, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from pathlib import Path
from scipy.io import loadmat
R=Path(__file__).resolve().parents[1]; RUN=R/'04_runs'; O=RUN/'EAG_W16_figures'; O.mkdir(); USED={}
def use(p): f=RUN/p; USED[p]=hashlib.sha256(f.read_bytes()).hexdigest(); return f
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial'],'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'axes.linewidth':.8,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'grid.color':'#D7DEE8','grid.linewidth':.55,'axes.axisbelow':True,'pdf.fonttype':42,'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','xtick.major.size':2.5,'ytick.major.size':2.5})
def save(f,n): [f.savefig(O/f'{n}.{e}',dpi=600) for e in ('pdf','png')]; plt.close(f)
ST={'S-CA':('Main network','#0B5CAD','o','-'),'S-T':('Channel exclusion','#7A4B9E','^',':'),'S-B':('No perturbation','#B5781E','s','--'),'classical':('Linearized','#B83B3B','D','-.'),'TV':('TV','#111827','P',(0,(5,1))),'LC':('Level-conditioned','#137A63','v',(0,(4,1,1,1,1,1))),'GA':('Gain perturbation','#6B7280','h',(0,(1,1)))}
def scores(m,kind):
    if m=='TV':
        d=pd.read_csv(use('EAG_W9_TV_eval/scores.csv')); d=d[(d.variant=='N0')&(d.scope==kind)].rename(columns={'score':'s'}); d['run']=0
    else:
        L=[]
        for i,n in enumerate(['classical'] if m=='classical' else [f'{m}_s{s}' for s in (42,43,44)]):
            x=pd.read_csv(use(f'EAG_REV3_C_eval/scores/{n}/{kind}_scores.csv'),low_memory=False); L.append(x[(x.variant=='N0')&(x.scope==kind)].assign(run=i))
        d=pd.concat(L).rename(columns={'official_ktc_score':'s'})
    assert d.s.notna().all(); return d
# ---- Fig. 1
def fig1():
    s=pd.read_csv(use('EAG_REV_A_oed/e10_single.csv')); p=pd.read_csv(use('EAG_REV_A_oed/e10_pair.csv')); col={'injecting_sink':'#0B5CAD','injecting_other':'#8FC3F5','measuring_only':'white'}
    assert len(s)==32 and len(p)==32; f=plt.figure(figsize=(3.5,3.2)); a=f.add_axes([.04,.52,.42,.46]); th=np.linspace(0,2*np.pi,200); a.plot(np.cos(th),np.sin(th),c='#6B7280',lw=.9,zorder=1)
    for e,r in zip(s.electrode,s.role):
        t=np.pi/2+(e-1)*2*np.pi/32; sk=r=='injecting_sink'; a.plot(np.cos(t),np.sin(t),'s' if sk else 'o',ms=6.5 if sk else 5,mfc=col[r],mec='k',mew=.6,zorder=3)
        if e%4==1: a.text(1.25*np.cos(t),1.25*np.sin(t),str(e),ha='center',va='center',fontsize=7.5)
    a.annotate('',xy=(.6*np.cos(2.25),.6*np.sin(2.25)),xytext=(.6*np.cos(1.75),.6*np.sin(1.75)),arrowprops=dict(arrowstyle='->',lw=.8,connectionstyle='arc3,rad=.15')); a.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),aspect='equal'); a.axis('off')
    h=[Line2D([],[],ls='',marker='s',ms=6,mfc=col['injecting_sink'],mec='k',mew=.6),Line2D([],[],ls='',marker='o',ms=5,mfc=col['injecting_other'],mec='k',mew=.6),Line2D([],[],ls='',marker='o',ms=5,mfc='w',mec='k',mew=.6),Line2D([],[],ls='--',marker='x',c='k',ms=4,lw=.9)]
    f.legend(h,['Injecting, common sink','Injecting, other','Measuring only',r'Adjacent pair ($e$, $e$+1) lost'],loc='center left',bbox_to_anchor=(.47,.76),title='Electrode role / loss pattern',title_fontsize=7.5,labelspacing=.55,handletextpad=.5)
    b=f.add_axes([.125,.12,.865,.335]); b.bar(s.electrode,s.OED_D,.72,color=[col[r] for r in s.role],ec='k',lw=.5,hatch=['////' if r=='injecting_sink' else '' for r in s.role],zorder=2)
    b.plot(p.electrode+.5,p.OED_D,'--x',c='k',ms=3.8,lw=.8,mew=1,zorder=3); b.grid(axis='y'); b.set(xlim=(.3,33),ylim=(0,46),xticks=[1,5,9,13,17,21,25,29,32],xlabel='Electrode index $e$ (counterclockwise)',ylabel=r'OED$_D$ (nats)')
    f.text(.005,.985,'(a)',weight='bold',va='top'); f.text(.005,.485,'(b)',weight='bold',va='top'); g=s.groupby('role').OED_D.agg(['min','max']).round(1); print(g); assert tuple(g.loc['injecting_sink'])==(34.6,37.5); save(f,'fig01_protocol')
# ---- Fig. 2
def fig2():
    f,a=plt.subplots(figsize=(3.5,2.0)); f.subplots_adjust(left=.125,right=.99,bottom=.17,top=.825); rec=[]
    for m,o in (('S-CA',-.3),('S-T',-.15),('S-B',0),('classical',.15),('TV',.3)):
        l,c,k,_=ST[m]; d=scores(m,'level'); d['level']=d.key.str[1].astype(int); ph=d.groupby(['level','key']).s.mean(); sm=d.groupby(['run','level']).s.mean().unstack(); mu=sm.mean()
        a.scatter([x+o for x,_ in ph.index],ph,s=4.5,c=c,alpha=.38,lw=0,zorder=2); a.errorbar(mu.index+o,mu,None if m in('classical','TV') else [mu-sm.min(),sm.max()-mu],fmt=k,ms=3.9,color=c,mew=0,elinewidth=1,label=l,zorder=3); rec+=[(m,L,mu[L]) for L in mu.index]
    a.axhline(.319,c='k',lw=.8,ls=(0,(2,2)),zorder=1); h,l=a.get_legend_handles_labels(); h=[x[0] for x in h]+[Line2D([],[],c='k',lw=.8,ls=(0,(2,2)))]; l+=['All background']
    [a.axvline(L+.5,c='#D7DEE8',lw=.55,zorder=0) for L in range(1,7)]; a.set(xlim=(.5,7.5),ylim=(0,1),xticks=range(1,8),ylabel='KTC score',xlabel='Challenge level $L$ (electrodes 1 to 2($L$ − 1) lost)'); a.grid(axis='y'); a.tick_params(axis='x',length=0)
    f.legend(h,l,ncol=3,loc='upper center',bbox_to_anchor=(.54,1.015),handletextpad=.3,columnspacing=1.2,labelspacing=.2,handlelength=1.6); t=pd.DataFrame(rec,columns=['model','level','mean']); t.to_csv(O/'fig02.csv',index=False); g=t.groupby('model')['mean'].mean().round(3); print(g.to_dict()); assert abs(g['TV']-.588)<.0011 and abs(g['S-CA']-.557)<.0011; save(f,'fig02_levels')
# ---- Fig. 3
def fig3():
    f=plt.figure(figsize=(3.5,3.25)); a=f.add_axes([.14,.625,.845,.365]); b=f.add_axes([.395,.12,.59,.33]); d=pd.read_csv(use('EAG_REV3_A2_gain/phantom_gain_S_25.csv')); x=100*d.residual_on_current; V=[x.min(),x.max()]
    for c,l,k,fc,ec in (('residual_first_neighbour','First neighbor','o','#0B5CAD','#0B5CAD'),('residual_second_neighbour','Second neighbor','s','none','#B5781E'),('residual_far','Far','^','none','#6B7280')):
        y=100*d[c]; V+=[y.min(),y.max()]; a.scatter(x,y,s=11 if k=='o' else 15,marker=k,facecolors=fc,edgecolors=ec,lw=.85,zorder=3,label=f'{l} ($r$ = {np.corrcoef(x,y)[0,1]:.3f})')
    q=(np.floor(min(V))-.5,np.ceil(max(V))+.5); a.plot(q,q,'--',c='#172033',lw=.9,zorder=2,label='Equal residuals'); a.set(xlim=(x.min()-.7,x.max()+.7),ylim=q,xlabel='Residual of on-current channels (%)',ylabel='Residual (%)'); a.grid(); a.set_ylim(q[0],7.6); a.set_yticks([-5,0,5]); a.legend(loc='upper left',ncol=2,handletextpad=.3,labelspacing=.2,columnspacing=.8,borderaxespad=.1,handlelength=1.5)
    p=pd.read_csv(use('EAG_REV3_D_stats/resume_001/paired_contrasts.csv')); p=p[p.variant=='N0'].set_index(['scope','left','right']); Q=(('Main − linearized','S-CA','classical'),('Gain − no perturb.','GA','S-B'),('Gain − main','GA','S-CA'),('Gain+on-curr. − gain','GACA','GA'),('Gain+amplitude − gain','AMP','GA'),('No mask − main','NM','S-CA'))
    for i,(l,m,n) in enumerate(Q):
        for s,o,k,fc,c in (('level',-.17,'o','#0B5CAD','#0B5CAD'),('mask',.17,'s','white','#B5781E')): r=p.loc[(s,m,n)]; b.errorbar(r['mean'],i+o,xerr=[[r['mean']-r.percentile_lo],[r.percentile_hi-r['mean']]],fmt=k,ms=4,color=c,mfc=fc,mew=.9,elinewidth=1.1,capsize=1.8,zorder=3,label=('21 level cases' if s=='level' else '168 masks') if i==0 else None)
    b.axvline(0,c='#172033',lw=.9,zorder=1); b.set(yticks=range(len(Q)),ylim=(len(Q)-.5,-.5),xlabel='Difference in KTC score'); b.set_yticklabels([z[0] for z in Q]); b.tick_params(axis='y',length=0); b.grid(axis='x'); b.legend(loc='lower center',bbox_to_anchor=(.45,.97),ncol=2,handletextpad=.2,columnspacing=1.2,borderaxespad=.1)
    f.text(.005,.985,'(a)',weight='bold',va='top'); f.text(.005,.5,'(b)',weight='bold',va='top'); save(f,'fig03_gain')
# ---- Fig. 4
def fig4():
    f,A=plt.subplots(2,1,figsize=(3.5,3.05),sharex=True,sharey=True); f.subplots_adjust(left=.125,right=.99,bottom=.125,top=.815,hspace=.2); B=np.random.default_rng(42).integers(0,21,(10000,21)); rec=[]
    for j,m in enumerate(('S-CA','GA','S-B','classical','TV','LC')):
        l,c,k,ls=ST[m]; d=scores(m,'mask'); d=d[d.k>0]
        for a,F in ((A[0],'CR'),(A[1],'DP')):
            t=d[d.family.isin(list(F))].groupby(['key','k']).s.mean().unstack(); assert len(t)==21; mu=t.mean(); lo,hi=np.percentile(t.values[B].mean(1),(2.5,97.5),axis=0); a.errorbar(np.asarray(t.columns,float)+(j-2.5)*.17,mu,[mu-lo,hi-mu],color=c,marker=k,ls=ls,ms=4.2 if m=='TV' else 3.9,mec=c if m=='TV' else 'white',mew=.4,elinewidth=.75,lw=1.1,label=l,zorder=3); rec+=[(m,F,n,mu[n],lo[i],hi[i]) for i,n in enumerate(t.columns)]
    for a,t in zip(A,('(a) Contiguous and random loss (used in training)','(b) Dispersed and paired loss (not used in training)')): a.set_title(t,loc='left',pad=2,weight='bold',fontsize=7.5); a.set(ylim=(0,.8),yticks=np.arange(0,.81,.2),ylabel='KTC score',xticks=range(2,13,2),xlim=(1.3,12.7)); a.grid(axis='y')
    A[1].set_xlabel(r'Number of lost electrodes $n_{\mathrm{L}}$'); h,l=A[0].get_legend_handles_labels(); f.legend([x[0] for x in h],l,ncol=2,loc='upper center',bbox_to_anchor=(.55,1.008),columnspacing=1.5,handlelength=2.8,handletextpad=.4,labelspacing=.15); pd.DataFrame(rec,columns=['model','families','n_lost','mean','lo','hi']).to_csv(O/'fig04.csv',index=False); save(f,'fig04_masks')
# ---- Fig. 5
def fig5():
    A=loadmat(use('EAG_W10_fig6_continuous/fig6_continuous.mat')); G=loadmat(use('EAG_W10_matlab_data/fig6_gallery.mat')); im=G['images']; S=G['ktc_score']; E=G['lost_electrodes']; x=-1+(np.arange(256)+.5)/128; X,Y=np.meshgrid(x,-x); disk=X**2+Y**2<=1
    cm=LinearSegmentedColormap.from_list('bwr2',[(0,(.06,.28,.53)),(.5,(1,1,1)),(1,(.72,.10,.10))],256); Z=[[None]*6 for _ in range(4)]
    for c in range(6):
        g=im[0,c]; Z[0][c]=(g==2)*1.-(g==1); v=A['classical_delta_sigma'][c].astype(float); Z[1][c]=v/np.abs(v[disk]).max(); Z[2][c]=A['prob_no_augmentation'][c][2]-A['prob_no_augmentation'][c][1]; Z[3][c]=A['prob_augmented'][c][2]-A['prob_augmented'][c][1]
    W,H=3.5,2.85; f=plt.figure(figsize=(W,H)); w,gp,x0,top,pt=.455,.05,.43,2.68,.565; th=np.linspace(0,2*np.pi,361)
    for c,h in enumerate(('L1 P1','L4 P1','L7 P1','L1 P3','Dispersed','Paired')):
        l=x0+c*(w+gp); f.text((l+w/2)/W,(top+.03)/H,h,ha='center',va='bottom',fontsize=7.5)
        for r in range(4):
            b=top-w-r*pt; a=f.add_axes([l/W,b/H,w/W,w/H]); a.imshow(np.where(disk,Z[r][c],0),cmap=cm,vmin=-1,vmax=1,extent=(-1,1,-1,1),interpolation='nearest'); a.plot(np.cos(th),np.sin(th),'k',lw=.5); a.set(xlim=(-1.13,1.13),ylim=(-1.13,1.13)); a.axis('off')
            if r==0:
                for e in np.where(E[c]>0)[0]: t=np.pi/2+2*np.pi*e/32; a.plot([np.cos(t),1.11*np.cos(t)],[np.sin(t),1.11*np.sin(t)],'k',lw=1)
            else: f.text((l+w/2)/W,(b-.005)/H,f'{S[r-1,c]:.2f}',ha='center',va='top',fontsize=7.5)
    for r,t in enumerate(('Ground\ntruth','Linearized','No per-\nturbation','Main\nnetwork')): f.text(.2/W,(top-w/2-r*pt)/H,t,rotation=90,ha='center',va='center',linespacing=.95)
    a=f.add_axes([.94/W,.31/H,1.9/W,.065/H]); cb=f.colorbar(plt.cm.ScalarMappable(plt.Normalize(-1,1),cm),cax=a,orientation='horizontal',ticks=[-1,0,1]); cb.outline.set_linewidth(.5); cb.ax.tick_params(length=2,pad=1); cb.set_label('Normalized change / probability difference',labelpad=1); save(f,'fig05_gallery')
# ---- Fig. 6
def fig6():
    sys.argv=['52']; sp=importlib.util.spec_from_file_location('m52',R/'03_scripts/52_w9_own_tank.py'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); Z=np.load(use('EAG_W9_own_tank/images.npz')); nm=list(Z['names']); PX=Z['px']; ok=Z['ok']; im=m.Imager(Z['jp'],float(Z['length']),float(Z['sd'])); ix=np.round((PX+m.R-.125)/.25).astype(int); th=np.linspace(0,2*np.pi,200)
    f=plt.figure(figsize=(3.5,4.05))
    for i,(t,n) in enumerate((('Two metals','d42kl5.5'),('Two acrylic','D42PK5.5'),('Acrylic + metal','D4MIX5.5'))):
        q=nm.index(n); M=m.meta(n)[1]; vm=np.abs(Z['full'][q]).max()
        for j,l in enumerate(((),(11,12,13),(15,0,1))):
            a=f.add_axes([.075+j*.31,.965-.222*(i+1)+.01,.30,.205]); v=im.image(Z['data'][q],ok[q]&(m.keep(l) if l else np.ones(208,bool))); J=np.full((64,64),np.nan); J[ix[:,1],ix[:,0]]=v; a.imshow(J,origin='lower',extent=[-8,8,-8,8],cmap='RdBu_r',vmin=-vm,vmax=vm,interpolation='nearest'); a.plot(8*np.cos(th),8*np.sin(th),'k',lw=.5)
            for x,y,c in M: a.plot(x+np.cos(th),y+np.sin(th),'k--' if c=='PK' else 'k-',lw=.8)
            for z in m.locate(v,M): a.plot(z[0],z[1],'+',c='k',ms=5,mew=.9)
            for e in range(16): u=np.pi/2-2*np.pi*e/16; a.plot(8.7*np.cos(u),8.7*np.sin(u),'x' if e in l else 's',c='k',ms=4.2 if e in l else 1.8,mew=1.1 if e in l else .3,mfc='0.6')
            a.set(xlim=(-9.6,9.6),ylim=(-9.6,9.6),aspect='equal'); a.axis('off')
            if i==0: a.set_title(['All electrodes','3 lost, near left','3 lost, top'][j],fontsize=8,pad=1)
        f.text(.012,.965-.222*(i+.5)+.005,t,rotation=90,va='center',ha='left'); f.text(.085,.965-.222*i-.012,f'({"abc"[i]})',fontweight='bold')
    a=f.add_axes([.135,.098,.845,.17]); rec=[]; rng=np.random.default_rng(1)
    T=pd.read_csv(use('EAG_W9_own_tank/errors.csv')).rename(columns={'sheet':'case','steps_to_lost':'steps','delta_error_mm':'delta_mm'}); N=pd.read_csv(use('EAG_W9_net16_vs_eval/errors.csv'),low_memory=False); N=N[N.tank=='own']; K=pd.read_csv(use('EAG_W9_open16_final/errors.csv')); D=pd.read_csv(use('EAG_W9_real02/errors.csv')); D=D[D.dataset=='B without vh']
    for i,(Q,k,l,mk,ls,c,fc) in enumerate(((T,1,'1','o','-','#0072B2',None),(T,2,'2','s','--','#D55E00',None),(T,3,'3','^','-.','#009E73',None),(T,4,'4','D',':','k',None),(N,3,'3, network','^',(0,(1,1)),'#009E73','w'),(K,3,'3, KIT4','v','-','#7F3C8D','w'),(D,3,'3, Deng','o','--','0.35','w'))):
        q=Q[(Q.family=='block')&(Q.k==k)].copy(); s=q.steps.astype(float).to_numpy(); q['b']=np.where(s<=1,0,np.where(s<=2,1,np.where(s<=3,2,np.where(s<4,3,4)))); q['case']=q.case.astype(str); g=q.groupby(['case','b']).delta_mm.mean().unstack(); mu=g.mean(); bt=np.array([np.nanmean(g.values[rng.integers(0,len(g),len(g))],0) for _ in range(5000)]); lo,hi=np.percentile(bt,[2.5,97.5],0); a.errorbar(mu.index+(i-3)*.085,mu,yerr=[mu-lo,hi-mu],marker=mk,ls=ls,c=c,mfc=fc or c,ms=3.6,lw=1,capsize=1.5,elinewidth=.7,label=l); rec+=[(l,b,mu[b],lo[z],hi[z]) for z,b in enumerate(mu.index)]
    r=pd.DataFrame(rec,columns=['series','bin','mean_mm','lo95','hi95']); r.to_csv(O/'fig06d.csv',index=False); w=r[r.bin==0].set_index('series').mean_mm.round(1).to_dict(); print(w); assert (w['1'],w['2'],w['3'],w['4'],w['3, network'],w['3, KIT4'])==(5.8,13.0,20.3,27.6,10.7,7.8)
    a.axhline(0,c='0.6',lw=.5); a.set(ylim=(-3,60),yticks=[0,20,40],xlabel='Steps from object to nearest lost electrode',ylabel='Added error (mm)',xticks=range(5)); a.set_xticklabels(['≤1','1–2','2–3','3–4','≥4']); a.yaxis.set_label_coords(-.095,.38); a.legend(title='Lost electrodes (adjacent)',ncol=4,columnspacing=.5,loc='upper right',borderaxespad=0,handlelength=1.7,title_fontsize=7.5); f.text(.012,.287,'(d)',fontweight='bold'); save(f,'fig06_tanks')
for g in (fig1,fig2,fig3,fig4,fig5,fig6): g(); print('done',g.__name__)
json.dump({'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'inputs':USED},open(O/'provenance.json','w'),indent=1)
