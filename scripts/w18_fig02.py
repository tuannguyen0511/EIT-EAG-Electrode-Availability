"""W18 Fig. 2: images (a)-(c) as in w16_figures.fig6; the distance curves split into (d) tank A, one to four lost electrodes, and (e) three lost electrodes, all tanks.
python 03_scripts/w18_fig02.py  ->  04_runs/EAG_W18_fig02/ (must not exist)"""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]; S=R/'03_scripts/w16_figures.py'; s=S.read_text(encoding='utf-8')
head=s[:s.index('# ---- Fig. 1')].replace("RUN/'EAG_W16_figures'","RUN/'EAG_W18_fig02'"); body=s[s.index('def fig6():'):s.index("for g in (fig1,")]
cut=body.index("    a=f.add_axes([.135,.098,.845,.17])"); body=body[:cut]
assert "EAG_W18_fig02" in head
tail='''    rec=[]; rng=np.random.default_rng(1)
    T=pd.read_csv(use('EAG_W9_own_tank/errors.csv')).rename(columns={'sheet':'case','steps_to_lost':'steps','delta_error_mm':'delta_mm'}); N=pd.read_csv(use('EAG_W9_net16_vs_eval/errors.csv'),low_memory=False); N=N[N.tank=='own']; K=pd.read_csv(use('EAG_W9_open16_final/errors.csv')); D=pd.read_csv(use('EAG_W9_real02/errors.csv')); D=D[D.dataset=='B without vh']
    def panel(a,L):
        for i,(Q,k,l,mk,ls,c,fc) in enumerate(L):
            q=Q[(Q.family=='block')&(Q.k==k)].copy(); st=q.steps.astype(float).to_numpy(); q['b']=np.where(st<=1,0,np.where(st<=2,1,np.where(st<=3,2,np.where(st<4,3,4)))); q['case']=q.case.astype(str); g=q.groupby(['case','b']).delta_mm.mean().unstack(); mu=g.mean(); bt=np.array([np.nanmean(g.values[rng.integers(0,len(g),len(g))],0) for _ in range(5000)]); lo,hi=np.percentile(bt,[2.5,97.5],0)
            a.errorbar(mu.index+(i-1.5)*.11,mu,yerr=[mu-lo,hi-mu],marker=mk,ls=ls,c=c,mfc=fc or c,ms=3.6,lw=1,capsize=1.5,elinewidth=.7,label=l,zorder=3); rec.extend((l,k,b,mu[b],lo[z],hi[z]) for z,b in enumerate(mu.index))
        a.axhline(0,c='0.6',lw=.5); a.set(xticks=range(5),xlim=(-.35,4.35)); a.set_xticklabels(['≤1','1–2','2–3','3–4','≥4']); a.grid(axis='y')
    a=f.add_axes([.12,.098,.375,.175]); b=f.add_axes([.605,.098,.385,.175])
    panel(a,((T,1,'1','o','-','#0072B2',None),(T,2,'2','s','--','#D55E00',None),(T,3,'3','^','-.','#009E73',None),(T,4,'4','D',':','k',None)))
    panel(b,((T,3,'Tank A','^','-.','#009E73',None),(N,3,'Tank A, network','^',(0,(1,1)),'#0072B2','w'),(K,3,'KIT4','v','-','#7F3C8D','w'),(D,3,'Deng','o','--','0.35','w')))
    a.set(ylim=(-3,42),yticks=[0,10,20,30]); b.set(ylim=(-3,42),yticks=[0,10,20,30]); a.set_ylabel('Added error (mm)',labelpad=2); a.yaxis.set_label_coords(-.195,.36); f.text(.55,.012,'Steps from object to nearest lost electrode',ha='center',va='bottom')
    H=lambda x:([h[0] for h in x.get_legend_handles_labels()[0]],x.get_legend_handles_labels()[1])
    a.legend(*H(a),title='Lost electrodes',ncol=2,loc='upper right',columnspacing=.7,handlelength=1.7,handletextpad=.4,labelspacing=.2,borderaxespad=0,title_fontsize=7.5); b.legend(*H(b),title='Three lost electrodes',loc='upper right',bbox_to_anchor=(1.02,1.09),handlelength=2.2,handletextpad=.4,labelspacing=.1,borderaxespad=0,title_fontsize=7.5)
    f.text(.012,.287,'(d)',fontweight='bold'); f.text(.515,.287,'(e)',fontweight='bold')
    r=pd.DataFrame(rec,columns=['series','n_lost','bin','mean_mm','lo95','hi95']); r.to_csv(O/'fig02de.csv',index=False); w=r[r.bin==0].set_index('series').mean_mm.round(1).to_dict(); print(w); assert (w['1'],w['2'],w['3'],w['4'],w['Tank A, network'],w['KIT4'],w['Deng'])==(5.8,13.0,20.3,27.6,10.7,7.8,7.4); print(r.hi95.max()); save(f,'fig02_tanks')
fig6()
'''
exec(compile(head+body+tail,'w18fig','exec'))
json.dump({'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'w16_figures_sha256':hashlib.sha256(S.read_bytes()).hexdigest(),'inputs':USED},open(O/'provenance.json','w'),indent=1)
