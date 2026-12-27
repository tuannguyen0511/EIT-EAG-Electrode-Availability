"""Fig. 2 for W18_6: w18_fig02.py with the Deng curve in (e) taken from the measured voltages (EAG_MEAS_deng79, measured object-free reference). Nothing else changes.
python 03_scripts/w18_6_fig02.py  ->  04_runs/EAG_W18_6_fig02/ (must not exist)"""
from pathlib import Path
H=Path(__file__).resolve(); S=H.with_name('w18_fig02.py'); s=S.read_text(encoding='utf-8')
for a,b,n in (("EAG_W18_fig02","EAG_W18_6_fig02",3),("use('EAG_W9_real02/errors.csv')","use('EAG_MEAS_deng79/errors.csv')",1),("D.dataset=='B without vh'","D.dataset=='A measured vh'",1),("10.7,7.8,7.4)","10.7,7.8,3.0)",1)):
    assert s.count(a)==n,(a,s.count(a)); s=s.replace(a,b)
import dataclasses, matplotlib.font_manager as fm
if not any(f.name=='Arial' for f in fm.fontManager.ttflist): print('Arial not installed: Liberation Sans (same metrics) is used'); fm.fontManager.ttflist+=[dataclasses.replace(f,name='Arial') for f in fm.fontManager.ttflist if f.name=='Liberation Sans']
exec(compile(s,'w18_fig02','exec'),{'__name__':'__main__','__file__':str(H)})
