"""W18 Figs. 1 and 3: same data and code as w16_figures.fig1 and fig4, smaller height.
python 03_scripts/w18_fig01_03.py  ->  04_runs/EAG_W18_fig01_03/ (must not exist)"""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]; S=R/'03_scripts/w16_figures.py'; s=S.read_text(encoding='utf-8')
def sub(a,b):
    global s
    assert s.count(a)==1,a; s=s.replace(a,b)
sub("RUN/'EAG_W16_figures'","RUN/'EAG_W18_fig01_03'"); sub("figsize=(3.5,3.2)","figsize=(3.5,2.9)"); sub("figsize=(3.5,3.05)","figsize=(3.5,2.75)"); sub("bottom=.125,top=.815,hspace=.2","bottom=.14,top=.795,hspace=.22"); sub("b=f.add_axes([.125,.12,.865,.335])","b=f.add_axes([.125,.13,.865,.325])")
sub("save(f,'fig04_masks')","save(f,'fig03_masks')")
exec(compile(s[:s.index("for g in (fig1,")]+"\nfig1(); fig4()\n",'w18f','exec'))
json.dump({'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'w16_figures_sha256':hashlib.sha256(S.read_bytes()).hexdigest(),'inputs':USED},open(O/'provenance.json','w'),indent=1)
