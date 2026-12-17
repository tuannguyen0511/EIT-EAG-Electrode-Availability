#!/usr/bin/env python3
"""REV3-D supplement: read-only statistical extraction and archive inventory.
No model imports, inference, bootstrap, simulation, manuscript changes, or writes to old runs.
Only a new run and one appended RUN_REGISTRY row are permitted.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics as st
import sys
import subprocess
import tempfile
from datetime import datetime, timezone

RUN = 'EAG_REV3_D_supplement'
SCRIPT = '03_scripts/45b_rev3_d_supplement_hf2.py'
C = '04_runs/EAG_REV3_C_eval'
DROOT = '04_runs/EAG_REV3_D_stats'
D = DROOT + '/resume_001'
H = '04_runs/EAG_REV3_D_uncertainty_HF2'
CK = H + '_checkpoints'
SCRIPT_HASHES = {
    '03_scripts/45a_rev3_d_supplement_hf1.py': '229788d2468e2e3177cb151270da0ad7ab6468e0cb3599d1b3cf96b5f80496bd',
    '03_scripts/45_rev3_d_supplement.py': 'c7bf2809afdb9be6f82ea738a740ff2e22394a330dea144d0be2a872d45197f8',
    '03_scripts/39a_rev3_evaluate.py': '78676111e3425316a27109e81c71aec6d18ceed8ef4626c39754f816dd40cf84',
    '03_scripts/40_rev3_stats.py': 'f34c56fe59a6712d58e6a53b42b15ad1aedf74fa30374c94fb861f96d45fd563',
    '03_scripts/40a_rev3_uncertainty_hf1.py': '1e0b1f5b85cfff384d3bd4a202c532a73a44e56048e9b8ad17ad6a45aaf90104',
    '03_scripts/40b_rev3_uncertainty_hf2.py': '9fe5df5617b62948f91838bf833ae309af64ccb5a08210c3fb0f3b4436297f26',
}
MODELS = ('S-CA','S-B','S-T','GA','GACA','LC','PA','NM','AMP','IMP','classical')
COUNTS = {'phantom_sampling':10000,'training_seeds':3,'ground_truth':17,'gain_N0_N1':2,'gain_bias':21,'calibration':4,'repeatability_primary':200}
STRESS = 'uncorrected target-frame gain offset stress test (frozen N0 calibration)'
CONCLUSION = 'Dấu và độ lớn của S-CA - classical không được xác định chắc chắn; không tuyên bố vượt trội.'
MARGIN = 0.05
FIELDS = ('section','item','scope','variant','model','metric','value','n','rank','relation_to_margin_0p05','note','source_path','source_sha256','archive_path','archive_sha256','archive_bytes')

def hard(ok, message):
    if not ok: raise RuntimeError(message)

def utc(): return datetime.now(timezone.utc).isoformat()

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def fingerprint(p):
    a=p.stat(); return (a.st_size,a.st_mtime_ns,a.st_ino)

def finite(x):
    v=float(x); hard(math.isfinite(v),f'Nonfinite numeric value {x!r}'); return v

def close(a,b,label):
    hard(math.isclose(a,b,rel_tol=0,abs_tol=1e-10),f'{label}: {a:.17g} != {b:.17g}')

def one(rows,predicate,label):
    matched=[r for r in rows if predicate(r)]; hard(len(matched)==1,f'{label}: expected one row, got {len(matched)}');return matched[0]

def relation(v): return 'above' if v>MARGIN else 'below' if v<MARGIN else 'equal'

def indexed(rows, key, ids, label):
    hard(len(rows)==len(ids) and len({r[key] for r in rows})==len(ids) and {r[key] for r in rows}==set(ids),label+' identity/coverage')
    return {r[key]:r for r in rows}

def replicate_values(rows, n, key='replicate'):
    hard(len(rows)==n and {int(finite(r[key])) for r in rows}==set(range(1,n+1)) and all(finite(r[key]).is_integer() for r in rows),'Replicate identity/coverage: '+key)
    hard(all(finite(r['n_seeds'])==3 for r in rows),'Replicate seed count')
    return [finite(r['D']) for r in rows]

def csv_text(rows):
    buf=io.StringIO(newline=''); w=csv.DictWriter(buf,fieldnames=FIELDS,lineterminator='\n');w.writeheader();w.writerows(rows);return buf.getvalue()

def fmt(x):
    if isinstance(x,float):return format(x,'.12g')
    return str(x)

def mdcell(x):return fmt(x).replace('|','\\|').replace('\n',' ')

def mdtable(head,rows):
    return ['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(mdcell(x) for x in r)+' |' for r in rows]

def verify_retained_hf2_lock(root):
    # Never remove, rename, or write the retained lock. Verify terminal provenance before reading it.
    hard(os.name=='nt','Retained HF2 lock requires Windows live process verification')
    ps=r"$ErrorActionPreference='Stop'; $p=Get-CimInstance Win32_Process | Where-Object {$_.Name -like 'python*' -and $_.CommandLine -match '39[a-z]?_rev3|40[a-z]?_rev3|46_rev3'}; if($p){$p | Format-List ProcessId,CommandLine; exit 1}; Write-Output 'NO_ACTIVE_CONFLICTING_PROCESS'"
    check=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',ps],capture_output=True,text=True,check=True)
    hard('NO_ACTIVE_CONFLICTING_PROCESS' in check.stdout,'Process check did not return required marker')
    prov=json.loads((root/H/'provenance.json').read_text('utf-8'))
    hard(prov['status']=='COMPLETE' and prov['script_sha256']==SCRIPT_HASHES['03_scripts/40b_rev3_uncertainty_hf2.py'],'HF2 completion not established')
    expected=prov['output_sha256']['uncertainty_combined.csv'];path=root/H/'uncertainty_combined.csv'
    hard(sha(path)==expected,'HF2 combined SHA mismatch')
    with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    hard(len(rows)==1 and rows[0]['status']=='complete' and float(rows[0]['n_available'])==float(rows[0]['n_required'])==7,'HF2 component coverage')
    hard(len(list((root/CK).glob('*.unit.json')))==67,'HF2 checkpoint coverage')
    print('REV3_D_SUPPLEMENT_RETAINED_HF2_LOCK_PASS preserved=YES',flush=True)


class Inventory:
    def __init__(self,root):
        self.root=root;self.hashes={};self.stats={};self.used={};self.verified=0
    def path(self,rel):
        p=self.root/rel;hard(not Path(rel).is_absolute() and '..' not in Path(rel).parts and p.resolve().is_relative_to(self.root),f'Unsafe path: {rel}');return p
    def files(self):
        out=set(SCRIPT_HASHES)|{SCRIPT}
        for folder in (C,DROOT,H,CK):
            d=self.path(folder);hard(d.is_dir(),f'Missing archive directory: {folder}')
            hard(not d.is_symlink(),f'Symlink archive directory: {folder}')
            found=[]
            for p in d.rglob('*'):
                hard(not p.is_symlink(),f'Symlink in archive: {p}')
                if p.is_file():found.append(p.relative_to(self.root).as_posix())
            hard(found,f'Empty archive directory {folder}');out.update(found)
        for rel in out:
            if rel == CK+'/ACTIVE.lock':
                verify_retained_hf2_lock(self.root)
            else:hard(Path(rel).name not in {'ACTIVE.lock','ACTIVE_EVALUATION.lock'},f'Active lock present: {rel}')
        return sorted(out)
    def scan(self):
        rels=self.files();print(f'REV3_D_SUPPLEMENT_ARCHIVE_SCAN files={len(rels)}',flush=True)
        for i,rel in enumerate(rels,1):
            p=self.path(rel);hard(p.is_file() and not p.is_symlink(),f'Missing or linked file: {rel}')
            before=fingerprint(p);h=sha(p);hard(fingerprint(p)==before,f'File changed while hashing: {rel}')
            self.hashes[rel]=h;self.stats[rel]=before
            if i%100==0 or i==len(rels):print(f'REV3_D_SUPPLEMENT_HASHED {i}/{len(rels)}',flush=True)
        for rel,h in SCRIPT_HASHES.items():hard(self.hashes[rel]==h,'Script SHA mismatch: '+rel)
    def read(self,rel):
        p=self.path(rel);hard(rel in self.hashes,'Not in archive inventory: '+rel);b=p.read_bytes();hard(hashlib.sha256(b).hexdigest()==self.hashes[rel],'Read SHA mismatch: '+rel);self.used[rel]=self.hashes[rel];return b
    def j(self,rel):return json.loads(self.read(rel))
    def csv(self,rel):
        t=csv.DictReader(io.StringIO(self.read(rel).decode('utf-8-sig'),newline=''));rows=list(t)
        hard(t.fieldnames and len(set(t.fieldnames))==len(t.fieldnames) and rows and all(None not in r and all(v is not None for v in r.values()) for r in rows),'Invalid/empty CSV '+rel);return rows
    def verify_manifest(self,provrel,base,script_rel,statuses):
        p=self.j(provrel);hard(p['script_sha256']==self.hashes[script_rel],f'Provenance script mismatch {provrel}')
        hard(p['status'] in statuses,f'Unexpected provenance status {provrel}: {p["status"]}')
        hashes=p['output_sha256'];hard(isinstance(hashes,dict) and hashes,'Missing output hash map '+provrel)
        mapped={}
        for name,h in hashes.items():
            hard(not Path(name).is_absolute() and '..' not in Path(name).parts,'Invalid manifest path '+name)
            rel=(Path(base)/name).as_posix();hard(self.hashes.get(rel)==h,f'Archived output SHA mismatch or missing: {rel}');mapped[rel]=h;self.verified+=1
        return p,mapped
    def unchanged(self):
        hard(self.files()==sorted(self.hashes),'Archive file inventory changed during execution')
        for rel,stat in self.stats.items():hard(fingerprint(self.path(rel))==stat,'Archive file metadata changed: '+rel)
        for rel,h in self.used.items():hard(sha(self.path(rel))==h,'Analytical input changed: '+rel)


def analyze(inv, cbase, verified, expected_published=True):
    rows=[];sections={}
    def load(rel):
        hard(rel in verified,'CSV not covered by original provenance: '+rel);return inv.csv(rel)
    def add(section,item,metric,value,src,**extra):
        paths=[src] if isinstance(src,str) else list(src)
        r=dict(section=section,item=item,metric=metric,value=value,source_path='; '.join(paths),source_sha256='; '.join(inv.hashes[p] for p in paths),**extra)
        rows.append(r);sections.setdefault(section,[]).append(r);return r
    contrast_path=D+'/primary_contrasts.csv';pr=load(contrast_path)
    hard(len(pr)==4,'Primary contrast coverage')
    contrast={}
    for scope in ('level','mask'):
        for v in ('N0','N1'):
            r=one(pr,lambda r:r['scope']==scope and r['variant']==v and r['left']=='S-CA' and r['right']=='classical',f'Primary {scope}/{v}')
            hard(r['status']=='complete' and finite(r['n_seeds'])==3 and finite(r['n_phantoms'])==21 and finite(r['n_masks'])==(0 if scope=='level' else 168),'Primary coverage invalid')
            contrast[scope,v]=r
    gain_path=H+'/gain_bias_replicates.csv';g=replicate_values(load(gain_path),21)
    for metric,value in [('mean_D',st.mean(g)),('min_D',min(g)),('max_D',max(g)),('count_D_lt_0',sum(x<0 for x in g)),('count_D_lt_0p05',sum(x<MARGIN for x in g))]:
        add('1_gain_stress',STRESS,metric,value,gain_path,n=21,scope='level',variant='N0',note='Not gain-estimator uncertainty; strict inequality for counts.')
    gt_path=H+'/gt_perturbations.csv';gtrows=load(gt_path)
    gt_ids={'baseline_v3','gt_v2','dilate_1px','dilate_2px','erode_1px','erode_2px'}|{f'shift_{d}_{k}px' for d in ('up','down','left','right') for k in (1,2,3)}
    gt=indexed(gtrows,'perturbation',gt_ids,'GT'); perturb=[finite(r['delta_SCA_classical']) for k,r in gt.items() if k!='baseline_v3'];hard(len(perturb)==17,'GT perturbation count')
    n0=finite(contrast['level','N0']['mean']);n1=finite(contrast['level','N1']['mean'])
    # A3 uses the earlier G4P prediction path (37_rev3_metric_protocol.py: get_predictions/metric),
    # D uses C level scores (40_rev3_stats.py: contrast_tables). These are distinct frozen inputs.
    # Validate each A3 row internally, never equate it to the C/D point estimate.
    for k,r in gt.items():
        close(finite(r['S-CA_mean_ktc'])-finite(r['classical_mean_ktc']),finite(r['delta_SCA_classical']),'A3 internal delta '+k)
    a3_base=finite(gt['baseline_v3']['delta_SCA_classical'])
    print(f'REV3_D_SUPPLEMENT_DISTINCT_BASELINES D_N0={n0:.17g} A3_GT_v3={a3_base:.17g} abs_diff={abs(n0-a3_base):.17g}',flush=True)
    for item,val,src,n in [('baseline N0',n0,contrast_path,21),('baseline N1',n1,contrast_path,21),('A3 GT baseline_v3 (separate prediction source)',a3_base,gt_path,21),('gt_v2',finite(gt['gt_v2']['delta_SCA_classical']),gt_path,21),('min of 17 GT perturbations',min(perturb),gt_path,17),('max of 17 GT perturbations',max(perturb),gt_path,17)]:
        add('2_margin',item,'D',val,src,n=n,scope='level',relation_to_margin_0p05=relation(val),note='Point estimate vs +0.05; not a superiority or noninferiority test. GT extrema exclude baseline_v3.')
    add('2_margin','A3 GT baseline_v3 minus D N0','signed_baseline_difference',a3_base-n0,[gt_path,contrast_path],scope='level',note='Distinct frozen prediction sources; diagnostic difference only, not a contrast against the +0.05 margin.')
    budget_path=H+'/uncertainty_budget.csv';budget=load(budget_path)
    hard(len(budget)==8,'Uncertainty budget coverage')
    b=indexed(budget,'component',set(COUNTS)|{'mask_knowledge'},'Budget')
    hard(b['mask_knowledge']['status']=='not applicable','Mask knowledge applicability')
    u0={};u1={}
    cal_path=H+'/calibration_loo.csv';cal=replicate_values(load(cal_path),4,'omitted_dev')
    rep_path=H+'/repeatability_primary_replicates.csv';rep=replicate_values(load(rep_path),200)
    sens_path=H+'/repeatability_sensitivity_replicates.csv';sens=replicate_values(load(sens_path),200)
    checks={'phantom_sampling':(finite(contrast['level','N0']['stratified_sd']),contrast_path),'training_seeds':(finite(contrast['level','N0']['seed_SD'])*math.sqrt(2/3),contrast_path),'ground_truth':(st.pstdev(perturb),gt_path),'gain_N0_N1':(st.pstdev([n0,n1]),contrast_path),'gain_bias':(st.pstdev(g),gain_path),'calibration':(st.pstdev(cal),cal_path),'repeatability_primary':(st.pstdev(rep),rep_path)}
    for component,n in COUNTS.items():
        r=b[component];hard(r['status']=='available' and finite(r['n'])==n,'Budget coverage '+component)
        u=finite(r['u']);hard(u>=0,'Negative standard uncertainty');check,src=checks[component];close(u,check,component+' ddof=0 parity')
        u0[component]=u;u1[component]=u if component=='phantom_sampling' else u*math.sqrt(n/(n-1))
        add('3_uncertainty',component,'u_ddof0',u,[budget_path,src],n=n,note=STRESS if component=='gain_bias' else 'Published component; unchanged.')
        add('3_uncertainty',component,'u_ddof1_sensitivity',u1[component],[budget_path,src],n=n,note='Phantom sampling kept fixed.' if component=='phantom_sampling' else 'u0 * sqrt(n/(n-1)); sensitivity only.')
    close(finite(b['repeatability_primary']['u_sensitivity']),st.pstdev(sens),'Repeatability sensitivity parity')
    combined_path=H+'/uncertainty_combined.csv';combined=load(combined_path);hard(len(combined)==1,'Combined rows');co=combined[0]
    hard(co['status']=='complete' and finite(co['n_available'])==finite(co['n_required'])==7 and co['independence_assumed'].lower()=='true','Published combination scope')
    uc0=finite(co['u_c']);U0=finite(co['U_2uc']);close(uc0,math.sqrt(math.fsum(v*v for v in u0.values())),'Published RSS parity');close(U0,2*uc0,'Published U parity')
    if expected_published:hard(f'{uc0:.4f}'=='0.0596' and f'{U0:.4f}'=='0.1191','Published rounded uncertainty mismatch')
    uc1=math.sqrt(math.fsum(v*v for v in u1.values()))
    for metric,val in [('u_c_ddof0_published',uc0),('U_k2_ddof0_published',U0),('u_c_ddof1_sensitivity',uc1),('U_k2_ddof1_sensitivity',2*uc1)]:
        add('3_uncertainty','combined RSS',metric,val,[combined_path,budget_path],n=7,note='Independence assumed in both calculations. ddof=1 is sensitivity only; published values unchanged.')
    for (scope,v),r in contrast.items():
        for metric in ('mean','percentile_lo','percentile_hi','bca_lo','bca_hi','stratified_lo','stratified_hi','sign_flip_p_two_sided'):
            val=finite(r[metric]);hard(metric!='sign_flip_p_two_sided' or 0<=val<=1,'Invalid p')
            add('4_primary_contrast','S-CA - classical',metric,val,contrast_path,scope=scope,variant=v,n=21,note='Frozen CI/p, unadjusted two-sided sign-flip p; no new test.')
        for typ in ('percentile','bca','stratified'):hard(finite(r[typ+'_lo'])<=finite(r[typ+'_hi']),'CI ordering')
    model_path=cbase+'/model_summary.csv';mr=load(model_path)
    for v in ('N0','N1'):
        sub=[r for r in mr if r['variant']==v and r['scope']=='level' and r['slice']=='all'];by=indexed(sub,'model',MODELS,'Levels '+v)
        for arm,r in by.items():
            expected=1 if arm=='classical' else 3
            hard(r['status']=='complete' and finite(r['n_runs'])==expected and finite(r['n_seeds'])==(0 if arm=='classical' else 3),'Level model coverage '+v+' '+arm)
        vals={arm:finite(r['mean_ktc']) for arm,r in by.items()}
        close(vals['S-CA']-vals['classical'],finite(contrast['level',v]['mean']),'C/D levels contrast '+v)
        for arm,score in sorted(vals.items(),key=lambda x:(-x[1],x[0])):
            rank=1+sum(x>score for x in vals.values());add('5_level_ranking',arm,'mean_ktc',score,model_path,scope='level',variant=v,model=arm,n=int(finite(by[arm]['n_runs'])),rank=rank,note='Descriptive descending rank; exact ties share rank. No model selection or superiority claim.')
    return rows,sections


def render(sections,inv,cbase):
    lines=['# REV3-D supplement','', 'Post hoc, CPU-only CSV extraction. Frozen HF2 results and manuscript/Table V are unchanged.','', 'D = mean KTC(S-CA) - mean KTC(classical). All numeric values use full-precision CSV inputs; display rounding does not enter comparisons.','', '## 1. '+STRESS,'','This is not gain-estimator uncertainty. Counts use strict inequalities; 21 existing stress scenarios.','']
    lines+=mdtable(['Metric','Value','n'],[[r['metric'],r['value'],r['n']] for r in sections['1_gain_stress']]);lines+=['','## 2. Point estimates relative to +0.05','', 'GT extrema use 17 perturbations excluding baseline_v3. A3 GT sensitivity uses the earlier G4P prediction path; D N0/N1 use the C evaluation path. The two baseline estimates are reported separately and are not forced equal. The signed difference is A3 minus D N0, not a margin test. All other margin comparisons are point estimates only, not hypothesis tests.','']
    lines+=mdtable(['Case','D','Relation'],[[r['item'],r['value'],r.get('relation_to_margin_0p05','not applicable')] for r in sections['2_margin']]);lines+=['','## 3. Uncertainty: ddof sensitivity','', 'Original population SD and RSS remain published values. For each component other than phantom sampling, u1 = u0 sqrt(n/(n-1)). Phantom sampling remains fixed. RSS assumes independent components; the ddof=1 result is sensitivity only.','']
    us=sections['3_uncertainty'];lines+=mdtable(['Component','n','ddof=0','ddof=1 sensitivity'],[[us[i]['item'],us[i]['n'],us[i]['value'],us[i+1]['value']] for i in range(0,14,2)]);lines+=['']+mdtable(['Combined metric','Value'],[[r['metric'],r['value']] for r in us[14:]])
    lines+=['','## 4. Frozen primary contrasts','', '95% CI and two-sided sign-flip p copied from original D resume_001. P-values are unadjusted. Mask N1 is not generalized to superiority across scopes.','']
    cr=sections['4_primary_contrast'];groups=[]
    for i in range(0,len(cr),8):
        g=cr[i:i+8];a={r['metric']:r['value'] for r in g};groups.append([g[0]['scope'],g[0]['variant'],a['mean']]+[f"[{fmt(a[t+'_lo'])}, {fmt(a[t+'_hi'])}]" for t in ('percentile','bca','stratified')]+[a['sign_flip_p_two_sided']])
    lines+=mdtable(['Scope','Variant','D','Percentile CI','BCa CI','Stratified CI','Sign-flip p'],groups)
    lines+=['','## 5. Descriptive level rankings','',f'Source: `{cbase}/model_summary.csv`. Rank by unrounded mean KTC, separately by variant. Ties share rank. No model selection.','']
    for v in ('N0','N1'):
        lines+=['### '+v,'']+mdtable(['Rank','Model','Mean KTC','Runs'],[[r['rank'],r['model'],r['value'],r['n']] for r in sections['5_level_ranking'] if r['variant']==v])+['']
    lines+=['## 6. Archive inventory','', 'The completed HF2 checkpoint ACTIVE.lock, if retained, is included unchanged after live process and completion checks. Every requested script and every file recursively under the four requested directories is listed with SHA-256 and byte count in `supplement.csv` (section `6_archive`). D includes all snapshots, including resume_001. No archive is created and no original file is changed.','']
    lines+=mdtable(['Archive scope','Files','SHA-256 (individual script; directories use per-file inventory)'],[[p,1,inv.hashes.get(p,'synthetic test')] for p in list(SCRIPT_HASHES)+[SCRIPT]]+[[p,sum(x.startswith(p+'/') for x in inv.hashes),'See supplement.csv'] for p in (C,DROOT,H,CK)])
    lines+=['',f'Total files: {len(inv.hashes)}. Original provenance output SHA checks: {inv.verified}. Checkpoint files are inventoried; this does not independently validate their internal scientific content.','', 'See `NUMBER_TRACE.md` for exact sources, SHA-256, and derivations.','', '## Mandatory conclusion','',CONCLUSION,'','The sign and magnitude of S-CA - classical are not established with certainty; no superiority is claimed.']
    return '\n'.join(lines)+'\n'


def execute(root):
    start=utc();out=root/'04_runs'/RUN;reg=root/'RUN_REGISTRY.md';hard(not out.exists(),'Output collision: preserve existing supplement')
    hard(reg.is_file(),'RUN_REGISTRY.md missing');oldreg=reg.read_bytes();hard(b'| RUN_NAME |' in oldreg and f'| {RUN} |'.encode() not in oldreg,'Registry invalid or supplement already registered')
    inv=Inventory(root);inv.scan();hard(Path(__file__).resolve()==(root/SCRIPT).resolve(),'Install script at exact project path')
    # Select the latest completed C snapshot using the same root/resume ordering as HF1.
    candidates=[C]+[p.relative_to(root).as_posix() for p in sorted((root/C).glob('resume_*')) if p.is_dir()]
    candidates=[p for p in candidates if p+'/model_summary.csv' in inv.hashes and p+'/provenance.json' in inv.hashes]
    hard(bool(candidates),'Missing C final model_summary/provenance');cbase=candidates[-1]
    if len(candidates)>1:print('REV3_D_SUPPLEMENT_C_SNAPSHOT latest immutable final snapshot='+cbase,flush=True)
    cp,verified=inv.verify_manifest(cbase+'/provenance.json',C,'03_scripts/39a_rev3_evaluate.py',{'COMPLETE','PARTIAL'})
    for base in [DROOT]+[p.relative_to(root).as_posix() for p in sorted((root/DROOT).glob('resume_*')) if p.is_dir()]:
        if base+'/provenance.json' in inv.hashes:
            _,m=inv.verify_manifest(base+'/provenance.json',base,'03_scripts/40_rev3_stats.py',{'COMPLETE','PARTIAL'});verified.update(m)
    hard(D+'/provenance.json' in inv.used,'Missing required D resume_001 provenance')
    _,m=inv.verify_manifest(H+'/provenance.json',H,'03_scripts/40b_rev3_uncertainty_hf2.py',{'COMPLETE'});verified.update(m)
    hard(C+'/base_lock.json' in inv.hashes,'C base lock missing');lock=inv.j(C+'/base_lock.json');hard(cp['base_identity']==lock['identity'] and lock['script_sha256']==SCRIPT_HASHES['03_scripts/39a_rev3_evaluate.py'],'C lock identity mismatch')
    units=[p for p in inv.hashes if p.startswith(CK+'/') and p.endswith('.unit.json')];hard(len(units)==67,'HF2 checkpoint count !=67')
    hard(CK+'/identity.json' in inv.hashes,'HF2 checkpoint identity missing')
    print(f'REV3_D_SUPPLEMENT_FROZEN_SHA_PASS manifest_entries={inv.verified} checkpoints=67',flush=True)
    rows,sections=analyze(inv,cbase,verified)
    print('REV3_D_SUPPLEMENT_ANALYSIS_PASS sections=5 published_uc_unchanged=YES',flush=True)
    for rel,h in inv.hashes.items():rows.append(dict(section='6_archive',item='file',archive_path=rel,archive_sha256=h,archive_bytes=inv.stats[rel][0]))
    md=render(sections,inv,cbase)
    trace=['# NUMBER_TRACE | REV3-D supplement','',f'Script: `{SCRIPT}` @ `{inv.hashes[SCRIPT]}`',f'Date UTC: {start}', '', 'All values below derive from immutable CSV inputs. Archive file byte counts and SHA-256 are recorded per file in supplement.csv. For ddof sensitivity, use n and u0 from frozen budget; phantom sampling unchanged.','']
    trace+=mdtable(['CSV line','Metric','Value','n','rank','Source path(s)','Source SHA-256(s)'],[[i+2,r['section']+'/'+r['item']+'/'+r.get('scope','')+'/'+r.get('variant','')+'/'+r['metric'],r['value'],r.get('n',''),r.get('rank',''),r['source_path'],r['source_sha256']] for i,r in enumerate(rows) if r['section']!='6_archive'])
    trace+=['',f'Archive files: {len(inv.hashes)}; original manifest entries verified: {inv.verified}. Derived counts and exact file hashes appear in supplement.csv.','']
    # All validation happens before publishing any output. Stage only new files.
    with tempfile.TemporaryDirectory(prefix='.'+RUN+'_',dir=out.parent) as td:
        stage=Path(td)/'run';stage.mkdir()
        (stage/'supplement.csv').write_text(csv_text(rows),encoding='utf-8',newline='\n')
        (stage/'supplement.md').write_text(md,encoding='utf-8',newline='\n')
        (stage/'NUMBER_TRACE.md').write_text('\n'.join(trace),encoding='utf-8',newline='\n')
        prov=dict(run_name=RUN,status='COMPLETE',analysis_type='post hoc CSV-only supplement; no new model computation',script_path=SCRIPT,script_sha256=inv.hashes[SCRIPT],start_utc=start,end_utc=utc(),device='cpu',python=sys.version,c_snapshot=cbase,input_sha256=inv.used,archive_sha256=inv.hashes,archive_file_count=len(inv.hashes),verified_manifest_entries=inv.verified,output_sha256={p.name:sha(p) for p in sorted(stage.iterdir())},ddof_sensitivity='u1=u0*sqrt(n/(n-1)); phantom sampling fixed; independent RSS',baseline_policy='A3 G4P prediction path vs D C evaluation path; internally validate each A3 delta and C/D parity separately; report distinct baselines and signed difference; no tolerance relaxation',published_uncertainty_unchanged=True,old_runs_modified=False,manuscript_modified=False,registry_policy='append one row only',retained_hf2_lock_policy='preserved and inventoried only after no active conflicting process and verified HF2 completion',conclusion=CONCLUSION)
        (stage/'provenance.json').write_text(json.dumps(prov,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        inv.unchanged();hard(reg.read_bytes()==oldreg,'Registry changed concurrently');hard(not out.exists(),'Output collision')
        stage.rename(out)
    # Do not overwrite or normalize the existing registry bytes.
    date=datetime.now(timezone.utc).date().isoformat();line=f'| {RUN} | REV3-D supplement (CSV only) | {SCRIPT}@{inv.hashes[SCRIPT]} | provenance.json | N/A (no new RNG) | 04_runs/{RUN}/ | COMPLETE | {date} |\n'
    try:
        hard(reg.read_bytes()==oldreg,'Registry changed before append')
        with reg.open('ab') as f:
            f.write((b'' if oldreg.endswith(b'\n') else b'\n')+line.encode('utf-8'));f.flush();os.fsync(f.fileno())
    except Exception:
        print('OUTPUT_PUBLISHED_REGISTRY_APPEND_FAILED: preserve output, audit registry manually',file=sys.stderr,flush=True);raise
    hard(reg.read_bytes()==oldreg+(b'' if oldreg.endswith(b'\n') else b'\n')+line.encode('utf-8'),'Registry append verification failed')
    for p,h in prov['output_sha256'].items():hard(sha(out/p)==h,'New output SHA mismatch: '+p)
    print(md.split('## 6. Archive inventory')[0],flush=True)
    print(f'REV3_D_SUPPLEMENT_COMPLETE archive_files={len(inv.hashes)} sections=6 old_runs_unchanged=YES registry_appended=YES',flush=True)
    print(CONCLUSION,flush=True)


def self_test():
    # Test exact extraction and correction logic using synthetic tables, not project data.
    class Fake:
        def __init__(self):self.data={};self.hashes={};self.verified=0
        def put(self,p,rows):self.data[p]=[{k:str(v) for k,v in r.items()} for r in rows];self.hashes[p]=hashlib.sha256(json.dumps(self.data[p]).encode()).hexdigest()
        def csv(self,p):return self.data[p]
    f=Fake();n0=.0661;n1=.0415;pr=[]
    for scope in ('level','mask'):
        for v,x in [('N0',n0),('N1',n1)]:
            pr.append(dict(scope=scope,variant=v,left='S-CA',right='classical',status='complete',n_seeds=3,n_phantoms=21,n_masks=0 if scope=='level' else 168,mean=x,percentile_lo=-.04,percentile_hi=.16,bca_lo=-.05,bca_hi=.15,stratified_lo=-.03,stratified_hi=.15,sign_flip_p_two_sided=.2,stratified_sd=.0475,seed_SD=.0017))
    f.put(D+'/primary_contrasts.csv',pr)
    g=[-.01,.05]+[.06]*19;cal=[.0088,.0613,.0786,.0739];rep=[.066+i*.000001 for i in range(200)];sens=[.066+i*.0000005 for i in range(200)]
    for name,x,key in [('gain_bias_replicates',g,'replicate'),('calibration_loo',cal,'omitted_dev'),('repeatability_primary_replicates',rep,'replicate'),('repeatability_sensitivity_replicates',sens,'replicate')]:f.put(H+'/'+name+'.csv',[{key:i+1,'D':v,'n_seeds':3} for i,v in enumerate(x)])
    ids=['gt_v2','dilate_1px','dilate_2px','erode_1px','erode_2px']+[f'shift_{d}_{k}px' for d in ('up','down','left','right') for k in (1,2,3)];gt=[.0449]+[.06]*16
    a3_base=n0+0.000041994755358474
    f.put(H+'/gt_perturbations.csv',[dict(perturbation=k,delta_SCA_classical=v,**{'S-CA_mean_ktc':.49+v,'classical_mean_ktc':.49}) for k,v in [('baseline_v3',a3_base)]+list(zip(ids,gt))])
    u=[.0475,.0017*math.sqrt(2/3),st.pstdev(gt),st.pstdev([n0,n1]),st.pstdev(g),st.pstdev(cal),st.pstdev(rep)]
    f.put(H+'/uncertainty_budget.csv',[dict(component=k,u=v,n=COUNTS[k],status='available',u_sensitivity=st.pstdev(sens) if k=='repeatability_primary' else '') for k,v in zip(COUNTS,u)]+[dict(component='mask_knowledge',status='not applicable')]);uc=math.sqrt(sum(x*x for x in u));f.put(H+'/uncertainty_combined.csv',[dict(status='complete',n_available=7,n_required=7,independence_assumed=True,u_c=uc,U_2uc=2*uc)])
    mr=[]
    for v,d in [('N0',n0),('N1',n1)]:
        for i,arm in enumerate(MODELS):mr.append(dict(model=arm,variant=v,scope='level',slice='all',n_runs=1 if arm=='classical' else 3,n_seeds=0 if arm=='classical' else 3,status='complete',mean_ktc=.49 if arm=='classical' else .49+d if arm=='S-CA' else .50+i*.001))
    f.put(C+'/model_summary.csv',mr)
    rows,s=analyze(f,C,f.hashes,False);hard(len(s['5_level_ranking'])==22 and len(s['4_primary_contrast'])==32,'Self-test coverage');hard(s['1_gain_stress'][3]['value']==1 and s['1_gain_stress'][4]['value']==1,'Strict threshold test');hard(s['3_uncertainty'][0]['value']==s['3_uncertainty'][1]['value'],'Phantom SD invariant');hard(s['3_uncertainty'][-2]['value']>uc,'ddof sensitivity');hard(CONCLUSION in render(s,f,C),'Mandatory conclusion');hard(len(list(csv.DictReader(io.StringIO(csv_text(rows)))))==len(rows),'CSV roundtrip')
    margins=s['2_margin'];hard(len(margins)==7,'Distinct baseline report coverage');close(margins[2]['value'],a3_base,'A3 preserved');close(margins[-1]['value'],a3_base-n0,'Baseline discrepancy preserved');hard('relation_to_margin_0p05' not in margins[-1],'Discrepancy is not a margin comparison')
    # Verify internal A3 corruption is rejected, even when D and A3 legitimately differ.
    a3=f.data[H+'/gt_perturbations.csv'][0];saved=a3['S-CA_mean_ktc'];a3['S-CA_mean_ktc']='0.9'
    try:analyze(f,C,f.hashes,False)
    except RuntimeError as e:hard('A3 internal delta' in str(e),'Unexpected A3 rejection')
    else:raise RuntimeError('Invalid A3 internal delta accepted')
    a3['S-CA_mean_ktc']=saved
    # Verify mismatches fail closed.
    f.data[H+'/uncertainty_combined.csv'][0]['u_c']='0.9'
    try:analyze(f,C,f.hashes,False)
    except RuntimeError:pass
    else:raise RuntimeError('Self-test mismatch was not rejected')
    f.data[H+'/uncertainty_combined.csv'][0]['u_c']=str(uc)
    print('REV3_D_SUPPLEMENT_SELF_TEST_PASS',flush=True)
    return f

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    if args.self_test:self_test()
    else:execute(Path(__file__).resolve().parent.parent)
