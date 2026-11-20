#!/usr/bin/env python3
"""EIT_EAG REV2-D read-only prerequisite audit. No analysis or file modification.

This does NOT implement 34_rev2_stats.py and cannot declare REV2-D complete.
"""
from __future__ import annotations
import hashlib
import os
import re
import sys
import zipfile
from pathlib import Path

# Never consume accelerator or excessive CPU alongside the running REV2-B job.
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

EXPECTED_PROJECT = 'EIT_EAG'
D_RUN = '04_runs/EAG_REV2_D_stats'
SOURCES = {
    '26_rev_stats.py': '03_scripts/26_rev_stats.py',
    '28_rev_classical_masks.py': '03_scripts/28_rev_classical_masks.py',
    '17_g4p_sealed_test.py': '03_scripts/17_g4p_sealed_test.py',
    '16b_s_evaluate.py': '03_scripts/16b_s_evaluate.py',
}
REQUIRED_INPUTS = {
    'G4P prediction lock': '04_runs/EAG_G4P/predictions_lock.json',
    'G4P level predictions': '04_runs/EAG_G4P/predictions_levels.npz',
    'G4P mask predictions': '04_runs/EAG_G4P/predictions_masks.npz',
    'G4P scores levels': '04_runs/EAG_G4P/levels_per_seed_scores.csv',
    'G4P scores masks': '04_runs/EAG_G4P/masks_per_seed_scores.csv',
    'Classical mask predictions': '04_runs/EAG_REV_C_classical/classical_predictions_masks.npz',
    'REV-D e3 summary': '04_runs/EAG_REV_D_eval/e3',
    'OED descriptors': '04_runs/EAG_S04_oed/oed_battery_v1.parquet',
    'S-CA simulation seed42 scores': '04_runs/EAG_S_eval/sim_scores_S-CA_s42.parquet',
    'S-CA simulation seed43 scores': '04_runs/EAG_S_eval/sim_scores_S-CA_s43.parquet',
    'S-CA simulation seed44 scores': '04_runs/EAG_S_eval/sim_scores_S-CA_s44.parquet',
    'KTC SHA256 manifest': '01_data_real/REAL03_KTC2023/SHA256_MANIFEST.txt',
}
GT_VERSIONS = '01_data_real/REAL03_KTC2023_GT_versions'
ORIGINAL = '01_data_real/REAL03_KTC2023'

def sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda: stream.read(1024*1024), b''):
            digest.update(b)
    return digest.hexdigest()

def gt_key(path: Path):
    s=path.as_posix().lower()
    mt=re.search(r'(?:^|/)groundtruths/true([1-4])\.mat$',s)
    if mt: return f'DEV_P{mt.group(1)}'
    ev=re.search(r'(?:^|/)groundtruths/level_([1-7])/([1-3])_true\.mat$',s)
    if ev: return f'L{ev.group(1)}_P{ev.group(2)}'
    return None

def gt_inventory(root: Path):
    result={}
    for p in root.rglob('*.mat') if root.is_dir() else ():
        key=gt_key(p)
        if key:
            result.setdefault(key,[]).append(p)
    return result

def expected_gt():
    return {f'DEV_P{p}' for p in range(1,5)} | {f'L{l}_P{p}' for l in range(1,8) for p in range(1,4)}

def audit():
    # Test the path-layout parser independently of user files.
    assert gt_key(Path('Codes_Python/GroundTruths/true1.mat')) == 'DEV_P1'
    assert gt_key(Path('EvaluationData/GroundTruths/level_7/3_true.mat')) == 'L7_P3'
    assert gt_key(Path('TrainingData/data1.mat')) is None
    root=Path.cwd().resolve()
    print('REV2_D_CONTEXT_CHECK=EIT_EAG/REV2-D')
    if root.name != EXPECTED_PROJECT or not (root/'03_scripts').is_dir() or not (root/'04_runs').is_dir():
        print('PROJECT_CONTEXT_MISMATCH=BLOCKED')
        print('ACTIVE=UNKNOWN RECEIVED=EIT_EAG/REV2-D')
        print('ACTION=NOT_EXECUTED NEXT_ACTION=RUN_FROM_VERIFIED_EIT_EAG_ROOT')
        return 3
    print('PROJECT_ROOT='+str(root))
    missing=[]
    for label,rel in SOURCES.items():
        p=root/rel
        found=p.is_file()
        print('SOURCE '+label+' '+('PRESENT' if found else 'MISSING')+' '+rel)
        if not found: missing.append(rel)
    for label,rel in REQUIRED_INPUTS.items():
        p=root/rel
        present=p.exists() and (p.is_file() if p.suffix else p.is_dir())
        print('INPUT '+label+' '+('PRESENT' if present else 'MISSING')+' '+rel)
        if not present: missing.append(rel)
    exp=expected_gt()
    # Inventory original GT without reading the sealed MAT values.
    orig=gt_inventory(root/ORIGINAL)
    print(f'GT_ORIGINAL_FOUND={len(exp.intersection(orig))}/25')
    for key in sorted(exp-orig.keys()):
        print('GT_ORIGINAL_MISSING '+key)
        missing.append('original GT '+key)
    vers={}
    for version in ('v2','v3'):
        base=root/GT_VERSIONS/version
        inv=gt_inventory(base)
        vers[version]=inv
        print(f'GT_VERSION_{version}_PRESENT='+str(base.is_dir()).upper()+f' matched={len(exp.intersection(inv))}/25')
        for key in sorted(exp - inv.keys()):
            print(f'GT_{version.upper()}_MISSING '+key)
            missing.append(version+' GT '+key)
        for key,paths in sorted(inv.items()):
            if key in exp and len(paths)!=1:
                print(f'GT_{version.upper()}_DUPLICATE {key} count={len(paths)}')
                missing.append(version+' duplicate '+key)
    if all(len(orig.get(key,[]))>=1 and len(vers['v2'].get(key,[]))==1 and len(vers['v3'].get(key,[]))==1 for key in exp):
        counts={'v2':0,'v3':0,'neither':0}
        for key in sorted(exp):
            current=sha256(orig[key][0]); a=sha256(vers['v2'][key][0]); b=sha256(vers['v3'][key][0]);
            match='both' if current==a==b else 'v2' if current==a else 'v3' if current==b else 'neither'
            counts[match] = counts.get(match,0)+1
            print(f'GT_VERSION_MATCH {key} original={current} v2={a} v3={b} match={match}')
        print('GT_MATCH_COUNTS='+str(counts))
    # Read-only and does not touch B or any prior run.
    print('READ_ONLY=TRUE NO_FILE_WRITES=TRUE CUDA_USED=FALSE')
    print('REV2_D_INPUTS_READY=' + ('YES' if not missing else 'NO'))
    print('MISSING_COUNT='+str(len(missing)))
    if missing:
        print('=== REV2-D MISSING INPUTS ===')
        for p in missing:print('NEEDED '+p)
        print('TASK_BLOCKED PHASE=INPUT_AUDIT EXIT_CODE=2 NEXT_ACTION=PROVIDE_MISSING_SOURCES_AND_GROUNDTRUTHS')
        return 2
    print('REV2_D_READINESS_PASS=TRUE')
    print('TASK_BLOCKED PHASE=RESEARCH_SCRIPT_NOT_PACKAGED EXIT_CODE=0 NEXT_ACTION=PREPARE_34_REV2_STATS_FROM_VERIFIED_SOURCES')
    return 0

if __name__=='__main__':
    sys.exit(audit())
