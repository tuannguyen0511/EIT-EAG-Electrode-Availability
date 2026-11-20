#!/usr/bin/env python3
"""REV1-C2 post-processing-only repair for pandas thread-setting dtype bug.

Standalone, CPU-only. Does NOT import any EIT_EAG project scripts.
Does NOT rerun Classical, read GroundTruths, or change frozen runs.
Writes only missing final artifacts in EAG_REV_C2_parity and the intended
RUN_REGISTRY entry after strict verification of the original worker outputs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = 'EAG_REV_C2_parity'
RUN = ROOT / '04_runs' / RUN_NAME
ORIGINAL_REL = '03_scripts/28b_rev_classical_parity.py'
ORIGINAL_SHA = '8e1f7785c47dd14db674bc2c8dea8099b867bd6c9bb54585c770bc4cf45a1bbd'
SOURCE_SHA = {
    '03_scripts/28_rev_classical_masks.py': '0d2585c5d19d6a3aaa683c16251cc6fac43163b993283f20cf640f4c32e3bad2',
    '03_scripts/17_g4p_sealed_test.py': '28df2daa2d3116d824851f321cca3b65ea316c2c161ea16e5f29a38ebf35ddaa',
}
KTC_REL = '01_data_real/REAL03_KTC2023'
SETTINGS = ('1', '6', 'default')
PHANTOMS = ('L1_P1', 'L1_P2', 'L1_P3', 'ALL')
COMPARATORS = ('frozen_G4P', 'computed_original')
METHODS = ('classical', 'S-CA')
DESCRIPTORS = ('max_gap', 'OED_A', 'OED_D', 'N_inj')
MANIFEST_REL = KTC_REL + '/SHA256_MANIFEST.txt'


def hard(condition, message):
    if not bool(condition):
        raise RuntimeError('HARD_STOP: ' + str(message))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def json_read(path):
    hard(path.is_file(), 'Missing file: ' + str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def valid_rel(relative):
    p = (ROOT / relative).resolve()
    hard(p.is_relative_to(ROOT.resolve()), 'Path escaped EIT_EAG root: ' + str(relative))
    return p


def checked_inputs(all_hashes):
    hard(isinstance(all_hashes, dict) and len(all_hashes) >= 80,
         'Unexpected C2 input SHA manifest size')
    hard(all_hashes.get(ORIGINAL_REL) is None,
         'Original C2 script unexpectedly stored as input SHA')
    for name, expected in SOURCE_SHA.items():
        hard(all_hashes.get(name) == expected, 'Frozen source in lock differs: ' + name)
    count=0
    for name, expected in all_hashes.items():
        hard(re.fullmatch(r'[a-f0-9]{64}', str(expected)) is not None,
             'Malformed SHA256 in inputs lock: ' + str(name))
        if name.startswith('sealed/'):
            rel = KTC_REL + '/' + name[len('sealed/'):]
        else:
            rel = name
        target=valid_rel(rel)
        hard(target.is_file(), 'Input missing since C2 worker execution: ' + rel)
        hard(digest(target) == expected, 'Input changed since C2 worker execution: ' + rel)
        count+=1
    print(f'REV_C2_FINALIZE_INPUT_SHA256_PASS count={count}',flush=True)


def read_worker(setting):
    folder = RUN / ('threads_' + setting)
    done = json_read(folder/'thread_complete.json')
    hard(done.get('setting')==setting and done.get('status')=='COMPLETE',
         'Worker not complete: '+setting)
    outputs = done.get('output_sha256',{})
    required = {'per_mask_comparison.csv','comparison_summary.csv','M001_solution_norm.csv',
                'predictions_L1.npz','thread_runtime.json'}
    hard(set(outputs)==required, 'Unexpected worker output manifest: '+setting)
    for name, sha in outputs.items():
        hard(re.fullmatch(r'[a-f0-9]{64}',str(sha)) is not None and
             digest(folder/name)==sha, 'Worker artifact SHA256 FAIL: '+setting+'/'+name)
    runtime=json_read(folder/'thread_runtime.json')
    hard(runtime.get('setting')==setting, 'Worker runtime thread-setting mismatch '+setting)
    env=runtime.get('environment',{})
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        expected = None if setting=='default' else setting
        hard(env.get(name)==expected, f'Runtime env differs from requested {setting}: {name}')
    # Key repair: force string dtype, even if one CSV contains only '1' or '6'.
    summary=pd.read_csv(folder/'comparison_summary.csv',
                        dtype={'thread_setting':str,'phantom':str,'comparator':str})
    detail=pd.read_csv(folder/'per_mask_comparison.csv',
                       dtype={'thread_setting':str,'phantom':str,'mask_id':str})
    norm=pd.read_csv(folder/'M001_solution_norm.csv')
    hard(len(summary)==8 and len(detail)==504 and len(norm)==3,
         'Worker report row count mismatch '+setting)
    hard(set(summary.thread_setting)=={setting} and set(detail.thread_setting)=={setting},
         'Worker thread_setting mismatches after dtype normalization '+setting)
    hard(not summary.duplicated(['phantom','comparator']).any() and
         {(p,c) for p in PHANTOMS for c in COMPARATORS} ==
         set(map(tuple,summary[['phantom','comparator']].itertuples(index=False,name=None))),
         'Worker summary phantom/comparator schema incomplete '+setting)
    hard(set(detail.phantom)==set(PHANTOMS[:3]) and
         all(len(detail[detail.phantom.eq(p)])==168 for p in PHANTOMS[:3]) and
         not detail.duplicated(['phantom','mask_id']).any() and
         detail.mask_id.nunique()==168,
         'Worker detail lacks 3 x 168 unique masks '+setting)
    for comp,pixels,scores in [
        ('frozen_G4P','pixels_vs_frozen','abs_score_diff_vs_frozen'),
        ('computed_original','pixels_vs_computed_original','abs_score_diff_vs_computed_original'),
    ]:
        hard(np.isfinite(detail[pixels].to_numpy(float)).all() and
             (detail[pixels] >= 0).all() and (detail[pixels] <= 65536).all(),
             'Invalid pixel count '+setting+'/'+comp)
        hard(np.isfinite(detail[scores].to_numpy(float)).all() and
             (detail[scores] >= 0).all(),
             'Invalid score difference '+setting+'/'+comp)
        for p in PHANTOMS:
            d = detail if p=='ALL' else detail[detail.phantom.eq(p)]
            rows=summary[(summary.phantom==p)&(summary.comparator==comp)]
            hard(len(rows)==1, 'Missing unique summary '+setting+'/'+p+'/'+comp)
            r=rows.iloc[0]
            hard(int(r['n_masks'])==168 and int(r['n_phantom_masks'])==len(d) and
                 int(r['differing_masks'])==int((d[pixels]>0).sum()) and
                 int(r['differing_pixels'])==int(d[pixels].sum()) and
                 abs(float(r['mean_abs_score_diff'])-float(d[scores].mean()))<1e-12 and
                 abs(float(r['max_abs_score_diff'])-float(d[scores].max()))<1e-12 and
                 bool(r['exact_pixel_match'])==bool((d[pixels]==0).all()),
                 'Worker summary/detail aggregate mismatch '+setting+'/'+p+'/'+comp)
    hard(set(norm.phantom.astype(int))=={1,2,3} and
         set(norm.mask_id)=={'M001'} and
         np.isfinite(norm[['raw_solution_l2_norm','linear_system_rel_residual']].to_numpy(float)).all(),
         'Invalid M001 solution norm '+setting)
    norm.insert(0,'thread_setting',setting)
    print('REV_C2_FINALIZE_WORKER_SHA256_AND_SCHEMA_PASS='+setting,flush=True)
    return summary, norm


def validate_mechanism(frame):
    required={'dataset','scenario','method','descriptor','n_masks','base_R2',
              'delta_R2','LOMO_R2_gain','LOFO_R2_gain','permutation_p',
              'permutations','p_Holm'}
    hard(required.issubset(frame.columns) and len(frame)==8 and
         not frame.duplicated(['method','descriptor']).any() and
         set(map(tuple,frame[['method','descriptor']].itertuples(index=False,name=None))) ==
         {(m,d) for m in METHODS for d in DESCRIPTORS} and
         set(frame.dataset)=={'measured'} and set(frame.scenario)=={'without_M121'} and
         set(frame.n_masks.astype(int))=={167} and
         set(frame.permutations.astype(int))=={10000},
         'Existing mechanism_measured_167.csv schema invalid')
    columns=['base_R2','delta_R2','LOMO_R2_gain','LOFO_R2_gain',
             'permutation_p','p_Holm']
    hard(np.isfinite(frame[columns].to_numpy(float)).all() and
         (frame.permutation_p.between(1/10001-1e-12,1)).all() and
         (frame.p_Holm >= frame.permutation_p-1e-12).all(),
         'Existing 167-mask mechanism has invalid results')


def registry_plan(script_hash, manifest_sha):
    candidates=(ROOT/'RUN_REGISTRY.md',ROOT/'06_prereg/RUN_REGISTRY.md',
                ROOT/'records/RUN_REGISTRY.md')
    existing=[path for path in candidates if path.is_file()]
    hard(len(existing)==1,'Cannot identify exactly one RUN_REGISTRY.md')
    path=existing[0]
    body=path.read_text('utf-8')
    header='| RUN_NAME | stage | script (path@SHA) | data (split SHA) | seed | output dir | status | date |'
    hard(header in body,'RUN_REGISTRY header differs from REV1-C2 contract')
    previous=[line for line in body.splitlines()
              if line.startswith('| '+RUN_NAME+' |')]
    if previous:
        hard(len(previous)==1 and f'{ORIGINAL_REL}@{script_hash}' in previous[0],
             'Existing C2 registry row conflicts with original script SHA')
    return path, body, bool(previous), manifest_sha


def commit_new_json(path, value):
    data=(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')
    if path.exists():
        hard(path.read_bytes()==data,'Existing committed JSON differs: '+str(path))
        return
    pending=path.with_name(path.name+'.pending')
    hard(not pending.exists(),'Pending artifact exists: '+str(pending))
    try:
        with pending.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        hard(not path.exists(),'Artifact appeared during commit: '+str(path))
        os.replace(pending,path)
    finally:
        pending.unlink(missing_ok=True)


def start_audit(verify_input_hashes):
    hard(ROOT.joinpath('03_scripts').is_dir() and RUN.is_dir(),
         'Run from installed EIT_EAG project: C2 output missing')
    hard(Path(__file__).resolve()==(ROOT/'03_scripts/28c_rev_c2_finalize_fix.py').resolve(),
         'Finalizer must be installed at 03_scripts/28c_rev_c2_finalize_fix.py')
    hard(digest(ROOT/ORIGINAL_REL)==ORIGINAL_SHA,
         'Original 28b script was modified; preserving original run lock requires exact SHA')
    for name,sha in SOURCE_SHA.items():
        hard(digest(ROOT/name)==sha,'Original frozen source changed: '+name)
    record=json_read(RUN/'inputs_lock.json')
    hard(record.get('run_name')==RUN_NAME and
         record.get('script_sha256')==ORIGINAL_SHA and
         record.get('thread_settings')==list(SETTINGS) and
         int(record.get('permutations',0))==10000,
         'Original C2 input lock incompatible with finalizer')
    hard(not (RUN/'provenance.json').exists(),
         'C2 already has provenance.json; no modifications permitted')
    if verify_input_hashes:
        checked_inputs(record['input_sha256'])
    return record


def finish(mode='audit', verify_input_hashes=True):
    record=start_audit(verify_input_hashes)
    summary_frames=[]
    norm_frames=[]
    for setting in SETTINGS:
        summary,norm=read_worker(setting)
        summary_frames.append(summary)
        norm_frames.append(norm)
    summary=pd.concat(summary_frames,ignore_index=True)
    norms=pd.concat(norm_frames,ignore_index=True)
    hard(len(summary)==24 and len(norms)==9,
         'Expected 3 thread settings with 8 summary and 3 norm rows each')
    # Original C2 wrote these three top-level files BEFORE the pandas dtype bug.
    saved_summary=RUN/'parity_thread_summary.csv'
    saved_norms=RUN/'M001_norms_by_thread.csv'
    saved_mechanism=RUN/'mechanism_measured_167.csv'
    hard(saved_summary.is_file() and saved_norms.is_file() and saved_mechanism.is_file(),
         'Original worker aggregation was not committed; this fix only finalizes completed C2')
    expected_summary_bytes=summary.to_csv(index=False,float_format='%.16g').encode('utf-8')
    expected_norms_bytes=norms.to_csv(index=False,float_format='%.16g').encode('utf-8')
    hard(saved_summary.read_bytes()==expected_summary_bytes,
         'Preexisting parity_thread_summary.csv differs from worker evidence')
    hard(saved_norms.read_bytes()==expected_norms_bytes,
         'Preexisting M001_norms_by_thread.csv differs from worker evidence')
    mechanism=pd.read_csv(saved_mechanism)
    validate_mechanism(mechanism)
    print('REV_C2_FINALIZE_EXISTING_THREE_CSV_PASS',flush=True)

    exact=[]
    for setting in SETTINGS:
        rows=summary[(summary.thread_setting==setting)&
                     (summary.phantom=='ALL')&
                     (summary.comparator=='frozen_G4P')]
        hard(len(rows)==1,'Missing frozen_G4P ALL row for setting '+setting)
        if bool(rows.iloc[0].exact_pixel_match):
            exact.append(setting)
    report={'status':'COMPLETE','thread_settings':list(SETTINGS),
            'frozen_exact_match_thread_settings':exact,
            'hypothesis_resolved':bool(exact),
            'note':'An exact-match thread setting is an association, not proof of BLAS causality.',
            'one_mask_solution':'M001','n_phantoms':3,'n_masks':168,
            'mechanism_167':mechanism.to_dict('records')}
    reg_path,reg_body,reg_exists,manifest_sha=registry_plan(
        ORIGINAL_SHA,record['input_sha256'][MANIFEST_REL])
    print('REV_C2_FINALIZE_AUDIT_PASS verified_workers=3 '
          f'exact_frozen={",".join(exact) if exact else "NONE"} '
          f'registry_existing={reg_exists}',flush=True)
    if mode=='audit':
        print('REV_C2_FINALIZE_NO_WRITES_PASS',flush=True)
        return
    hard(mode=='finalize','Unknown finalizer mode')
    commit_new_json(RUN/'summary.json',report)
    if not reg_exists:
        row=(f'| {RUN_NAME} | REV1-C2 parity audit | '
             f'{ORIGINAL_REL}@{ORIGINAL_SHA} | '
             f'SEALED_SHA256_MANIFEST@{manifest_sha} | 42 | '
             f'04_runs/{RUN_NAME}/ | PASS | {datetime.now(timezone.utc).date()} |')
        with reg_path.open('a',encoding='utf-8',newline='\n') as output:
            if not reg_body.endswith('\n'):
                output.write('\n')
            output.write(row+'\n')
    output_shas={str(p.relative_to(RUN)).replace('\\','/'):digest(p)
                 for p in RUN.rglob('*') if p.is_file() and p.name!='provenance.json'}
    prov={**record,'status':'COMPLETE','end_utc':utc(),
          'output_sha256':output_shas,'registry_path':str(reg_path.relative_to(ROOT)),
          'finalization_recovery':'pandas-thread-setting-dtype-fix',
          'finalizer_script':'03_scripts/28c_rev_c2_finalize_fix.py',
          'finalizer_sha256':digest(Path(__file__))}
    commit_new_json(RUN/'provenance.json',prov)
    print(f'=== REV1 SUMMARY {RUN_NAME} ===',flush=True)
    for setting in SETTINGS:
        for comparison in COMPARATORS:
            r=summary[(summary.thread_setting==setting)&
                      (summary.phantom=='ALL')&
                      (summary.comparator==comparison)].iloc[0]
            print(f'THREADS={setting} COMPARE={comparison} '
                  f'DIFF_MASK_CASES={int(r.differing_masks)}/504 '
                  f'DIFF_PIXELS={int(r.differing_pixels)} '
                  f'MEAN_ABS_SCORE_DIFF={r.mean_abs_score_diff:.6g} '
                  f'MAX_ABS_SCORE_DIFF={r.max_abs_score_diff:.6g}',flush=True)
    print('FROZEN_EXACT_MATCH_THREADS='+(','.join(exact) if exact else 'NONE'),flush=True)
    for r in mechanism.itertuples(index=False):
        print(f'MECHANISM167_{r.method}_{r.descriptor} '
              f'DELTA_R2={r.delta_R2:.4f} P={r.permutation_p:.4f} '
              f'HOLM={r.p_Holm:.4f} LOFO_GAIN={r.LOFO_R2_gain:.4f}',flush=True)
    print('REV_C2_RUN_PASS provenance=COMPLETE existing_runs=READ_ONLY',flush=True)


def selftest():
    from io import StringIO
    samples=[]
    for setting in SETTINGS:
        raw='thread_setting,phantom,comparator,exact_pixel_match\n'+f'{setting},ALL,frozen_G4P,True\n'
        frame=pd.read_csv(StringIO(raw))
        if setting!='default':
            assert not frame.thread_setting.eq(setting).any()  # Original error.
        fixed=pd.read_csv(StringIO(raw),dtype={'thread_setting':str})
        assert len(fixed[fixed.thread_setting.eq(setting)])==1
        samples.append(fixed)
    concat=pd.concat(samples,ignore_index=True)
    assert set(concat.thread_setting)==set(SETTINGS)
    assert set(concat.exact_pixel_match)=={True}
    print('REV_C2_FINALIZE_SELF_TEST_PASS dtype_fix=YES no_sealed_access=YES',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test',action='store_true')
    mode.add_argument('--audit',action='store_true')
    mode.add_argument('--finalize',action='store_true')
    ap.add_argument('--skip-input-rehash',action='store_true',
                    help='Only skip full input rehash; worker SHA and source locks always checked')
    args=ap.parse_args()
    if args.self_test:
        selftest()
    else:
        finish('audit' if args.audit else 'finalize',not args.skip_input_rehash)


if __name__=='__main__':
    main()
