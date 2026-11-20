#!/usr/bin/env python3
"""EIT_EAG REV2-B immutable post-run audit; REV2-C locked training source capture.

No importing project scripts, CUDA execution, or mutation to B run/frozen data.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, tempfile, zipfile
from collections import Counter
from pathlib import Path

PROJECT_ID = 'EIT_EAG'
B_RUN = '04_runs/EAG_REV2_B_gainnorm'
B_SOURCE = '03_scripts/32_rev2_gain_norm.py'
B_SOURCE_SHA = '82c04a92a294b576da8f48093804025c978d01e452896f49d927cc869ac54c6a'
B_AUDIT_OUT = '04_runs/EAG_REV2_B_HF1_audit'
C_SNAPSHOT_OUT = '04_runs/EAG_REV2_C_source_snapshot'
C_SOURCES = (
    '03_scripts/29_rev_train.py',
    '03_scripts/30_rev_evaluate.py',
    '03_scripts/16b_s_evaluate.py',
    '03_scripts/17_g4p_sealed_test.py',
)
OUTPUT_SHA_FILES = {
    'development_model_variant_means.csv',
    'per_phantom_model_mask_variant.csv',
    'model_variant_per_seed.csv',
    'per_phantom_3seed_means.csv',
    'model_variant_means.csv',
    'paired_bootstrap_95.csv',
    'gain_estimators_by_phantom.csv',
    'n1_dev_only_params.json',
    'provenance.json',
}
VARIANTS = ('REF', 'N0', 'N1', 'N2')
MODELS = tuple(f'{arm}_s{seed}' for arm in ('S-CA', 'S-B') for seed in (42,43,44))
ANALYSIS_TYPE = 'post hoc (REV2), no model selection on sealed data'


def hard(ok, msg):
    if not ok:
        raise RuntimeError('HARD_STOP: ' + str(msg))


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def clean_path(root, rel):
    path=Path(rel)
    hard(not path.is_absolute() and path.parts and '..' not in path.parts,
         'Unsafe relative path '+str(rel))
    absolute=(root/path).resolve()
    hard(absolute.is_relative_to(root.resolve()),'Input escapes root: '+str(rel))
    hard(absolute.is_file(),'Input file missing: '+str(rel))
    return absolute


def data_sha(rows):
    return sha_bytes(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def unit_ids():
    return [(scope,key,model)
            for model in MODELS
            for scope,key in (
                [('dev',f'DEV_P{i}') for i in range(1,5)]
                +[(scope,f'L{level}_P{i}')
                  for level in range(1,8) for i in range(1,4)
                  for scope in ('level','mask')])]


def audit_unit(path, scope, key, model, scriptsha, inputidentity):
    record=json.loads(path.read_text('utf8'))
    hard(record.get('scope')==scope and record.get('key')==key and
         record.get('model')==model, 'Checkpoint identity mismatch: '+path.name)
    hard(record.get('source_sha256')==scriptsha and
         record.get('input_identity_sha256')==inputidentity,
         'Checkpoint source/input mismatch: '+path.name)
    rows=record['rows']
    hard(record.get('rows_sha256')==data_sha(rows),
         'Checkpoint scores SHA mismatch: '+path.name)
    n_expected=4*168 if scope=='mask' else 4
    hard(len(rows)==n_expected,'Checkpoint rows incomplete: '+path.name)
    hard({r['variant'] for r in rows}==set(VARIANTS),
         'Checkpoint variants incomplete: '+path.name)
    hard(all(r['scope']==scope and r['key']==key and r['model']==model for r in rows),
         'Checkpoint row identity mismatch: '+path.name)
    counter=Counter((r['variant'],r['mask_id']) for r in rows)
    hard(len(counter)==n_expected and all(count==1 for count in counter.values()),
         'Checkpoint duplicate variant/mask row: '+path.name)
    if scope=='mask':
        ids={m for _,m in counter}
        hard(len(ids)==168,'Mask battery incomplete: '+path.name)
        for v in VARIANTS:
            hard({m for variant,m in counter if variant==v}==ids,
                 'Variant mask battery mismatch: '+path.name)
    else:
        hard(len({m for _,m in counter})==1,'Dev/level mask duplicated: '+path.name)
    return len(rows)


def csv_rows(path, headers):
    with path.open('r',encoding='utf8',newline='') as f:
        reader=csv.DictReader(f)
        hard(headers.issubset(reader.fieldnames or []),'CSV schema mismatch: '+path.name)
        return sum(1 for _ in reader)


def context(root):
    hard(root.name=='EIT_EAG' and (root/'RUN_REGISTRY.md').is_file() and
         (root/'04_runs/EAG_REV2_A_gain/DONE.json').is_file() and
         (root/'03_scripts/17_g4p_sealed_test.py').is_file(),
         'PROJECT_CONTEXT_MISMATCH: expected EIT_EAG/REV2-B/REV2-C')
    src=clean_path(root,B_SOURCE)
    hard(digest(src)==B_SOURCE_SHA,'REV2-B frozen script differs from completed run')
    return src


def verify_b(root):
    context(root)
    run=root/B_RUN
    hard(run.is_dir(),'REV2-B run folder missing')
    done=json.loads(clean_path(root,B_RUN+'/DONE.json').read_text('utf8'))
    hard(done.get('status')=='COMPLETE' and done.get('completed_units')==276,
         'REV2-B DONE incomplete')
    output=done.get('output_sha256',{})
    hard(isinstance(output,dict) and set(output)==OUTPUT_SHA_FILES,
         'REV2-B expected nine hashed output files')
    for name,expected in sorted(output.items()):
        hard(digest(clean_path(root,B_RUN+'/'+name))==expected,
             'REV2-B output SHA mismatch: '+name)
    print('REV2_B_HF1_OUTPUT_SHA_PASS count=9',flush=True)
    proven=json.loads((run/'provenance.json').read_text('utf8'))
    hard(proven.get('status')=='COMPLETE' and proven.get('run_name')=='EAG_REV2_B_gainnorm' and
         proven.get('script_sha256')==B_SOURCE_SHA and proven.get('frozen_runs_read_only') is True and
         proven.get('analysis_type')==ANALYSIS_TYPE and proven.get('completed_units')==276 and
         proven.get('models')==6 and proven.get('n_masks')==168 and
         proven.get('n_sealed')==21 and proven.get('n_dev')==4,
         'REV2-B provenance inconsistent')
    insha=proven.get('input_sha256',{})
    hard(isinstance(insha,dict) and len(insha)==109,
         'REV2-B input provenance expected 109 files')
    for rel,expected in sorted(insha.items()):
        hard(digest(clean_path(root,rel))==expected,
             'REV2-B frozen input SHA mismatch: '+rel)
    print('REV2_B_HF1_INPUT_SHA_PASS count=109',flush=True)
    inputidentity=sha_bytes(json.dumps(insha,sort_keys=True).encode())
    expected={f'{scope}__{key}__{model}.json':(scope,key,model)
              for scope,key,model in unit_ids()}
    hard(len(expected)==276,'Internal checkpoint expected count mismatch')
    cdir=run/'checkpoints'
    hard(cdir.is_dir(),'REV2-B checkpoints directory missing')
    actual={p.name for p in cdir.iterdir() if p.is_file()}
    hard(actual==set(expected),'REV2-B checkpoint inventory mismatch: '+
         f'missing={len(set(expected)-actual)} unexpected={len(actual-set(expected))}')
    total=0
    for idx,(name,(scope,key,model)) in enumerate(sorted(expected.items()),1):
        total+=audit_unit(cdir/name,scope,key,model,B_SOURCE_SHA,inputidentity)
        if idx%46==0:print(f'REV2_B_HF1_CHECKPOINT_AUDIT={idx}/276',flush=True)
    hard(total==85272,'REV2-B checkpoint total score rows incorrect')
    hard(csv_rows(run/'per_phantom_model_mask_variant.csv',
                  {'scope','key','model','arm','seed','mask_id','variant','official_ktc_score'})==total,
         'Combined CSV row count mismatches checkpoints')
    expected_csv={
        'development_model_variant_means.csv':24,
        'model_variant_per_seed.csv':48,
        'per_phantom_3seed_means.csv':336,
        'model_variant_means.csv':16,
        'paired_bootstrap_95.csv':20,
        'gain_estimators_by_phantom.csv':25,
    }
    for name,expected_len in expected_csv.items():
        hard(csv_rows(run/name,set())==expected_len,
             f'Unexpected rows in {name}')
    hard(set(json.loads((run/'n1_dev_only_params.json').read_text('utf8'))) == {'S-B','S-CA'},
         'N1 R1 dev-only parameters malformed')
    registry=(root/'RUN_REGISTRY.md').read_text('utf8')
    rows=[line for line in registry.splitlines() if line.startswith('| EAG_REV2_B_gainnorm |')]
    hard(len(rows)==1 and ' | PASS | ' in rows[0] and B_SOURCE_SHA in rows[0],
         'REV2-B registry PASS row missing/duplicate')
    return {'project_id':'EIT_EAG','task_id':'REV2-B','status':'VERIFIED_COMPLETE',
            'original_process_exit_code':120,
            'explanation':'Final interpreter stdout flush after completed outputs raised ValueError; no inference rerun',
            'script_sha256':B_SOURCE_SHA,'models':6,'variants':4,
            'input_sha256_verified':len(insha),'output_sha256_verified':len(output),
            'checkpoint_units_verified':276,'score_rows_verified':total,
            'run_registry_row_verified':True,'provenance_status':'COMPLETE',
            'done_status':'COMPLETE','source_files_modified':False}


def write_if_same_or_new(path,raw):
    hard(path.parent.is_dir(),'Output parent directory missing: '+str(path.parent))
    if path.exists():
        hard(path.is_file() and path.read_bytes()==raw,
             'Conflicting immutable artifact: '+str(path))
        return 'REUSED_IDENTICAL'
    with path.open('xb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    return 'CREATED'


def commit_b_audit(root,record):
    dest=root/B_AUDIT_OUT
    dest.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(record,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode('utf8')
    status=write_if_same_or_new(dest/'audit_hf1.json',raw)
    print(f'REV2_B_HF1_AUDIT_RECORD={status} path={dest/"audit_hf1.json"}',flush=True)


def source_capture(root):
    # Copy source code for the Executor to create 33_rev2_gain_train.py by exact comparison.
    # No training, no AST edits based on unverified source.
    import io
    files={}
    for rel in C_SOURCES:
        path=clean_path(root,rel)
        raw=path.read_bytes()
        compile(raw,str(path),'exec')
        files[rel]=raw
    manifest={'project_id':'EIT_EAG','task_id':'REV2-C',
              'purpose':'source capture; no training or inference performed',
              'source_sha256':{rel:sha_bytes(data) for rel,data in sorted(files.items())},
              'source_sizes':{rel:len(data) for rel,data in sorted(files.items())},
              'frozen_source_files_modified':False}
    raw_manifest=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode('utf8')
    zipbuf=io.BytesIO()
    with zipfile.ZipFile(zipbuf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,data in [*sorted(files.items()),('SOURCE_MANIFEST.json',raw_manifest)]:
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            z.writestr(info,data)
    raw=zipbuf.getvalue()
    dest=root/C_SNAPSHOT_OUT
    dest.mkdir(parents=True,exist_ok=True)
    target=dest/'REV2_C_SOURCES_FOR_EXECUTOR.zip'
    status=write_if_same_or_new(target,raw)
    hard(digest(target)==sha_bytes(raw),'Source capture ZIP integrity failure')
    with zipfile.ZipFile(target,'r') as z:
        hard(z.testzip() is None and len(z.namelist())==len(files)+1,
             'Source capture ZIP member/CRC failure')
        for name,data in files.items():
            hard(z.read(name)==data,'Captured source mismatch '+name)
    print(f'REV2_C_SOURCE_CAPTURE_PASS status={status} files={len(files)}',flush=True)
    print('REV2_C_SOURCE_BUNDLE_SHA256='+digest(target),flush=True)
    print('REV2_C_SOURCE_BUNDLE='+str(target),flush=True)
    return target


def self_test():
    hard(len(unit_ids())==276,'Unit inventory self-test fail')
    rows=[{'scope':'dev','key':'DEV_P1','model':'S-CA_s42',
           'variant':v,'mask_id':'full'} for v in VARIANTS]
    raw=json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    expected=sha_bytes(raw)
    rec={'scope':'dev','key':'DEV_P1','model':'S-CA_s42','rows':rows,
         'rows_sha256':expected,'source_sha256':'a'*64,'input_identity_sha256':'b'*64}
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'toy.json'
        path.write_text(json.dumps(rec),'utf8')
        hard(audit_unit(path,'dev','DEV_P1','S-CA_s42','a'*64,'b'*64)==4,
             'Valid checkpoint rejected')
        rec['rows'][0]['variant']='N2'
        path.write_text(json.dumps(rec),'utf8')
        try:audit_unit(path,'dev','DEV_P1','S-CA_s42','a'*64,'b'*64)
        except RuntimeError:pass
        else:raise RuntimeError('Corrupted checksum must fail')
    print('REV2_B_HF1_SYNTHETIC_SELF_TEST_PASS no_project_writes=YES',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:return self_test()
    root=Path.cwd().resolve()
    print('PROJECT_ID=EIT_EAG TASK_ID=REV2-B_HF1+REV2-C_SOURCE_CAPTURE',flush=True)
    print('REV2_B_HF1_PHASE=AUDIT',flush=True)
    record=verify_b(root)
    commit_b_audit(root,record)
    print('REV2_B_HF1_AUDIT_PASS checkpoint_units=276/276 '
          'input_hashes=109 output_hashes=9 score_rows=85272',flush=True)
    print('REV2_B_FINAL_STATUS=ARTIFACTS_VERIFIED original_exit_code=120 '
          'gpu_inference_reused=YES',flush=True)
    print('REV2_C_PHASE=SOURCE_CAPTURE',flush=True)
    try:
        target=source_capture(root)
    except RuntimeError as e:
        print('REV2_C_SOURCE_CAPTURE_BLOCKED '+str(e),flush=True)
        print('TASK_BLOCKED PHASE=REV2-C-SOURCE-CAPTURE EXIT_CODE=2 '
              'NEXT_ACTION=PROVIDE_29_REV_TRAIN_AND_REFERENCE_SOURCES',flush=True)
        raise SystemExit(2)
    print('TASK_PASS EXIT_CODE=0 B_VERIFIED_UNITS=276/276 '
          'C_SOURCE_FILES=4 C_TRAINING_NOT_STARTED=YES '
          f'REPORT_PATH={target} '
          'NEXT_ACTION=UPLOAD_REV2_C_SOURCES_FOR_EXECUTOR_ZIP',flush=True)


if __name__=='__main__':
    try:main()
    except RuntimeError as e:
        print('TASK_FAIL PHASE=B_AUDIT_OR_C_SOURCE_CAPTURE EXIT_CODE=1 ERROR='+str(e),flush=True)
        raise SystemExit(1)
