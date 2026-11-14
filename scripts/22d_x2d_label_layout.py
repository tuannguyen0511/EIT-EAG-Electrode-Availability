#!/usr/bin/env python3
"""X2D supplemental simulation-only MATLAB-v7.3/HDF5 label-layout audit.

Confirms whether MATLAB renderGT(x-right,y-up) masks were transposed by
h5py when consumed by frozen X2 train_arrays() and partition600().
Never accesses REAL labels/voltages, EvaluationData, checkpoints, or training.
Never modifies an existing artifact. No automatic Stage 4 correction.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, io, json, os, tempfile
from pathlib import Path
import numpy as np
import h5py

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / '04_runs/EAG_X2D_LAYOUT_AUDIT'
REPORT = ROOT / '05_reports/X2D_LABEL_LAYOUT_AUDIT.md'
FRAME_SHA = '2a6202ae6fb730c7453235a7b7dcd9603ff70e601fbd5d6bcc60574f53cacc3b'
X2D_PROVENANCE_SHA = 'fed0d33a69a8817b3b5d344e977f8e98685a89b4fcf16fcbe926c928353d4505'
X2D_REPORT_SHA = 'e1ac4655861cd7fdca11bddeed4a5ce6463acd21f56bcf7492d66e026682a8ca'
COMMON_SHA = 'a414841d8dd52b3706500652503784d7b3bdfd16a0933782e3b3d3c28f13b8ef'
TRAIN_SHA = 'ef2669b2dae942c5267cb97f85a427d7d60664b9aac0bbc47e695bcd82391729'
R4_SHA = '0f63645287f5ca50a9c4327f9d0e072769ad7150dba8ec5f63ee7e2c0f055edb'


def hard(value, reason):
    if not bool(value):
        raise RuntimeError('X2DL_HARD_STOP: ' + reason)


def checked_path(relative):
    p = (ROOT / relative).resolve() if not Path(relative).is_absolute() else Path(relative).resolve()
    hard(p.is_relative_to(ROOT.resolve()), 'Outside project: ' + str(p))
    hard(not any('evaluationdata' in segment.lower() for segment in p.parts), 'Forbidden path')
    hard('01_data_real' not in p.parts, 'Real-data access prohibited in X2DL')
    return p


def sha(path):
    p = checked_path(path)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def atomic(path, data):
    path = checked_path(path)
    hard(path.parent.is_dir() and not path.exists(), 'Output occupied or parent absent: ' + str(path))
    fd, pending = tempfile.mkstemp(prefix=path.name+'.', suffix='.pending', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        hard(not path.exists(), 'Concurrent writer: ' + str(path))
        os.replace(pending, path)
    finally:
        Path(pending).unlink(missing_ok=True)


def d8_t6(x):
    return np.rot90(np.flip(x, axis=-1), k=1, axes=(-2, -1))


def dice(a, b, disk):
    pa = (a != 0) & disk
    pb = (b != 0) & disk
    den = np.count_nonzero(pa) + np.count_nonzero(pb)
    return (2 * np.count_nonzero(pa & pb) / den) if den else 1.0


def disk_mask(n):
    yy, xx = np.mgrid[:n, :n]
    return (xx+.5-n/2)**2 + (yy+.5-n/2)**2 <= (n/2)**2


def prerequisites():
    sources = {
        '03_scripts/21_x2_common.py': COMMON_SHA,
        '03_scripts/21_x2_train.py': TRAIN_SHA,
        '04_runs/EAG_X2D/frame_stage.json': FRAME_SHA,
        '04_runs/EAG_X2D/provenance.json': X2D_PROVENANCE_SHA,
        '05_reports/X2D_DIAGNOSTIC.md': X2D_REPORT_SHA,
    }
    for key, digest in sources.items():
        hard(sha(key) == digest, 'Frozen SHA mismatch: ' + key)
    stage = json.loads(checked_path('04_runs/EAG_X2D/frame_stage.json').read_text('utf-8'))
    hard(stage.get('verdict') == 'FRAME_OK' and stage.get('best_transform') == 1,
         'Original FRAME_OK/T1 stage changed')
    x2d = json.loads(checked_path('04_runs/EAG_X2D/provenance.json').read_text('utf-8'))
    hard(x2d.get('stage4') == 'SKIPPED_NO_LABEL_FREE_BUG' and
         x2d.get('training_performed') is False, 'Original X2D status differs')
    train_src = checked_path('03_scripts/21_x2_train.py').read_text('utf-8')
    common_src = checked_path('03_scripts/21_x2_common.py').read_text('utf-8')
    hard('train_u,train_gt=train_arrays()' in train_src and
         'train_arrays=common.train_arrays' in train_src and
         "GT[c*1000:(c+1)*1000]=np.asarray(f['gt256'])" in common_src,
         'Training label-loader source signature changed')
    hard("gt=np.asarray(f['gt256'][:600],np.uint8)" in common_src,
         'Simulation test label-loader source signature changed')
    hard(RUN.is_dir(), 'MATLAB export directory missing')
    hard(not (RUN/'layout_results.csv').exists() and
         not (RUN/'provenance.json').exists() and not REPORT.exists(),
         'Diagnostic already finalized; never overwrite')
    meta_path = checked_path(RUN/'matlab_export.json')
    meta = json.loads(meta_path.read_text('utf-8'))
    hard(meta.get('status') == 'MATLAB_ROW_MAJOR_EXPORT_COMPLETE' and
         meta.get('n_samples') == 200 and meta.get('first_test_id') == 51001 and
         meta.get('last_test_id') == 51200 and
         meta.get('r4_source_sha256') == R4_SHA and
         meta.get('x2d_frame_stage_sha256') == FRAME_SHA,
         'MATLAB export provenance mismatch')
    mat_src = '03_scripts/22c_x2d_label_layout.m'
    mat_alias = '03_scripts/x2d_22c_label_layout.m'
    hard(sha(mat_src) == sha(mat_alias) == meta['matlab_source_sha256'],
         'MATLAB source/alias byte identity failed')
    manifest = checked_path('02_data_sim/SIM_16EL_V1/manifest.csv')
    with manifest.open(newline='',encoding='utf-8-sig') as f:
        chunks = list(csv.DictReader(f))
    hard(len(chunks) == 52 and chunks[51]['file'] == 'chunk_051.mat',
         'SIM manifest invalid')
    chunk = checked_path('02_data_sim/SIM_16EL_V1/chunk_051.mat')
    hard(sha(chunk) == chunks[51]['sha256'] == meta['source_sim_chunk_sha256'],
         'Simulation chunk SHA mismatch')
    for n in (64,256):
        label_file = RUN/f'matlab_gt{n}_rowmajor.bin'
        hard(label_file.is_file() and label_file.stat().st_size == 200*n*n,
             'MATLAB label binary missing/wrong length')
        hard(sha(label_file) == meta[f'matlab_gt{n}_sha256'],
             'MATLAB binary hash mismatch')
    print('X2DL_PREFLIGHT_PASS frame=T1 n=200 real_labels_accessed=False', flush=True)
    return meta, sources, chunk


def audit(meta, sources, chunk):
    results = []
    summary = {}
    with h5py.File(chunk, 'r') as f:
        hard('id' in f and 'gt64' in f and 'gt256' in f,
             'Test HDF5 dataset missing fields')
        ids = np.asarray(f['id'][:200]).reshape(-1)
        hard(np.array_equal(ids,np.arange(51001,51201)), 'Test IDs wrong in HDF5')
        for n in (64, 256):
            h5 = np.asarray(f[f'gt{n}'][:200], dtype=np.uint8)
            canonical = np.fromfile(checked_path(RUN/f'matlab_gt{n}_rowmajor.bin'),
                                    dtype=np.uint8).reshape((200,n,n))
            hard(h5.shape == canonical.shape == (200,n,n), 'Cross-language label dimensions')
            hard(np.isin(h5,[0,1,2]).all() and np.isin(canonical,[0,1,2]).all(),
                 'Unexpected label class')
            d = disk_mask(n)
            exact_same = 0
            exact_t6 = 0
            identity_dice = []
            t6_dice = []
            for j in range(200):
                same = bool(np.array_equal(h5[j],canonical[j]))
                transposed = bool(np.array_equal(d8_t6(h5[j]),canonical[j]))
                exact_same += same
                exact_t6 += transposed
                raw_dice = dice(h5[j],canonical[j],d)
                fixed_dice = dice(d8_t6(h5[j]),canonical[j],d)
                identity_dice.append(raw_dice)
                t6_dice.append(fixed_dice)
                results.append({'id':int(ids[j]),'resolution':n,
                       'h5_matches_matlab_identity':int(same),
                       'h5_matches_matlab_T6':int(transposed),
                       'object_dice_identity':raw_dice,
                       'object_dice_T6':fixed_dice,
                       'pixel_agreement_identity':float(np.mean(h5[j][d]==canonical[j][d])),
                       'pixel_agreement_T6':float(np.mean(d8_t6(h5[j])[d]==canonical[j][d]))})
            summary[n] = {'sample_count':200,'identity_exact_count':exact_same,
                          'T6_exact_count':exact_t6,
                          'identity_mean_object_dice':float(np.mean(identity_dice)),
                          'T6_mean_object_dice':float(np.mean(t6_dice))}
            print(f'X2DL_RESOLUTION={n} IDENTITY_EXACT={exact_same}/200 '
                  f'T6_EXACT={exact_t6}/200 '
                  f'DICE_IDENTITY={summary[n]["identity_mean_object_dice"]:.9f} '
                  f'DICE_T6={summary[n]["T6_mean_object_dice"]:.9f}',flush=True)
        # Verify the unchanged test loader returns the same HDF5 arrays used above.
        spec=importlib.util.spec_from_file_location('x2dl_common',
                     checked_path('03_scripts/21_x2_common.py'))
        c=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(c)
        ids_loaded,u_loaded,gt_loaded=c.partition600('test')
        hard(ids_loaded.shape == (600,) and gt_loaded.shape == (600,256,256) and
             np.array_equal(gt_loaded[:200],np.asarray(f['gt256'][:200],np.uint8)),
             'Frozen partition600 does not expose raw HDF5 label orientation')
    hard(summary[64]['T6_exact_count']==200 and summary[256]['T6_exact_count']==200,
         'T6 not a byte-exact mapping; investigate without selecting a correction')
    hard(summary[64]['identity_exact_count']<200 and summary[256]['identity_exact_count']<200,
         'HDF5 labels already canonical, unexpected T6 hypothesis')
    verdict = 'SIM_TRAIN_LABEL_HDF5_TRANSPOSE_CONFIRMED'
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer,fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)
    atomic(RUN/'layout_results.csv',buffer.getvalue().encode('utf-8'))
    lines=[
      '# EIT_EAG X2D: Supplemental MATLAB/HDF5 Image-Label Layout Audit',
      '',
      f'**Simulation-only verdict:** `{verdict}`.',
      '',
      'Frozen X2D MATLAB forward-model frame remains `FRAME_OK`, best T1.',
      'This audit checks a separate software data-layout boundary: MATLAB v7.3 `gt64/gt256` stored in HDF5 versus the same arrays read as NumPy tensors.',
      '',
      '| Resolution | Exact identity / 200 | Exact T6 / 200 | Mean object Dice identity | Mean object Dice after T6 |',
      '|---|---:|---:|---:|---:|',
    ]
    for n in (64,256):
        s=summary[n]
        lines.append(f'| {n}×{n} | {s["identity_exact_count"]} | {s["T6_exact_count"]} | {s["identity_mean_object_dice"]:.9f} | {s["T6_mean_object_dice"]:.9f} |')
    lines += [
      '',
      'Here T6 = `rot90(fliplr(A),1) = A.T` for each 2-D image.',
      'The frozen `21_x2_common.train_arrays()` copies HDF5 `gt256` into training tensors without transpose, and `21_x2_train.py` uses this loader. The frozen simulation evaluation uses the same HDF5 orientation. MATLAB `renderGT` and EIDORS `calc_slices` refer to the canonical MATLAB frame.',
      'Consequently, the simulation KTC scores and full-data network outputs can share a transposed label convention while the real MATLAB/CSV labels use the other convention.',
      '',
      '**Interpretation:** This is an independently demonstrated source-to-loader layout mismatch on simulation labels. It does not rely on real GT to discover or select T6.',
      '**Scope:** This audit does not itself rerun full real evaluation, change checkpoint weights, or establish clinical/confirmatory performance.',
      '**Frozen status:** Original X2D Stage 4 remained skipped. A separately versioned, post hoc, no-training correction can be proposed to Director only after this audit is reviewed.',
      '**Real labels accessed by this script:** No. **REAL01 cases 23–35 accessed:** No. **EvaluationData accessed:** No.',
      '',
    ]
    atomic(REPORT,'\n'.join(lines).encode('utf-8'))
    inp={key:sha(key) for key in sources}
    inp.update({
       '02_data_sim/SIM_16EL_V1/manifest.csv':sha('02_data_sim/SIM_16EL_V1/manifest.csv'),
       '02_data_sim/SIM_16EL_V1/chunk_051.mat':sha(chunk),
       '03_scripts/22c_x2d_label_layout.m':sha('03_scripts/22c_x2d_label_layout.m'),
       '03_scripts/x2d_22c_label_layout.m':sha('03_scripts/x2d_22c_label_layout.m'),
       '03_scripts/22d_x2d_label_layout.py':sha('03_scripts/22d_x2d_label_layout.py'),
       '04_runs/EAG_X2D_LAYOUT_AUDIT/matlab_export.json':sha(RUN/'matlab_export.json'),
       '04_runs/EAG_X2D_LAYOUT_AUDIT/matlab_gt64_rowmajor.bin':sha(RUN/'matlab_gt64_rowmajor.bin'),
       '04_runs/EAG_X2D_LAYOUT_AUDIT/matlab_gt256_rowmajor.bin':sha(RUN/'matlab_gt256_rowmajor.bin'),
    })
    output={
      '04_runs/EAG_X2D_LAYOUT_AUDIT/layout_results.csv':sha(RUN/'layout_results.csv'),
      '05_reports/X2D_LABEL_LAYOUT_AUDIT.md':sha(REPORT),
    }
    prov={'status':'X2DL_COMPLETE','verdict':verdict,'n_samples':200,
          'frame_status_unchanged':'FRAME_OK_T1','transformation':'T6_TRANSPOSE',
          'resolutions':summary,'real_labels_accessed':False,
          'real01_cases_23_35_loaded':False,'evaluationdata_accessed':False,
          'frozen_files_modified':False,'training_performed':False,
          'posthoc_corrected_evaluation_performed':False,
          'input_sha256':inp,'output_sha256':output}
    atomic(RUN/'provenance.json',(json.dumps(prov,indent=2,allow_nan=False)+'\n').encode('utf-8'))
    print(f'X2DL_REPORT_SHA256={sha(REPORT)}',flush=True)
    print(f'X2DL_PROVENANCE_SHA256={sha(RUN/"provenance.json")}',flush=True)
    print(f'X2DL_EXECUTION_COMPLETE verdict={verdict} samples=200 real_labels_accessed=False',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        a=np.arange(12).reshape(3,4)
        hard(np.array_equal(d8_t6(a),a.T), 'T6 transpose identity failed')
        hard(np.array_equal(d8_t6(d8_t6(a)),a), 'T6 involution failed')
        print('X2DL_SELF_TEST_PASS T6=TRANSPOSE',flush=True)
        return
    meta,sources,chunk=prerequisites()
    if args.preflight:
        print('X2DL_PREFLIGHT_EXIT_READY no_new_outputs=True',flush=True)
        return
    audit(meta,sources,chunk)


if __name__ == '__main__':
    main()
