#!/usr/bin/env python3
"""EIT_EAG X2D: immutable X2 diagnostic. 4 stages; no fitting or training.

Stage 1 is executed separately by MATLAB. This script consumes the frozen
synthetic-only frame verdict, performs label-free input statistics first, then
uses real labels only to DESCRIBE eight image transforms. A correction is
allowed ONLY when the synthetic-only frame test establishes FRAME_MISMATCH.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import h5py
import numpy as np
import torch
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / '04_runs/EAG_X2D'
REPORT = ROOT / '05_reports/X2D_DIAGNOSTIC.md'
BASE = ROOT / '04_runs/EAG_X2_eval_s42_exploratory'
COMMON_SHA = 'a414841d8dd52b3706500652503784d7b3bdfd16a0933782e3b3d3c28f13b8ef'
EVAL_SHA = '22fd1a2781de14f31470e503a8b519f782b81f46aed2afadfc765d2c34607e4f'
BASE_REPORT_SHA = '4b26825d41703a23cf1e18085fda99d7d8786f98747382cd04f571f287c70444'
BASE_PROV = ROOT / '04_runs/EAG_X2_eval_s42_exploratory/provenance.json'
CLASSICAL_SHA = '91d40a376648cb6c40b53a31e61aba0016eadf97f5dcb64ff013fb5a07fa1fc1'
CLASSICAL_PROV_SHA = 'd6c968e244ed5648c71b5a97173ad50546aa8d09333a25e7fa25442867d628b0'
RUNS = {'B16': 'd43b7ceb4b602fd912fbcfc12ffe27d9563b0aa68ccb9a1dfeaec9608512dbfa',
        'CA16': '69152a69619e2aff031ea826310b04cbd44ea295f2b4432c032f1c92c839d6b0'}


def hard(ok, why):
    if not bool(ok):
        raise RuntimeError('X2D_HARD_STOP: ' + str(why))


def sha(path):
    p = Path(path).resolve()
    hard(p.is_file(), f'Missing SHA input: {p}')
    hard('evaluationdata' not in str(p).lower(), 'Forbidden EvaluationData path')
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def record_input(path):
    p = Path(path).resolve()
    hard(p.is_relative_to(ROOT.resolve()), f'Input outside project: {p}')
    rel = p.relative_to(ROOT.resolve()).as_posix()
    if rel.startswith('01_data_real/REAL01_TBD/'):
        for part in rel.split('/'):
            if part.endswith('.mat') and part[:2].isdigit():
                hard(int(part[:2]) <= 22, 'REAL01 cases 23-35 prohibited')
            if part.startswith('case_') and part[5:7].isdigit():
                hard(int(part[5:7]) <= 22, 'REAL01 GT cases 23-35 prohibited')
    value = sha(p)
    before = INPUTS.get(rel)
    hard(before is None or before == value, f'Changed input during diagnostic: {rel}')
    INPUTS[rel] = value
    return p


INPUTS: dict[str, str] = {}


def module(filename, name, expected):
    p = record_input(ROOT / '03_scripts' / filename)
    hard(INPUTS[p.relative_to(ROOT).as_posix()] == expected, f'Frozen Python source changed: {filename}')
    spec = importlib.util.spec_from_file_location(name, p)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def readcsv(path):
    with record_input(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def verify_baseline():
    c.verify(prereq_real=False, test=False)  # Label-free phase: do not read/hash REAL GT.
    p = json.loads(record_input(BASE_PROV).read_text('utf-8'))
    hard(p['status'] == 'X2E_EXPLORATORY_S42_COMPLETE', 'Frozen X2 incomplete')
    hard({(x['arm'], x['seed']) for x in p['models']} == {('B16', 42), ('CA16', 42)},
         'Unexpected X2 models')
    record_input(ROOT / '05_reports/X2_16EL_RESULTS_s42_EXPLORATORY.md')
    hard(sha(ROOT / '05_reports/X2_16EL_RESULTS_s42_EXPLORATORY.md') == BASE_REPORT_SHA,
         'Frozen X2 report modified')
    source = record_input(BASE / 'real_scores.csv')
    hard(sha(source) == p['files_sha256']['real_scores.csv'], 'Frozen real_scores hash changed')
    classical = ROOT / '04_runs/EAG_X2_classical'
    hard(sha(record_input(classical / 'classical_x64.mat')) == CLASSICAL_SHA, 'Classical output changed')
    hard(sha(record_input(classical / 'provenance.json')) == CLASSICAL_PROV_SHA, 'Classical provenance changed')
    for arm, expected in RUNS.items():
        run = ROOT / f'04_runs/EAG_X2_{arm}_s42'
        status = json.loads(record_input(run / 'status.json').read_text('utf-8'))
        record_input(run / 'manifest.json')
        hard(status['status'] == 'X2T_PASS' and status['test_accessed'] is False and
             status['seed'] == 42 and status['arm'] == arm and status['epochs'] == 60,
             f'Invalid checkpoint state {arm}')
        hard(sha(record_input(run / 'best.pt')) == expected == status['best_sha256'],
             f'Checkpoint identity failed {arm}')
    print('X2D_FROZEN_X1_X2_INPUTS_PASS', flush=True)
    return p


def verify_frame():
    hard(RUN.is_dir() and not REPORT.exists() and not (RUN / 'provenance.json').exists(),
         'Stage 1 absent or X2D report already exists; do not overwrite')
    m = json.loads(record_input(RUN / 'frame_stage.json').read_text('utf-8'))
    frame = record_input(RUN / 'frame_test.csv')
    hard(m['status'] == 'FRAME_TEST_COMPLETE' and m['n_samples'] == 200 and m['n_transforms'] == 8 and
         m.get('transform_direction') == 'renderGT_to_EIDORS_calc_slices',
         'Frame stage incomplete')
    hard(sha(frame) == m['frame_test_csv_sha256'], 'Frame CSV changed since MATLAB stage')
    hard(m['verdict'] in ('FRAME_OK', 'FRAME_UNRESOLVED') or
         m['verdict'] == f"FRAME_MISMATCH(T{m['best_transform']})",
         'Frame verdict invalid')
    f = readcsv(frame)
    hard(len(f) == 1600, 'Frame rows != 200*8')
    expected = {(i, t) for i in range(51001, 51201) for t in range(1, 9)}
    found = {(int(v['id']), int(v['transform'][1:])) for v in f}
    hard(len(found) == len(f) and found == expected, 'Frame id/transform coverage mismatch')
    for i in range(1, 9):
        observed = np.mean([float(x['object_dice']) for x in f if x['transform'] == f'T{i}'])
        hard(abs(observed - float(m['all_mean_dice'][i - 1])) < 1e-9,
             f'MATLAB frame marker mean mismatch T{i}')
    print(f"X2D_STAGE1_VERIFIED verdict={m['verdict']} n=200", flush=True)
    return m


def load_voltage_no_labels():
    """Stage 2 must never open any real GT; use the X2 voltage fields only."""
    sets = {}
    for dom, n in (('REAL01', 22), ('REAL02', 79)):
        signals, references, differences = [], [], []
        for case in range(1, n + 1):
            if dom == 'REAL01':
                path = record_input(ROOT / f'01_data_real/REAL01_TBD/{case:02d}.mat')
                with h5py.File(path, 'r') as f:
                    hard('vh' in f and 'v_diff_clean' in f, f'REAL01 missing voltage fields {case}')
                    vh = np.asarray(f['vh'], np.float64).reshape(-1)
                    diff = np.asarray(f['v_diff_clean'], np.float64).reshape(-1)
                vi = vh + diff
            else:
                path = record_input(ROOT / f'01_data_real/REAL02_Deng_79/eit_real_{case:02d}.mat')
                d = loadmat(path, variable_names=['vh_clean', 'vi_clean'])
                hard('vh_clean' in d and 'vi_clean' in d, f'REAL02 voltage fields absent {case}')
                vh = np.asarray(d['vh_clean'], np.float64).reshape(-1)
                vi = np.asarray(d['vi_clean'], np.float64).reshape(-1)
                diff = vi - vh
            hard(vh.shape == vi.shape == diff.shape == (208,) and
                 np.isfinite(vh).all() and np.isfinite(diff).all(), f'Invalid voltage case {dom} {case}')
            references.append(vh)
            signals.append(vi)
            differences.append(diff)
        sets[dom] = {'vi': np.stack(signals), 'vh': np.stack(references),
                     'diff': np.stack(differences), 'n': n}
    return sets


def d8(a, t):
    hard(1 <= t <= 8, 'Dihedral transform outside 1..8')
    return np.rot90(np.fliplr(a) if t > 4 else a, (t - 5 if t > 4 else t - 1), axes=(-2, -1)).copy()



def casewise_norm_exact(vi, vh):
    """Invoke frozen X2 c.norm with the exact per-case (208,) reference.

    c.norm accepts (208,) vh. It intentionally rejects a matrix of per-case
    references. Do not average references or replace them by SIM Uref.
    """
    vi = np.asarray(vi, np.float64)
    vh = np.asarray(vh, np.float64)
    hard(vi.ndim == 2 and vi.shape == vh.shape and vi.shape[1] == 208,
         f'Casewise voltage shape invalid: vi={vi.shape} vh={vh.shape}')
    hard(np.isfinite(vi).all() and np.isfinite(vh).all(),
         'Nonfinite real voltage before X2 normalisation')
    x = np.stack([c.norm(vi[j], vh[j]) for j in range(vi.shape[0])], axis=0)
    # Independently assert the original X2 per-case denominator and channel order.
    reference_floor = 0.05 * np.max(np.abs(vh), axis=1, keepdims=True)
    independent = (vi - vh) / np.maximum(np.abs(vh), reference_floor)
    hard(x.shape == vi.shape and np.isfinite(x).all() and
         np.array_equal(x, independent),
         'Frozen X2 per-case voltage normalisation identity failure')
    return x


def r1_coefficients(values, mu, std, mask):
    """Read-only extraction of EXACT original LOCO equations on allowed channels."""
    valid = np.flatnonzero(mask)
    hard(len(valid) > 0, 'R1 empty mask cannot estimate moments')
    z = (values - mu) / std
    sub = z[:, valid]
    count, nvalid = sub.shape
    hard(count >= 2, 'R1 cannot do leave-one-case-out')
    ss = sub.sum()
    ss2 = (sub * sub).sum()
    a = (ss - sub.sum(axis=1)) / ((count - 1) * nvalid)
    second = (ss2 - (sub * sub).sum(axis=1)) / ((count - 1) * nvalid)
    b = np.sqrt(np.maximum(second - a * a, 0))
    hard(np.isfinite(a).all() and np.isfinite(b).all() and (b > 0).all(),
         'R1 coefficients zero/nonfinite')
    return a, b


def load_sim_train_stats():
    manifest = c.manifest(test=False, verify_hashes=True)
    raw = []
    for i in range(50):
        path = record_input(ROOT / '02_data_sim/SIM_16EL_V1' / manifest[i]['file'])
        with h5py.File(path, 'r') as f:
            hard(f['U'].shape == (1000, 208) and f['U'].dtype == np.float32,
                 f'Train chunk HDF5 schema changed {i}')
            raw.append(np.asarray(f['U'], np.float64))
    u = np.concatenate(raw)
    hard(u.shape == (50000, 208) and np.isfinite(u).all(), 'Train U invalid')
    ref = c.read_ref()
    x = c.norm(u, ref)
    mu = x.mean(axis=0)
    sig = x.std(axis=0, ddof=0)
    check_mu, check_sig = c.sim_moments()
    hard(np.allclose(mu, check_mu, rtol=1e-10, atol=1e-10) and
         np.allclose(sig, check_sig, rtol=1e-10, atol=1e-10),
         'Independent SIM train moments differ from frozen evaluator')
    lo, hi = np.percentile(x, [1, 99], axis=0)
    hard((hi > lo).all(), 'SIM per-channel percentile range degenerate')
    # Feed the exact frozen evaluator moment computation to predictions.
    return x, u, ref, check_mu, check_sig, lo, hi


def mean_abs(a):
    return float(np.mean(np.abs(a)))


def stage2(frame, masks, info):
    """Label-free input domain diagnostics, with frozen B16 inference."""
    print('X2D_STAGE2_LABEL_FREE_START', flush=True)
    real = load_voltage_no_labels()
    table = c.mat5_first_22_columns('01_data_real/REAL01_TBD/V_diff_Practical_208.mat')
    record_input(ROOT / '01_data_real/REAL01_TBD/V_diff_Practical_208.mat')
    for j in range(22):
        err = np.linalg.norm(real['REAL01']['diff'][j] - table[:,j]) / max(np.linalg.norm(table[:,j]), 1e-30)
        hard(err <= 1e-6, f'REAL01 permitted voltage table mismatch case={j+1}: {err}')
    simz, simraw, simref, mu, std, lo, hi = load_sim_train_stats()
    global MOMENTS
    MOMENTS = (mu, std)
    full = np.ones(208, dtype=np.uint8)
    eval_sets = {}
    stats_rows = []
    ab_rows = []
    masks_all = np.concatenate((full[None, :], masks), axis=0)
    disk = c.disk_mask()
    masked_rows = []
    model = e.load_model('B16', 42)
    for dom, r in real.items():
        x = casewise_norm_exact(r['vi'], r['vh'])
        print(f'X2D_CASEWISE_NORM_CONTRACT_PASS domain={dom} n={r["n"]} channels=208', flush=True)
        refz = (x - mu) / std
        adjusted = e.corrected_inputs(x, mu, std, full)
        # Confirm source R1 algebra exactly; do not refit on GT.
        a, b = r1_coefficients(x, mu, std, full)
        formula = (mu + std * np.clip((refz - a[:, None]) / b[:, None], -8, 8)).astype(np.float32)
        hard(np.array_equal(formula, adjusted), 'Original R1 formula differs from independent algebra')
        afterz = (adjusted - mu) / std
        outside_before = float(np.mean((x < lo) | (x > hi)))
        outside_after = float(np.mean((adjusted < lo) | (adjusted > hi)))
        simpattern = simz.mean(axis=0)
        realpattern = x.mean(axis=0)
        valid = (simpattern != 0) & (realpattern != 0)
        hard(valid.any(), f'No sign-comparable channels {dom}')
        sign = float(np.mean(np.sign(simpattern[valid]) == np.sign(realpattern[valid])))
        denominators = np.median(np.abs(r['vh']), axis=1)
        hard((denominators > 0).all(), 'Real reference median zero')
        ratio = np.median(np.abs(r['diff']), axis=1) / denominators
        simrat = np.median(np.abs(simraw - simref), axis=1) / np.median(np.abs(simref))
        stats_rows.append(dict(dataset=dom, n_cases=r['n'],
            mean_abs_z_before=mean_abs(refz), mean_abs_z_after=mean_abs(afterz),
            outside_sim_p01_p99_before=outside_before,
            outside_sim_p01_p99_after=outside_after,
            real_median_absdiff_over_absref=float(np.median(ratio)),
            sim_median_absdiff_over_absref=float(np.median(simrat)),
            ratio_real_over_sim=float(np.median(ratio) / np.median(simrat)),
            sign_agreement_mean_deltaU_norm=sign,
            clip_fraction_r1=float(np.mean(np.abs((refz-a[:,None])/b[:,None]) > 8)),
            sim_ddof=0, valid_sign_channels=int(valid.sum())))
        for case in range(r['n']):
            ab_rows.append({'dataset': dom, 'case': case + 1, 'R1_a': float(a[case]),
                            'R1_b': float(b[case]), 'real_ratio': float(ratio[case])})
        print(f'X2D_R1_AUDIT domain={dom} n={r["n"]} mean_abs_z_before={mean_abs(refz):.6g} after={mean_abs(afterz):.6g} outside_before={outside_before:.6g} outside_after={outside_after:.6g}', flush=True)
        predicted_full = None
        for ci, mask in enumerate(masks_all):
            adjusted_mask = e.corrected_inputs(x, mu, std, mask)
            mm = np.broadcast_to(mask.astype(np.float32), (r['n'], 208))
            model_input = np.concatenate([adjusted_mask * mm, mm], axis=1).astype(np.float32)
            hard(model_input.shape == (r['n'], 416) and
                 np.array_equal(model_input[:, :208][:, mask == 0], np.zeros((r['n'], int((mask == 0).sum())), np.float32)) and
                 np.array_equal(model_input[:, 208:], mm),
                 'Masked input contract differs from training')
            # c.norm and identical concatenation are used in the frozen training source.
            pred = e.predict_batch(model, adjusted_mask, mask, resolution=64)
            fraction_case = np.mean((pred != 0)[:, disk], axis=1)
            mask_id = 'FULL' if ci == 0 else info[ci - 1]['mask_id']
            k = 0 if ci == 0 else int(info[ci - 1]['k'])
            masked_rows.append({'dataset':dom,'condition':ci,'mask_id':mask_id,'k':k,
                                'n_cases':r['n'],'mean_object_pixel_fraction':float(fraction_case.mean()),
                                'min_object_pixel_fraction':float(fraction_case.min()),
                                'max_object_pixel_fraction':float(fraction_case.max()),
                                'zeroed_masked_channels':True})
            if ci == 0: predicted_full = pred.copy()
            if (ci + 1) % 25 == 0 or ci == 203:
                print(f'X2D_STAGE2_B16_PROGRESS dataset={dom} conditions={ci+1}/204', flush=True)
        eval_sets[dom] = {'x': x, 'gt': None, 'full_pred_b16': predicted_full,
                          'material': None, 'nobj': None}
    del model
    torch.cuda.empty_cache()
    c.atomic_csv(RUN / 'input_stats.csv', stats_rows)
    c.atomic_csv(RUN / 'r1_coefficients.csv', ab_rows)
    c.atomic_csv(RUN / 'object_fraction_mask.csv', masked_rows)
    grouped = []
    for dom in ('REAL01', 'REAL02'):
        sub = [row for row in masked_rows if row['dataset'] == dom]
        for k in range(7):
            values = [r['mean_object_pixel_fraction'] for r in sub if r['k'] == k and r['condition'] > 0]
            grouped.append({'dataset':dom, 'k':k, 'n_masks':len(values),
                            'mean_object_fraction':float(np.mean(values))})
    c.atomic_csv(RUN / 'object_fraction_k.csv', grouped)
    hard(len(masked_rows) == 408 and all(v['zeroed_masked_channels'] for v in masked_rows),
         'Stage2 incomplete/masking mismatch')
    print('X2D_STAGE2_LABEL_FREE_PASS datasets=2 models=B16 conditions=204', flush=True)
    return real, eval_sets, stats_rows, grouped, ab_rows


def stage3(eval_sets):
    """REAL labels first accessed here. Never choose orientation from REAL labels."""
    # Only NOW verify GT-containing X1 files and allow label use.
    c.verify(prereq_real=True, test=False)
    frozen = readcsv(BASE / 'real_scores.csv')
    full = {(r['dataset'], int(r['case']), r['arm']): float(r['dice'])
            for r in frozen if int(r['condition']) == 0 and r['arm'] in RUNS}
    hard(len(full) == 101 * 2, 'Frozen full-data Dice identity keys missing')
    disk = c.disk_mask()
    rows = []
    all_labels = {}
    for dom, n in (('REAL01', 22), ('REAL02', 79)):
        gts, mats, cnts = [], [], []
        for case in range(1, n + 1):
            if dom == 'REAL01':
                _, _, gt, _ = c.real01_case(case)
                record_input(ROOT / f'01_data_real/REAL01_TBD/_debug_manual_gt/case_{case:02d}/gt_mask_64.csv')
                mats.append(''); cnts.append(0)
            else:
                _, _, gt, mat, count = c.real02_case(case)
                mats.append(mat); cnts.append(count)
            gts.append(gt)
        all_labels[dom] = {'gt':np.stack(gts),'material':mats,'nobj':cnts}
    for arm in ('B16', 'CA16'):
        model = e.load_model(arm, 42) if arm != 'B16' else None
        for dom, obj in eval_sets.items():
            if arm == 'B16':
                preds = obj['full_pred_b16']
            else:
                fullmask = np.ones(208, dtype=np.uint8)
                preds = e.predict_batch(model, e.corrected_inputs(obj['x'], *MOMENTS, fullmask),
                                        fullmask, resolution=64)
            truths = all_labels[dom]['gt']
            for j in range(len(preds)):
                for t in range(1, 9):
                    pred = d8(preds[j], t)
                    score, iou = c.binary_metrics(pred != 0, truths[j], disk)
                    rows.append({'dataset': dom,'arm':arm,'case':j+1,'transform':f'T{t}',
                                 'dice':score,'iou':iou})
                    if t == 1:
                        orig = full[(dom, j + 1, arm)]
                        hard(abs(score - orig) <= 1e-12,
                             f'Frozen full-data score identity mismatch: {dom} case {j+1} arm={arm}: {score} vs {orig}')
        if model is not None:
            del model
            torch.cuda.empty_cache()
    c.atomic_csv(RUN / 'real_dihedral_descriptive.csv', rows)
    results = []
    for dom in ('REAL01','REAL02'):
        for arm in ('B16','CA16'):
            domain = [r for r in rows if r['dataset'] == dom and r['arm'] == arm]
            for t in range(1, 9):
                selected = [r for r in domain if r['transform'] == f'T{t}']
                results.append({'dataset':dom,'arm':arm,'transform':f'T{t}',
                                'mean_dice':float(np.mean([r['dice'] for r in selected])),
                                'mean_iou':float(np.mean([r['iou'] for r in selected]))})
    c.atomic_csv(RUN / 'real_dihedral_summary.csv', results)
    print('X2D_STAGE3_FROZEN_FULL_DATA_PREDICTION_IDENTITY_PASS arms=2 cases=101 transforms=8', flush=True)
    return all_labels, results, frozen


def bootstrap(values, rep=10000):
    a = np.asarray(values, np.float64)
    hard(len(a) >= 2 and np.isfinite(a).all(), 'Invalid bootstrap input')
    rng = np.random.default_rng(0)
    means = np.empty(rep, np.float64)
    for j in range(rep):
        means[j] = np.mean(a[rng.integers(0, len(a), size=len(a))])
    return float(np.mean(a)), float(np.quantile(means, .025)), float(np.quantile(means, .975))


def stage4(frame, eval_sets, all_labels, frozen, info, masks):
    """Only synthetic frame evidence may trigger a correction; no REAL GT selection."""
    verdict = str(frame['verdict'])
    if not verdict.startswith('FRAME_MISMATCH('):
        print('X2D_STAGE4_SKIPPED no_label_free_proof_of_bug', flush=True)
        return 'SKIPPED_NO_LABEL_FREE_BUG'
    t = int(frame['best_transform'])
    hard(t != 1 and float(frame['best_mean_dice']) >= .9 and
         float(frame['margin']) >= .2 and verdict == f'FRAME_MISMATCH(T{t})',
         'Correction was not triggered by exact Stage1 criterion')
    out = RUN / 'corrected'
    hard(not out.exists(), 'Corrected output folder already exists')
    out.mkdir(exist_ok=False)
    # Preserve 204 classical rows per case verbatim, no interpolation/recalculation.
    rows = []
    for r in frozen:
        if r['arm'] == 'CLASSICAL':
            rows.append({**r})
    hard(len(rows) == 101*204, 'Frozen classical row count invalid')
    disk = c.disk_mask()
    masks_all = np.concatenate((np.ones((1,208), np.uint8), masks), axis=0)
    for arm in ('B16', 'CA16'):
        model = e.load_model(arm, 42)
        for dom, data in eval_sets.items():
            n = len(data['x'])
            truth = all_labels[dom]['gt']
            mats = all_labels[dom]['material']
            counts = all_labels[dom]['nobj']
            for ci, mask in enumerate(masks_all):
                adjusted = e.corrected_inputs(data['x'], *MOMENTS, mask)
                preds = e.predict_batch(model, adjusted, mask, resolution=64)
                for j in range(n):
                    z = d8(preds[j], t)
                    dice, iou = c.binary_metrics(z != 0, truth[j], disk)
                    correct = ''
                    if dom == 'REAL02' and counts[j] == 1:
                        target_cls = (1 if 'acrylic' in mats[j] else
                                      2 if 'metal' in mats[j] else None)
                        if target_cls is not None:
                            correct = c.binary_metrics(z == target_cls, truth[j], disk)[0]
                    rows.append({'dataset': dom,'case':j+1,'arm':arm,'seed':42,
                                 'condition':ci,
                                 'mask_id':'FULL' if ci == 0 else info[ci-1]['mask_id'],
                                 'k':0 if ci == 0 else int(info[ci-1]['k']),
                                 'dice':dice,'iou':iou,'class_correct_dice':correct})
                if (ci + 1) % 25 == 0 or ci == 203:
                    print(f'X2D_STAGE4_PROGRESS arm={arm} domain={dom} conditions={ci+1}/204',flush=True)
        del model
        torch.cuda.empty_cache()
    hard(len(rows) == 101*204*3, 'Corrected real row count invalid')
    c.atomic_csv(out / 'real_scores_corrected.csv', rows)
    bycase = defaultdict(list)
    summary = []
    for r in rows:
        if int(r['condition']) > 0:
            bycase[(r['dataset'],int(r['case']),r['arm'])].append(float(r['dice']))
    for dom in ('REAL01','REAL02'):
        for arm in ('B16','CA16','CLASSICAL'):
            for typ in ('all_203','explicit_full'):
                sub = [r for r in rows if r['dataset'] == dom and r['arm'] == arm and
                       ((int(r['condition']) > 0) if typ == 'all_203' else (int(r['condition']) == 0))]
                summary.append({'dataset':dom,'arm':arm,'condition':typ,'n':len(sub),
                                'mean_dice':float(np.mean([float(r['dice']) for r in sub])),
                                'mean_iou':float(np.mean([float(r['iou']) for r in sub]))})
    c.atomic_csv(out / 'real_summary.csv', summary)
    boots = []
    for dom in ('REAL01','REAL02','POOLED'):
        cases = ([(d, j) for d, n in (('REAL01',22),('REAL02',79)) for j in range(1,n+1)]
                 if dom == 'POOLED' else [(dom,j) for j in range(1,(22 if dom=='REAL01' else 79)+1)])
        for left,right in (('CA16','B16'),('B16','CLASSICAL'),('CA16','CLASSICAL')):
            delta = [np.mean(bycase[(d,j,left)]) - np.mean(bycase[(d,j,right)]) for d,j in cases]
            mean,low,hi = bootstrap(delta)
            boots.append({'dataset':dom,'contrast':f'{left}-{right}','n_cases':len(cases),
                          'mean_delta_dice':mean,'ci95_low':low,'ci95_high':hi,
                          'P_X2_supported':bool(low <= 0 <= hi or mean < .01) if left == 'CA16' else ''})
    c.atomic_csv(out / 'real_case_bootstrap.csv', boots)
    meta = {'status':'X2D_CORRECTED_EXPLORATORY_COMPLETE',
            'label':'X2-R1 corrected after label-free bug finding',
            'trigger':'SIMULATION_ONLY_FRAME_MISMATCH','transform':f'T{t}',
            'scientific_status':'EXPLORATORY_SINGLE_SEED_POST_HOC_DIAGNOSTIC',
            'training_changed':False,'original_evaluation_changed':False,
            'classical_predictions_unchanged':True,'n_cases':101,'n_conditions':204,
            'output_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()}}
    c.atomic_json(out / 'provenance.json',meta)
    print(f'X2D_STAGE4_CORRECTED_COMPLETE transform=T{t} cases=101 conditions=204',flush=True)
    return 'CORRECTED_SYNTHETIC_FRAME_MISMATCH'


def report(frame, stats_rows, grouped, ab, stage3_summary, stage4_status):
    lines = ['# EIT_EAG X2D: read-only diagnostic of the 16-electrode evaluation pipeline','',
      '**Status:** diagnostic, post-X2, exploratory. No retraining or modifications to frozen X1/X2 artifacts.','',
      '## Stage 1. Synthetic-only frame comparison','',
      f"- Verdict: **{frame['verdict']}**; best transform T{frame['best_transform']}; mean Dice {frame['best_mean_dice']:.9f}; margin {frame['margin']:.9f}.",
      f"- EIDORS electrode 1 azimuth: {frame['electrode1_eidors_angle_deg']:.6f} deg; renderGT azimuth: {frame['electrode1_renderGT_angle_deg']:.6f} deg.",
      f"- calc_slices: 64 by 64, filter {frame['slice_filter']} (as X2 classical).",
      f"- Regenerated U versus stored float32 representation: max relative error {frame['max_U_single_relerr']:.12g}.",
      f"- Unquantized double U versus stored float32: maximum relative error {frame['max_U_raw_float64_vs_single_relerr']:.12g}; no 1e-9 requirement on that unquantized comparison.",
      '- Dihedral convention: T1..T4 = rot90(0..3); T5..T8 = rot90(fliplr,0..3).',
      '- Transform direction: renderGT / network-prediction image to EIDORS calc_slices frame.','',
      '## Stage 2. Real input voltage statistics, no GT used','',
      '| Domain | n | mean abs z before | mean abs z after R1 | outside sim [p1,p99] before | after | real delta/ref | sim delta/ref | sign agreement |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in stats_rows:
        lines.append(f"| {r['dataset']} | {r['n_cases']} | {r['mean_abs_z_before']:.6f} | {r['mean_abs_z_after']:.6f} | {r['outside_sim_p01_p99_before']:.6f} | {r['outside_sim_p01_p99_after']:.6f} | {r['real_median_absdiff_over_absref']:.6f} | {r['sim_median_absdiff_over_absref']:.6f} | {r['sign_agreement_mean_deltaU_norm']:.6f} |")
    lines += ['', '- z uses source-simulation train-only componentwise moments with ddof=0.',
              '- R1 is the frozen X2 leave-one-case-out affine transformation over valid channels, clipped to ±8 in z-space.',
              '- R1 coefficients for each permitted real case: `r1_coefficients.csv`.',
              '- B16 predicted object fractions for full and every canonical mask: `object_fraction_mask.csv`, aggregated by k in `object_fraction_k.csv`.',
              '- Input masking verified: signal values at excluded channels are exactly zero and appended channel-mask bits match training.',
              '- Voltage scaling documents from a separate S2R project are not substituted for X2 input. No real-domain refitting was introduced.','',
              '## Stage 3. Real label-based description only (no transform selection)','',
              '| Domain | Arm | Transform | Mean Dice | Mean IoU |',
              '|---|---|---|---:|---:|']
    for r in stage3_summary:
        lines.append(f"| {r['dataset']} | {r['arm']} | {r['transform']} | {r['mean_dice']:.6f} | {r['mean_iou']:.6f} |")
    lines += ['', '- Frozen full-data predictions were reproduced by seed-42 checkpoints and matched the original per-case Dice exactly.',
              '- No real-label score was used to choose a transform or adjust input processing.','',
              '## Stage 4. Corrected evaluation decision','',
              f'- Status: **{stage4_status}**.',
              '- A corrected evaluation is permitted only if the simulation-only Stage 1 produces FRAME_MISMATCH(Tk) with mean Dice >= 0.9 and margin >= 0.2.',
              '- No correction is based on the best real-domain transform.',
              '- If executed, all 204 conditions were recomputed for B16 and CA16. Original classical metrics were retained unchanged, and 10,000 paired case bootstrap replicates use seed 0.',
              '- All original findings remain frozen. A corrected result is secondary and exploratory.','',
              '## Scientific scope and provenance','',
              '- X2 single-seed evaluation remains exploratory under X2_PREREG_V1.md.',
              '- Stage 1 reads only first 200 X2 SIM test IDs (51001-51200); stages 2-4 read only allowed REAL01 01-22 and REAL02 01-79.',
              '- EvaluationData and REAL01 cases 23-35 were not accessed by this diagnostic.',
              '- Input and output hashes appear in `04_runs/EAG_X2D/provenance.json`.','']
    c.atomic_bytes(REPORT, '\n'.join(lines).encode('utf-8'))


def preflight():
    hard(Path(__file__).resolve() == (ROOT / '03_scripts/22b_x2d_diagnose.py').resolve(),
         'Python diagnostic must have canonical filename')
    hard(not (RUN / 'input_stats.csv').exists() and not REPORT.exists(),
         'Stage2 already started or output exists; do not overwrite')
    frame = verify_frame()
    verify_baseline()
    info, masks, _ = c.battery()
    frozen_sources = {
        '03_scripts/21_x2_train.py': 'ef2669b2dae942c5267cb97f85a427d7d60664b9aac0bbc47e695bcd82391729',
        '03_scripts/21b_x2_classical.m': '71ce42735837d8269a743f89868a198648bb11c0818fb8bc2d5aff8a9b77a47a',
    }
    for rel in ('06_prereg/X2_PREREG_V1.md',
                '04_runs/EAG_X1/provenance.json',
                '04_runs/EAG_X1/masks16.npz',
                '04_runs/EAG_X1/mask_battery_16.json',
                '04_runs/EAG_X1/protocol16.mat',
                '04_runs/EAG_X1/Uref16.mat',
                '02_data_sim/SIM_16EL_V1/manifest.csv',
                '02_data_sim/SIM_16EL_V1/split.csv',
                '03_scripts/21_x2_train.py',
                '03_scripts/21b_x2_classical.m',
                '03_scripts/22a_x2d_frame_test.m',
                '03_scripts/x2d_22a_frame_test.m',
                '03_scripts/22b_x2d_diagnose.py'):
        record_input(ROOT / rel)
        if rel in frozen_sources:
            hard(INPUTS[rel] == frozen_sources[rel], f'Frozen X2 script changed: {rel}')
    # Versioned read-only source recovery is an auditable X2D input.
    recovery = record_input(ROOT / '05_reports/X2D_STAGE2_R2_RECOVERY_AMENDMENT.json')
    rmeta = json.loads(recovery.read_text('utf-8'))
    hard(rmeta.get('status') == 'X2D_STAGE2_R2_SOURCE_RECOVERY' and
         rmeta.get('frame_stage_sha256') == sha(RUN / 'frame_stage.json') and
         rmeta.get('original_sha256') ==
           '44113f22696b2727fb573da601465e12505ca05ff45b4c13c88a7d6c4bce35a5' and
         rmeta.get('new_sha256') == sha(__file__),
         'X2D Stage2 R2 recovery amendment/source identity mismatch')
    recovery_r1 = record_input(ROOT / '03_scripts/22b_x2d_diagnose_R1_backup.py')
    hard(sha(recovery_r1) == rmeta['original_sha256'],
         'X2D Stage2 R1 source backup identity mismatch')
    print('X2D_R2_RECOVERY_AMENDMENT_PASS original_R1_preserved=True', flush=True)
    # The R4 source may be installed using either historical filename.
    source_candidates = ('03_scripts/x1_20b_sim16.m', '03_scripts/x1_20b_sim16_R4.m')
    matches = [rel for rel in source_candidates if (ROOT / rel).is_file() and
               sha(ROOT / rel) == '0f63645287f5ca50a9c4327f9d0e072769ad7150dba8ec5f63ee7e2c0f055edb']
    hard(bool(matches), 'Frozen R4 MATLAB source missing or hash changed')
    record_input(ROOT / matches[0])
    hard(masks.shape == (203,208), 'Mask schema invalid')
    # No execution of GT-dependent stages, no new report in preflight.
    print('X2D_PREFLIGHT_PASS no_real_labels=True no_new_outputs=True',flush=True)
    return frame, info, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        a = np.arange(16).reshape(4,4)
        hard(np.array_equal(d8(a,5),np.fliplr(a)) and np.array_equal(d8(a,2),np.rot90(a)),
             'Dihedral self-test')
        q=np.random.default_rng(0).normal(size=(10,208))
        mu=np.zeros(208); sig=np.ones(208)
        a,b=r1_coefficients(q,mu,sig,np.ones(208,bool))
        hard(a.shape==b.shape==(10,) and (b>0).all(), 'R1 self-test')
        vi = np.array([[4., 5., 6.]*69 + [4.]], dtype=np.float64)
        vh = np.array([[2., 2., 4.]*69 + [2.]], dtype=np.float64)
        check = casewise_norm_exact(np.concatenate([vi, vi * 2], axis=0),
                                    np.concatenate([vh, vh * 2], axis=0))
        hard(check.shape == (2, 208) and np.array_equal(check[0], check[1]),
             'Casewise 2D reference compatibility self-test failed')
        print('X2D_CASEWISE_NORM_SELF_TEST_PASS',flush=True)
        print('X2D_PYTHON_SELF_TEST_PASS',flush=True)
        return
    hard(torch.cuda.is_available(), 'CUDA GPU required for frozen seed42 inference')
    frame, info, masks = preflight()
    if args.preflight: return
    global MOMENTS
    # Stage 2 computes source-train moments once and stores their frozen-copy values.
    print('X2D_STAGE2_START',flush=True)
    real, eval_sets, stats_rows, grouped, ab = stage2(frame, masks, info)
    print('X2D_STAGE3_START_REAL_LABEL_READ',flush=True)
    all_labels, stage3_summary, frozen = stage3(eval_sets)
    stage4_status = stage4(frame, eval_sets, all_labels, frozen, info, masks)
    report(frame, stats_rows, grouped, ab, stage3_summary, stage4_status)
    output_paths = [p for p in RUN.rglob('*') if p.is_file() and p.name != 'provenance.json']
    outputs = {p.relative_to(RUN).as_posix():sha(p) for p in output_paths}
    outputs['05_reports/X2D_DIAGNOSTIC.md'] = sha(REPORT)
    rec = {'status':'X2D_DIAGNOSTIC_COMPLETE','scientific_status':'EXPLORATORY_POST_TEST_DIAGNOSTIC',
           'stage1_frame_verdict':frame['verdict'],'stage4':stage4_status,
           'input_sha256':dict(sorted(INPUTS.items())),
           'output_sha256':dict(sorted(outputs.items())),
           'real01_cases_23_35_loaded':False,'evaluationdata_accessed':False,
           'training_performed':False,'frozen_files_modified':False}
    c.atomic_json(RUN / 'provenance.json',rec)
    print('X2D_REPORT_SHA256=' + sha(REPORT),flush=True)
    print('X2D_PROVENANCE_SHA256=' + sha(RUN / 'provenance.json'),flush=True)
    print('X2D_EXECUTION_COMPLETE stage4=' + stage4_status,flush=True)


if __name__ == '__main__':
    # The original evaluator and common sources are frozen by SHA; import them
    # only after validating the code identity. No functions write to X1/X2.
    c = module('21_x2_common.py', 'x2d_frozen_common', COMMON_SHA)
    e = module('21c_x2_evaluate_s42.py', 'x2d_frozen_evaluator', EVAL_SHA)
    main()
