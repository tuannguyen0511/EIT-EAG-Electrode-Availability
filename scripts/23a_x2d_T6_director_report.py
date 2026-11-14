#!/usr/bin/env python3
"""EIT_EAG X2D T6, read-only quantitative audit and Claude Director report.

Inputs: frozen X2 seed-42 real score CSV, X2D-T6 corrected score CSV and
both provenance records. Does not open real .mat, GT or SIM datasets. Does not
run inference, train, alter R1 or mutate any frozen file.

Run: python -B -u 03_scripts/23a_x2d_T6_director_report.py --self-test
     python -B -u 03_scripts/23a_x2d_T6_director_report.py --preflight
     python -B -u 03_scripts/23a_x2d_T6_director_report.py --run
     python -B -u 03_scripts/23a_x2d_T6_director_report.py --audit
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '04_runs/EAG_X2_eval_s42_exploratory'
CORR = ROOT / '04_runs/EAG_X2D/corrected'
DIA = ROOT / '04_runs/EAG_X2D'
LAYOUT = ROOT / '04_runs/EAG_X2D_LAYOUT_AUDIT'
OUT = ROOT / '04_runs/EAG_X2D_T6_DIRECTOR_AUDIT'
REPORT = ROOT / '05_reports/X2D_T6_DIRECTOR_SCIENTIFIC_REPORT.md'
SCRIPT = ROOT / '03_scripts/23a_x2d_T6_director_report.py'
DATASETS = (('REAL01', 22), ('REAL02', 79))
ARMS = ('B16', 'CA16', 'CLASSICAL')
CONDITIONS = ('explicit_full', 'all_203')
VERSIONS = ('baseline', 'T6_corrected')
REPS = 10_000
BOOT_SEED = 0


def hard(condition, message):
    if not bool(condition):
        raise RuntimeError('X2D_T6_DIR_HARD_STOP: ' + str(message))


def safe(relative):
    path = Path(relative)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    hard(path.is_relative_to(ROOT.resolve()), 'Outside project: ' + str(path))
    hard(not any('evaluationdata' in part.lower() for part in path.parts),
         'Forbidden EvaluationData path')
    return path


def sha(path):
    h = hashlib.sha256()
    with safe(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with safe(path).open('r', encoding='utf-8') as f:
        return json.load(f)


def read_csv(path):
    with safe(path).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def atomic_bytes(path, payload):
    path = safe(path)
    hard(path.parent.is_dir() and not path.exists(), 'Output occupied: ' + str(path))
    fd, pending = tempfile.mkstemp(prefix=path.name + '.', suffix='.pending', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        hard(not path.exists(), 'Concurrent output appeared: ' + str(path))
        os.replace(pending, path)
    finally:
        Path(pending).unlink(missing_ok=True)


def atomic_csv(path, rows):
    hard(bool(rows), 'No rows for ' + str(path))
    buffer = io.StringIO(newline='')
    w = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode('utf-8'))


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, allow_nan=False,
                                   indent=2, sort_keys=True) + '\n').encode('utf-8'))


def verify_inputs(verify_hashes=True, check_outputs_absent=True):
    hard(SCRIPT.resolve() == Path(__file__).resolve(), 'Expected canonical script installation')
    if check_outputs_absent:
        hard(not OUT.exists() and not REPORT.exists(), 'Director report/output exists; no overwrite')
    bp = read_json(BASE / 'provenance.json')
    cp = read_json(CORR / 'provenance.json')
    xp = read_json(DIA / 'provenance.json')
    lp = read_json(LAYOUT / 'provenance.json')
    hard(bp['status'] == 'X2E_EXPLORATORY_S42_COMPLETE', 'Frozen X2 status')
    hard(bp['scientific_status'] == 'EXPLORATORY_POST_PREREG_SINGLE_SEED', 'X2 classification')
    hard({(r['arm'], int(r['seed'])) for r in bp['models']} ==
         {('B16', 42), ('CA16', 42)}, 'X2 model selection')
    hard(cp['status'] == 'X2D_T6_CORRECTED_EXPLORATORY_COMPLETE', 'T6 corrected incomplete')
    hard(cp['scientific_status'] == 'EXPLORATORY_POST_HOC_SINGLE_SEED', 'T6 classification')
    hard(cp['single_fix'] == 'T6_TRANSPOSE_OF_NETWORK_CLASS_PREDICTIONS_ONLY', 'Unexpected correction')
    hard(cp['transform'] == 'T6_TRANSPOSE' and cp['classical_unchanged'] is True,
         'Transform/classical metadata inconsistent')
    for k in ('training_performed', 'checkpoint_changed', 'r1_changed',
              'original_evaluation_changed', 'frozen_files_modified',
              'real01_cases_23_35_loaded', 'evaluationdata_accessed'):
        hard(cp[k] is False, 'Frozen access/change flag ' + k)
    hard(cp['network_frozen_identity_rows'] == 41208 and
         cp['full_T6_X2D_identity_rows'] == 202 and
         cp['classical_frozen_rows'] == 20604, 'Frozen identity gate counts')
    hard(cp['n_cases'] == 101 and cp['n_conditions'] == 204 and cp['seed'] == 42,
         'Correction size/seed inconsistency')
    hard(cp.get('recovery_mode') == 'REPORT_AND_PROVENANCE_ONLY_NO_INFERENCE',
         'Recovery lineage not verified')
    hard(xp['status'] == 'X2D_DIAGNOSTIC_COMPLETE' and
         xp['stage1_frame_verdict'] == 'FRAME_OK' and
         xp['stage4'] == 'SKIPPED_NO_LABEL_FREE_BUG', 'Frozen X2D diagnostic status')
    hard(lp['verdict'] == 'SIM_TRAIN_LABEL_HDF5_TRANSPOSE_CONFIRMED' and
         lp['n_samples'] == 200 and lp['real_labels_accessed'] is False and
         lp['transformation'] == 'T6_TRANSPOSE', 'Independent layout proof')
    for res in ('64', '256'):
        r = lp['resolutions'][res]
        hard(r['T6_exact_count'] == 200 and r['sample_count'] == 200 and
             r['identity_exact_count'] == 0 and
             abs(r['T6_mean_object_dice'] - 1.0) < 1e-12,
             'Layout T6 proof invalid ' + res)
    hard(bp['real01_cases_23_35_loaded'] is False and
         bp['evaluationdata_accessed'] is False, 'Baseline forbidden-input flag')
    # Hash the actual score tables and both signed reports. The original large-file
    # 219-input audit is already completed by the frozen recovery/original audits.
    important = [BASE / 'real_scores.csv', BASE / 'real_summary.csv',
                 BASE / 'real_case_bootstrap.csv', BASE / 'g2.csv',
                 CORR / 'real_scores_corrected.csv', CORR / 'real_summary.csv',
                 CORR / 'real_case_bootstrap.csv', CORR / 'baseline_vs_corrected.csv']
    for file in important:
        hard(file.is_file(), 'Missing required input: ' + str(file))
    if verify_hashes:
        hard(len(bp['files_sha256']) == 18, 'Baseline output count changed')
        hard(len(cp['output_sha256']) == 7, 'Corrected output count changed')
        # Full baseline/corrected published-output integrity, not merely CSV presence.
        for key, expect in bp['files_sha256'].items():
            file = (ROOT / '05_reports/X2_16EL_RESULTS_s42_EXPLORATORY.md'
                    if key == 'X2_16EL_RESULTS.md' else BASE / key)
            hard(sha(file) == expect, 'Frozen X2 output changed: ' + key)
        for key, expect in cp['output_sha256'].items():
            hard(sha(ROOT / key) == expect, 'T6 output changed: ' + key)
        hard(sha(ROOT / '05_reports/X2_16EL_RESULTS_s42_EXPLORATORY.md') ==
             '4b26825d41703a23cf1e18085fda99d7d8786f98747382cd04f571f287c70444',
             'Original frozen X2 report SHA mismatch')
    print('X2D_T6_DIR_INPUT_AUDIT_PASS baseline_outputs=18 corrected_outputs=7 '
          'layout=T6_200/200 seed=42', flush=True)
    return bp, cp, xp, lp


def index_scores(records, label):
    hard(len(records) == 61812, f'{label} expected 61812 rows')
    indexed = {}
    counts = defaultdict(int)
    for r in records:
        dom, arm = r['dataset'], r['arm']
        hard(dom in ('REAL01', 'REAL02') and arm in ARMS, 'Invalid domain or arm')
        n = 22 if dom == 'REAL01' else 79
        case, ci = int(r['case']), int(r['condition'])
        hard(1 <= case <= n and 0 <= ci <= 203, 'Case/condition out of scope')
        hard(int(r['seed']) == (0 if arm == 'CLASSICAL' else 42), 'Unexpected seed')
        key = (dom, arm, case, ci)
        hard(key not in indexed, 'Duplicate score key: ' + str(key))
        indexed[key] = r
        counts[(dom, arm)] += 1
        for metric in ('dice', 'iou'):
            value = float(r[metric])
            hard(math.isfinite(value) and 0 <= value <= 1, 'Invalid ' + metric + ' ' + str(key))
    for dom, n in DATASETS:
        for arm in ARMS:
            hard(counts[(dom, arm)] == n * 204,
                 'Incomplete score domain/arm ' + str((dom, arm)))
    return indexed


def verify_score_identity(base, corrected):
    hard(base.keys() == corrected.keys(), 'Baseline/T6 score key mismatch')
    classic = network = changed = 0
    for key, old in base.items():
        new = corrected[key]
        hard(set(new) == set(old), 'Score schema drift ' + str(key))
        if key[1] == 'CLASSICAL':
            hard(old == new, 'Classical row modified ' + str(key))
            classic += 1
        else:
            for field in old:
                if field not in ('dice', 'iou', 'class_correct_dice'):
                    hard(old[field] == new[field],
                         'Nonprediction field changed: ' + str((key, field)))
            if abs(float(new['dice']) - float(old['dice'])) > 1e-12:
                changed += 1
            network += 1
    hard(classic == 20604 and network == 41208, 'Frozen identity row counts mismatch')
    print(f'X2D_T6_DIR_FROZEN_ROW_PASS network={network} classical={classic} '
          f'network_dice_changed={changed}', flush=True)
    return {'network_rows': network, 'classical_unchanged_rows': classic,
            'network_rows_with_dice_change': changed}


def cases_for(dataset):
    return [(d, i) for d, n in DATASETS for i in range(1, n + 1)] \
        if dataset == 'POOLED' else [(dataset, i) for i in range(1, 23 if dataset == 'REAL01' else 80)]


def case_metrics(index):
    per = {}
    for dom, n in DATASETS:
        for arm in ARMS:
            for case in range(1, n + 1):
                full = index[(dom, arm, case, 0)]
                dice = [float(index[(dom, arm, case, j)]['dice']) for j in range(1, 204)]
                iou = [float(index[(dom, arm, case, j)]['iou']) for j in range(1, 204)]
                per[(dom, arm, case, 'explicit_full')] = (
                    float(full['dice']), float(full['iou']))
                per[(dom, arm, case, 'all_203')] = (float(np.mean(dice)), float(np.mean(iou)))
    return per


def bootstrap(data):
    arr = np.asarray(data, dtype=np.float64)
    hard(arr.ndim == 1 and len(arr) >= 2 and np.isfinite(arr).all(),
         'Invalid case-level bootstrap observations')
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(arr), size=(REPS, len(arr)))
    bs = arr[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return float(arr.mean()), float(lo), float(hi)


def method_effects(base, corr):
    output = []
    for dom in ('REAL01', 'REAL02', 'POOLED'):
        cases = cases_for(dom)
        for arm in ARMS:
            for cond in CONDITIONS:
                dice_b = np.asarray([base[(d, arm, i, cond)][0] for d, i in cases])
                dice_c = np.asarray([corr[(d, arm, i, cond)][0] for d, i in cases])
                iou_b = np.asarray([base[(d, arm, i, cond)][1] for d, i in cases])
                iou_c = np.asarray([corr[(d, arm, i, cond)][1] for d, i in cases])
                dd, dlo, dhi = bootstrap(dice_c - dice_b)
                di, ilo, ihi = bootstrap(iou_c - iou_b)
                mb, mc = float(dice_b.mean()), float(dice_c.mean())
                output.append({'dataset': dom, 'arm': arm, 'condition': cond,
                    'n_cases': len(cases), 'baseline_dice': mb, 'corrected_dice': mc,
                    'delta_dice': dd, 'delta_dice_ci95_low': dlo, 'delta_dice_ci95_high': dhi,
                    'relative_dice_change_pct': (100*dd/mb if mb else ''),
                    'baseline_iou': float(iou_b.mean()),
                    'corrected_iou': float(iou_c.mean()), 'delta_iou': di,
                    'delta_iou_ci95_low': ilo, 'delta_iou_ci95_high': ihi})
    return output


def contrasts(base, corr):
    out = []
    for dom in ('REAL01', 'REAL02', 'POOLED'):
        cases = cases_for(dom)
        for cond in CONDITIONS:
            for version, group in (('baseline', base), ('T6_corrected', corr)):
                for left, right in (('CA16', 'B16'), ('B16', 'CLASSICAL'),
                                    ('CA16', 'CLASSICAL')):
                    dice_delta = [group[(d, left, i, cond)][0] - group[(d, right, i, cond)][0]
                                  for d, i in cases]
                    mean, lo, hi = bootstrap(dice_delta)
                    out.append({'dataset': dom, 'condition': cond, 'version': version,
                                'contrast': f'{left}-{right}', 'n_cases': len(cases),
                                'mean_delta_dice': mean, 'ci95_low': lo, 'ci95_high': hi,
                                'P_X2_rule': (str(bool(lo <= 0 <= hi or mean < .01))
                                              if (left, right) == ('CA16', 'B16') and cond=='all_203'
                                              else '')})
    return out


def verify_published_summaries(effects, contrasts):
    for folder, version in ((BASE, 'baseline'), (CORR, 'T6_corrected')):
        summary = read_csv(folder / 'real_summary.csv')
        hard(len(summary) == 12, 'Published real summary should contain 12 rows')
        eidx = {(r['dataset'], r['arm'], r['condition']): r for r in effects}
        for r in summary:
            key = (r['dataset'], r['arm'], r['condition'])
            hard(key[0] != 'POOLED' and key in eidx, 'Published summary key unknown')
            src = eidx[key]
            actual = ('baseline_dice', 'baseline_iou') if version == 'baseline' else (
                'corrected_dice', 'corrected_iou')
            hard(abs(float(r['mean_dice']) - src[actual[0]]) < 2e-12,
                 'Published Dice mismatch: ' + str((version, key)))
            hard(abs(float(r['mean_iou']) - src[actual[1]]) < 2e-12,
                 'Published IoU mismatch: ' + str((version, key)))
        stored = read_csv(folder / 'real_case_bootstrap.csv')
        hard(len(stored) == 9, 'Expected 9 published bootstrap contrasts')
        cmap = {(r['dataset'], r['version'], r['condition'], r['contrast']): r
                for r in contrasts}
        for r in stored:
            key = (r['dataset'], version, 'all_203', r['contrast'])
            hard(key in cmap, 'Unexpected bootstrap contrast: ' + str(key))
            b = cmap[key]
            for f in ('mean_delta_dice', 'ci95_low', 'ci95_high'):
                hard(abs(float(r[f]) - b[f]) < 2e-12,
                     'Bootstrap rerun mismatch ' + str((key, f)))
    compare = read_csv(CORR / 'baseline_vs_corrected.csv')
    hard(len(compare) == 12, 'Expected 12 stored baseline-vs-corrected rows')
    eidx = {(r['dataset'], r['arm'], r['condition']): r for r in effects}
    for r in compare:
        src = eidx[(r['dataset'], r['arm'], r['condition'])]
        for field, calc in (('baseline_dice', 'baseline_dice'),
                            ('T6_corrected_dice', 'corrected_dice'),
                            ('delta_corrected_minus_baseline', 'delta_dice'),
                            ('baseline_iou', 'baseline_iou'),
                            ('T6_corrected_iou', 'corrected_iou')):
            hard(abs(float(r[field]) - src[calc]) < 2e-12,
                 'Stored correction summary mismatch ' + str((field, r['dataset'], r['arm'])))
    print('X2D_T6_DIR_STATISTICAL_IDENTITY_PASS summary=12 bootstrap=9 comparisons=12 '
          'reps=10000 seed=0', flush=True)


def full_mask_rows(effects):
    lookup = {(e['dataset'], e['arm'], e['condition']): e for e in effects}
    out = []
    for dom in ('REAL01', 'REAL02', 'POOLED'):
        for arm in ARMS:
            full = lookup[(dom, arm, 'explicit_full')]
            masks = lookup[(dom, arm, 'all_203')]
            out.append({'dataset': dom, 'arm': arm,
                        'baseline_full_minus_masked': full['baseline_dice'] - masks['baseline_dice'],
                        'corrected_full_minus_masked': full['corrected_dice'] - masks['corrected_dice'],
                        'baseline_full_dice': full['baseline_dice'],
                        'corrected_full_dice': full['corrected_dice'],
                        'baseline_masked_mean_dice': masks['baseline_dice'],
                        'corrected_masked_mean_dice': masks['corrected_dice']})
    return out


def fnum(x):
    return f'{float(x):.6f}'


def mark_ci(mean, lo, hi):
    return f'{mean:+.6f} [{lo:+.6f}, {hi:+.6f}]'


def render_report(effects, contrasts_rows, fullmask, identity, bp, cp, xp, lp, g2):
    by = {(r['dataset'], r['arm'], r['condition']): r for r in effects}
    ctr = {(r['dataset'], r['condition'], r['version'], r['contrast']): r
           for r in contrasts_rows}
    text = [
        '# EIT_EAG X2D-T6: Final Scientific Report to Claude Director', '',
        '**Date:** 13 November 2026',
        '**Experiment:** 16-electrode adjacent/adjacent EIT, 208 measurements',
        '**Scientific classification:** Post hoc exploratory, seed 42 only',
        '**Requested Director action:** Review the layout correction, accept technical completion, and delimit scientific claims.', '',
        '## 1. Objective', '',
        'Quantify the effect of a demonstrable MATLAB/HDF5 image-axis transpose on real-domain ',
        'reconstruction performance of frozen B16 and CA16 seed-42 checkpoints. Compare frozen X2 ',
        'baseline, T6-transposed network predictions and unchanged EIDORS one-step classical outputs ',
        'for REAL01 cases 01–22 and REAL02 cases 01–79. Preserve the original preregistration and all frozen artifacts.', '',
        '## 2. Independent basis for the correction', '',
        '- The original simulation-only EIDORS/renderGT frame diagnostic returned `FRAME_OK`, T1,',
        '  mean Dice **0.941879** and best-transform margin **0.657891** over 200 synthetic phantoms.',
        '- Subsequent independent MATLAB-to-Python HDF5 label-layout testing found exact identity in **0/200** samples',
        '  and exact T6 transpose match in **200/200** samples at **both 64 × 64 and 256 × 256**.',
        '- T6 is matrix transpose, `prediction.T`, and was selected based on simulation data-layout',
        '  evidence, not by optimizing real-label Dice.',
        '- The corrected evaluation changes only the network class-label frame after frozen inference.',
        '  R1 input processing, checkpoints, masks, real GT, classical inversion and bootstrap rule are unchanged.', '',
        '## 3. Execution and provenance', '',
        f'- Frozen network score identities validated: **{identity["network_rows"]:,}** rows.',
        f'- Classical score rows preserved byte-for-byte in their CSV dictionaries: **{identity["classical_unchanged_rows"]:,}** rows.',
        '- Independent full-data T6 identity comparisons with X2D Stage 3: **202/202**.',
        '- Corrected output comprises 101 cases × 204 conditions × 3 methods = **61,812 rows**.',
        '- Both corrected evaluator and recovery audits previously passed SHA256 verification: **219 inputs and 7 outputs**.',
        '- This additional report generator independently reverified original/corrected output hashes,',
        '  all case-condition keys, per-case means, published bootstrap values, and classical invariance.',
        '- No data from REAL01 23–35 or any `EvaluationData` path were opened by this reporting script.',
        '- The original X2D Stage 4 remains immutable and recorded as SKIPPED. This is a new post hoc recovery branch.', '',
        '## 4. Simulation gate retained from original X2 (not rerun)', '',
        '| Arm | Seed | Full KTC | Spearman(score, k) | G2 |',
        '|---|---:|---:|---:|---|'
    ]
    for r in g2:
        text.append(f"| {r['arm']} | {r['seed']} | {fnum(r['full_ktc'])} | {fnum(r['spearman_score_k'])} | {r['G2_pass']} |")
    text += ['', 'The simulation score is not a corrected real-domain Dice score.', '',
             '## 5. Real Dice and IoU: frozen baseline versus T6', '',
             '| Dataset | Arm | Condition | Baseline Dice | T6 Dice | ΔDice | 95% paired CI for ΔDice | Baseline IoU | T6 IoU | ΔIoU |',
             '|---|---|---|---:|---:|---:|---|---:|---:|---:|']
    for dom in ('REAL01', 'REAL02', 'POOLED'):
        for arm in ARMS:
            for cond in CONDITIONS:
                r = by[(dom, arm, cond)]
                text.append(f"| {dom} | {arm} | {cond} | {fnum(r['baseline_dice'])} | "
                            f"{fnum(r['corrected_dice'])} | {r['delta_dice']:+.6f} | "
                            f"[{r['delta_dice_ci95_low']:+.6f}, {r['delta_dice_ci95_high']:+.6f}] | "
                            f"{fnum(r['baseline_iou'])} | {fnum(r['corrected_iou'])} | "
                            f"{r['delta_iou']:+.6f} |")
    text += ['', 'The 95% intervals above use a paired, 10,000-resample, case-level percentile bootstrap',
             '(seed 0), with each case averaged across the 203 masks before resampling. For explicit_full',
             'each case contributes one observation. These intervals do not characterize training-seed uncertainty.', '',
             '## 6. Network-versus-classical comparisons, matched cases', '',
             '| Dataset | Condition | Contrast | Baseline ΔDice [95% CI] | T6 ΔDice [95% CI] |',
             '|---|---|---|---|---|']
    for dom in ('REAL01', 'REAL02', 'POOLED'):
        for cond in CONDITIONS:
            for contrast in ('B16-CLASSICAL', 'CA16-CLASSICAL'):
                old = ctr[(dom, cond, 'baseline', contrast)]
                new = ctr[(dom, cond, 'T6_corrected', contrast)]
                text.append(f"| {dom} | {cond} | {contrast} | "
                            f"{mark_ci(old['mean_delta_dice'], old['ci95_low'], old['ci95_high'])} | "
                            f"{mark_ci(new['mean_delta_dice'], new['ci95_low'], new['ci95_high'])} |")
    text += ['', 'Negative contrast values favor classical EIDORS. The original classical score rows are unchanged.', '',
             '## 7. Contact-drift augmentation P-X2: baseline and corrected', '',
             '| Dataset | Version | CA16 − B16 ΔDice | Paired 95% CI | Original rule |',
             '|---|---|---:|---|---|']
    for dom in ('REAL01', 'REAL02', 'POOLED'):
        for version in VERSIONS:
            r = ctr[(dom, 'all_203', version, 'CA16-B16')]
            text.append(f"| {dom} | {version} | {r['mean_delta_dice']:+.6f} | "
                        f"[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] | {r['P_X2_rule']} |")
    text += ['', 'P-X2 originally declares rule support when the 95% CI spans zero OR mean(CA16−B16) is below +0.01.',
             'This rule must not be equated with equivalence or noninferiority. P-X2 remains exploratory',
             'because the three-seed preregistered experiment was reduced to one seed.', '',
             '## 8. Full-data versus 203-mask behavior', '',
             '| Dataset | Arm | Baseline full − mask Dice | T6 full − mask Dice |',
             '|---|---|---:|---:|']
    for r in fullmask:
        text.append(f"| {r['dataset']} | {r['arm']} | "
                    f"{r['baseline_full_minus_masked']:+.6f} | {r['corrected_full_minus_masked']:+.6f} |")
    text += ['', 'The 203-mask mean includes the canonical k=0 mask; it is not an independent dataset.',
             'The table is descriptive; it cannot diagnose input normalization without further label-free evidence.', '',
             '## 9. Interpretation and limits', '']
    for dom in ('REAL01', 'REAL02'):
        for arm in ('B16', 'CA16'):
            full = by[(dom, arm, 'explicit_full')]
            masked = by[(dom, arm, 'all_203')]
            t6v = masked['corrected_dice']
            classic = by[(dom, 'CLASSICAL', 'all_203')]['corrected_dice']
            outcome = 'exceeds' if t6v > classic else ('equals' if abs(t6v-classic) <= 1e-12 else 'remains below')
            text.append(f"- **{dom} {arm}:** after T6, mean Dice over 203 masks is **{t6v:.6f}**, "
                        f"which **{outcome}** classical Dice **{classic:.6f}**; "
                        f"full-data Dice changes from {full['baseline_dice']:.6f} to {full['corrected_dice']:.6f}.")
    text += ['', '- A confirmed label-axis/data-layout mismatch explains why the previously evaluated',
             '  network predictions were scored in the incorrect orientation. A corrected result does not',
             '  by itself prove perfect sim-to-real generalization or absence of any separate voltage-domain gap.',
             '- No GT-driven transform search was used to choose the fix; nonetheless, diagnostic discovery',
             '  and correction happened after original X2 results were inspected.',
             '- All results involve phantoms, not patient-level validation.',
             '- Case bootstrap variation does not capture the omitted training seeds (43 and 44).',
             '- P-X1 and P-X3 original synthetic tests were not changed or rerun by the correction.',
             '- Original preregistration V1 and its uncorrected report remain preserved.', '',
             '## 10. Director decisions requested', '',
             '1. Accept X2D-T6 as technically complete and hash-audited, with the single post-inference',
             '   transpose justified by independent simulation-only MATLAB/HDF5 proof.',
             '2. Approve reporting the corrected real scores as a separate **post hoc exploratory correction**',
             '   rather than silently replacing the historical X2 report.',
             '3. Review whether residual gaps between corrected networks and classical EIDORS justify',
             '   an independently preregistered follow-up study. Do not modify current checkpoints.',
             '4. Confirm that X2 PREREG V1 remains **incomplete as a confirmatory three-seed experiment**.', '',
             '## 11. Audit sources and reproducibility', '',
             f'- Original X2 provenance SHA256: `{sha(BASE / "provenance.json")}`.',
             f'- Corrected X2D-T6 provenance SHA256: `{sha(CORR / "provenance.json")}`.',
             f'- Independent simulation label-layout provenance SHA256: `{sha(LAYOUT / "provenance.json")}`.',
             f'- Original X2D diagnostic provenance SHA256: `{sha(DIA / "provenance.json")}`.',
             f'- Original X2 report SHA256: `{sha(ROOT / "05_reports/X2_16EL_RESULTS_s42_EXPLORATORY.md")}`.',
             f'- Corrected evaluator report SHA256: `{sha(ROOT / "05_reports/X2D_T6_LAYOUT_CORRECTED_EXPLORATORY.md")}`.',
             '- This Director report is generated solely from frozen score tables and their provenance.',
             '- Source score files, corrected tables and all frozen files remain unchanged.', ''
             ]
    return '\n'.join(text)


def run():
    bp, cp, xp, lp = verify_inputs(verify_hashes=True)
    oldrows = read_csv(BASE / 'real_scores.csv')
    newrows = read_csv(CORR / 'real_scores_corrected.csv')
    baseline = index_scores(oldrows, 'X2 original')
    corrected = index_scores(newrows, 'X2D T6')
    identity = verify_score_identity(baseline, corrected)
    a = case_metrics(baseline)
    b = case_metrics(corrected)
    effects = method_effects(a, b)
    contrasts_rows = contrasts(a, b)
    verify_published_summaries(effects, contrasts_rows)
    full = full_mask_rows(effects)
    g2 = read_csv(BASE / 'g2.csv')
    hard(len(g2)==2 and {r['arm'] for r in g2}=={'B16','CA16'}, 'G2 row count/arm')
    for r in g2:
        hard(int(r['seed'])==42 and r['G2_pass'].strip().lower()=='true', 'G2 identity')
    report = render_report(effects, contrasts_rows, full, identity, bp, cp, xp, lp, g2)
    # The analysis is fully computed before the exclusive output directory is created.
    hard(not OUT.exists() and not REPORT.exists(), 'Outputs appeared while computing')
    OUT.mkdir(parents=False, exist_ok=False)
    atomic_csv(OUT / 'method_correction_effect.csv', effects)
    atomic_csv(OUT / 'paired_method_contrasts.csv', contrasts_rows)
    atomic_csv(OUT / 'full_vs_mask.csv', full)
    context = {'status': 'X2D_T6_DIRECTOR_ANALYSIS_COMPLETE',
               'scientific_status': 'EXPLORATORY_POST_HOC_SINGLE_SEED',
               'seed': 42, 'bootstrap_replicates': REPS, 'bootstrap_seed': BOOT_SEED,
               'models': ['B16','CA16'], 'classical_unchanged': True,
               'n_cases': 101, 'n_conditions': 204, 'n_rows': 61812,
               'frozen_identity': identity,
               'method_correction_effect': effects,
               'paired_method_contrasts': contrasts_rows,
               'full_vs_mask': full}
    atomic_json(OUT / 'numeric_summary.json', context)
    atomic_bytes(REPORT, report.encode('utf-8'))
    output_files = [OUT / 'method_correction_effect.csv', OUT / 'paired_method_contrasts.csv',
                    OUT / 'full_vs_mask.csv', OUT / 'numeric_summary.json', REPORT]
    input_files = [BASE / 'provenance.json', CORR / 'provenance.json',
                   LAYOUT / 'provenance.json', DIA / 'provenance.json',
                   BASE / 'real_scores.csv', CORR / 'real_scores_corrected.csv',
                   BASE / 'real_summary.csv', CORR / 'real_summary.csv',
                   BASE / 'real_case_bootstrap.csv', CORR / 'real_case_bootstrap.csv',
                   CORR / 'baseline_vs_corrected.csv', BASE / 'g2.csv',
                   ROOT / '05_reports/X2_16EL_RESULTS_s42_EXPLORATORY.md',
                   ROOT / '05_reports/X2D_T6_LAYOUT_CORRECTED_EXPLORATORY.md', SCRIPT]
    p = {'status':'X2D_T6_DIRECTOR_AUDIT_COMPLETE',
         'scientific_status':'EXPLORATORY_POST_HOC_SINGLE_SEED',
         'n_cases':101, 'n_conditions':204, 'n_methods':3,
         'baseline_rows':61812, 'corrected_rows':61812,
         'network_rows':41208, 'classical_rows_unchanged':20604,
         'data_access': 'DERIVED_SCORE_CSV_ONLY',
         'training_performed':False, 'inference_performed':False,
         'original_results_modified':False, 'gt_loaded':False,
         'real01_cases_23_35_loaded':False, 'evaluationdata_accessed':False,
         'bootstrap_replicates':REPS, 'bootstrap_seed':BOOT_SEED,
         'input_sha256': {f.relative_to(ROOT).as_posix(): sha(f) for f in input_files},
         'output_sha256': {f.relative_to(ROOT).as_posix(): sha(f) for f in output_files}}
    atomic_json(OUT / 'provenance.json', p)
    print('X2D_T6_DIR_REPORT_SHA256=' + sha(REPORT), flush=True)
    print('X2D_T6_DIR_PROVENANCE_SHA256=' + sha(OUT / 'provenance.json'), flush=True)
    print('X2D_T6_DIR_COMPLETE rows=61812 network=41208 classical_unchanged=20604 '
          'bootstrap=10000 inference=0', flush=True)
    print('X2D_T6_DIR_REPORT_PATH=' + str(REPORT), flush=True)
    return 0


def audit():
    hard(OUT.is_dir() and REPORT.is_file(), 'Director report missing')
    p = read_json(OUT / 'provenance.json')
    hard(p['status']=='X2D_T6_DIRECTOR_AUDIT_COMPLETE' and
         p['scientific_status']=='EXPLORATORY_POST_HOC_SINGLE_SEED' and
         p['inference_performed'] is False and p['training_performed'] is False and
         p['original_results_modified'] is False and p['gt_loaded'] is False,
         'Director provenance invalid')
    for key, value in p['input_sha256'].items():
        hard(sha(key)==value, 'Director input hash mismatch '+key)
    for key, value in p['output_sha256'].items():
        hard(sha(key)==value, 'Director output hash mismatch '+key)
    hard(len(read_csv(OUT / 'method_correction_effect.csv'))==18, 'Method effects count')
    hard(len(read_csv(OUT / 'paired_method_contrasts.csv'))==36, 'Contrasts count')
    hard(len(read_csv(OUT / 'full_vs_mask.csv'))==9, 'Full mask rows count')
    print(f'X2D_T6_DIR_HASH_PASS inputs={len(p["input_sha256"])} '
          f'outputs={len(p["output_sha256"])}', flush=True)
    print('X2D_T6_DIR_FINAL_AUDIT_PASS', flush=True)


def self_test():
    old = {}
    new = {}
    for dom, n in DATASETS:
        for arm in ARMS:
            for i in range(1, n+1):
                for cond in range(204):
                    key = (dom, arm, i, cond)
                    old[key] = {'dataset':dom,'arm':arm,'case':str(i),'condition':str(cond),
                                'seed':str(0 if arm=='CLASSICAL' else 42),
                                'dice':'0.4','iou':'0.25','mask_id':'FULL' if cond==0 else 'MASK',
                                'k':'0','class_correct_dice':''}
                    newer = dict(old[key])
                    if arm!='CLASSICAL':
                        newer['dice']='0.6'
                        newer['iou']='0.42857142857142855'
                    new[key] = newer
    assert verify_score_identity(old,new)['classical_unchanged_rows']==20604
    a=case_metrics(old)
    b=case_metrics(new)
    ef=method_effects(a,b)
    ctr=contrasts(a,b)
    hard(len(ef)==18 and len(ctr)==36,'Self-test output length')
    for r in ef:
        if r['arm']=='CLASSICAL':
            hard(abs(r['delta_dice'])<1e-15,'Self-test classical changed')
        else:
            hard(abs(r['delta_dice']-0.2)<1e-14,'Self-test T6 effect')
    print('X2D_T6_DIR_SELF_TEST_PASS rows=61812 effects=18 contrasts=36 '
          'source_files_not_opened=True', flush=True)


def main():
    ap = argparse.ArgumentParser()
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument('--self-test', action='store_true')
    modes.add_argument('--preflight', action='store_true')
    modes.add_argument('--run', action='store_true')
    modes.add_argument('--audit', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.preflight:
        verify_inputs(verify_hashes=True)
        print('X2D_T6_DIR_PREFLIGHT_PASS original_outputs_untouched=True '
              'no_GT_access=True no_new_outputs=True', flush=True)
    elif args.run:
        run()
    else:
        audit()


if __name__ == '__main__':
    main()
