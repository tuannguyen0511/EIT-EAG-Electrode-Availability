#!/usr/bin/env python3
"""X2D T6 report/provenance finalization, no rerun of inference.

Recovery is allowed ONLY after frozen R1 produced all six corrected CSV files,
passed its 41,208/202/20,604 identity gate, and failed at the report writer's
unbound local `c`. This script never edits R1, X1, X2, X2D, or checkpoints.

Usage:
    python -B -u 03_scripts/22f_x2d_T6_finalize_recovery.py --self-test
    python -B -u 03_scripts/22f_x2d_T6_finalize_recovery.py --preflight
    python -B -u 03_scripts/22f_x2d_T6_finalize_recovery.py --finalize
    python -B -u 03_scripts/22f_x2d_T6_finalize_recovery.py --audit
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / '03_scripts'
CORRECTED = ROOT / '04_runs/EAG_X2D/corrected'
REPORT = ROOT / '05_reports/X2D_T6_LAYOUT_CORRECTED_EXPLORATORY.md'
LOG = ROOT / '05_reports/X2D_T6_console.log'
LEGACY = SCRIPTS / '22e_x2d_T6_corrected_eval.py'
AMEND = ROOT / '05_reports/X2D_T6_FINALIZATION_RECOVERY_AMENDMENT.md'
SOURCE = SCRIPTS / '22f_x2d_T6_finalize_recovery.py'
ORIGINAL_SHA = '6af4879ba0a8ff583b916f337d5460ee4486b2d1df83df8ff17c666f20144f32'
SUCCESS_MARKER = 'X2D_T6_FROZEN_IDENTITY_PASS predictions=41208 full_T6=202 classical_unchanged=20604'
EXPECTED_CSV = {
    'real_scores_corrected.csv',
    'real_summary.csv',
    'real_detailed_summary.csv',
    'real_oed_descriptive.csv',
    'real_case_bootstrap.csv',
    'baseline_vs_corrected.csv',
}


def hard(condition, message):
    if not bool(condition):
        raise RuntimeError('X2D_T6_RECOVERY_HARD_STOP: ' + message)


def sha(path):
    path = Path(path)
    hard(path.is_file(), 'Missing file: ' + str(path))
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    hard(spec is not None and spec.loader is not None, 'Cannot import ' + str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def base_gate(include_report=False):
    hard(SOURCE.is_file() and SOURCE.resolve() == (SCRIPTS / SOURCE.name).resolve(),
         'Recovery script not installed at canonical path')
    hard(sha(LEGACY) == ORIGINAL_SHA, 'R1 original SHA256 mismatch')
    hard(AMEND.is_file(), 'Recovery amendment not installed')
    hard(CORRECTED.is_dir(), 'Missing incomplete corrected run')
    hard(LOG.is_file(), 'Missing original console log')
    log = LOG.read_text('utf-8', errors='replace')
    hard(log.count(SUCCESS_MARKER) == 1, 'R1 frozen identity gate not found exactly once')
    hard("NameError: name 'c' is not defined" in log and 'render_report' in log,
         'Unexpected R1 failure; do not finalize')
    existing = {p.name for p in CORRECTED.iterdir() if p.is_file()}
    if include_report:
        hard(existing == EXPECTED_CSV | {'provenance.json'},
             'Corrected output set invalid after finalization: ' + str(existing))
        hard(REPORT.is_file(), 'Completed report missing')
    else:
        hard(existing == EXPECTED_CSV,
             'Expected exactly six completed corrected CSVs, found: ' + str(existing))
        hard(not REPORT.exists(), 'Report already exists; never overwrite')
    return log


def read_csv(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def keys_and_coverage(rows):
    hard(len(rows) == 101 * 204 * 3, 'Corrected real-score row count is not 61,812')
    counts = Counter()
    found = set()
    for row in rows:
        dom, arm = row['dataset'], row['arm']
        case, cond = int(row['case']), int(row['condition'])
        hard(dom in ('REAL01', 'REAL02') and arm in ('B16', 'CA16', 'CLASSICAL'),
             'Unexpected dataset/arm')
        hard(1 <= case <= (22 if dom == 'REAL01' else 79) and 0 <= cond <= 203,
             'Out-of-scope case or condition')
        key = (dom, arm, case, cond)
        hard(key not in found, 'Duplicate corrected key ' + str(key))
        found.add(key)
        counts[(dom, arm)] += 1
        hard(int(row['seed']) == (0 if arm == 'CLASSICAL' else 42),
             'Unexpected seed in corrected output')
        for metric in ('dice', 'iou'):
            value = float(row[metric])
            hard(math.isfinite(value) and 0 <= value <= 1,
                 'Invalid corrected ' + metric + ' for ' + str(key))
    for dom, n in (('REAL01', 22), ('REAL02', 79)):
        for arm in ('B16', 'CA16', 'CLASSICAL'):
            hard(counts[(dom, arm)] == n * 204,
                 'Incomplete case/mask coverage for ' + str((dom, arm)))
    return found


def compare_values(stored, generated, label, tolerance=2e-12):
    hard(len(stored) == len(generated), label + ': row count mismatch')
    for i, (lhs, rhs) in enumerate(zip(stored, generated)):
        hard(set(lhs) == set(rhs), f'{label} row {i}: field mismatch')
        for key in lhs:
            a, b = str(lhs[key]), str(rhs[key])
            if a == b:
                continue
            try:
                fa, fb = float(a), float(b)
            except (ValueError, TypeError):
                raise RuntimeError(f'X2D_T6_RECOVERY_HARD_STOP: {label} row {i}, field {key}: {a!r} != {b!r}')
            hard(math.isfinite(fa) and math.isfinite(fb) and
                 abs(fa - fb) <= tolerance * max(1.0, abs(fa), abs(fb)),
                 f'{label} row {i}, field {key}: {a} != {b}')


def collect_all_inputs(r1):
    """Hash all inputs named in R1's original verification/evaluation contract.

    No GT arrays are parsed and no forbidden REAL01 cases are opened.
    """
    for rel, digest in r1.KNOWN.items():
        r1.record(rel, digest)
    r1.record(LEGACY, ORIGINAL_SHA)
    r1.record(SOURCE)
    r1.record(AMEND)
    r1.record(LOG)
    xp = r1.json_read(r1.X2D / 'provenance.json')
    hard(xp.get('status') == 'X2D_DIAGNOSTIC_COMPLETE' and
         xp.get('stage1_frame_verdict') == 'FRAME_OK' and
         xp.get('stage4') == 'SKIPPED_NO_LABEL_FREE_BUG' and
         xp.get('training_performed') is False and
         xp.get('frozen_files_modified') is False,
         'Original X2D provenance/state changed')
    frame = r1.json_read(r1.X2D / 'frame_stage.json')
    hard(frame.get('verdict') == 'FRAME_OK' and frame.get('best_transform') == 1,
         'Simulation frame proof invalid')
    r1.record(r1.X2D / 'frame_test.csv', frame['frame_test_csv_sha256'])
    lp = r1.json_read(r1.LAYOUT / 'provenance.json')
    hard(lp.get('verdict') == 'SIM_TRAIN_LABEL_HDF5_TRANSPOSE_CONFIRMED' and
         lp.get('n_samples') == 200 and lp.get('real_labels_accessed') is False and
         lp.get('transformation') == 'T6_TRANSPOSE',
         'Independent simulation-only T6 proof no longer valid')
    for res in ('64', '256'):
        q = lp['resolutions'][res]
        hard(int(q['T6_exact_count']) == 200 and int(q['sample_count']) == 200 and
             int(q['identity_exact_count']) == 0 and
             abs(float(q['T6_mean_object_dice']) - 1) < 1e-12,
             'SIM label-layout identity invalid for resolution ' + res)
    for key, digest in lp['output_sha256'].items():
        r1.record(key, digest)
    for item in ('matlab_export.json', 'layout_results.csv',
                 'matlab_gt64_rowmajor.bin', 'matlab_gt256_rowmajor.bin'):
        r1.record(r1.LAYOUT / item)
    baseprov = r1.json_read(r1.BASE / 'provenance.json')
    hard(baseprov.get('status') == 'X2E_EXPLORATORY_S42_COMPLETE' and
         {(x['arm'], int(x['seed'])) for x in baseprov['models']} ==
         {('B16', 42), ('CA16', 42)},
         'X2 baseline model provenance mismatch')
    for arm, digest in r1.STATES.items():
        s = r1.json_read(r1.ROOT / f'04_runs/EAG_X2_{arm}_s42/status.json')
        hard(s.get('status') == 'X2T_PASS' and s.get('test_accessed') is False and
             s.get('best_sha256') == digest and int(s['seed']) == 42,
             'Frozen training checkpoint metadata changed for ' + arm)
        r1.record(r1.ROOT / f'04_runs/EAG_X2_{arm}_s42/manifest.json')
        r1.record(r1.ROOT / f'04_runs/EAG_X2_{arm}_s42/best.pt', digest)
    for csvname in ('real_scores.csv', 'real_summary.csv'):
        r1.record(r1.BASE / csvname, baseprov['files_sha256'][csvname])
    for name in ('real_dihedral_descriptive.csv', 'real_dihedral_summary.csv'):
        r1.record(r1.X2D / name, xp['output_sha256'][name])
    for relative in ('04_runs/EAG_X1/masks16.npz',
                     '04_runs/EAG_X1/mask_battery_16.json',
                     '04_runs/EAG_X1/oed16.csv',
                     '04_runs/EAG_X1/Uref16.mat',
                     '04_runs/EAG_X1/protocol16.mat',
                     '02_data_sim/SIM_16EL_V1/manifest.csv',
                     '02_data_sim/SIM_16EL_V1/split.csv',
                     '01_data_real/REAL01_TBD/V_diff_Practical_208.mat'):
        r1.record(relative)
    # The original inference read permitted 22+79 cases only. Record their hashes.
    for i in range(1, 23):
        r1.record(f'01_data_real/REAL01_TBD/{i:02d}.mat')
        r1.record(f'01_data_real/REAL01_TBD/_debug_manual_gt/case_{i:02d}/gt_mask_64.csv')
    for i in range(1, 80):
        r1.record(f'01_data_real/REAL02_Deng_79/eit_real_{i:02d}.mat')
    import csv as _csv
    with (r1.ROOT / '02_data_sim/SIM_16EL_V1/manifest.csv').open(newline='', encoding='utf-8-sig') as f:
        manifest = list(_csv.DictReader(f))
    hard(len(manifest) == 52, 'SIM manifest count mismatch')
    for idx in range(51):  # TRAIN 0..49 + VAL 50. Never open TEST chunk_051.
        row = manifest[idx]
        hard(row['file'] == f'chunk_{idx:03d}.mat', 'SIM manifest order changed')
        r1.record(r1.ROOT / '02_data_sim/SIM_16EL_V1' / row['file'], row['sha256'])
    return lp


def original_result_integrity(r1, c, e):
    """Verify complete R1 CSVs and recompute statistics without model inference."""
    r1.record(r1.RUN / 'real_scores_corrected.csv')
    rows = read_csv(CORRECTED / 'real_scores_corrected.csv')
    keys_and_coverage(rows)
    baseidx, classics = r1.baseline_rows()
    corrected = {(r['dataset'], r['arm'], int(r['case']), int(r['condition'])): r for r in rows}
    hard(len(corrected) == 61812, 'Corrected row map missing entries')
    class_n = 0
    net_n = 0
    for key, original in baseidx.items():
        hard(key in corrected, 'Missing corrected key: ' + str(key))
        new = corrected[key]
        if key[1] == 'CLASSICAL':
            hard(new == original, 'Classical row changed ' + str(key))
            class_n += 1
        else:
            hard(set(new) == set(original), 'Changed network row schema ' + str(key))
            for fld in original:
                if fld not in ('dice', 'iou', 'class_correct_dice'):
                    hard(new[fld] == original[fld],
                         'Nonprediction field changed ' + str(key) + ':' + fld)
            net_n += 1
    hard(class_n == 20604 and net_n == 41208, 'Frozen baseline row identity mismatch')
    t6full = r1.stage3_scores()
    n_full = 0
    for (dom, arm, case), reference in t6full.items():
        actual = corrected[(dom, arm, case, 0)]
        for metric in ('dice', 'iou'):
            hard(abs(float(actual[metric]) - float(reference[metric])) < 1e-12,
                 'Full-data T6 identity differs: ' + str((dom, arm, case, metric)))
        n_full += 1
    hard(n_full == 202, 'Expected exactly 202 full-data T6 references')
    print(f'X2D_T6_RECOVERY_FROZEN_IDENTITY_PASS predictions={net_n} '
          f'full_T6={n_full} classical_unchanged={class_n}', flush=True)

    info, masks, seen = c.battery()
    hard(masks.shape == (203, 208), 'Frozen mask shape invalid')
    oed = r1.csv_read(r1.ROOT / '04_runs/EAG_X1/oed16.csv')
    hard(len(oed) == 203 and all(a['mask_id'] == b['mask_id'] for a, b in zip(info, oed)),
         'Frozen OED mask ordering mismatch')
    boots = r1.calc_bootstrap(c, rows)
    summaries, detailed, oedrows = r1.make_summaries(c, e, rows, info, seen, oed)
    old_summary = r1.csv_read(r1.BASE / 'real_summary.csv')
    old_by = {(q['dataset'], q['arm'], q['condition']): q for q in old_summary}
    comparisons = []
    for rec in summaries:
        old = old_by[(rec['dataset'], rec['arm'], rec['condition'])]
        original_dice, corrected_dice = float(old['mean_dice']), float(rec['mean_dice'])
        old_iou, corrected_iou = float(old['mean_iou']), float(rec['mean_iou'])
        comparisons.append({'dataset': rec['dataset'], 'arm': rec['arm'],
                            'condition': rec['condition'], 'baseline_dice': original_dice,
                            'T6_corrected_dice': corrected_dice,
                            'delta_corrected_minus_baseline': corrected_dice - original_dice,
                            'baseline_iou': old_iou, 'T6_corrected_iou': corrected_iou})
        if rec['arm'] == 'CLASSICAL':
            hard(abs(original_dice - corrected_dice) <= 1e-12 and
                 abs(old_iou - corrected_iou) <= 1e-12,
                 'Classical summary differs from X2 baseline')

    for name, computed in (
        ('real_summary.csv', summaries),
        ('real_detailed_summary.csv', detailed),
        ('real_oed_descriptive.csv', oedrows),
        ('real_case_bootstrap.csv', boots),
        ('baseline_vs_corrected.csv', comparisons),
    ):
        stored = read_csv(CORRECTED / name)
        compare_values(stored, computed, name)
        r1.record(CORRECTED / name)
        print(f'X2D_T6_RECOVERY_TABLE_PASS file={name} rows={len(stored)}', flush=True)

    return boots, summaries, comparisons, net_n


def self_test():
    rows = []
    for dataset, n in (('REAL01', 22), ('REAL02', 79)):
        for arm in ('B16', 'CA16', 'CLASSICAL'):
            for case in range(1, n + 1):
                for ci in range(204):
                    rows.append({'dataset': dataset, 'arm': arm, 'case': str(case),
                                 'condition': str(ci), 'seed': '0' if arm == 'CLASSICAL' else '42',
                                 'dice': '0.5', 'iou': '0.333333333333'})
    keys = keys_and_coverage(rows)
    hard(len(keys) == 61812, 'Synthetic coverage test failed')
    compare_values([{'a': '0.1', 'b': 'PASS'}], [{'a': 0.1, 'b': 'PASS'}], 'test')
    print('X2D_T6_RECOVERY_SELF_TEST_PASS expected_rows=61812', flush=True)


def finalize():
    base_gate(include_report=False)
    r1 = load_module(LEGACY, 'eit_x2d_t6_r1_for_report_recovery')
    hard(r1.ROOT.resolve() == ROOT.resolve() and r1.RUN.resolve() == CORRECTED.resolve()
         and r1.REPORT.resolve() == REPORT.resolve(), 'R1 canonical paths changed')
    layout = collect_all_inputs(r1)
    c = r1.import_frozen('03_scripts/21_x2_common.py', 'x2d_t6_recovery_common')
    e = r1.import_frozen('03_scripts/21c_x2_evaluate_s42.py', 'x2d_t6_recovery_evaluator')
    c.verify(prereq_real=True, test=False)  # verifies hashes, but never loads test chunk or GT
    boots, summaries, comparisons, identity_count = original_result_integrity(r1, c, e)
    hard(not REPORT.exists() and not (CORRECTED / 'provenance.json').exists(),
         'Concurrent completion detected')
    # R1 report renderer has exactly one unbound symbol `c`; supply immutable
    # common module as a module-scope reference, WITHOUT editing the R1 file.
    r1.c = c
    r1.render_report(boots, summaries, comparisons, identity_count, layout)
    hard(REPORT.is_file(), 'Report not written by frozen R1 renderer')
    outs = {p.relative_to(ROOT).as_posix(): r1.sha(p)
            for p in sorted(CORRECTED.iterdir()) if p.is_file()}
    hard(set(p.name for p in CORRECTED.iterdir() if p.is_file()) == EXPECTED_CSV,
         'Corrected six-CSV output set changed while writing report')
    outs[REPORT.relative_to(ROOT).as_posix()] = r1.sha(REPORT)
    # Exclude generated CSV outputs from the input set; they are recorded as outputs.
    ins = {key: digest for key, digest in r1.INP.items()
           if not key.startswith('04_runs/EAG_X2D/corrected/') and
           key != REPORT.relative_to(ROOT).as_posix()}
    prov = {
        'status': 'X2D_T6_CORRECTED_EXPLORATORY_COMPLETE',
        'scientific_status': 'EXPLORATORY_POST_HOC_SINGLE_SEED',
        'label': 'X2-R1 corrected after label-free bug finding',
        'single_fix': 'T6_TRANSPOSE_OF_NETWORK_CLASS_PREDICTIONS_ONLY',
        'trigger': 'SIM_TRAIN_LABEL_HDF5_TRANSPOSE_CONFIRMED_200_OF_200_BOTH_RESOLUTIONS',
        'transform': 'T6_TRANSPOSE',
        'baseline_frame_verdict': 'FRAME_OK_T1',
        'no_transform_chosen_using_real_labels': True,
        'n_cases': 101, 'n_conditions': 204, 'masks': 203, 'seed': 42,
        'models': ['B16', 'CA16'], 'network_frozen_identity_rows': 41208,
        'full_T6_X2D_identity_rows': 202, 'classical_frozen_rows': 20604,
        'classical_unchanged': True, 'training_performed': False,
        'checkpoint_changed': False, 'r1_changed': False,
        'original_evaluation_changed': False, 'frozen_files_modified': False,
        'real01_cases_23_35_loaded': False, 'evaluationdata_accessed': False,
        'recovery_mode': 'REPORT_AND_PROVENANCE_ONLY_NO_INFERENCE',
        'recovery_cause': "R1 render_report NameError: name 'c' is not defined",
        'original_evaluator_sha256': ORIGINAL_SHA,
        'original_success_gate_in_console_log': SUCCESS_MARKER,
        'input_sha256': dict(sorted(ins.items())),
        'output_sha256': dict(sorted(outs.items())),
    }
    c.atomic_json(CORRECTED / 'provenance.json', prov)
    print('X2D_T6_RECOVERY_REPORT_SHA256=' + r1.sha(REPORT), flush=True)
    print('X2D_T6_RECOVERY_PROVENANCE_SHA256=' + r1.sha(CORRECTED / 'provenance.json'), flush=True)
    print('X2D_T6_RECOVERY_COMPLETE mode=REPORT_AND_PROVENANCE_ONLY '
          'inference=0 rows=61812 classical_unchanged=20604', flush=True)


def audit():
    base_gate(include_report=True)
    p = json.loads((CORRECTED / 'provenance.json').read_text('utf-8'))
    hard(p.get('status') == 'X2D_T6_CORRECTED_EXPLORATORY_COMPLETE' and
         p.get('scientific_status') == 'EXPLORATORY_POST_HOC_SINGLE_SEED' and
         p.get('recovery_mode') == 'REPORT_AND_PROVENANCE_ONLY_NO_INFERENCE',
         'Recovered provenance status invalid')
    for relative, digest in p['input_sha256'].items():
        path = ROOT / relative
        hard(sha(path) == digest, 'Recovered input changed: ' + relative)
    for relative, digest in p['output_sha256'].items():
        path = ROOT / relative
        hard(sha(path) == digest, 'Recovered output changed: ' + relative)
    rows = read_csv(CORRECTED / 'real_scores_corrected.csv')
    keys_and_coverage(rows)
    print(f'X2D_T6_RECOVERY_AUDIT_HASH_PASS inputs={len(p["input_sha256"])} '
          f'outputs={len(p["output_sha256"])} rows={len(rows)}', flush=True)
    print('X2D_T6_RECOVERY_FINAL_AUDIT_PASS', flush=True)


def main():
    ap = argparse.ArgumentParser()
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument('--self-test', action='store_true')
    modes.add_argument('--preflight', action='store_true')
    modes.add_argument('--finalize', action='store_true')
    modes.add_argument('--audit', action='store_true')
    args = ap.parse_args()
    if not args.self_test:
        hard(SOURCE.resolve() == Path(__file__).resolve(), 'Canonical recovery source mismatch')
    if args.self_test:
        self_test()
    elif args.preflight:
        base_gate(include_report=False)
        rows = read_csv(CORRECTED / 'real_scores_corrected.csv')
        keys_and_coverage(rows)
        print('X2D_T6_RECOVERY_PREFLIGHT_PASS six_csv=True frozen_r1=True '
              'no_new_outputs=True no_real_labels_read=True', flush=True)
    elif args.finalize:
        finalize()
    elif args.audit:
        audit()


if __name__ == '__main__':
    main()
