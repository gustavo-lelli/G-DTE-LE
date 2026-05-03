#!/usr/bin/env python3
"""
run_and_report.py — Run all DTE experiments and generate CSV result tables.

Runs all method variants for each provided dataset, then writes CSV tables
to DTE/reports/:
  results_{dataset}.csv        — mean ± std per method per metric
  results_{dataset}_folds.csv  — per-fold raw values
  timing_{dataset}.csv         — train/predict/total time per method (when available)

Usage (from DTE/ directory):
    python run_and_report.py --datasets ../data/dataset_filtered.csv
    python run_and_report.py --datasets ../data/dataset_filtered.csv ../data/mips_final_preprocessed.csv
    python run_and_report.py --skip-existing --datasets ../data/dataset_filtered.csv
"""

import argparse
import os
import re
import subprocess
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Experiment definitions (mirrors run_experiments.sh)
# ---------------------------------------------------------------------------

EXPERIMENTS = [
    ('mainRF_Flat.py',     [],                        'RF_Flat'),
    ('mainRF_Global.py',   [],                        'RF_Global'),
    ('mainTE_Flat.py',     ['--os'],                  'DTE_Global_os'),
    ('mainTE_Flat.py',     ['--te', '--os'],           'DTE_Global_te_os'),
    ('mainTE_Flat.py',     ['--te', '--os', '--lo'],   'DTE_Global_te_os_lo'),
    ('mainTE_Flat_new.py', ['--te', '--os', '--lo'],   'DTE_Flat_te_os_lo'),
    ('mainTE_Flat_new.py', ['--te', '--os'],           'DTE_Flat_te_os'),
    ('mainTE_LCPNB.py',    ['--te', '--os', '--lo'],   'LCPNB_te_os_lo'),
    ('mainTE_LCL.py',      ['--te', '--os', '--lo'],   'LCL_te_os_lo'),
    ('mainTE_LCPNB.py',    ['--te', '--os'],           'LCPNB_te_os'),
    ('mainTE_LCL.py',      ['--te', '--os'],           'LCL_te_os'),
]

METHOD_DISPLAY = {
    'RF_Flat':             'Flat (RF)',
    'RF_Global':           'Global (RF)',
    'DTE_Global_os':       'Global (DTE; OS)',
    'DTE_Global_te_os':    'Global (DTE; TE+OS)',
    'DTE_Global_te_os_lo': 'Global (DTE; TE+OS; leaves-only)',
    'DTE_Flat_te_os_lo':   'Flat (DTE; TE+OS; leaves-only)',
    'DTE_Flat_te_os':      'Flat (DTE; TE+OS)',
    'LCPNB_te_os_lo':      'LCPNB (DTE; TE+OS; leaves-only)',
    'LCL_te_os_lo':        'LCL (DTE; TE+OS; leaves-only)',
    'LCPNB_te_os':         'LCPNB (DTE; TE+OS)',
    'LCL_te_os':           'LCL (DTE; TE+OS)',
}

METRICS = ['hP', 'hC', 'hF', 'AUROC', 'AUPRC', 'AUPRC_weighted', 'Pooled AUPRC']

# ---------------------------------------------------------------------------
# Running experiments
# ---------------------------------------------------------------------------

def run_experiment(script, flags, dataset_path, output_file, script_dir, skip_existing):
    if skip_existing and os.path.exists(output_file) and os.path.getsize(output_file) > 0:
        print(f'  [skip]  {os.path.basename(output_file)}')
        return True

    cmd = [sys.executable, script, '--dataset', dataset_path] + flags
    print(f'  Running: python {script} --dataset {os.path.basename(dataset_path)} {" ".join(flags)}')

    try:
        with open(output_file, 'w') as out:
            proc = subprocess.run(
                cmd, stdout=out, stderr=subprocess.PIPE,
                cwd=script_dir, text=True,
            )
        if proc.returncode != 0:
            tail = proc.stderr.strip()[-400:] if proc.stderr.strip() else '(no stderr)'
            print(f'  [ERROR] exit {proc.returncode}: {tail}')
            return False
        return True
    except Exception as exc:
        print(f'  [ERROR] {exc}')
        return False


# ---------------------------------------------------------------------------
# Result file parsing
# ---------------------------------------------------------------------------

def parse_result_file(filepath):
    """Returns {fold_idx: {metric: value}}."""
    with open(filepath) as f:
        content = f.read()

    fold_pattern = re.compile(r'FOLD\s+(\d+)\b', re.IGNORECASE)
    fold_positions = [(int(m.group(1)), m.start()) for m in fold_pattern.finditer(content)]
    if not fold_positions:
        fold_positions = [(1, 0)]

    results = {}
    for i, (fold_num, pos) in enumerate(fold_positions):
        end = fold_positions[i + 1][1] if i + 1 < len(fold_positions) else len(content)
        block = content[pos:end]
        metrics = {}
        for label, patterns in [
            ('hP',             [r'hP\s*(?:\(Hierarchical Precision\))?\s*:?\s*([0-9.]+)']),
            ('hC',             [r'hC\s*(?:\(Hierarchical Coverage\))?\s*:?\s*([0-9.]+)']),
            ('hF',             [r'hF\s*(?:\(Hierarchical F-measure\))?\s*:?\s*([0-9.]+)']),
            ('AUROC',          [r'AUROC\s*(?:\(Area Under ROC\))?\s*:?\s*([0-9.]+)']),
            ('AUPRC',          [r'AUPRC\s*(?:\(Avg Area Under PR\))?\s*:?\s*([0-9.]+)']),
            ('AUPRC_weighted', [r'AUPRC_weighted\s*:?\s*([0-9.]+)']),
            ('Pooled AUPRC',   [r'Pooled AUPRC\s*(?:\(Micro-avg\))?\s*:?\s*([0-9.]+)']),
        ]:
            for pat in patterns:
                m = re.search(pat, block)
                if m:
                    metrics[label] = float(m.group(1))
                    break
        if metrics:
            results[fold_num] = metrics
    return results


def parse_timing(filepath):
    """Returns {fold_idx: {train, predict, total}} from TIMING SUMMARY block."""
    with open(filepath) as f:
        content = f.read()
    pattern = re.compile(
        r'Fold\s+(\d+):\s+Train=([\d.]+)s,\s+Predict=([\d.]+)s,\s+Total=([\d.]+)s'
    )
    result = {}
    for m in pattern.finditer(content):
        result[int(m.group(1))] = {
            'train':   float(m.group(2)),
            'predict': float(m.group(3)),
            'total':   float(m.group(4)),
        }
    return result


def compute_stats(fold_data):
    """Returns {metric: {mean, std, values}} from {fold_idx: {metric: value}}."""
    result = {}
    for metric in METRICS:
        vals = [fold_data[f][metric] for f in sorted(fold_data) if metric in fold_data.get(f, {})]
        if vals:
            result[metric] = {
                'mean':   float(np.mean(vals)),
                'std':    float(np.std(vals, ddof=0)),
                'values': vals,
            }
    return result


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

def write_results_csv(dataset_prefix, method_stats, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f'results_{dataset_prefix}.csv')

    header = ['method'] + [f for metric in METRICS for f in (f'{metric}_mean', f'{metric}_std')]

    with open(path, 'w') as f:
        f.write(','.join(header) + '\n')
        for suffix, stats in method_stats.items():
            row = [METHOD_DISPLAY.get(suffix, suffix)]
            for metric in METRICS:
                if metric in stats:
                    row += [f'{stats[metric]["mean"]:.4f}', f'{stats[metric]["std"]:.4f}']
                else:
                    row += ['', '']
            f.write(','.join(row) + '\n')

    print(f'  Saved: {path}')


def write_folds_csv(dataset_prefix, method_fold_data, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f'results_{dataset_prefix}_folds.csv')

    header = ['method', 'fold'] + METRICS

    with open(path, 'w') as f:
        f.write(','.join(header) + '\n')
        for suffix, fold_data in method_fold_data.items():
            name = METHOD_DISPLAY.get(suffix, suffix)
            for fold_idx in sorted(fold_data):
                metrics = fold_data[fold_idx]
                row = [name, str(fold_idx)]
                for metric in METRICS:
                    row.append(f'{metrics[metric]:.4f}' if metric in metrics else '')
                f.write(','.join(row) + '\n')

    print(f'  Saved: {path}')


def write_timing_csv(dataset_prefix, method_timing, output_dir):
    if not method_timing:
        return
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f'timing_{dataset_prefix}.csv')

    header = ['method',
              'train_mean', 'train_std',
              'predict_mean', 'predict_std',
              'total_mean', 'total_std']

    with open(path, 'w') as f:
        f.write(','.join(header) + '\n')
        for suffix, fold_timing in method_timing.items():
            if not fold_timing:
                continue
            name = METHOD_DISPLAY.get(suffix, suffix)
            trains   = [fold_timing[k]['train']   for k in fold_timing]
            predicts = [fold_timing[k]['predict'] for k in fold_timing]
            totals   = [fold_timing[k]['total']   for k in fold_timing]
            row = [
                name,
                f'{np.mean(trains):.4f}',   f'{np.std(trains):.4f}',
                f'{np.mean(predicts):.4f}', f'{np.std(predicts):.4f}',
                f'{np.mean(totals):.4f}',   f'{np.std(totals):.4f}',
            ]
            f.write(','.join(row) + '\n')

    print(f'  Saved: {path}')


# ---------------------------------------------------------------------------
# Per-dataset orchestration
# ---------------------------------------------------------------------------

def process_dataset(dataset_path, script_dir, reports_dir, skip_existing):
    dataset_path = os.path.abspath(dataset_path)
    dataset_prefix = os.path.splitext(os.path.basename(dataset_path))[0]
    print(f'\n{"="*60}')
    print(f'Dataset: {dataset_prefix}')
    print(f'{"="*60}')

    print('\n[1/2] Running experiments')
    for script, flags, suffix in EXPERIMENTS:
        output_file = os.path.join(script_dir, f'{dataset_prefix}_{suffix}.txt')
        run_experiment(script, flags, dataset_path, output_file, script_dir, skip_existing)

    print('\n[2/2] Generating CSV tables')
    method_fold_data = {}
    method_timing = {}

    for _, _, suffix in EXPERIMENTS:
        txt_path = os.path.join(script_dir, f'{dataset_prefix}_{suffix}.txt')
        if not os.path.exists(txt_path) or os.path.getsize(txt_path) == 0:
            continue
        fold_data = parse_result_file(txt_path)
        if fold_data:
            method_fold_data[suffix] = fold_data
        timing = parse_timing(txt_path)
        if timing:
            method_timing[suffix] = timing

    if not method_fold_data:
        print(f'  [WARN] No metrics found for {dataset_prefix} — check experiment output files.')
        return

    method_stats = {s: compute_stats(fd) for s, fd in method_fold_data.items()}
    write_results_csv(dataset_prefix, method_stats, reports_dir)
    write_folds_csv(dataset_prefix, method_fold_data, reports_dir)
    write_timing_csv(dataset_prefix, method_timing, reports_dir)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Run all DTE experiments and write CSV result tables to DTE/reports/.'
    )
    parser.add_argument(
        '--datasets', nargs='+', required=True,
        metavar='CSV',
        help='Paths to preprocessed dataset CSV files (e.g. ../data/dataset_filtered.csv)',
    )
    parser.add_argument(
        '--skip-existing', action='store_true',
        help='Skip any experiment whose output .txt file already exists and is non-empty',
    )
    args = parser.parse_args()

    script_dir  = os.path.dirname(os.path.abspath(__file__))
    reports_dir = os.path.join(script_dir, 'reports')

    for dataset_path in args.datasets:
        if not os.path.exists(dataset_path):
            print(f'[ERROR] Dataset not found: {dataset_path}')
            continue
        process_dataset(dataset_path, script_dir, reports_dir, args.skip_existing)

    print(f'\nDone. Tables written to: {reports_dir}')


if __name__ == '__main__':
    main()
