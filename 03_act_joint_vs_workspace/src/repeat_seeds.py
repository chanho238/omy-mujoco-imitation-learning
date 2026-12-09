#!/usr/bin/env python3
"""Run paired lr_low for seeds 42, 43, 44. Reuse matching completed runs."""
import argparse
import csv
import math
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from hw8_eval_common import find_run, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument('--collect-only', action='store_true', help='Aggregate existing completed runs only')
    p.add_argument('--dry-run', action='store_true', help='Show plan without starting training')
    a = p.parse_args()
    project = a.project.resolve()
    trainer = project / 'src/train_extended.py'
    if not trainer.is_file():
        raise FileNotFoundError(trainer)
    seeds, spaces = [42, 43, 44], ['joint', 'workspace']
    records = []
    for seed in seeds:
        for space in spaces:
            found = find_run(project, space, seed)
            if found is None:
                command = [sys.executable, '-u', str(trainer), '--space', space, '--paired',
                           '--trial', 'lr_low', '--steps', '1000', '--eval-every', '100',
                           '--val-frames', '0', '--seed', str(seed)]
                print('[MISSING]', space, 'seed', seed, flush=True)
                print('[COMMAND]', ' '.join(command), flush=True)
                if a.collect_only:
                    raise FileNotFoundError('A required completed run is missing. Run without --collect-only.')
                if a.dry_run:
                    continue
                subprocess.run(command, check=True, cwd=project / 'src')
                found = find_run(project, space, seed)
                if found is None:
                    raise RuntimeError('Training returned without a matching completed summary')
            directory, s = found
            print('[USE]', space, 'seed', seed, directory, flush=True)
            records.append({'space': space, 'seed': seed, 'best_step': s['best_step'],
                            'validation_L1': s['best_val_l1_common'],
                            'position_mm': s['tcp_position_mm_at_best'],
                            'rotation_deg': s['tcp_rotation_deg_at_best'],
                            'gripper_mae': s['gripper_mae_at_best'], 'run_dir': str(directory)})
    if a.dry_run:
        print('[DRY RUN DONE] No training started.')
        return
    assert len(records) == 6
    out = project / 'train/seed_repeat' / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6])
    out.mkdir(parents=True)
    with (out / 'seed_results.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    aggregation = {}
    print('\n[SEED SUMMARY] Mean +/- sample standard deviation, n=3')
    for space in spaces:
        selected = [x for x in records if x['space'] == space]
        aggregation[space] = {}
        for key in ['validation_L1', 'position_mm', 'rotation_deg', 'gripper_mae']:
            values = [float(x[key]) for x in selected]
            if not all(math.isfinite(v) for v in values):
                raise ValueError('Non-finite metric')
            m, sd = statistics.mean(values), statistics.stdev(values)
            aggregation[space][key] = {'mean': m, 'sample_std': sd, 'values': values}
            print(f'{space:10s} {key:15s} {m:.6f} +/- {sd:.6f}')
    write_json(out / 'seed_summary.json', {'seeds': seeds, 'records': records, 'aggregation': aggregation,
               'selection': 'Minimum full validation common-horizon L1 checkpoint for each seed',
               'scope': 'Same dataset and split; training randomness only, not independent test datasets'})
    print('[SEED DONE]', out)


if __name__ == '__main__':
    main()
