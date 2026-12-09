"""Recompute the reported manual-data experiment using only the standard library."""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CABINET = 'cabinet_epoch_20_1793117981905376268.csv'
PICK_PLACE = 'pick_place_epoch_10_1793354296962094825.csv'
DEVELOPMENT = {
    'epoch_10': 'pick_place_epoch_10_1793350671264494399.csv',
    'best_epoch_11': 'pick_place_epoch_best_1793350326324922788.csv',
    'epoch_15': 'pick_place_epoch_15_1793351238312770081.csv',
    'epoch_20': 'pick_place_epoch_20_1793349892392568560.csv',
}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def summarize(filename, task):
    path = ROOT / 'results' / filename
    rows = read_csv(path)
    good = [r for r in rows if r['success'].lower() == 'true']
    for r in good:
        if task == 'pick_place':
            assert all(r[k].lower() == 'true' for k in ('grasped', 'lifted', 'in_tray', 'gripper_open'))
            assert float(r['peak_ball_z']) >= .305
            assert float(r['retreat_m']) >= .08
            assert float(r['ball_speed_mps']) < .05
            assert float(r['success_hold_seconds']) >= .5
            assert abs(float(r['ball_x']) - .22) <= .045 + 1e-6
            assert abs(float(r['ball_y']) + .32) <= .04 + 1e-6
            assert abs(float(r['ball_z']) - .25) <= .012
        else:
            assert float(r['drawer_opening_m']) >= .105 - 1e-9
            assert float(r['retreat_distance_m']) >= .1
            assert r['gripper_closed'].lower() == 'false'
            assert float(r['success_hold_seconds']) >= .3 - 1e-9
    times = [float(r['elapsed_seconds']) for r in good]
    result = {'source': 'results/' + filename, 'completed': len(rows), 'successes': len(good),
              'success_rate': len(good) / len(rows),
              'mean_success_seconds': statistics.mean(times) if times else None,
              'median_success_seconds': statistics.median(times) if times else None,
              'min_success_seconds': min(times) if times else None,
              'max_success_seconds': max(times) if times else None}
    if path.with_suffix('.json').exists():
        protocol = json.loads(path.with_suffix('.json').read_text())
        assert protocol['completed_episodes'] == len(rows)
        assert protocol['successes'] == len(good)
        assert abs(protocol['success_rate'] - result['success_rate']) < 1e-12
    return result


def main():
    result = {'cabinet': summarize(CABINET, 'cabinet'),
              'pick_place_manual': summarize(PICK_PLACE, 'pick_place'),
              'checkpoint_development': {k: summarize(v, 'pick_place') for k, v in DEVELOPMENT.items()}}
    data = {}
    for split in ('train', 'val'):
        root = ROOT / 'records/dataset_metadata/pick_place_joint' / split
        info = json.loads((root / 'meta/info.json').read_text())
        episodes = [json.loads(s) for s in (root / 'meta/episodes.jsonl').read_text().splitlines() if s]
        demos = [json.loads(s) for s in (root / 'demonstration_log.jsonl').read_text().splitlines() if s]
        protocol = json.loads((root / 'collection_protocol.json').read_text())
        assert protocol['demo_source'] == 'keyboard_teleoperation'
        assert all(d['demo_source'] == 'keyboard_teleoperation' for d in demos)
        assert info['total_episodes'] == len(episodes) == len(demos)
        assert info['total_frames'] == sum(x['length'] for x in episodes)
        data[split] = {'episodes': len(episodes), 'frames': info['total_frames'],
                       'fps': info['fps'], 'source': protocol['demo_source']}
    result['manual_dataset'] = data
    metrics = read_csv(ROOT / 'records/training/pick_place_joint/training_metrics.csv')
    assert [int(x['epoch']) for x in metrics] == list(range(1, 21))
    selected = metrics[9]
    result['training'] = {'completed_epochs': len(metrics), 'selected_epoch': 10,
        'selected_train_loss': float(selected['train_loss']),
        'selected_validation_mae_rad': float(selected['val_joint_mae_rad']),
        'train_loss_reduction_at_selected_epoch': 1 - float(selected['train_loss']) / float(metrics[0]['train_loss']),
        'minimum_validation': min(metrics, key=lambda r: float(r['val_joint_mae_rad']))}
    destination = ROOT / 'records/analysis/results_summary.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('PASS: evaluation counts, physical success records, manual data metadata and training metrics agree.')


if __name__ == '__main__':
    main()
