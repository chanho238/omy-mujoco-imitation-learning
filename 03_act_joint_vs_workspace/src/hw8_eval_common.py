"""Resolve completed, comparable HW8 lr_low runs without changing originals."""
import json
from pathlib import Path


def find_run(project, space, seed, steps=1000, weights=False):
    root = Path(project) / 'train/extended/paired'
    candidates = []
    for path in root.glob(f'{space}_lr_low_*/summary.json'):
        summary = json.loads(path.read_text(encoding='utf-8'))
        expected = {'space': space, 'trial': 'lr_low', 'seed': seed,
                    'steps': steps, 'completed_steps': steps, 'paired': True,
                    'batch_size': 2, 'image_height': 120, 'image_width': 160,
                    'eval_horizon': 20, 'eval_every': 100,
                    'validation_frames': 531, 'sampled_validation_frames': 531,
                    'train_frames': 2128, 'train_episodes': [0, 1],
                    'validation_episodes': [2], 'validation_all_anchors': True,
                    'lr': 3e-5, 'chunk_size': 20, 'kl_weight': 10.0,
                    'model_selection_metric': 'val_l1_common'}
        if not all(summary.get(k) == v for k, v in expected.items()):
            continue
        checkpoint = path.parent / 'best_model'
        if weights and not ((checkpoint / 'model.safetensors').is_file()
                            and (checkpoint / 'config.json').is_file()):
            continue
        candidates.append((path.parent.name, path.parent, summary))
    if not candidates:
        return None
    _, directory, summary = sorted(candidates, key=lambda x: x[0])[-1]
    return directory, summary


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
