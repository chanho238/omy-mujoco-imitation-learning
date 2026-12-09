#!/usr/bin/env python3
"""Convert saved joint demonstrations to a matched workspace dataset via FK.

The source is never modified. Images, episode order, frame order, timestamps and
gripper values are retained. Workspace ACTION = FK of commanded joint target,
not the original requested EE pose; this distinction is stored in the manifest.
An existing output directory is never overwritten.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from hw8_pose import RobotFK, dataset_fingerprint


def rgb_uint8(sample):
    a = sample['observation.wrist_image']
    if hasattr(a, 'detach'):
        a = a.detach().cpu().numpy()
    a = np.asarray(a)
    if a.ndim != 3:
        raise ValueError(f'Unexpected image shape {a.shape}')
    if a.shape[0] == 3:
        a = a.transpose(1, 2, 0)
    if a.shape[-1] != 3:
        raise ValueError(f'Expected RGB image, got {a.shape}')
    if a.dtype != np.uint8:
        if a.min() < -1e-6 or a.max() > 1.000001:
            raise ValueError('Expected unnormalized float image in [0, 1]')
        a = np.rint(np.clip(a, 0., 1.) * 255.).astype(np.uint8)
    return np.ascontiguousarray(a)


def vector(sample, key):
    a = sample[key]
    if hasattr(a, 'detach'):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=np.float64)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parent.parent)
    a = p.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    project = a.project.resolve()
    source = project / 'dataset/cabinet_opening_joint'
    target = project / 'dataset/cabinet_opening_paired_workspace'
    manifest_path = target / 'paired_manifest.json'
    fingerprint = dataset_fingerprint(source)
    if target.exists():
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            if (manifest.get('status') == 'verified'
                    and manifest.get('source_fingerprint') == fingerprint
                    and manifest.get('target_fingerprint') == dataset_fingerprint(target)):
                print('[ALREADY VERIFIED]', target)
                print('Frames:', manifest['total_frames'], 'Episodes:', manifest['total_episodes'])
                return
        raise FileExistsError(f'Output already exists or conversion incomplete: {target}. '
                              'Preserve it and rename it before retrying; nothing was overwritten.')
    fk = RobotFK(project)
    data = LeRobotDataset('omy', root=source)
    for key in ['observation.state', 'action']:
        if list(data.meta.features[key]['shape']) != [7]:
            raise ValueError(f'Source must have 7D joint vectors: {key}')
    shape = tuple(data.meta.features['observation.wrist_image']['shape'])
    if shape[-1] != 3:
        raise ValueError('Expected reference HWC image metadata')
    features = {
        'observation.wrist_image': {'dtype': 'image', 'shape': shape,
                                    'names': ['height', 'width', 'channel']},
        'observation.state': {'dtype': 'float64', 'shape': (10,), 'names': ['state']},
        'action': {'dtype': 'float64', 'shape': (10,), 'names': ['action']},
    }
    converted = LeRobotDataset.create('omy', fps=data.fps, root=target, robot_type='omy',
                                      features=features, use_videos=False,
                                      image_writer_processes=0, image_writer_threads=2)
    image_hash = hashlib.sha256()
    episodes = sorted(int(e) for e in data.meta.episodes)
    lengths = []
    print('[SOURCE]', source, flush=True)
    print('[TARGET]', target, flush=True)
    try:
        for ep in episodes:
            start = int(data.episode_data_index['from'][ep])
            stop = int(data.episode_data_index['to'][ep])
            lengths.append(stop - start)
            for idx in range(start, stop):
                sample = data[idx]
                image = rgb_uint8(sample)
                image_hash.update(image.tobytes())
                converted.add_frame({
                    'observation.wrist_image': image,
                    'observation.state': fk.to_workspace(vector(sample, 'observation.state')),
                    'action': fk.to_workspace(vector(sample, 'action')),
                }, task=sample.get('task', 'Opening the Cabinet'),
                   timestamp=float(sample['timestamp']))
                if (idx + 1) % 250 == 0:
                    print(f'[CONVERT] {idx+1}/{len(data)}', flush=True)
            converted.save_episode()
            print(f'[SAVED] source_episode={ep} frames={stop-start}', flush=True)
    finally:
        converted.stop_image_writer()
    check = LeRobotDataset('omy', root=target)
    if len(check) != len(data) or check.meta.total_episodes != len(episodes):
        raise AssertionError('Converted episode/frame count mismatch')
    output_image_hash = hashlib.sha256()
    max_pose_difference = 0.
    for idx in range(len(data)):
        src, dst = data[idx], check[idx]
        output_image_hash.update(rgb_uint8(dst).tobytes())
        for key in ['observation.state', 'action']:
            expected = fk.to_workspace(vector(src, key))
            actual = vector(dst, key)
            # LeRobot loads floating vectors as float32 even when metadata is float64.
            if not np.allclose(actual, expected, atol=2e-6, rtol=2e-6):
                raise AssertionError(f'FK conversion mismatch at frame {idx}: {key}')
            max_pose_difference = max(max_pose_difference, float(np.max(np.abs(actual-expected))))
        for key in ['episode_index', 'frame_index', 'timestamp']:
            if not np.allclose(float(src[key]), float(dst[key]), atol=1e-6):
                raise AssertionError(f'Ordering/timestamp mismatch: {key} at {idx}')
        if (idx+1) % 500 == 0:
            print(f'[VERIFY] {idx+1}/{len(data)}', flush=True)
    if image_hash.hexdigest() != output_image_hash.hexdigest():
        raise AssertionError('Image pixel digest mismatch')
    manifest = {
        'status': 'verified', 'source_root': str(source), 'target_root': str(target),
        'source_fingerprint': fingerprint,
        'source_image_pixel_sha256': image_hash.hexdigest(),
        'target_image_pixel_sha256': output_image_hash.hexdigest(),
        'target_fingerprint': dataset_fingerprint(target),
        'total_episodes': len(episodes), 'total_frames': len(data), 'episode_lengths': lengths,
        'source_episodes': episodes, 'fps': data.fps,
        'conversion': 'state=FK(observed arm joint angles)+gripper; action=FK(commanded arm joint angles)+gripper',
        'rotation_convention': 'first two ROWS of rotation matrix flattened',
        'frame': 'URDF tcp_link; same frame as supplied Pinocchio collection code',
        'max_reloaded_fk_component_error': max_pose_difference,
        'note': 'Offline FK of commanded target differs from the original collector requested EE target if IK has residual error.',
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[PAIRED VERIFIED]')
    print('Episodes:', len(episodes), 'Frames:', len(data), 'Dimensions: joint 7 / workspace 10')
    print('Images identical: YES; episode/frame/timestamp order identical: YES')
    print('Max reloaded FK component error:', max_pose_difference)
    print('Manifest:', manifest_path)


if __name__ == '__main__':
    main()
