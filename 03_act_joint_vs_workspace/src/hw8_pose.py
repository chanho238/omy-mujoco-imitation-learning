"""Shared FK conversion and offline pose-error metrics for HW8.

Uses the supplied URDF's tcp_link coordinate frame. These are target-action
prediction errors, not measured execution/rollout errors.
"""
from pathlib import Path
import numpy as np


class RobotFK:
    def __init__(self, project):
        import pinocchio as pin
        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(Path(project) / 'asset/urdf_omy/omy.urdf'))
        self.data = self.model.createData()
        self.frame = self.model.getFrameId('tcp_link')
        if self.frame >= self.model.nframes:
            raise ValueError('tcp_link frame missing in URDF')
        self.neutral = pin.neutral(self.model)
        for i in range(6):
            name = f'joint{i+1}'
            jid = self.model.getJointId(name)
            if jid == 0 or jid >= self.model.njoints:
                raise ValueError(f'Arm joint missing: {name}')
            joint = self.model.joints[jid]
            if joint.nq != 1 or joint.idx_q != i:
                raise ValueError('Unexpected arm joint order; expected recorded q[:6] = joint1..6')

    def poses(self, actions):
        a = np.asarray(actions, dtype=np.float64)
        if a.shape[-1] != 7 or not np.isfinite(a).all():
            raise ValueError('Expected finite 7D joint-space vectors')
        shape = a.shape[:-1]
        translations, rotations = [], []
        for row in a.reshape(-1, 7):
            q = self.neutral.copy()
            q[:6] = row[:6]
            # tcp_link is attached to the arm before the gripper branches;
            # gripper articulation does not change this FK frame.
            self.pin.forwardKinematics(self.model, self.data, q)
            self.pin.updateFramePlacements(self.model, self.data)
            pose = self.data.oMf[self.frame]
            translations.append(pose.translation.copy())
            rotations.append(pose.rotation.copy())
        return (np.asarray(translations).reshape(*shape, 3),
                np.asarray(rotations).reshape(*shape, 3, 3))

    def to_workspace(self, vectors):
        a = np.asarray(vectors, dtype=np.float64)
        p, r = self.poses(a)
        # Preserve the reference code's first-two-ROWS 6D convention.
        rot6d = r[..., :2, :].reshape(*a.shape[:-1], 6)
        return np.concatenate([p, rot6d, a[..., -1:]], axis=-1)


def rot6d_to_matrix(values):
    x = np.asarray(values, dtype=np.float64)
    a = x[..., :3]
    b = x[..., 3:]
    norm_a = np.linalg.norm(a, axis=-1, keepdims=True)
    e1 = a / np.maximum(norm_a, 1e-12)
    b_orth = b - np.sum(b * e1, axis=-1, keepdims=True) * e1
    norm_b = np.linalg.norm(b_orth, axis=-1, keepdims=True)
    e2 = b_orth / np.maximum(norm_b, 1e-12)
    e3 = np.cross(e1, e2)
    matrices = np.stack([e1, e2, e3], axis=-2)
    degenerate = (norm_a[..., 0] < 1e-8) | (norm_b[..., 0] < 1e-8)
    return matrices, degenerate


def pose_error_sums(predicted, target, valid, space, fk):
    """Sum over valid action timesteps; caller divides by count.

    Degenerate workspace rotation predictions count as 180 degree errors.
    All spaces are evaluated in the same URDF tcp_link coordinate convention.
    """
    pred = np.asarray(predicted, dtype=np.float64)[valid]
    truth = np.asarray(target, dtype=np.float64)[valid]
    if len(pred) == 0:
        return {'position_mm': 0., 'rotation_deg': 0., 'gripper_abs': 0.,
                'count': 0, 'invalid_rotation_count': 0}
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError('Non-finite physical action prediction')
    if space == 'joint':
        pp, pr = fk.poses(pred)
        tp, tr = fk.poses(truth)
        bad = np.zeros(len(pred), dtype=bool)
    elif space == 'workspace':
        pp, tp = pred[:, :3], truth[:, :3]
        pr, bad = rot6d_to_matrix(pred[:, 3:9])
        tr, target_bad = rot6d_to_matrix(truth[:, 3:9])
        if target_bad.any():
            raise ValueError('Degenerate ground-truth workspace rotation')
    else:
        raise ValueError(space)
    pos = np.linalg.norm(pp - tp, axis=-1) * 1000.
    relative = pr @ np.swapaxes(tr, -1, -2)
    cosine = (np.trace(relative, axis1=-2, axis2=-1) - 1.) / 2.
    angle = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
    angle[bad] = 180.
    grip = np.abs(pred[:, -1] - truth[:, -1])
    return {'position_mm': float(pos.sum()), 'rotation_deg': float(angle.sum()),
            'gripper_abs': float(grip.sum()), 'count': len(pred),
            'invalid_rotation_count': int(bad.sum())}


def dataset_fingerprint(root):
    """Hash metadata and parquet contents; images have a separate pixel digest."""
    import hashlib
    root = Path(root)
    h = hashlib.sha256()
    paths = sorted((root / 'meta').glob('*.json*')) + sorted((root / 'data').rglob('*.parquet'))
    if not paths:
        raise FileNotFoundError(f'Dataset files missing under {root}')
    for p in paths:
        h.update(p.relative_to(root).as_posix().encode())
        with p.open('rb') as f:
            while block := f.read(1024 * 1024):
                h.update(block)
    return h.hexdigest()
