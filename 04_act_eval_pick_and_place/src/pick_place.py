"""Pick-and-Place additions shared by reference collection and evaluation.

The expert is an IK demonstration generator, NOT a learned ACT policy.
No ball pose is included in ACT observations (RGB wrist image + joint7 only).
"""
import numpy as np
import mujoco
import pinocchio as pin
from ik import solve_ik_safe

DOWN_ROTATION = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
HOME_Q = np.array([1.27302804, -.06987350, -.79678448, -.70410849,
                   -1.57073881, .29769367, 0., 0., 0., 0.])
HOME_TCP = np.array([.02, -.32, .34])
TABLE_TOP = .22
BALL_RADIUS = .025


def pin_target_from_tcp(position, rotation):
    # Original URDF tcp_joint has xyz=0; MJCF tcp_link has pos=(0,-0.22,0).
    return pin.SE3(rotation, np.asarray(position) - rotation @ np.array([0., -.22, 0.]))


class PickPlaceTask:
    def __init__(self, model, data, seed=20):
        self.model, self.data = model, data
        self.rng = np.random.default_rng(seed)
        self.ball_id = model.body('ball').id
        self.ball_geom = model.geom('ball_geom').id
        jid = model.body_jntadr[self.ball_id]
        self.ball_qadr = int(model.jnt_qposadr[jid])
        self.ball_dadr = int(model.jnt_dofadr[jid])
        self.tcp_id = model.body('tcp_link').id
        self.goal = model.body_pos[model.body('pp_tray').id].copy()
        self.grip_adrs = [int(model.jnt_qposadr[model.joint(n).id]) for n in ('rh_r1', 'rh_l1')]
        self.right = {model.body(n).id for n in ('rh_p12_rn_r1', 'rh_p12_rn_r2')}
        self.left = {model.body(n).id for n in ('rh_p12_rn_l1', 'rh_p12_rn_l2')}
        self.reset()

    def reset(self, xy=None):
        mujoco.mj_resetData(self.model, self.data)
        if xy is None:
            xy = np.array([.02, -.32]) + self.rng.uniform(-.015, .015, size=2)
        self.start_xy = np.asarray(xy, dtype=float).copy()
        self.data.qpos[:10] = HOME_Q
        self.data.ctrl[:10] = HOME_Q
        self.data.qpos[self.ball_qadr:self.ball_qadr+3] = [*self.start_xy, TABLE_TOP + BALL_RADIUS]
        self.data.qpos[self.ball_qadr+3:self.ball_qadr+7] = [1., 0., 0., 0.]
        mujoco.mj_forward(self.model, self.data)
        self.grasped = False
        self.lifted = False
        self.success_since = None
        self.hold = 0.
        self.success = False
        self.peak_ball_z = float(self.data.xpos[self.ball_id, 2])
        self.trajectory = []
        self.trajectory_index = 0

    def update(self):
        ball = self.data.xpos[self.ball_id]
        right, left = False, False
        for contact in self.data.contact:
            other = None
            if contact.geom1 == self.ball_geom:
                other = int(self.model.geom_bodyid[contact.geom2])
            elif contact.geom2 == self.ball_geom:
                other = int(self.model.geom_bodyid[contact.geom1])
            right |= other in self.right
            left |= other in self.left
        if right and left:
            self.grasped = True
        self.peak_ball_z = max(self.peak_ball_z, float(ball[2]))
        if self.grasped and ball[2] >= .305:
            self.lifted = True
        metrics = self.metrics()
        ready = (self.grasped and self.lifted and metrics['in_tray']
                 and metrics['gripper_open'] and metrics['retreat_m'] >= .08
                 and metrics['ball_speed_mps'] < .05)
        if ready:
            if self.success_since is None:
                self.success_since = float(self.data.time)
            self.hold = float(self.data.time) - self.success_since
        else:
            self.success_since, self.hold = None, 0.
        if self.hold + 1e-9 >= .5:
            self.success = True

    def metrics(self):
        ball = self.data.xpos[self.ball_id].copy()
        in_xy = abs(ball[0]-self.goal[0]) <= .045 + 1e-6 and abs(ball[1]-self.goal[1]) <= .04 + 1e-6
        expected_z = self.goal[2] + .005 + BALL_RADIUS
        speed = float(np.linalg.norm(self.data.qvel[self.ball_dadr:self.ball_dadr+3]))
        return {'ball_x': float(ball[0]), 'ball_y': float(ball[1]), 'ball_z': float(ball[2]),
                'in_tray': bool(in_xy and abs(ball[2]-expected_z) <= .012),
                'grasped': bool(self.grasped), 'lifted': bool(self.lifted),
                'peak_ball_z': self.peak_ball_z,
                'gripper_open': bool(np.max(self.data.qpos[self.grip_adrs]) < .15),
                'retreat_m': float(np.linalg.norm(self.data.xpos[self.tcp_id]-ball)),
                'ball_speed_mps': speed, 'success_hold_seconds': round(self.hold, 3)}

    def make_expert_trajectory(self, pin_model, pin_data, frame_id, dt=.02):
        """Generate labels via IK waypoints; execute through mj_data.ctrl only."""
        x, y = self.start_xy
        gx, gy = self.goal[:2]
        waypoints = [
            ([x, y, .34], 0., 1.),
            ([x, y, .26], 0., 1.5),
            ([x, y, .26], .75, 1.),
            ([x, y, .34], .75, 1.5),
            ([gx, gy, .34], .75, 2.),
            ([gx, gy, .265], .75, 1.5),
            ([gx, gy, .265], 0., 1.),
            ([gx, gy, .34], 0., 1.5),
            ([gx, gy, .34], 0., 1.),
        ]
        trajectory = []
        q_prev, grip_prev = HOME_Q.copy(), 0.
        for tcp, grip, duration in waypoints:
            ok, q_end, error = solve_ik_safe(pin_model, pin_data, frame_id, q_prev,
                pin_target_from_tcp(tcp, DOWN_ROTATION), max_iters=1500)
            if not ok or not np.isfinite(q_end).all():
                raise RuntimeError(f'Expert waypoint is unreachable: {tcp}, error={np.linalg.norm(error)}')
            n = max(1, round(duration/dt))
            for i in range(n):
                u = (i+1)/n
                u = u*u*(3-2*u)
                trajectory.append(np.r_[(1-u)*q_prev[:6]+u*q_end[:6], (1-u)*grip_prev+u*grip])
            q_prev, grip_prev = q_end.copy(), grip
        self.trajectory, self.trajectory_index = trajectory, 0

    def next_expert_q(self):
        action = self.trajectory[self.trajectory_index]
        self.trajectory_index += 1
        return np.r_[action[:6], action[6], 0., action[6], 0.]

    def expert_finished(self):
        return self.trajectory_index >= len(self.trajectory)
