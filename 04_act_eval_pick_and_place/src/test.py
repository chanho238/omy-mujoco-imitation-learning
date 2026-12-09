import os
import cv2
import time
import torch
import glfw
import numpy as np
import pinocchio as pin
from pathlib import Path
import mujoco
import mujoco.viewer as mj_view
from lerobot.policies.act.modeling_act import ACTPolicy

from ik import solve_ik_safe
from pick_place import PickPlaceTask, HOME_Q

def key_callback(keycode):
    global pre_keycode, key_state, gripper_state

    if keycode == glfw.KEY_LEFT_SHIFT:
        print("Reset")

    if keycode == pre_keycode:
        key_state[keycode] = True
    else:
        key_state = {}
        key_state[keycode] = True

    pre_keycode = keycode

def is_task_success(
    ee_position, handle_pos, gripper_state,
    drawer_position, handle_range_max=0.15
):
    if np.linalg.norm(ee_position - handle_pos) < 0.1:
        return False

    if gripper_state:
        return False

    if drawer_position / handle_range_max < 0.7:
        return False

    return True

# HW9_FINISH_CHECK_V1
def new_episode_status():
    return {"hold": 0.0, "success": False,
            "deadline": EPISODE_SECONDS, "opened": False,
            "success_since": None}


def update_episode_status(status, now, dt, frame_success, drawer_position):
    # now는 mj_data.time에서 읽은 실제 시뮬레이션 시간입니다.
    # dt 인자는 기존 호출 형태를 유지하기 위해 남겨 둡니다.
    if drawer_position >= 0.105 and not status["opened"]:
        status["opened"] = True
        status["deadline"] = max(status["deadline"], now + RETREAT_GRACE_SECONDS)
    if frame_success:
        if status["success_since"] is None:
            status["success_since"] = now
        status["hold"] = max(0.0, now - status["success_since"])
    else:
        status["success_since"] = None
        status["hold"] = 0.0
    if status["hold"] + 1e-9 >= SUCCESS_HOLD_SECONDS:
        status["success"] = True


def normalize(vec, eps=1e-12):
    norm = np.linalg.norm(vec, axis=-1)
    norm = np.maximum(norm, eps)
    out = (vec.T / norm).T
    return out

def rot6d_to_mat(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = normalize(a1)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = normalize(b2)
    b3 = np.cross(b1, b2, axis=-1)
    out = np.stack((b1, b2, b3), axis=-2)
    return out

def mat_to_rot6d(mat):
    batch_dim = mat.shape[:-2]
    out = mat[..., :2, :].copy().reshape(batch_dim + (6,))
    return out

TASK_MODE = os.environ.get("OMY_TASK", "pick_place")
if TASK_MODE not in ("cabinet", "pick_place"):
    raise ValueError("OMY_TASK must be cabinet or pick_place")
is_joint_space = True
is_random_spawn_cabinet = TASK_MODE == "cabinet"
is_spawn_ball = True
epoch = os.environ.get("OMY_EPOCH", "10" if TASK_MODE == "pick_place" else "20")
checkpoint_name = epoch if epoch in ("best", "epoch_latest") else f"epoch_{epoch}"
POLICY_ROOT = os.environ.get("OMY_POLICY_ROOT",
    f'../train/pick_place_joint/{checkpoint_name}' if TASK_MODE == "pick_place"
    else f'../train/cabinet_opening_formal_joint/{checkpoint_name}')

print("Loading policy from:", POLICY_ROOT)


pretrained_policy_path = Path(POLICY_ROOT)
if not (pretrained_policy_path / "model.safetensors").is_file():
    raise FileNotFoundError(f"32MB 제출본의 가중치는 별도 보관됩니다. 해당 model.safetensors를 배치한 뒤 실행하세요: {pretrained_policy_path}")
policy = ACTPolicy.from_pretrained(pretrained_policy_path)
device = torch.device("cuda")
policy.to(device)
policy.eval()
policy.reset()

EVALUATION_SEED = int(os.environ.get("OMY_SEED", "2020"))
np.random.seed(EVALUATION_SEED)

if TASK_MODE == "pick_place":
    xml_path = os.path.abspath("../asset/scene_pick_place.xml")
elif is_spawn_ball:
    xml_path = os.path.abspath("../asset/scene_with_ball.xml")
else:
    xml_path = os.path.abspath("../asset/scene.xml")

urdf_path = os.path.abspath("../asset/urdf_omy/omy.urdf")
mesh_path = os.path.abspath("../asset/urdf_omy")

mj_model = mujoco.MjModel.from_xml_path(xml_path)
mj_data = mujoco.MjData(mj_model)
drawer_slide_idx = int(mj_model.joint(name="drawer_slide").id) if TASK_MODE == "cabinet" else None

if is_random_spawn_cabinet:
    cabinet_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "cabinet_root")
    x = np.random.uniform(-0.1, 0.1)
    y = np.random.uniform(-0.125, 0.0)
    z = 0.0
    mj_model.body_pos[cabinet_bid] = [x, y, z]
    print(f"cabinet position: {x}, {y}, {z}")

    if is_spawn_ball:
        ball_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        ball_jid = mj_model.body_jntadr[ball_bid]
        ball_qposadr = mj_model.jnt_qposadr[ball_jid]
        ball_pos_init = mj_model.qpos0[ball_qposadr:ball_qposadr + 3].copy()
        mj_data.qpos[ball_qposadr:ball_qposadr + 3] = ball_pos_init + [x, y, z]
        print("init pos:", mj_data.qpos[ball_qposadr:ball_qposadr + 3])

pin_model, _, _ = pin.buildModelsFromUrdf(urdf_path, package_dirs=[mesh_path])
pin_data = pin_model.createData()
frame_id = pin_model.getFrameId("tcp_link")

key_state = {}
pre_keycode = None
gripper_state = False

pre_ee_position = None
pre_handle_pos = None

q0 = np.array([1.57079629, 0.325819591, -1.73266281, 0.930127424, -1.57079296, -1.57080310,0,0,0,0])
pp_task = PickPlaceTask(mj_model, mj_data, seed=EVALUATION_SEED) if TASK_MODE == "pick_place" else None
if pp_task:
    q0 = HOME_Q.copy()
mj_data.qpos[:pin_model.nq] = q0
mj_data.ctrl[:pin_model.nq] = q0
mujoco.mj_forward(mj_model, mj_data)

dt = 0.02 # 50Hz
substeps = round(dt / mj_model.opt.timestep)
if substeps < 1 or not np.isclose(substeps * mj_model.opt.timestep, dt):
    raise ValueError("물리 시간 간격이 제어 주기 0.02초를 나누어야 합니다.")

t0 = time.time()
t = 0.0

cnt_success = 0
cnt_episode = 0

NUM_EPISODES = int(os.environ.get("OMY_EPISODES", "30"))
EPISODE_SECONDS = 30.0 if TASK_MODE == "pick_place" else 60.0
SUCCESS_HOLD_SECONDS = 0.3
RETREAT_GRACE_SECONDS = 30.0
evaluation_results = []
episode_status = new_episode_status()

np.set_printoptions(precision=3, suppress=True, linewidth=200, floatmode='fixed')
try:
    with mj_view.launch_passive(mj_model, mj_data, key_callback=key_callback) as viewer:
        renderer = mujoco.Renderer(mj_model, 480, 640)
        
        viewer.cam.azimuth = 200
        viewer.cam.elevation = -25
        viewer.cam.distance = 1.5
        viewer.cam.lookat[:] = [0.2, -0.3, 0.5]
        if TASK_MODE == "pick_place":
            viewer.cam.distance = 1.1
            viewer.cam.elevation = -28
            viewer.cam.lookat[:] = [0.12, -0.30, 0.28]
        
        while viewer.is_running() and cnt_episode < NUM_EPISODES:
            if episode_status["success"] or t >= episode_status["deadline"]:
                key_state = {}

                if pp_task:
                    task_metrics = pp_task.metrics()
                    ee_position = mj_data.xpos[pp_task.tcp_id].copy()
                    handle_pos = mj_data.xpos[pp_task.ball_id].copy()
                    gripper_closed = not task_metrics["gripper_open"]
                    success = pp_task.success
                else:
                    # 실제 물리 상태와 유지 시간에 기반한 성공 판정 구현
                    drawer_qposadr = mj_model.jnt_qposadr[drawer_slide_idx]
                    drawer_position = float(mj_data.qpos[drawer_qposadr])

                    ee_position = mj_data.xpos[
                        mj_model.body("tcp_link").id
                    ].copy()

                    handle_pos = mj_data.geom_xpos[
                        mj_model.geom("handle").id
                    ].copy()

                    gripper_positions = [
                        float(mj_data.qpos[
                            mj_model.jnt_qposadr[mj_model.joint(name).id]
                        ])
                        for name in ("rh_r1", "rh_l1")
                    ]
                    gripper_closed = max(gripper_positions) >= 0.15

                    success = episode_status["success"]

                cnt_episode += 1
                cnt_success += int(success)

                retreat_distance = float(
                    np.linalg.norm(ee_position - handle_pos)
                )

                if pp_task:
                    evaluation_results.append({
                        "episode": cnt_episode, "success": bool(success), "seed": EVALUATION_SEED,
                        "elapsed_seconds": round(t, 2), "allowed_seconds": episode_status["deadline"],
                        "start_ball_x": float(pp_task.start_xy[0]), "start_ball_y": float(pp_task.start_xy[1]),
                        **task_metrics
                    })
                    print(f"\nPick-and-Place {cnt_episode}/{NUM_EPISODES}: "
                          f"{'SUCCESS' if success else 'FAIL'} | time={t:.2f}s | "
                          f"grasped={task_metrics['grasped']} lifted={task_metrics['lifted']} "
                          f"in_tray={task_metrics['in_tray']} | rate={cnt_success/cnt_episode:.1%}")
                else:
                    evaluation_results.append({
                        "elapsed_seconds": round(t, 2),
                        "allowed_seconds": round(episode_status["deadline"], 2),
                        "success_hold_seconds": round(episode_status["hold"], 3),
                        "episode": cnt_episode,
                        "success": success,
                        "drawer_opening_m": drawer_position,
                        "retreat_distance_m": retreat_distance,
                        "gripper_closed": gripper_closed
                    })

                    print(
                        f"\nEpisode {cnt_episode}/{NUM_EPISODES}: "
                        f"{'SUCCESS' if success else 'FAIL'} | "
                        f"drawer={drawer_position:.3f}m | "
                        f"retreat={retreat_distance:.3f}m | "
                        f"time={t:.2f}/{episode_status['deadline']:.2f}s | "
                        f"gripper_closed={gripper_closed} | "
                        f"success_rate={cnt_success / cnt_episode:.1%}"
                    )

                if cnt_episode >= NUM_EPISODES:
                    break

                if pp_task:
                    pp_task.reset()
                else:
                    # 이전 시도의 위치·속도 등 물리 상태 초기화
                    mujoco.mj_resetData(mj_model, mj_data)

                    offset = np.zeros(3)

                    if is_random_spawn_cabinet:
                        x = np.random.uniform(-0.1, 0.1)
                        y = np.random.uniform(-0.125, 0.0)
                        offset = np.array([x, y, 0.0])

                        cabinet_bid = mj_model.body("cabinet_root").id
                        mj_model.body_pos[cabinet_bid] = offset

                    if is_spawn_ball:
                        ball_bid = mj_model.body("ball").id
                        ball_jid = mj_model.body_jntadr[ball_bid]
                        ball_qposadr = mj_model.jnt_qposadr[ball_jid]

                        # XML의 초기 위치를 기준으로 공 위치 복원
                        # 이전 무작위 이동량이 누적되지 않도록 처리
                        mj_data.qpos[
                            ball_qposadr:ball_qposadr + 3
                        ] = mj_model.qpos0[
                            ball_qposadr:ball_qposadr + 3
                        ] + offset

                    mj_data.qpos[:pin_model.nq] = q0
                    mj_data.ctrl[:pin_model.nq] = q0
                    mj_data.qpos[drawer_qposadr] = 0.0

                    mujoco.mj_forward(mj_model, mj_data)

                # 이전 시도에서 남은 ACT 액션 초기화
                policy.reset()

                viewer.sync()
                t0 = time.time()
                t = 0.0
                episode_status = new_episode_status()
                continue
            
            renderer.update_scene(mj_data, camera="egocentric")
            rgb_overlay = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            # cv2.imshow("Wrist Camera", rgb_overlay)

            # 64, 3, 256, 256
            wrist_image = cv2.cvtColor(rgb_overlay, cv2.COLOR_BGR2RGB)
            wrist_image = cv2.resize(wrist_image, (256, 256), interpolation=cv2.INTER_LINEAR)
            wrist_image = np.transpose(wrist_image, (2, 0, 1))
            wrist_image = torch.from_numpy(wrist_image).float().div(255.0).to(device)
            # print("Wrist image shape:", wrist_image.shape)
            # cv2.waitKey(1)
            
            q = np.copy(mj_data.qpos[:pin_model.nq])
            pin.forwardKinematics(pin_model, pin_data, q)
            pin.updateFramePlacements(pin_model, pin_data)
            T_current = pin_data.oMf[frame_id]
            
            current_ee_pose = np.concatenate([T_current.translation,
                                      mat_to_rot6d(T_current.rotation)], axis=0)
            if is_joint_space:
                state = np.concatenate([q[:6], [q[-2]]], axis=0)
            else:
                state = np.concatenate([current_ee_pose, [q[-2]]], axis=0)
            
            batch = {
                'observation.wrist_image': wrist_image[None, :],
                'observation.state': torch.from_numpy(state).float().to(device)[None, :],
                'task': ['Pick the ball and place it in the blue tray' if pp_task else 'Opening the Cabinet'],
                
            }
            
            action = policy.select_action(batch)
            # print("Action:", action)
            if is_joint_space:
                q_sol = q0.copy()
                q_sol[:6] = action[0, :6].cpu().detach().numpy()
                q_sol[-2] = action[0, 6].cpu().detach().numpy()
                q_sol[-4] = q_sol[-2]
            else:
                R_target = rot6d_to_mat(action[0, 3:9].cpu().detach().numpy())
                p_target = action[0, :3].cpu().detach().numpy()
                T_target = pin.SE3(R_target, p_target)
                success, q_sol, _ = solve_ik_safe(pin_model, pin_data, frame_id, q, T_target)
                q_sol[-2] = action[0, 9].cpu().detach().numpy()
                q_sol[-4] = q_sol[-2]

            if not np.isfinite(q_sol).all():
                raise RuntimeError("정책이 유효하지 않은 액션을 출력했습니다.")
            q_sol[-2] = np.clip(q_sol[-2], 0.0, 0.9)
            q_sol[-4] = q_sol[-2]
            mj_data.ctrl[:pin_model.nq] = np.clip(
                q_sol, mj_model.actuator_ctrlrange[:, 0], mj_model.actuator_ctrlrange[:, 1])
            
            handle_id = mj_model.geom(name="ball_geom" if pp_task else "handle").id
            handle_pos = mj_data.geom_xpos[handle_id]
            
            pre_handle_pos = handle_pos
            pre_ee_position = T_current.translation

            for _ in range(substeps):
                # mujoco.mj_forward(mj_model, mj_data)
                mujoco.mj_step(mj_model, mj_data)


            mujoco.mj_forward(mj_model, mj_data)
            if pp_task:
                pp_task.update()
                t = float(mj_data.time)
                episode_status["success"] = pp_task.success
                episode_status["hold"] = pp_task.hold
            else:
                frame_drawer_adr = mj_model.jnt_qposadr[drawer_slide_idx]
                frame_drawer = float(mj_data.qpos[frame_drawer_adr])
                frame_gripper_closed = max(
                    float(mj_data.qpos[mj_model.jnt_qposadr[mj_model.joint(name).id]])
                    for name in ("rh_r1", "rh_l1")
                ) >= 0.15
                frame_success = is_task_success(
                    mj_data.xpos[mj_model.body("tcp_link").id],
                    mj_data.geom_xpos[mj_model.geom("handle").id],
                    frame_gripper_closed,
                    frame_drawer
                )
                was_opened = episode_status["opened"]
                # 시간은 수동 누적하지 않고 MuJoCo에서 직접 읽습니다.
                t = float(mj_data.time)
                update_episode_status(episode_status, t, dt, frame_success, frame_drawer)
                if episode_status["opened"] and not was_opened:
                    print(f"\n서랍 열림 감지: 종료 시한 {episode_status['deadline']:.1f}초")

            # 렌더링·대기 처리는 물리 서브스텝 반복문 바깥에서 1회 수행합니다.
            viewer.sync()
            t_sleep = t - (time.time() - t0)
            if t_sleep > 0:
                time.sleep(t_sleep)

        
except KeyboardInterrupt:
    print("\nSimulation interrupted by user.")

# 성공률 출력 및 시도별 평가 결과 저장 구현
if cnt_episode > 0:
    success_rate = cnt_success / cnt_episode

    print(f"\nCompleted episodes: {cnt_episode}")
    print(f"Successful episodes: {cnt_success}")
    print(f"Task success rate: {success_rate:.2%}")

    import csv

    result_dir = Path(__file__).resolve().parents[1] / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    result_path = result_dir / (
        f"{TASK_MODE}_epoch_{epoch}_{time.time_ns()}.csv"
    )

    with result_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(evaluation_results[0])
        )
        writer.writeheader()
        writer.writerows(evaluation_results)

    import json
    protocol = {"task": TASK_MODE, "seed": EVALUATION_SEED, "checkpoint": str(pretrained_policy_path.resolve()),
                "planned_episodes": NUM_EPISODES, "completed_episodes": cnt_episode,
                "successes": cnt_success, "success_rate": success_rate,
                "base_horizon_seconds": EPISODE_SECONDS,
                "success_definition": ("bilateral grasp; lift>=0.305m; whole ball in tray; release; retreat>=0.08m; speed<0.05m/s; stable 0.5s"
                    if pp_task else "drawer>=0.105m; open gripper; retreat>=0.10m; stable 0.3s"),
                "note": "same-range randomized initial positions; not out-of-distribution proof"}
    result_path.with_suffix(".json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("Results saved to:", result_path)
else:
    print("No completed episodes.")

renderer.close()

viewer.close()
# cv2.destroyAllWindows()
