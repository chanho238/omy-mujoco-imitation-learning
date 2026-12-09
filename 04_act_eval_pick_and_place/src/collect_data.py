import os
import time
import cv2
import glfw
import mujoco
import mujoco.viewer as mj_view
import numpy as np
import pinocchio as pin
import shutil
import json
from pathlib import Path
from pick_place import PickPlaceTask, HOME_Q, HOME_TCP, DOWN_ROTATION, pin_target_from_tcp

from ik import solve_ik_safe

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def solve_manual_step(model, data, frame_id, previous_command, target):
    """수동 Pick-and-Place의 작은 이동만 허용하고 실패 시 이전 명령 유지."""
    try:
        ok, candidate, error = solve_ik_safe(
            model, data, frame_id, previous_command.copy(), target,
            max_iters=120, eps=5e-4, dt=0.2, damp=1e-4,
        )
    except (np.linalg.LinAlgError, ValueError, RuntimeError) as exc:
        return False, previous_command.copy(), f"IK 계산 오류: {exc}"
    if not ok or not np.all(np.isfinite(candidate)):
        return False, previous_command.copy(), "도달할 수 없는 목표 또는 IK 미수렴"
    if np.max(np.abs(candidate[:6] - previous_command[:6])) > 0.10:
        return False, previous_command.copy(), "급격한 관절 자세 변화 감지"
    if (np.any(candidate[:6] < model.lowerPositionLimit[:6])
            or np.any(candidate[:6] > model.upperPositionLimit[:6])):
        return False, previous_command.copy(), "관절 가동 범위 초과"
    return True, candidate, ""


def key_callback(keycode):
    global pre_keycode, key_state, gripper_state

    if keycode == glfw.KEY_SPACE:
        gripper_state = not gripper_state

    if keycode == glfw.KEY_LEFT_SHIFT:
        print("Reset")

    if keycode == glfw.KEY_H:
        key_state = {}
        pre_keycode = None
        return

    if keycode == pre_keycode:
        key_state[keycode] = True
    else:
        key_state = {}
        key_state[keycode] = True

    pre_keycode = keycode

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

# 기존 파일을 재사용하며 환경변수로 Task를 선택합니다.
TASK_MODE = os.environ.get("OMY_TASK", "pick_place")
if TASK_MODE not in ("cabinet", "pick_place"):
    raise ValueError("OMY_TASK must be cabinet or pick_place")
COLLECTION_SPLIT = os.environ.get("OMY_SPLIT", "train")
if COLLECTION_SPLIT not in ("train", "val"):
    raise ValueError("OMY_SPLIT must be train or val")
AUTO_DEMO = TASK_MODE == "pick_place" and os.environ.get("OMY_AUTO", "0") == "1"
is_random_spawn_cabinet = TASK_MODE == "cabinet"
is_joint_space = True
is_spawn_ball = True
NUM_DEMO = int(os.environ.get("OMY_DEMOS", "30"))
ROOT = (f"../dataset/pick_place_joint/{COLLECTION_SPLIT}" if TASK_MODE == "pick_place"
        else "../dataset/cabinet_opening_formal_joint")
REPO_NAME = "omy_pick_place" if TASK_MODE == "pick_place" else "OMY"
TASK_NAME = "Pick the ball and place it in the blue tray" if TASK_MODE == "pick_place" else "Opening the Cabinet"
COLLECTION_SEED = int(os.environ.get("OMY_SEED", "20" if COLLECTION_SPLIT == "train" else "1020"))
np.random.seed(COLLECTION_SEED)
xml_path = os.path.abspath("../asset/scene_pick_place.xml" if TASK_MODE == "pick_place" else "../asset/scene_with_ball.xml")
urdf_path = os.path.abspath("../asset/urdf_omy/omy.urdf")
mesh_path = os.path.abspath("../asset/urdf_omy")

while True:
    anwser = input(f"Select one of the following options to proceed:\n"
                f"1. Create a new dataset at {ROOT} (existing datasets are retained).\n"
                f"2. Append to the existing dataset at {ROOT}.\n"
                f"Enter 1 or 2: ")

    if anwser == '1':
        if os.path.exists(ROOT):
            print("기존 데이터는 지우지 않습니다. 이어서 수집하려면 2를 선택하세요.")
            continue
            
        if is_joint_space:
            dataset = LeRobotDataset.create(
                repo_id=REPO_NAME,
                root = ROOT,
                robot_type="omy",
                use_videos=False,
                fps=50,
                features={
                    "observation.wrist_image": {
                        "dtype": "image",
                        "shape": (256, 256, 3),
                        "names": ["height", "width", "channel"],
                    },
                    "observation.state": {
                        "dtype": "float64",
                        "shape": (7,), # joint space
                        "names": ["state"],
                    },
                    "action": {
                        "dtype": "float64",
                        "shape": (7,), # joint space
                        "names": ["action"],
                    },
                },
                image_writer_threads=2,
                image_writer_processes=0,
            )
            
        else:
            dataset = LeRobotDataset.create(
                repo_id=REPO_NAME,
                root = ROOT,
                robot_type="omy",
                use_videos=False,
                fps=50,
                features={
                    "observation.wrist_image": {
                        "dtype": "image",
                        "shape": (256, 256, 3),
                        "names": ["height", "width", "channel"],
                    },
                    "observation.state": {
                        "dtype": "float64",
                        "shape": (10,),
                        "names": ["state"],
                    },
                    "action": {
                        "dtype": "float64",
                        "shape": (10,),
                        "names": ["action"],
                    },
                },
                image_writer_threads=2,
                image_writer_processes=0,
            )
        print("Creating a new dataset...")
            
        break
    
    elif anwser == '2':
        if os.path.exists(ROOT):
            dataset = LeRobotDataset(
                repo_id=REPO_NAME,
                root = ROOT,
            )
            dataset.start_image_writer(num_processes=0, num_threads=2)
            print("Appending to the existing dataset...")
            
        else:
            print(f"The folder {ROOT} does not exist.")
            continue
        
        break
    
    else:
        print("Invalid input. Please enter 1 or 2.")
        continue
        

mj_model = mujoco.MjModel.from_xml_path(xml_path)
mj_data = mujoco.MjData(mj_model)
drawer_slide_idx = int(mj_model.joint(name="drawer_slide").id) if TASK_MODE == "cabinet" else None

pin_model, _, _ = pin.buildModelsFromUrdf(urdf_path, package_dirs=[mesh_path])

pin_data = pin_model.createData()
frame_id = pin_model.getFrameId("tcp_link")

action = np.zeros(7)
episode_id = dataset.meta.total_episodes if TASK_MODE == "pick_place" else 0
record_flag = False

q0 = np.array([1.57079629, 0.325819591, -1.73266281, 0.930127424, -1.57079296, -1.57080310,0,0,0,0])
if TASK_MODE == "pick_place":
    q0 = HOME_Q.copy()
mj_data.qpos[:pin_model.nq] = q0
mj_data.ctrl[:pin_model.nq] = q0
ee_position_0 = np.array([0.113, -0.1895, 0.535])
ee_rotvec_0 = np.array([0.37008376, -1.53892958, -0.37008376])
if TASK_MODE == "pick_place":
    ee_position_0 = HOME_TCP.copy()
    ee_rotvec_0 = pin.log3(DOWN_ROTATION)

delta = 0.002
# 수동 Pick-and-Place 이동 속도: 0.8 mm / 20 ms = 4 cm/s.
move_delta = 0.0008 if TASK_MODE == "pick_place" and not AUTO_DEMO else delta
max_grip = 0.9
min_grip = 0.0
key_state = {}
pre_keycode = None
gripper_state = False

dt = 0.02 # 50Hz

t0 = time.time()
t = 0.0
pp_task = PickPlaceTask(mj_model, mj_data, seed=COLLECTION_SEED) if TASK_MODE == "pick_place" else None
if pp_task:
    for _ in range(episode_id):
        pp_task.reset()
    manifest = Path(ROOT) / "collection_protocol.json"
    protocol = {"task": "pick_place", "split": COLLECTION_SPLIT, "seed": COLLECTION_SEED,
                "demo_source": "scripted_IK_expert" if AUTO_DEMO else "keyboard_teleoperation",
                "image_shape": [256, 256, 3], "fps": 50,
                "state_action_shape": [7], "source_xy_jitter_m": 0.015}
    if manifest.exists():
        old_protocol = json.loads(manifest.read_text())
        if old_protocol != protocol:
            raise RuntimeError("기존 수집 설정이 다릅니다. 동일한 OMY_SPLIT/OMY_AUTO/OMY_SEED를 사용하세요.")
    else:
        manifest.write_text(json.dumps(protocol, indent=2), encoding="utf-8")


def discard_recording():
    dataset._wait_image_writer()
    dataset.clear_episode_buffer()


def save_recording():
    index = dataset.meta.total_episodes
    metrics = pp_task.metrics() if pp_task else {}
    dataset.save_episode()
    if pp_task:
        with (Path(ROOT) / "demonstration_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"episode": index, "source_xy": pp_task.start_xy.tolist(),
                "demo_source": "scripted_IK_expert" if AUTO_DEMO else "keyboard_teleoperation",
                **metrics}) + "\n")


def reset_collection_episode(resample=True):
    global ee_position, eulers, gripper_state, key_state, record_flag, t0, t
    global manual_q_command, accepted_ee_position, accepted_eulers
    if pp_task:
        pp_task.reset(None if resample else pp_task.start_xy)
    else:
        mujoco.mj_resetData(mj_model, mj_data)
        offset = np.array([np.random.uniform(-.1, .1), np.random.uniform(-.125, 0.), 0.])
        mj_model.body_pos[mj_model.body("cabinet_root").id] = offset
        ball_bid = mj_model.body("ball").id
        ball_adr = int(mj_model.jnt_qposadr[mj_model.body_jntadr[ball_bid]])
        mj_data.qpos[ball_adr:ball_adr+3] = mj_model.qpos0[ball_adr:ball_adr+3] + offset
        mj_data.qpos[:pin_model.nq] = q0
        mj_data.ctrl[:pin_model.nq] = q0
        mujoco.mj_forward(mj_model, mj_data)
    ee_position, eulers = ee_position_0.copy(), np.zeros(3)
    manual_q_command = q0.copy()
    accepted_ee_position, accepted_eulers = ee_position.copy(), eulers.copy()
    gripper_state, key_state, record_flag = False, {}, False
    pin.forwardKinematics(pin_model, pin_data, q0)
    pin.updateFramePlacements(pin_model, pin_data)
    if AUTO_DEMO:
        pp_task.make_expert_trajectory(pin_model, pin_data, frame_id, dt)
        record_flag = True
    t0, t = time.time(), float(mj_data.time)


reset_collection_episode(resample=False)
print(f"Task={TASK_MODE}; split={COLLECTION_SPLIT}; auto={AUTO_DEMO}; saved={episode_id}/{NUM_DEMO}")
if AUTO_DEMO:
    print("자동 시연은 IK 전문가 데이터입니다. ACT 학습 모델의 평가 결과와 구분합니다.")
elif TASK_MODE == "pick_place":
    print("수동 조작: 방향키 XY / J 하강 / K 상승 / H 정지 / Space 그리퍼")
    print("이동 키는 입력 후 계속 이동합니다. 원하는 위치에서 H로 멈추세요.")
    print("오른쪽 Shift 녹화 / 왼쪽 Shift 성공 시연 저장 / Backspace 현재 시연 폐기")
if AUTO_DEMO and episode_id >= NUM_DEMO:
    dataset.stop_image_writer()
    raise SystemExit("목표 개수가 이미 저장되어 있습니다.")
attempts = 0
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

        pin.forwardKinematics(pin_model, pin_data, q0)
        pin.updateFramePlacements(pin_model, pin_data)
        current_SE3 = pin_data.oMf[frame_id]
        ee_position = ee_position_0.copy()

        eulers = np.zeros(3)

        while viewer.is_running() and episode_id < NUM_DEMO:
            if AUTO_DEMO and pp_task.expert_finished():
                attempts += 1
                if pp_task.success and pp_task.metrics()["in_tray"]:
                    save_recording()
                    episode_id += 1
                    print(f"성공 시연 저장: {episode_id}/{NUM_DEMO}", pp_task.metrics())
                else:
                    print("실패한 전문가 시연은 저장하지 않습니다:", pp_task.metrics())
                    discard_recording()
                if episode_id >= NUM_DEMO:
                    break
                if attempts >= NUM_DEMO * 5:
                    raise RuntimeError("시연 실패가 반복되어 수집을 중단합니다.")
                reset_collection_episode()
                continue
            if AUTO_DEMO:
                key_state = {}
            if key_state.get(glfw.KEY_J):
                ee_position[2] -= move_delta
            elif key_state.get(glfw.KEY_K):
                ee_position[2] += move_delta
            elif key_state.get(glfw.KEY_LEFT):
                ee_position[1] -= move_delta
            elif key_state.get(glfw.KEY_RIGHT):
                ee_position[1] += move_delta
            elif key_state.get(glfw.KEY_UP):
                ee_position[0] -= move_delta
            elif key_state.get(glfw.KEY_DOWN):
                ee_position[0] += move_delta
            elif key_state.get(glfw.KEY_Y):
                eulers[0] += delta 
            elif key_state.get(glfw.KEY_U):
                eulers[0] -= delta 
            elif key_state.get(glfw.KEY_BACKSPACE):
                if dataset.episode_buffer["size"]:
                    discard_recording()
                reset_collection_episode(resample=False)
                print("현재 미저장 시연을 버리고 초기화했습니다.")
                continue
            elif key_state.get(glfw.KEY_LEFT_SHIFT):
                if dataset.episode_buffer["size"] == 0:
                    print("오른쪽 Shift로 녹화를 시작하세요.")
                    key_state = {}
                    continue
                if pp_task and not (pp_task.success and pp_task.metrics()["in_tray"]):
                    print("아직 Pick-and-Place 성공 조건을 충족하지 않았습니다:", pp_task.metrics())
                    key_state = {}
                    continue
                save_recording()
                episode_id += 1
                print(f"시연 저장: {episode_id}/{NUM_DEMO}")
                reset_collection_episode()
                continue
            elif key_state.get(glfw.KEY_RIGHT_SHIFT):
                if not record_flag and sum(action) != 0:
                    record_flag = True
                    print("Start recording")
            
            R_0 = pin.exp3(ee_rotvec_0)
            R_target = pin.rpy.rpyToMatrix(eulers) @ R_0
            T_target = (pin_target_from_tcp(ee_position, R_target) if pp_task
                        else pin.SE3(R_target, ee_position))

            ee_rotvec_target = pin.log3(R_target)
            # print(f"ee position: {ee_position}, ee rotvec: {ee_rotvec_target}, joint pos: {mj_data.qpos[:pin_model.nq]}")
            q = np.copy(mj_data.qpos[:pin_model.nq])
            pin.forwardKinematics(pin_model, pin_data, q)
            pin.updateFramePlacements(pin_model, pin_data)
            T_current = pin_data.oMf[frame_id]
            current_ee_pose = np.concatenate([T_current.translation,
                                      mat_to_rot6d(T_current.rotation)], axis=0)

            if AUTO_DEMO:
                q_sol = pp_task.next_expert_q()
            else:
                if pp_task:
                    success, q_sol, reason = solve_manual_step(
                        pin_model, pin_data, frame_id, manual_q_command, T_target
                    )
                    if success:
                        accepted_ee_position = ee_position.copy()
                        accepted_eulers = eulers.copy()
                    else:
                        # 목표를 계속 누적하지 않고 마지막 유효한 명령으로 복원합니다.
                        ee_position = accepted_ee_position.copy()
                        eulers = accepted_eulers.copy()
                        R_target = pin.rpy.rpyToMatrix(eulers) @ R_0
                        T_target = pin_target_from_tcp(ee_position, R_target)
                        key_state = {}
                        print(f"[수동 이동 정지] {reason}. 이전 목표 유지. 다른 방향 또는 Backspace를 누르세요.")
                else:
                    success, q_sol, _ = solve_ik_safe(pin_model, pin_data, frame_id, q, T_target)
                    if not success:
                        q_sol = q.copy()
                if gripper_state:
                    q_sol[-2] = min(q_sol[-2] + delta * 20, max_grip)
                else:
                    q_sol[-2] = max(q_sol[-2] - delta * 20, min_grip)
                q_sol[-4] = q_sol[-2]

                q_sol[-1] = 0.0
                q_sol[-3] = 0.0
                if pp_task:
                    manual_q_command = q_sol.copy()
            mj_data.ctrl[:pin_model.nq] = q_sol

            renderer.update_scene(mj_data, camera="egocentric")
            rgb_overlay = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            # cv2.imshow("Wrist Camera", rgb_overlay)

            wrist_image = cv2.cvtColor(rgb_overlay, cv2.COLOR_BGR2RGB)
            wrist_image = cv2.resize(
                wrist_image, (256, 256),
                interpolation=cv2.INTER_LINEAR
            )

            target_ee_pose = np.concatenate([T_target.translation, mat_to_rot6d(T_target.rotation)])
            if is_joint_space:
                state = np.concatenate([q[:6], [q[-2]]], axis=0)
                action = np.concatenate([q_sol[:6], [q_sol[-2]]], axis=0)
            else:
                state = np.concatenate([current_ee_pose, [q[-2]]], axis=0)
                action = np.concatenate([target_ee_pose, [q_sol[-2]]], axis=0)
                
            #cv2.waitKey(1)
            if record_flag:
                dataset.add_frame( {
                        "observation.wrist_image": wrist_image,
                        "observation.state": state,
                        "action": action,
                    }, task = TASK_NAME
                )

            for _ in range(int(dt / 0.002)):
                # mujoco.mj_forward(mj_model, mj_data)
                mujoco.mj_step(mj_model, mj_data)

            mujoco.mj_forward(mj_model, mj_data)
            if pp_task:
                pp_task.update()
            t = float(mj_data.time)
            t_sleep = t - (time.time() - t0)

            viewer.sync()
            if t_sleep > 0:
                time.sleep(t_sleep)

except KeyboardInterrupt:
    print("\nSimulation interrupted. Closing viewer...")

if dataset.episode_buffer and dataset.episode_buffer.get("size", 0):
    discard_recording()
dataset.stop_image_writer()
renderer.close()
viewer.close()
# cv2.destroyAllWindows()

# shutil.rmtree(dataset.root / 'images')
