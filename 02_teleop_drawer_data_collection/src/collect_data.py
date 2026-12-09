"""Week 7: reference-based OMY teleoperation and LeRobot 0.3.3 recording.

Run from the project: QT_QPA_PLATFORM=xcb python src/collect_data.py
1/2 (including keypad): up/down; arrows: XY; Y/U: roll; Space: grip.
Enter: record; Left Shift: save then reset; Delete: discard then reset.
3: next cabinet position (only with an empty buffer); Esc: save partial and exit.
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
import cv2
os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"
import argparse
import csv
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue
import time

import glfw
import mujoco
import mujoco.viewer as mj_view
import numpy as np
import pinocchio as pin
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from ik import solve_ik_safe

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ID = "local/omy_hw7"
TASK = "Opening the Cabinet"
FPS = 50
DT = 1.0 / FPS
DELTA = 0.002
# Translations of cabinet_root, not absolute coordinates of the handle.
POSITIONS = [
    ("center", [0.0, 0.0, 0.0]),
    ("x_minus", [-0.05, 0.0, 0.0]),
    ("x_plus", [0.05, 0.0, 0.0]),
    ("y_minus", [0.0, -0.05, 0.0]),
    ("diagonal", [0.05, -0.05, 0.0]),
]


def mat_to_rot6d(mat):
    # Same row-based rotation representation as the reference code.
    return mat[:2, :].copy().reshape(6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--position", type=int, choices=range(len(POSITIONS)), default=0)
    args = parser.parse_args()
    root = args.root or PROJECT_ROOT / "dataset" / datetime.now().strftime("hw7_%Y%m%d_%H%M%S_%f")
    root = root.expanduser().resolve()

    pose_names = ["x", "y", "z", "r00", "r01", "r02", "r10", "r11", "r12", "gripper"]
    features = {
        "observation.images.wrist": {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
        "observation.state": {"dtype": "float32", "shape": (10,), "names": pose_names},
        "action": {"dtype": "float32", "shape": (10,), "names": pose_names},
        "observation.cabinet_position": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
        "observation.drawer_position": {"dtype": "float32", "shape": (1,), "names": ["slide_m"]},
    }
    model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "asset" / "scene.xml"))
    data = mujoco.MjData(model)
    cabinet_bid = model.body("cabinet_root").id
    drawer_qadr = int(model.jnt_qposadr[model.joint("drawer_slide").id])
    pin_model, _, _ = pin.buildModelsFromUrdf(
        str(PROJECT_ROOT / "asset" / "urdf_omy" / "omy.urdf"),
        package_dirs=[str(PROJECT_ROOT / "asset" / "urdf_omy")],
    )
    pin_data = pin_model.createData()
    frame_id = pin_model.getFrameId("tcp_link")
    q0 = np.array([1.57079629, 0.325819591, -1.73266281, 0.930127424,
                   -1.57079296, -1.57080310, 0, 0, 0, 0])
    if pin_model.nq != len(q0) or model.nu != len(q0):
        raise ValueError("Robot layout differs from the supplied reference model.")
    if not pin_model.existFrame("tcp_link"):
        raise ValueError("tcp_link frame is missing.")
    if args.append:
        if not (root / "meta" / "info.json").exists():
            raise FileNotFoundError("Append requires an existing dataset: " + str(root))
        dataset = LeRobotDataset(REPO_ID, root=root, video_backend="pyav")
        for key, feature in features.items():
            if key not in dataset.features or tuple(dataset.features[key]["shape"]) != feature["shape"]:
                raise ValueError("Existing dataset schema differs: " + key)
        if dataset.fps != FPS:
            raise ValueError("Existing dataset FPS differs.")
    else:
        if root.exists():
            raise FileExistsError("Dataset already exists; choose another --root or use --append.")
        dataset = LeRobotDataset.create(
            repo_id=REPO_ID, root=root, fps=FPS, robot_type="omy",
            features=features, use_videos=True, video_backend="pyav",
        )

    if dataset.episode_buffer is None:
        dataset.episode_buffer = dataset.create_episode_buffer()
    events = SimpleQueue()
    position_index = args.position
    recording = False
    gripper_closed = False
    ee_position_0 = np.array([0.113, -0.1895, 0.535])
    ee_rotvec_0 = np.array([0.37008376, -1.53892958, -0.37008376])
    ee_position = ee_position_0.copy()
    eulers = np.zeros(3)
    renderer = None
    last_toggle = {}
    measured_start = None
    measured_frames = 0
    max_drawer = 0.0
    ik_failures = 0

    def key_callback(key):
        events.put(key)

    def reset():
        nonlocal ee_position, eulers, gripper_closed
        mujoco.mj_resetData(model, data)
        model.body_pos[cabinet_bid] = POSITIONS[position_index][1]
        data.qpos[:pin_model.nq] = q0
        data.ctrl[:pin_model.nq] = q0
        ee_position = ee_position_0.copy()
        eulers = np.zeros(3)
        gripper_closed = False
        mujoco.mj_forward(model, data)
        print("[POSITION]", position_index, POSITIONS[position_index], flush=True)

    def save(reason):
        nonlocal recording
        recording = False
        count = dataset.episode_buffer["size"] if dataset.episode_buffer else 0
        if count == 0:
            print("[SAVE] No frames to save.", flush=True)
            return
        episode = dataset.meta.total_episodes
        elapsed = time.perf_counter() - measured_start if measured_start else 0.0
        dataset.save_episode()
        summary = root / "episode_summary.csv"
        new_file = not summary.exists()
        with summary.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["episode", "position_label", "root_x", "root_y", "root_z",
                                 "frames", "dataset_duration_s", "wall_duration_s", "wall_fps",
                                 "max_drawer_m", "ik_failure_frames", "save_reason"])
            writer.writerow([episode, POSITIONS[position_index][0], *POSITIONS[position_index][1],
                             count, count / FPS, round(elapsed, 3),
                             round(measured_frames / elapsed, 2) if elapsed else 0,
                             round(max_drawer, 6), ik_failures, reason])
        print(f"[SAVED] episode={episode} frames={count} max_drawer={max_drawer:.4f}m reason={reason}", flush=True)

    reset()
    print("\nROOT:", root, "\nREPO_ID:", REPO_ID, flush=True)
    print("1/2: Z  Arrows: XY  Y/U: roll  Space: grip\n"
          "Enter: record  Left Shift: save/reset  Delete: discard/reset\n"
          "3: next cabinet position  Esc: save partial and exit", flush=True)
    try:
        with mj_view.launch_passive(model, data, key_callback=key_callback) as viewer:
            renderer = mujoco.Renderer(model, height=480, width=640)
            cv2.namedWindow("Wrist Camera", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Wrist Camera", 640, 480)
            viewer.cam.azimuth = 200
            viewer.cam.elevation = -25
            viewer.cam.distance = 1.5
            viewer.cam.lookat[:] = [0.2, -0.3, 0.5]
            quit_requested = False
            while viewer.is_running() and not quit_requested:
                loop_start = time.perf_counter()
                while not events.empty():
                    key = events.get()
                    # Debounce repeated toggle keys, but keep each movement event.
                    if key in (glfw.KEY_SPACE, glfw.KEY_ENTER, glfw.KEY_KP_ENTER,
                               glfw.KEY_LEFT_SHIFT, glfw.KEY_DELETE, glfw.KEY_3, glfw.KEY_KP_3):
                        now = time.perf_counter()
                        if now - last_toggle.get(key, -1) < 0.3:
                            continue
                        last_toggle[key] = now
                    if key in (glfw.KEY_1, glfw.KEY_KP_1):
                        ee_position[2] += DELTA
                    elif key in (glfw.KEY_2, glfw.KEY_KP_2):
                        ee_position[2] -= DELTA
                    elif key == glfw.KEY_LEFT:
                        ee_position[1] -= DELTA
                    elif key == glfw.KEY_RIGHT:
                        ee_position[1] += DELTA
                    elif key == glfw.KEY_UP:
                        ee_position[0] -= DELTA
                    elif key == glfw.KEY_DOWN:
                        ee_position[0] += DELTA
                    elif key == glfw.KEY_Y:
                        eulers[0] += DELTA
                    elif key == glfw.KEY_U:
                        eulers[0] -= DELTA
                    elif key == glfw.KEY_SPACE:
                        gripper_closed = not gripper_closed
                    elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
                        if not recording:
                            recording = True
                            measured_start = time.perf_counter()
                            measured_frames = 0
                            max_drawer = float(data.qpos[drawer_qadr])
                            ik_failures = 0
                            print("[RECORDING] position=", POSITIONS[position_index][0], flush=True)
                    elif key == glfw.KEY_LEFT_SHIFT:
                        save("manual_save")
                        reset()
                    elif key == glfw.KEY_DELETE:
                        recording = False
                        dataset.clear_episode_buffer()
                        print("[DISCARD] Current unsaved episode discarded.", flush=True)
                        reset()
                    elif key in (glfw.KEY_3, glfw.KEY_KP_3):
                        if recording or (dataset.episode_buffer and dataset.episode_buffer["size"]):
                            print("[POSITION] Save or discard the episode first.", flush=True)
                        else:
                            position_index = (position_index + 1) % len(POSITIONS)
                            reset()
                    elif key == glfw.KEY_ESCAPE:
                        quit_requested = True
                if quit_requested:
                    break

                q = data.qpos[:pin_model.nq].copy()
                pin.forwardKinematics(pin_model, pin_data, q)
                pin.updateFramePlacements(pin_model, pin_data)
                current = pin_data.oMf[frame_id]
                state = np.concatenate([current.translation.copy(), mat_to_rot6d(current.rotation), [q[-2]]]).astype(np.float32)
                rotation = pin.rpy.rpyToMatrix(eulers) @ pin.exp3(ee_rotvec_0)
                target = pin.SE3(rotation, ee_position.copy())
                success, q_sol, _ = solve_ik_safe(pin_model, pin_data, frame_id, q, target)
                if not success:
                    q_sol = q.copy()
                    if recording:
                        ik_failures += 1
                q_sol[-2] = np.clip(q[-2] + (0.04 if gripper_closed else -0.04), 0.0, 0.9)
                q_sol[-4] = q_sol[-2]
                q_sol[-1] = q_sol[-3] = 0.0
                data.ctrl[:pin_model.nq] = q_sol
                action = np.concatenate([target.translation, mat_to_rot6d(rotation), [q_sol[-2]]]).astype(np.float32)
                renderer.update_scene(data, camera="egocentric")
                rgb = renderer.render()
                cv2.imshow("Wrist Camera", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)
                if recording:
                    drawer = float(data.qpos[drawer_qadr])
                    max_drawer = max(max_drawer, drawer)
                    dataset.add_frame({
                        "observation.images.wrist": cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA),
                        "observation.state": state,
                        "action": action,
                        "observation.cabinet_position": model.body_pos[cabinet_bid].astype(np.float32).copy(),
                        "observation.drawer_position": np.array([drawer], dtype=np.float32),
                    }, task=TASK)
                    measured_frames += 1
                for _ in range(max(1, round(DT / model.opt.timestep))):
                    mujoco.mj_step(model, data)
                viewer.sync()
                remaining = DT - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
        save("window_closed_or_escape_partial")
    except KeyboardInterrupt:
        print("\nInterrupted; saving current partial episode.", flush=True)
        save("keyboard_interrupt_partial")
    finally:
        dataset.stop_image_writer()
        if renderer is not None:
            renderer.close()
        cv2.destroyAllWindows()
    print("\nDataset:", root, flush=True)
    print("Episodes:", dataset.meta.total_episodes, "Frames:", dataset.meta.total_frames, flush=True)


if __name__ == "__main__":
    main()
