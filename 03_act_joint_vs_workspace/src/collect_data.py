import os
import time
import cv2
import glfw
import mujoco
import mujoco.viewer as mj_view
import numpy as np
import pinocchio as pin
import shutil

from ik import solve_ik_safe

from lerobot.datasets.lerobot_dataset import LeRobotDataset

def key_callback(keycode):
    global pre_keycode, key_state, gripper_state

    if keycode == glfw.KEY_SPACE:
        gripper_state = not gripper_state

    if keycode == glfw.KEY_LEFT_SHIFT:
        print("Reset")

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

is_random_spawn_cabinet = False
is_joint_space = False

NUM_DEMO = 3
if is_random_spawn_cabinet:
    ROOT      = '../dataset/cabinet_opening_random_spawn' + ('_joint' if is_joint_space else '')
else:
    ROOT      = '../dataset/cabinet_opening' + ('_joint' if is_joint_space else '')

REPO_NAME = 'OMY'
TASK_NAME = 'Opening the Cabinet'

np.random.seed(20)

xml_path = os.path.abspath("../asset/scene.xml")
    
urdf_path = os.path.abspath("../asset/urdf_omy/omy.urdf")
mesh_path = os.path.abspath("../asset/urdf_omy")

while True:
    anwser = input(f"Select one of the following options to proceed:\n"
                f"1. Create a new dataset at {ROOT} (this will remove pre dataset).\n"
                f"2. Append to the existing dataset at {ROOT}.\n"
                f"Enter 1 or 2: ")

    if anwser == '1':
        if os.path.exists(ROOT):
            shutil.rmtree(ROOT)
            
        if is_joint_space:
            dataset = LeRobotDataset.create(
                repo_id=REPO_NAME,
                root = ROOT,
                robot_type="omy",
                fps=50,
                features={
                    "observation.wrist_image": {
                        "dtype": "image",
                        "shape": (480, 640, 3),
                        "names": ["height", "width", "channel"],
                    },
                    "observation.state": {
                        "dtype": "float64",
                        "shape": (7,),
                        "names": [
                            "joint1", "joint2", "joint3",
                            "joint4", "joint5", "joint6",
                            "gripper",
                        ],
                    },
                    "action": {
                        "dtype": "float64",
                        "shape": (7,),
                        "names": [
                            "joint1", "joint2", "joint3",
                            "joint4", "joint5", "joint6",
                            "gripper",
                        ],
                    },
                },
                image_writer_threads=10,
                image_writer_processes=5,
            )
            
        else:
            dataset = LeRobotDataset.create(
                repo_id=REPO_NAME,
                root = ROOT,
                robot_type="omy",
                fps=50,
                features={
                    "observation.wrist_image": {
                        "dtype": "image",
                        "shape": (480, 640, 3),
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
                image_writer_threads=10,
                image_writer_processes=5,
            )
        print("Creating a new dataset...")
            
        break
    
    elif anwser == '2':
        if os.path.exists(ROOT):
            dataset = LeRobotDataset(
                repo_id=REPO_NAME,
                root = ROOT,
            )
            print("Appending to the existing dataset...")
            
        else:
            print(f"The folder {ROOT} does not exist.")
        
        break
    
    else:
        print("Invalid input. Please enter 1 or 2.")
        continue
        

mj_model = mujoco.MjModel.from_xml_path(xml_path)
mj_data = mujoco.MjData(mj_model)
drawer_slide_idx = mj_model.joint(name="drawer_slide").jntid

if is_random_spawn_cabinet:
    cabinet_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "cabinet_root")
    x = np.random.uniform(-0.1, 0.1)
    y = np.random.uniform(-0.1, 0.1)
    z = 0.0
    mj_model.body_pos[cabinet_bid] = [x, y, z]

pin_model, _, _ = pin.buildModelsFromUrdf(urdf_path, package_dirs=[mesh_path])
pin_data = pin_model.createData()
frame_id = pin_model.getFrameId("tcp_link")

action = np.zeros(7)
episode_id = 0
record_flag = False

q0 = np.array([1.57079629, 0.325819591, -1.73266281, 0.930127424, -1.57079296, -1.57080310,0,0,0,0])
mj_data.qpos[:pin_model.nq] = q0
ee_position_0 = np.array([0.113, -0.1895, 0.535])
ee_rotvec_0 = np.array([0.37008376, -1.53892958, -0.37008376])

delta = 0.002
max_grip = 0.9
min_grip = 0.0
key_state = {}
pre_keycode = None
gripper_state = False

dt = 0.02 # 50Hz

t0 = time.time()
t = 0.0
try:
    with mj_view.launch_passive(mj_model, mj_data, key_callback=key_callback) as viewer:
        renderer = mujoco.Renderer(mj_model, 480, 640)
        
        viewer.cam.azimuth = 200
        viewer.cam.elevation = -25
        viewer.cam.distance = 1.5
        viewer.cam.lookat[:] = [0.2, -0.3, 0.5]

        pin.forwardKinematics(pin_model, pin_data, q0)
        pin.updateFramePlacements(pin_model, pin_data)
        current_SE3 = pin_data.oMf[frame_id]
        ee_position = ee_position_0.copy()

        eulers = np.zeros(3)

        while viewer.is_running() and episode_id < NUM_DEMO:
            if key_state.get(glfw.KEY_J):
                ee_position[2] -= delta
            elif key_state.get(glfw.KEY_K):
                ee_position[2] += delta
            elif key_state.get(glfw.KEY_LEFT):
                ee_position[1] -= delta
            elif key_state.get(glfw.KEY_RIGHT):
                ee_position[1] += delta
            elif key_state.get(glfw.KEY_UP):
                ee_position[0] -= delta
            elif key_state.get(glfw.KEY_DOWN):
                ee_position[0] += delta
            elif key_state.get(glfw.KEY_Y):
                eulers[0] += delta
            elif key_state.get(glfw.KEY_U):
                eulers[0] -= delta 
            elif key_state.get(glfw.KEY_LEFT_SHIFT):
                if dataset.episode_buffer["size"] == 0:
                    print("Please start recording first by pressing Right Shift + any movement key")
                    key_state = {}
                    continue

                print(f"Resetting the environment for the next episode: {episode_id}/{NUM_DEMO}")
                episode_id += 1
                record_flag = False
                
                ee_position = ee_position_0.copy()
                eulers = np.zeros(3)
                gripper_state = False
                key_state = {}
                
                mj_data.qpos[:pin_model.nq] = q0
                mj_data.qpos[drawer_slide_idx] = 0.0
                mj_data.qvel[:] = 0.0
                mj_data.qacc[:] = 0.0
                mujoco.mj_forward(mj_model, mj_data)
                
                pin.forwardKinematics(pin_model, pin_data, q0)
                pin.updateFramePlacements(pin_model, pin_data)
                
                dataset.save_episode()

                if is_random_spawn_cabinet:
                    cabinet_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "cabinet_root")
                    x = np.random.uniform(-0.1, 0.1)
                    y = np.random.uniform(-0.125, 0.0)
                    z = 0.0
                    mj_model.body_pos[cabinet_bid] = [x, y, z]


            elif key_state.get(glfw.KEY_RIGHT_SHIFT):
                if not record_flag and sum(action) != 0:
                    record_flag = True
                    print("Start recording")
            
            R_0 = pin.exp3(ee_rotvec_0)
            R_target = pin.rpy.rpyToMatrix(eulers) @ R_0
            T_target = pin.SE3(R_target, ee_position)

            ee_rotvec_target = pin.log3(R_target)
            # print(f"ee position: {ee_position}, ee rotvec: {ee_rotvec_target}, joint pos: {mj_data.qpos[:pin_model.nq]}")
            q = np.copy(mj_data.qpos[:pin_model.nq])
            pin.forwardKinematics(pin_model, pin_data, q)
            pin.updateFramePlacements(pin_model, pin_data)
            T_current = pin_data.oMf[frame_id]
            current_ee_pose = np.concatenate([T_current.translation,
                                      mat_to_rot6d(T_current.rotation)], axis=0)

            success, q_sol, _ = solve_ik_safe(pin_model, pin_data, frame_id, q, T_target)

            target_ee_pose = np.concatenate([T_target.translation,
                                          mat_to_rot6d(T_target.rotation)], axis=0)

            if gripper_state:
                q_sol[-2] = min(q_sol[-2] + delta * 20, max_grip)
            else:
                q_sol[-2] = max(q_sol[-2] - delta * 20, min_grip)
            q_sol[-4] = q_sol[-2]

            q_sol[-1] = 0.0
            q_sol[-3] = 0.0

            mj_data.ctrl[:pin_model.nq] = q_sol

            renderer.update_scene(mj_data, camera="egocentric")
            rgb_overlay = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            cv2.imshow("Wrist Camera", rgb_overlay)

            wrist_image = cv2.cvtColor(rgb_overlay, cv2.COLOR_BGR2RGB)
            # wrist_image = cv2.resize(wrist_image, (256, 256), interpolation=cv2.INTER_LINEAR)

            if is_joint_space:
                state = np.concatenate([q[:6], [q[-2]]], axis=0)
                action = np.concatenate([q_sol[:6], [q_sol[-2]]], axis=0)
            else:
                state = np.concatenate([current_ee_pose, [q[-2]]], axis=0)
                action = np.concatenate([target_ee_pose, [q_sol[-2]]], axis=0)
                
            cv2.waitKey(1)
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

            t += dt
            t_sleep = t - (time.time() - t0)

            viewer.sync()
            with viewer.lock():
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = False
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = False
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_INERTIA] = False
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = True

            viewer.sync()       
            if t_sleep > 0:
                time.sleep(t_sleep)

except KeyboardInterrupt:
    print("\nSimulation interrupted. Closing viewer...")

renderer.close()
viewer.close()
cv2.destroyAllWindows()

# shutil.rmtree(dataset.root / 'images')