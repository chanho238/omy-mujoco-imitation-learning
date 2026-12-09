import argparse
from contextlib import nullcontext
import csv
import math
import os
import time

import mujoco
import mujoco.viewer as mj_view
import numpy as np


parser = argparse.ArgumentParser(description="OMY 말단 수직 직선 운동 및 CSV 측정")
parser.add_argument("--headless", action="store_true",
                    help="뷰어 없이 16초 분량의 물리 계산과 CSV 저장을 수행합니다.")
args = parser.parse_args()

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)
xml_path = os.path.join(project_dir, "asset", "robotis_omy", "scene.xml")
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

result_dir = os.path.join(project_dir, "results")
os.makedirs(result_dir, exist_ok=True)

arm_names = [f"Joint{i}" for i in range(1, 7)]

arm_ids = [model.actuator(name).id for name in arm_names]
qpos_ids = [
    model.jnt_qposadr[model.joint(name).id]
    for name in arm_names
]

gripper_names = ["rh_r1", "rh_r2", "rh_l1", "rh_l2"]
gripper_ids = [
    model.actuator(name).id for name in gripper_names
]

# 목표 경로
X_FIXED = 0.25
Y_FIXED = -0.343
Z_LOW = 0.42
Z_HIGH = 0.54
PERIOD = 8.0
DURATION = 16.0


def target_position(t):
    z = Z_LOW + (Z_HIGH - Z_LOW) * 0.5 * (
        1.0 - math.cos(2.0 * math.pi * t / PERIOD)
    )
    return np.array([X_FIXED, Y_FIXED, z])


def calculate_joint_angles(t):
    x, _, z = target_position(t)

    # 현재 OMY 모델의 기구학 치수 [m]
    L1 = 0.247
    L2 = 0.2195
    base_height = 0.1715
    wrist_height = 0.1155

    s = z - base_height - wrist_height

    c3 = (
        x * x + s * s - L1 * L1 - L2 * L2
    ) / (2.0 * L1 * L2)

    if abs(c3) > 1.0 + 1e-10:
        raise ValueError("도달할 수 없는 목표 위치입니다.")

    q3 = math.acos(float(np.clip(c3, -1.0, 1.0)))

    q2 = math.atan2(x, s) - math.atan2(
        L2 * math.sin(q3),
        L1 + L2 * math.cos(q3)
    )

    # 말단 자세를 유지하는 손목 보상
    q4 = -q2 - q3

    q = np.array([0.0, q2, q3, q4, 0.0, 0.0])

    limits = model.actuator_ctrlrange[arm_ids]
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("목표 관절각이 제어 범위를 벗어났습니다.")

    return q


# 별도 상태에서 기구학 계산과 실제 XML이 일치하는지 확인
check_data = mujoco.MjData(model)

for test_t in np.linspace(0.0, PERIOD, 17):
    check_data.qpos[qpos_ids] = calculate_joint_angles(test_t)
    mujoco.mj_forward(model, check_data)

    error = np.linalg.norm(
        check_data.site("tcp").xpos - target_position(test_t)
    )
    if error > 1e-6:
        raise ValueError(
            f"TCP 또는 모델 치수를 확인하세요. 기구학 오차: {error} m"
        )

print("기구학 확인 완료")
print("제어 입력 개수:", model.nu)

# 실제 시뮬레이션의 시작 자세 설정
initial_angles = calculate_joint_angles(0.0)
data.qpos[qpos_ids] = initial_angles
data.ctrl[arm_ids] = initial_angles
data.ctrl[gripper_ids] = 0.0

mujoco.mj_forward(model, data)

# 시작 자세에서 약 1초 동안 안정화
for _ in range(round(1.0 / model.opt.timestep)):
    mujoco.mj_step(model, data)

motion_start = data.time
records = []
step_count = 0
max_horizontal_error = 0.0
max_position_error = 0.0

try:
    viewer_context = nullcontext(None) if args.headless else mj_view.launch_passive(model, data)
    with viewer_context as viewer:
        while (
            (viewer is None or viewer.is_running())
            and data.time - motion_start < DURATION - 1e-9
        ):
            step_start = time.perf_counter()
            t = data.time - motion_start

            # 목표각만 전달하고 실제 운동은 물리 엔진으로 계산
            data.ctrl[arm_ids] = calculate_joint_angles(t)
            data.ctrl[gripper_ids] = 0.0

            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)

            elapsed = data.time - motion_start
            target = target_position(elapsed)
            actual = data.site("tcp").xpos.copy()

            horizontal_error = np.linalg.norm(
                actual[:2] - target[:2]
            )
            position_error = np.linalg.norm(actual - target)

            max_horizontal_error = max(
                max_horizontal_error, horizontal_error
            )
            max_position_error = max(
                max_position_error, position_error
            )

            # 5스텝마다 좌표 기록
            if step_count % 5 == 0:
                records.append([
                    elapsed,
                    *target,
                    *actual,
                    horizontal_error * 1000.0,
                    position_error * 1000.0
                ])

            step_count += 1
            if viewer is not None:
                viewer.sync()

            remaining = (
                model.opt.timestep
                - (time.perf_counter() - step_start)
            )
            if not args.headless and remaining > 0:
                time.sleep(remaining)

except KeyboardInterrupt:
    print("\n사용자가 시뮬레이션을 종료했습니다.")

finally:
    csv_path = os.path.join(result_dir, "vertical_trajectory.csv")

    with open(
        csv_path, "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "time_s",
            "target_x_m", "target_y_m", "target_z_m",
            "actual_x_m", "actual_y_m", "actual_z_m",
            "horizontal_error_mm", "position_error_mm"
        ])
        writer.writerows(records)

    print(f"측정 시간: {data.time - motion_start:.3f}초")
    print(
        f"최대 수평 오차: "
        f"{max_horizontal_error * 1000.0:.3f} mm"
    )
    print(
        f"최대 3차원 위치 오차: "
        f"{max_position_error * 1000.0:.3f} mm"
    )
    print("결과 저장:", csv_path)