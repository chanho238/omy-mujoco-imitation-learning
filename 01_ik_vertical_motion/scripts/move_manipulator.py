import argparse
import math
import os
import time

import mujoco
import mujoco.viewer as mj_view

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manual", action="store_true")
args = parser.parse_args()
script_dir = os.path.dirname(os.path.abspath(__file__))
xml_path = os.path.abspath(os.path.join(
    script_dir, "../asset/robotis_omy/scene.xml"
))
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)
print("제어 입력 개수:", model.nu)
for i in range(model.nu):
    print(i, model.actuator(i).name)
start_time = time.time()
try:
    with mj_view.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t = time.time() - start_time
            if not args.manual:
                # 강의 39쪽: 인덱스 1, 2, 3은 Joint2, Joint3, Joint4이다.
                for i in range(1, 4):
                    data.ctrl[i] = -math.sin(t) if i == 1 else math.sin(t)
                # 현재 모델의 네 그리퍼 관절은 +, -, -, + 방향이다.
                angle = 0.25 * (1.0 - math.cos(2.0 * math.pi * t / 6.0))
                for name, sign in [("rh_r1", 1), ("rh_r2", -1),
                                   ("rh_l1", -1), ("rh_l2", 1)]:
                    data.ctrl[model.actuator(name).id] = sign * angle
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.001)
except KeyboardInterrupt:
    print("\nSimulation interrupted. Closing viewer...")