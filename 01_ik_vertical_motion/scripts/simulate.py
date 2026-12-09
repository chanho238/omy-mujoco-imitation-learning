import os
import time

import mujoco
import mujoco.viewer as mj_view

script_dir = os.path.dirname(os.path.abspath(__file__))
xml_path = os.path.abspath(os.path.join(
    script_dir, "../asset/robotis_omy/scene.xml"
))
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

try:
    with mj_view.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.001)
except KeyboardInterrupt:
    print("\nSimulation interrupted. Closing viewer...")