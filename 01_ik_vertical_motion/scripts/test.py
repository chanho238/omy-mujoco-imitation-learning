import mujoco
import mujoco.viewer as mj_view
import time

xml = """
<mujoco>
  <worldbody>
    <geom name="red_box"
          type="box"
          size=".2 .2 .2"
          rgba="1 0 0 1"/>

    <geom name="green_sphere"
          pos=".2 .2 .2"
          size=".1"
          rgba="0 1 0 1"/>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

try:
    with mj_view.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.001)

except KeyboardInterrupt:
    print("\nSimulation interrupted. Closing viewer...")