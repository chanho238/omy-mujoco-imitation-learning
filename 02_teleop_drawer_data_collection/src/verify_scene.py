"""Week 7: verify the sliding drawer model and the cabinet positions.

Run from the project:  python src/verify_scene.py
Outputs (results/):
  scene_check.json       model sizes, drawer joint settings, external-force test, handle coordinates
  drawer_range.png       drawer_slide = 0 / 0.075 / 0.15 m rendered from cabinet.xml
  positions_topdown.png  cabinet body and handle for the 5 POSITIONS (top view)
Requires matplotlib for the top-view figure (pip install matplotlib).
"""
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT = PROJECT_ROOT / "results"
# Same list as collect_data.py: translations of cabinet_root.
POSITIONS = [
    ("center", [0.0, 0.0, 0.0]),
    ("x_minus", [-0.05, 0.0, 0.0]),
    ("x_plus", [0.05, 0.0, 0.0]),
    ("y_minus", [0.0, -0.05, 0.0]),
    ("diagonal", [0.05, -0.05, 0.0]),
]
Q0 = np.array([1.57079629, 0.325819591, -1.73266281, 0.930127424, -1.57079296, -1.57080310, 0, 0, 0, 0])


def reset(model, data, root_pos, drawer=0.0):
    mujoco.mj_resetData(model, data)
    model.body_pos[model.body("cabinet_root").id] = root_pos
    data.qpos[:10] = Q0
    data.ctrl[:10] = Q0
    data.qpos[model.jnt_qposadr[model.joint("drawer_slide").id]] = drawer
    mujoco.mj_forward(model, data)


def main():
    OUT.mkdir(exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "asset" / "scene.xml"))
    data = mujoco.MjData(model)
    jid = model.joint("drawer_slide").id
    qadr = model.jnt_qposadr[jid]
    drawer_bid = model.body("drawer").id
    report = {
        "model": {"njnt": int(model.njnt), "nq": int(model.nq), "nu": int(model.nu),
                  "timestep": float(model.opt.timestep)},
        "drawer_slide": {"type": "slide" if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_SLIDE else "other",
                         "axis": model.jnt_axis[jid].tolist(), "range_m": model.jnt_range[jid].tolist(),
                         "damping": float(model.dof_damping[model.jnt_dofadr[jid]]),
                         "drawer_mass_kg": round(float(model.body_subtreemass[drawer_bid]), 4)},
    }

    # External-force test: +10 N along +Y for 1.5 s, then -10 N for 1.5 s.
    reset(model, data, POSITIONS[0][1])
    samples = []
    for i in range(1500):
        data.xfrc_applied[drawer_bid, :3] = [0.0, 10.0 if i < 750 else -10.0, 0.0]
        mujoco.mj_step(model, data)
        if (i + 1) % 50 == 0:
            samples.append([round(float(data.time), 2), round(float(data.qpos[qadr]), 4)])
    data.xfrc_applied[:] = 0.0
    report["force_test"] = {"force_N": 10, "samples_time_s_slide_m": samples}

    # Handle coordinates for each cabinet position.
    handles = []
    for name, pos in POSITIONS:
        reset(model, data, pos)
        h = data.geom("handle").xpos.copy()
        handles.append({"name": name, "root": pos, "handle_xyz": [round(float(v), 3) for v in h],
                        "horizontal_distance_m": round(float(np.linalg.norm(h[:2])), 3)})
    report["positions"] = handles
    (OUT / "scene_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Drawer range rendering.
    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 305, -22, 0.8
    cam.lookat[:] = [0.1, -0.58, 0.36]
    tiles = []
    for s in (0.0, 0.075, 0.15):
        reset(model, data, POSITIONS[0][1], drawer=s)
        renderer.update_scene(data, cam)
        img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        cv2.rectangle(img, (0, 0), (640, 34), (255, 255, 255), -1)
        cv2.putText(img, f"drawer_slide = {s:.3f} m", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
        tiles.append(img)
    renderer.close()
    grid = np.hstack(tiles)
    cv2.imwrite(str(OUT / "drawer_range.png"), cv2.resize(grid, (grid.shape[1] * 2 // 3, grid.shape[0] * 2 // 3)))

    # Top view of the 5 positions.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Rectangle
    except ImportError:
        print("matplotlib is not installed; skipped positions_topdown.png")
    else:
        cols = ["#2a6fdb", "#e07b39", "#2e9e6b", "#9b59b6", "#c0392b"]
        fig, ax = plt.subplots(figsize=(11, 6.6))
        for h, c in zip(handles, cols):
            dx, dy, _ = h["root"]
            ax.add_patch(Rectangle((0.1 + dx - 0.125, -0.7 + dy - 0.125), 0.25, 0.25, fill=False, ec=c, lw=1.8))
            ax.plot(h["handle_xyz"][0], h["handle_xyz"][1], "o", c=c, ms=10, mec="white", mew=1.2, zorder=3)
        ax.plot(0, 0, "s", c="#333", ms=13)
        ax.annotate("OMY base", (0, 0), xytext=(12, -5), textcoords="offset points", fontsize=10)
        ax.plot(0.113, -0.1895, "^", c="#333", ms=9)
        ax.annotate("initial EE target", (0.113, -0.1895), xytext=(12, -5), textcoords="offset points", fontsize=10)
        legend = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=10,
                         label=f"{i} {h['name']}\n   root ({h['root'][0]:+.2f}, {h['root'][1]:+.2f})  "
                               f"handle ({h['handle_xyz'][0]:.2f}, {h['handle_xyz'][1]:.3f})")
                  for i, (h, c) in enumerate(zip(handles, cols))]
        ax.legend(handles=legend, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=10, frameon=False, labelspacing=1.1)
        ax.set_aspect("equal"); ax.set_xlim(-0.12, 0.32); ax.set_ylim(-0.9, 0.07)
        ax.set_xlabel("world x [m]"); ax.set_ylabel("world y [m]"); ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.set_title("Top view: cabinet body (square) and drawer handle (dot)")
        fig.tight_layout(); fig.savefig(OUT / "positions_topdown.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    print(json.dumps({k: report[k] for k in ("model", "drawer_slide", "positions")}, indent=2))
    print("force test (t, slide):", [s for s in samples if s[0] in (0.1, 0.3, 1.5, 1.6, 1.8, 3.0)])
    print("saved to", OUT)


if __name__ == "__main__":
    main()
