"""Week 7: check and summarize the recorded LeRobot dataset.

Run from the project:  python src/analyze_dataset.py [--root dataset/hw7_demo_v2]
Outputs (results/):
  verification.json        Parquet vs MP4 frame counts, drawer start/end/max, cabinet position per episode
  episode_table.csv        one row per episode
  position_summary.csv     episodes / frames / best drawer opening per cabinet position
  opening_summary.csv      grasp target vs handle position and pull distance of the best episode per position
  opening_curves.png       drawer_slide over time, best episode of each position
  trajectories_topdown.png action (target EE) x-y path of the best episode of each position
  wrist_open_frames.png    wrist camera at grasp and at the last frame, best episode of each position
  wrist_positions.png      first wrist frame of the first episode recorded at each position
  ep8_state_action.png     y / gripper / drawer of episode 8 (change with --episode)
Requires pandas, av, opencv (installed with LeRobot) and matplotlib (pip install matplotlib).
"""
import argparse
import csv
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT = PROJECT_ROOT / "results"
NAMES = {(0.0, 0.0): "center", (-0.05, 0.0): "x_minus", (0.05, 0.0): "x_plus",
         (0.0, -0.05): "y_minus", (0.05, -0.05): "diagonal"}
ORDER = ["center", "x_minus", "x_plus", "y_minus", "diagonal"]
COLORS = {"center": "#2a6fdb", "x_minus": "#e07b39", "x_plus": "#2e9e6b", "y_minus": "#9b59b6", "diagonal": "#c0392b"}
HANDLE0 = np.array([0.1, -0.515])   # handle x, y when cabinet_root is not moved (see verify_scene.py)


def read_frames(path):
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        return frames, stream.codec_context.width, stream.codec_context.height, str(stream.average_rate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "dataset" / "hw7_demo_v2")
    parser.add_argument("--episode", type=int, default=8)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    OUT.mkdir(exist_ok=True)

    episodes = {}
    for f in sorted((root / "data" / "chunk-000").glob("episode_*.parquet")):
        d = pd.read_parquet(f)
        ep = int(d["episode_index"].iloc[0])
        st = np.stack(d["observation.state"]).astype(float)
        ac = np.stack(d["action"]).astype(float)
        cab = np.stack(d["observation.cabinet_position"]).astype(float)
        dr = np.stack(d["observation.drawer_position"]).reshape(-1).astype(float)
        name = NAMES[(round(cab[0, 0], 2), round(cab[0, 1], 2))]
        video = root / "videos" / "chunk-000" / "observation.images.wrist" / f"episode_{ep:06d}.mp4"
        frames, w, h, rate = read_frames(video)
        episodes[ep] = dict(name=name, st=st, ac=ac, cab=cab, dr=dr, t=d["timestamp"].to_numpy(), frames=frames,
                            video=dict(width=w, height=h, r_frame_rate=rate, nb_read_frames=str(len(frames))))

    # ---------------- verification.json / episode_table.csv
    verification = {"episodes": [], "total_episodes": len(episodes),
                    "total_frames": int(sum(len(e["dr"]) for e in episodes.values()))}
    rows = []
    for ep, e in episodes.items():
        n = len(e["dr"])
        verification["episodes"].append(dict(
            episode=ep, frames=n, video_frames_match=len(e["frames"]) == n,
            drawer_start=float(e["dr"][0]), drawer_end=float(e["dr"][-1]), drawer_max=float(e["dr"].max()),
            position=e["cab"][0].tolist(), position_label=e["name"], video=e["video"]))
        rows.append(dict(episode=ep, position=e["name"], frames=n, duration_s=round(n / 50, 2),
                         target_z_min=round(e["ac"][:, 2].min(), 3), target_z_max=round(e["ac"][:, 2].max(), 3),
                         gripper_max_rad=round(e["st"][:, 9].max(), 3), drawer_max_cm=round(e["dr"].max() * 100, 2),
                         drawer_end_cm=round(e["dr"][-1] * 100, 2)))
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    with (OUT / "episode_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # ---------------- per position
    pos_rows, open_rows, best = [], [], {}
    for name in ORDER:
        eps = [ep for ep, e in episodes.items() if e["name"] == name]
        b = max(eps, key=lambda k: episodes[k]["dr"].max())
        best[name] = b
        e = episodes[b]
        pos_rows.append(dict(position=name, episodes=" ".join(map(str, eps)), episode_count=len(eps),
                             frames=int(sum(len(episodes[k]["dr"]) for k in eps)), best_episode=b,
                             best_drawer_cm=round(e["dr"].max() * 100, 2)))
        k = int(np.argmax(e["st"][:, 9] > 0.5))          # first frame with the gripper closed on the handle
        handle = HANDLE0 + e["cab"][0, :2]
        open_rows.append(dict(position=name, episode=b, handle_x=round(handle[0], 3), handle_y=round(handle[1], 3),
                              grasp_target_x=round(e["ac"][k, 0], 4), grasp_target_y=round(e["ac"][k, 1], 4),
                              grasp_offset_y=round(e["ac"][k, 1] - handle[1], 4),
                              pull_cm=round((e["ac"][k:, 1].max() - e["ac"][k, 1]) * 100, 1),
                              drawer_max_cm=round(e["dr"].max() * 100, 2), frames=len(e["dr"]), grasp_frame=k))
    for fname, data in (("position_summary.csv", pos_rows), ("opening_summary.csv", open_rows)):
        with (OUT / fname).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader(); w.writerows(data)

    # ---------------- wrist images
    def label(img, text):
        img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (320, 320), interpolation=cv2.INTER_CUBIC)
        band = np.full((40, 320, 3), 255, np.uint8)
        cv2.putText(band, text, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (30, 30, 30), 2, cv2.LINE_AA)
        return np.vstack([band, img])

    def row(images):
        gap = np.full((images[0].shape[0], 8, 3), 255, np.uint8)
        out = []
        for im in images:
            out += [im, gap]
        return np.hstack(out[:-1])

    first = [label(episodes[min(ep for ep, e in episodes.items() if e["name"] == n)]["frames"][0],
                   f"ep{min(ep for ep, e in episodes.items() if e['name'] == n)}  {n}") for n in ORDER]
    cv2.imwrite(str(OUT / "wrist_positions.png"), row(first))
    grasp_row = [label(episodes[best[r["position"]]]["frames"][r["grasp_frame"]],
                       f"ep{r['episode']} {r['position']}: grasp") for r in open_rows]
    end_row = [label(episodes[best[r["position"]]]["frames"][-1],
                     f"ep{r['episode']} {r['position']}: {r['drawer_max_cm']:.1f} cm") for r in open_rows]
    gap = np.full((12, row(grasp_row).shape[1], 3), 255, np.uint8)
    cv2.imwrite(str(OUT / "wrist_open_frames.png"), np.vstack([row(grasp_row), gap, row(end_row)]))

    # ---------------- plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipped the plots")
    else:
        plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
        fig, ax = plt.subplots(figsize=(10, 4.2))
        for name in ORDER:
            e = episodes[best[name]]
            ax.plot(e["t"], e["dr"] * 100, lw=2.2, c=COLORS[name], label=f"{name} (ep{best[name]})")
        ax.axhline(15, c="#888", ls="--", lw=1)
        ax.text(0.05, 15.3, "joint range limit 15 cm", fontsize=9, color="#555")
        ax.set_xlabel("simulation time [s]"); ax.set_ylabel("drawer_slide [cm]"); ax.grid(alpha=0.3)
        ax.set_title("Drawer opening of the best episode at each cabinet position")
        ax.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout(); fig.savefig(OUT / "opening_curves.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 7.4))
        for r in open_rows:
            e, c = episodes[r["episode"]], COLORS[r["position"]]
            ax.plot(e["ac"][:, 0], e["ac"][:, 1], c=c, lw=2, label=f"{r['position']} (ep{r['episode']})")
            ax.plot(r["grasp_target_x"], r["grasp_target_y"], "o", c=c, ms=9, mec="white", mew=1)
            ax.plot(r["handle_x"], r["handle_y"], "s", c=c, ms=10, mec="black", mew=0.6)
            ax.plot([r["grasp_target_x"], r["handle_x"]], [r["grasp_target_y"], r["handle_y"]], c=c, lw=1, ls=":")
        ax.plot(0.113, -0.1895, "k^", ms=9)
        ax.annotate("start", (0.113, -0.1895), xytext=(8, 4), textcoords="offset points", fontsize=10)
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlabel("world x [m]"); ax.set_ylabel("world y [m]")
        ax.set_xlim(0.0, 0.2)
        ax.set_title("Target EE path (line), grasp point (circle)\nand closed-drawer handle (square)")
        ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
        fig.tight_layout(); fig.savefig(OUT / "trajectories_topdown.png", dpi=150, bbox_inches="tight"); plt.close(fig)

        e = episodes[args.episode]
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
        axs[0].plot(e["t"], e["ac"][:, 1], c="#2a6fdb", lw=2, label="action y (target)")
        axs[0].plot(e["t"], e["st"][:, 1], c="#e07b39", lw=1.5, ls="--", label="state y (measured)")
        axs[0].set_title("End-effector y [m]"); axs[0].legend(frameon=False, fontsize=9)
        axs[1].plot(e["t"], e["ac"][:, 9], c="#2a6fdb", lw=2, label="action gripper")
        axs[1].plot(e["t"], e["st"][:, 9], c="#e07b39", lw=1.5, ls="--", label="state gripper")
        axs[1].set_title("Gripper joint [rad]"); axs[1].legend(frameon=False, fontsize=9, loc="center right")
        axs[1].set_ylim(-0.05, 0.9)
        axs[2].plot(e["t"], e["dr"] * 100, c="#2e9e6b", lw=2.2); axs[2].set_title("Drawer slide [cm]")
        axs[2].annotate(f"max {e['dr'].max() * 100:.2f} cm", (e["t"][-1], e["dr"][-1] * 100), xytext=(-120, -8),
                        textcoords="offset points", arrowprops=dict(arrowstyle="->", color="#555"), fontsize=10)
        for a in axs:
            a.set_xlabel("simulation time [s]"); a.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(OUT / f"ep{args.episode}_state_action.png", dpi=150); plt.close(fig)

    print(f"episodes={verification['total_episodes']} frames={verification['total_frames']} "
          f"video match={all(x['video_frames_match'] for x in verification['episodes'])}")
    for r in pos_rows:
        print(r)
    for r in open_rows:
        print(r)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
