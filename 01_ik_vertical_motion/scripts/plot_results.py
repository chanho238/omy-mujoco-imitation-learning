"""저장된 실제 TCP 측정 CSV로 보고서용 그래프를 다시 생성합니다."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    result_dir = Path(__file__).resolve().parents[1] / "results"
    csv_path = result_dir / "vertical_trajectory.csv"
    if not csv_path.is_file():
        raise SystemExit("측정 CSV가 없습니다. move_up_and_down.py를 먼저 실행하세요.")
    data = np.genfromtxt(csv_path, delimiter=",", names=True, encoding="utf-8-sig")
    data = np.atleast_1d(data)
    if not data.size:
        raise SystemExit("CSV에 측정값이 없습니다. 시뮬레이션을 다시 실행하세요.")
    t = data["time_s"]
    target = np.column_stack([data[f"target_{a}_m"] for a in "xyz"])
    actual = np.column_stack([data[f"actual_{a}_m"] for a in "xyz"])
    if not np.isfinite(np.column_stack([t, target, actual])).all():
        raise SystemExit("CSV에 유효하지 않은 측정값이 있습니다.")
    error = actual - target
    horizontal = np.linalg.norm(error[:, :2], axis=1) * 1000
    position = np.linalg.norm(error, axis=1) * 1000
    if not (np.allclose(horizontal, data["horizontal_error_mm"], atol=1e-8)
            and np.allclose(position, data["position_error_mm"], atol=1e-8)):
        raise SystemExit("CSV 좌표와 저장된 오차 값이 일치하지 않습니다.")
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 4.8), sharex=True,
                             constrained_layout=True)
    axes[0].plot(t, target[:, 2] * 1000, color="#94a3b8", linewidth=3,
                 label="Target height")
    axes[0].plot(t, actual[:, 2] * 1000, "--", color="#246080", linewidth=1.8,
                 label="Measured height")
    axes[0].set_ylabel("TCP height (mm)")
    axes[1].plot(t, position, color="#b96624", label="3D position error")
    axes[1].plot(t, horizontal, color="#246080", label="Horizontal error")
    axes[1].set_ylabel("Error (mm)")
    axes[1].set_xlabel("Simulation time (s)")
    axes[1].set_xlim(float(np.floor(t[0])), float(np.ceil(t[-1])))
    for ax in axes:
        ax.margins(y=0.23)
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    output = result_dir / "vertical_trajectory.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"CSV 표본 수: {len(t)}")
    print(f"최대 수평 오차: {horizontal.max():.3f} mm")
    print(f"최대 3차원 위치 오차: {position.max():.3f} mm")
    print(f"3차원 위치 오차 RMS: {np.sqrt(np.mean(position ** 2)):.3f} mm")
    print(f"그래프 저장: {output}")


if __name__ == "__main__":
    main()
