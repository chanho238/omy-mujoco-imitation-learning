#!/usr/bin/env python3
"""Extended HW8 ACT experiments for LeRobot 0.3.3.

Put this file, hw8_pose.py and make_paired.py in ~/hw8/src.
--val-frames 0 evaluates ALL anchor frames in the held-out last episode.
--eval-horizon 20 evaluates the same first 20 target actions across chunk sizes.
--paired uses the original joint data and a matched FK-converted workspace copy.
Run make_paired.py first and wait for [PAIRED VERIFIED] before --paired.

Example:
  python train_extended.py --space both --suite --steps 1000 --eval-every 100 --val-frames 0
  python train_extended.py --space both --paired --trial lr_low --steps 1000 --eval-every 100 --val-frames 0

All runs start fresh, share the same split/seed/budget, and retain the default ACT
architecture with a pretrained ResNet18 backbone. Images are resized to 120x160
at loading only. Normalization uses training episodes only. Model selection uses
the common-horizon normalized validation L1, within each action representation.
In matched-space comparisons, offline target-action TCP error in mm/deg provides
a common physical metric. This uses the supplied URDF tcp_link convention,
not a measured gripper rollout. No autonomous success rate is measured.

Outputs: best_model, loss_log.csv/npz/png, pose_metrics.png, settings and summary.
Each run is saved to a new folder under train/extended/paired or unpaired.
The original collected datasets and earlier results are not overwritten.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

PRESETS = {
    "baseline": {"lr": 1e-4, "chunk_size": 20, "kl_weight": 10.0},
    "lr_low": {"lr": 3e-5, "chunk_size": 20, "kl_weight": 10.0},
    "chunk50": {"lr": 1e-4, "chunk_size": 50, "kl_weight": 10.0},
}
FOLDERS = {"joint": "cabinet_opening_joint", "workspace": "cabinet_opening"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--space", choices=["joint", "workspace", "both"], default="both")
    p.add_argument("--trial", choices=list(PRESETS), default="baseline")
    p.add_argument("--suite", action="store_true", help="Run all three presets for the selected spaces")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--val-frames", type=int, default=0, help="0 = ALL validation anchor frames; positive = evenly spaced subset")
    p.add_argument("--paired", action="store_true", help="Use original joint data and FK-derived MATCHED workspace data")
    p.add_argument("--eval-horizon", type=int, default=20, help="Common action horizon for model selection and pose metrics")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--height", type=int, default=120)
    p.add_argument("--width", type=int, default=160)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--save-latest", action="store_true")
    p.add_argument("--project", type=Path, default=Path(__file__).resolve().parent.parent)
    a = p.parse_args()
    for k in ["steps", "eval_every", "eval_horizon", "batch_size", "height", "width", "threads"]:
        if getattr(a, k) < 1:
            p.error(f"{k} must be positive")
    if a.val_frames < 0:
        p.error("val-frames must be zero (all) or positive")
    chosen = PRESETS.values() if a.suite else [PRESETS[a.trial]]
    if a.eval_horizon > min(x["chunk_size"] for x in chosen):
        p.error("eval-horizon must not exceed any selected chunk size")
    if min(a.height, a.width) < 32:
        p.error("Image height and width must be at least 32")
    return a


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def save_logs(rows, out):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (out / "loss_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez(out / "loss_log.npz", **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    steps = [r["step"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(steps, [r["train_total"] for r in rows], "o-", label="Training total")
    axes[0].set_title("Training ELBO objective (interval mean)")
    axes[1].plot(steps, [r["train_l1"] for r in rows], "o-", label="Training posterior L1")
    axes[1].plot(steps, [r["train_kl"] for r in rows], "o-", label="Training KL (unweighted)")
    axes[1].set_title("Training components (interval mean)")
    axes[2].plot(steps, [r["val_l1"] for r in rows], "o-", label="Validation prior L1")
    axes[2].set_title("Validation: inference, valid targets only")
    for ax in axes:
        ax.set_xlabel("Optimizer update step")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "loss_log.png", dpi=150)
    plt.close(fig)


def save_extra_plots(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, label in zip(axes,
            ["val_l1_common", "tcp_position_mm", "tcp_rotation_deg"],
            ["Common-horizon normalized L1", "URDF TCP position error (mm)", "URDF TCP rotation error (deg)"]):
        ax.plot([r["step"] for r in rows], [r[key] for r in rows], "o-")
        ax.set_xlabel("Optimizer update step")
        ax.set_ylabel(label)
        ax.grid(alpha=.3)
    fig.suptitle("Offline action-target prediction errors (not rollout)")
    fig.tight_layout()
    fig.savefig(out / "pose_metrics.png", dpi=150)
    plt.close(fig)


def train_one(a, space, trial):
    import numpy as np
    import torch
    from torchvision.transforms import v2
    from torch.utils.data import DataLoader, RandomSampler, Subset
    from lerobot.configs.types import FeatureType
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    if a.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu on this laptop.")
        torch.cuda.manual_seed_all(a.seed)
    device = torch.device(a.device)
    from hw8_pose import RobotFK, dataset_fingerprint, pose_error_sums
    project = a.project.resolve()
    if a.paired:
        paired_root = project / "dataset/cabinet_opening_paired_workspace"
        manifest_path = paired_root / "paired_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("Run python make_paired.py and wait for [PAIRED VERIFIED] first")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("status") != "verified":
            raise ValueError("Paired dataset has not passed verification")
        if manifest["source_fingerprint"] != dataset_fingerprint(project / "dataset/cabinet_opening_joint"):
            raise ValueError("Source joint dataset changed after pairing; preserve datasets and rebuild conversion")
        if manifest["target_fingerprint"] != dataset_fingerprint(paired_root):
            raise ValueError("Converted paired dataset changed after verification")
        root = paired_root if space == "workspace" else project / "dataset/cabinet_opening_joint"
    else:
        root = project / "dataset" / FOLDERS[space]
    fk = RobotFK(project)
    if not (root / "meta/info.json").is_file():
        raise FileNotFoundError(f"Dataset missing: {root}")
    metadata = LeRobotDatasetMetadata("omy", root=root)
    episodes = sorted(int(e) for e in metadata.episodes)
    if len(episodes) < 3:
        raise ValueError("At least 3 saved episodes are required")
    train_eps, val_eps = episodes[:-1], episodes[-1:]
    if not hasattr(metadata, "episodes_stats") or not metadata.episodes_stats:
        raise ValueError("Per-episode statistics required (LeRobot dataset v2.1)")
    stats = copy.deepcopy(aggregate_stats([metadata.episodes_stats[i] for i in train_eps]))
    # Clamp zero-variance channels, common with fixed gripper/rotation components.
    for key in stats:
        stats[key]["std"] = np.maximum(np.asarray(stats[key]["std"]), 1e-4)
    features = dataset_to_policy_features(metadata.features)
    for ft in features.values():
        if ft.type is FeatureType.VISUAL:
            ft.shape = (3, a.height, a.width)
    outputs = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
    inputs = {k: f for k, f in features.items() if f.type in (FeatureType.VISUAL, FeatureType.STATE)}
    preset = PRESETS[trial]
    cfg = ACTConfig(input_features=inputs, output_features=outputs, device=a.device,
                    chunk_size=preset["chunk_size"], n_action_steps=preset["chunk_size"],
                    kl_weight=preset["kl_weight"])
    deltas = resolve_delta_timestamps(cfg, metadata)
    resize = v2.Resize((a.height, a.width), antialias=True)
    # LeRobot 0.3.3 uses the global episode ID when indexing chunk boundaries.
    # Load the full dataset to keep those IDs aligned, then split with Subset.
    # Only training rows enter the optimizer; stats above remain train-only.
    all_data = LeRobotDataset("omy", root=root,
                              delta_timestamps=deltas, image_transforms=resize)
    def frame_indices(ep_ids):
        indices = []
        for ep in ep_ids:
            start = int(all_data.episode_data_index["from"][ep])
            stop = int(all_data.episode_data_index["to"][ep])
            indices.extend(range(start, stop))
        return indices
    train_data = Subset(all_data, frame_indices(train_eps))
    val_data = Subset(all_data, frame_indices(val_eps))
    ids = np.unique(np.linspace(0, len(val_data) - 1, (len(val_data) if a.val_frames == 0 else min(a.val_frames, len(val_data))), dtype=int)).tolist()
    generator = torch.Generator().manual_seed(a.seed)
    sampler = RandomSampler(train_data, replacement=True,
                            num_samples=a.steps * a.batch_size, generator=generator)
    loader = DataLoader(train_data, batch_size=a.batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(Subset(val_data, ids), batch_size=a.batch_size, num_workers=0,
                            generator=torch.Generator().manual_seed(a.seed + 111))
    policy = ACTPolicy(cfg, dataset_stats=stats).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=preset["lr"])
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    experiment = "paired" if a.paired else "unpaired"
    out = project / "train" / "extended" / experiment / f"{space}_{trial}_{run_id}"
    out.mkdir(parents=True, exist_ok=False)
    settings = {
        "space": space, "trial": trial, "paired": a.paired,
        "eval_horizon": a.eval_horizon, "validation_all_anchors": a.val_frames == 0,
        "model_selection_metric": "val_l1_common",
        "pose_metric_frame": "supplied URDF tcp_link; target-action error, not rollout error",
        **preset, "steps": a.steps, "batch_size": a.batch_size,
        "seed": a.seed, "device": a.device, "image_height": a.height, "image_width": a.width,
        "train_episodes": train_eps, "validation_episodes": val_eps, "train_frames": len(train_data),
        "validation_frames": len(val_data), "sampled_validation_frames": len(ids),
        "validation_frame_indices": ids, "eval_every": a.eval_every, "dataset_root": str(root),
        "normalization": "training episode statistics only; std floor 1e-4",
        "sampling": "random frame sampling with replacement; equal update budgets",
        "validation": "zero-latent inference L1; normalized, padding excluded; no rollout",
        "dataset_comparison": ("same demonstrations, images, split and frame order; workspace generated from joint targets by FK"
                               if a.paired else "separate demonstrations; frame counts and trajectories differ"),
        "torch_version": torch.__version__, "backbone": cfg.vision_backbone,
        "dim_model": cfg.dim_model, "dim_feedforward": cfg.dim_feedforward,
    }
    write_json(out / "settings.json", settings)
    print(f"\n[RUN] {space} / {trial} | train={train_eps}, validation={val_eps}", flush=True)
    print(f"[OUTPUT] {out}", flush=True)
    print(f"[VALIDATION] anchors={len(ids)}/{len(val_data)} common_horizon={a.eval_horizon} paired={a.paired}", flush=True)

    def to_device(batch):
        return {k: (v.to(device=device, dtype=torch.float32) if v.is_floating_point() else v.to(device))
                if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    def validate():
        # The eval-mode VAE posterior is None; evaluate the underlying ACT model.
        policy.eval()
        full_sum, full_count, common_sum, common_count = 0., 0, 0., 0
        pose_sums = {"position_mm": 0., "rotation_deg": 0., "gripper_abs": 0.,
                     "count": 0, "invalid_rotation_count": 0}
        horizon = a.eval_horizon
        with torch.inference_mode():
            for raw in val_loader:
                raw_batch = to_device(raw)
                raw_target = raw_batch["action"].detach().cpu().numpy().copy()
                batch = policy.normalize_inputs(raw_batch)
                batch = policy.normalize_targets(batch)
                batch = dict(batch)
                batch["observation.images"] = [batch[k] for k in policy.config.image_features]
                predicted, _ = policy.model(batch)
                valid = ~batch["action_is_pad"]
                mask = valid.unsqueeze(-1).expand_as(predicted)
                error = (predicted - batch["action"]).abs()
                full_sum += (error * mask).sum().item()
                full_count += int(mask.sum().item())
                common_sum += (error[:, :horizon] * mask[:, :horizon]).sum().item()
                common_count += int(mask[:, :horizon].sum().item())
                raw_pred = policy.unnormalize_outputs({"action": predicted})["action"]
                sums = pose_error_sums(raw_pred[:, :horizon].detach().cpu().numpy(),
                                       raw_target[:, :horizon],
                                       valid[:, :horizon].detach().cpu().numpy(), space, fk)
                for key in pose_sums:
                    pose_sums[key] += sums[key]
        policy.train()
        count = max(pose_sums["count"], 1)
        return {"val_l1": full_sum / max(full_count, 1),
                "val_l1_common": common_sum / max(common_count, 1),
                "tcp_position_mm": pose_sums["position_mm"] / count,
                "tcp_rotation_deg": pose_sums["rotation_deg"] / count,
                "gripper_mae": pose_sums["gripper_abs"] / count,
                "valid_pose_targets": int(pose_sums["count"]),
                "invalid_rotation_predictions": int(pose_sums["invalid_rotation_count"])}

    rows, best, best_step = [], math.inf, None
    window = {"train_total": 0.0, "train_l1": 0.0, "train_kl": 0.0}
    window_count = 0
    started = time.perf_counter()
    policy.train()
    for step, raw in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = policy.forward(to_device(raw))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        window["train_total"] += loss.item()
        window["train_l1"] += float(metrics["l1_loss"])
        window["train_kl"] += float(metrics.get("kld_loss", 0.0))
        window_count += 1
        if step == 1 or step % 10 == 0:
            print(f"[TRAIN] {space}/{trial} {step}/{a.steps} loss={loss.item():.6f}", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            evaluation = validate()
            val_l1 = evaluation["val_l1_common"]
            if not math.isfinite(val_l1):
                raise RuntimeError(f"Non-finite validation L1 at step {step}")
            row = {"step": step, **{k: v/window_count for k, v in window.items()},
                   **evaluation, "elapsed_seconds": time.perf_counter()-started}
            rows.append(row)
            if val_l1 < best:
                best, best_step = val_l1, step
                policy.save_pretrained(out / "best_model")
            save_logs(rows, out)
            save_extra_plots(rows, out)
            selected_row = min(rows, key=lambda r: r["val_l1_common"])
            summary = {**settings, "best_val_l1_common": best,
                       "tcp_position_mm_at_best": selected_row["tcp_position_mm"],
                       "tcp_rotation_deg_at_best": selected_row["tcp_rotation_deg"],
                       "gripper_mae_at_best": selected_row["gripper_mae"],
                       "best_step": best_step,
                       "completed_steps": step, "elapsed_seconds": time.perf_counter()-started,
                       "run_dir": str(out)}
            write_json(out / "summary.json", summary)
            print(f"[EVAL] step={step} train_mean={row['train_total']:.6f} "
                  f"val_common_L1={val_l1:.6f} TCP_mm={evaluation['tcp_position_mm']:.3f} "
                  f"TCP_deg={evaluation['tcp_rotation_deg']:.3f} best={best:.6f}", flush=True)
            window = {k: 0.0 for k in window}
            window_count = 0
    if a.save_latest:
        policy.save_pretrained(out / "latest_model")
    print(f"[DONE] {space}/{trial}: best common-horizon validation L1={best:.6f} at step {best_step}", flush=True)
    del policy, optimizer, loader, train_data, val_data
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main():
    a = parse_args()
    spaces = list(FOLDERS) if a.space == "both" else [a.space]
    trials = list(PRESETS) if a.suite else [a.trial]
    results = []
    for trial in trials:
        for space in spaces:
            results.append(train_one(a, space, trial))
    print("\n[SUMMARY] Select settings within each space by common-horizon L1. "
          "For PAIRED cross-space comparisons use TCP mm/deg; these are offline prediction errors.")
    for r in results:
        print(f"{r['space']:10s} {r['trial']:10s} best_common_L1={r['best_val_l1_common']:.6f} TCP_mm={r['tcp_position_mm_at_best']:.3f} TCP_deg={r['tcp_rotation_deg_at_best']:.3f} "
              f"step={r['best_step']} seconds={r['elapsed_seconds']:.1f}")
    comparison = a.project.resolve() / "train" / "extended" / ("paired" if a.paired else "unpaired")
    target = comparison / ("session_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6] + ".json")
    write_json(target, results)
    print(f"Session results: {target}")


if __name__ == "__main__":
    main()
