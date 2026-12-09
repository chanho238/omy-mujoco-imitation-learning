# lerobot==0.3.3

import os
import csv
import json
import random
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

import torch
from torchvision.transforms import v2

from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.datasets.factory import resolve_delta_timestamps

import tqdm

def save_loss_log_to_npz(loss_log: dict, save_dir: str) -> None:
    loss_log_np = {k: np.array(v) for k, v in loss_log.items()}
    np.savez(save_dir, **loss_log_np)

    # # 불러오기 예시
    # loaded = np.load(output_directory / "loss_log.npz")
    # for k in loaded.files:
    #     print(k, loaded[k].shape)

def visualize_loss(loss_log: dict, save_dir: str) -> None:
    has_val = "val_joint_mae_rad" in loss_log
    fig, axes = plt.subplots(2 if has_val else 1, 1, figsize=(10, 8 if has_val else 5))
    axes = np.atleast_1d(axes)
    for key, values in loss_log.items():
        if not values:
            continue
        steps, values = zip(*values)
        axis = axes[1] if key == "val_joint_mae_rad" else axes[0]
        axis.plot(steps, values, label=key)
    axes[0].set_ylabel("Training ACT loss")
    if has_val:
        axes[1].set_ylabel("Validation joint MAE (rad)")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
        axis.grid(True)
    fig.tight_layout()
    fig.savefig(save_dir)
    plt.close(fig)

def main():
    TASK_MODE = os.environ.get("OMY_TASK", "pick_place")
    if TASK_MODE not in ("cabinet", "pick_place"):
        raise ValueError("OMY_TASK must be cabinet or pick_place")
    DATASET_ROOT = '../dataset/pick_place_joint/train' if TASK_MODE == "pick_place" else '../dataset/cabinet_opening_formal_joint'
    VAL_ROOT = '../dataset/pick_place_joint/val' if TASK_MODE == "pick_place" else None
    POLICY_ROOT = os.environ.get("OMY_OUTPUT", '../train/pick_place_joint' if TASK_MODE == "pick_place" else '../train/cabinet_opening_formal_joint')
    PRETRAINED_POLICY_ROOT = os.environ.get("OMY_RESUME") or None
    REPO_ID = 'omy_pick_place' if TASK_MODE == "pick_place" else 'omy'
    seed = 17
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    start_epoch = 0
    if PRETRAINED_POLICY_ROOT:
        try:
            start_epoch = int(Path(PRETRAINED_POLICY_ROOT).name.split('_')[-1])
        except (ValueError, IndexError):
            print("Could not parse epoch number from pretrained model path. Starting from epoch 0.")
    
    output_directory = Path(POLICY_ROOT)
    if (not PRETRAINED_POLICY_ROOT and output_directory.exists()
            and ((output_directory / "best/config.json").exists()
                 or any(output_directory.glob("epoch_*/config.json")))):
        raise RuntimeError("기존 학습 결과가 있습니다. OMY_RESUME 또는 다른 OMY_OUTPUT 경로를 지정하세요.")
    output_directory.mkdir(parents=True, exist_ok=True)

    dataset_directory = Path(DATASET_ROOT)

    device = torch.device(os.environ.get("OMY_DEVICE", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없습니다. WSL 가상환경을 확인하세요.")

    training_epochs = int(os.environ.get("OMY_EPOCHS", "20" if TASK_MODE == "pick_place" else "100"))
    checkpoint_epochs = 5 if TASK_MODE == "pick_place" else 20
    if training_epochs < 1:
        raise ValueError("학습 에포크 수는 1 이상이어야 합니다.")
    if not (dataset_directory / "meta/info.json").exists():
        raise FileNotFoundError(f"먼저 데이터를 수집하세요: {dataset_directory}")
    dataset_metadata = LeRobotDatasetMetadata(REPO_ID, root=dataset_directory)
    if dataset_metadata.total_frames < 1:
        raise RuntimeError("학습 프레임이 없습니다.")

    if PRETRAINED_POLICY_ROOT:
        print(f"Loading pretrained model from {PRETRAINED_POLICY_ROOT}")
        policy = ACTPolicy.from_pretrained(PRETRAINED_POLICY_ROOT)
    else:
        features = dataset_to_policy_features(dataset_metadata.features)
        output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
        input_features = {key: ft for key, ft in features.items() if key not in output_features}

        cfg = ACTConfig(input_features=input_features, output_features=output_features, 
                            chunk_size=100, n_action_steps=50)

        delta_timestamps = resolve_delta_timestamps(cfg, dataset_metadata)
        # print(f"delta_timestamps length: {len(delta_timestamps['action'])}")
        # print(f"delta_timestamps: {delta_timestamps['action']}")
        
        policy = ACTPolicy(cfg, dataset_stats=dataset_metadata.stats)
    # 재학습 분기에서도 메타데이터와 시간 오프셋을 초기화합니다.
    cfg = policy.config
    delta_timestamps = resolve_delta_timestamps(cfg, dataset_metadata)
    policy.train()
    policy.to(device)

    image_pipeline = v2.Compose([
        v2.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        v2.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    ])

    dataset = LeRobotDataset(REPO_ID, root=dataset_directory, delta_timestamps=delta_timestamps, image_transforms=image_pipeline)
    print("dataset_metadata\n", dataset_metadata)
    print("dataset_dir:", dataset.root)

    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    if PRETRAINED_POLICY_ROOT:
        state_path = Path(PRETRAINED_POLICY_ROOT) / "training_state.pt"
        if state_path.exists():
            # 이 스크립트가 생성한 본인의 체크포인트만 사용하세요.
            state = torch.load(state_path, map_location=device, weights_only=False)
            optimizer.load_state_dict(state["optimizer"])
            start_epoch = state["epoch"]
            torch.set_rng_state(state["torch_rng"].cpu())
            np.random.set_state(state["numpy_rng"])
            random.setstate(state["python_rng"])
            if device.type == "cuda" and state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
            print("Optimizer and RNG state restored.")
        else:
            print("Optimizer state is absent: this is additional weight training, not exact state restoration.")
    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=4,
        batch_size=int(os.environ.get("OMY_BATCH_SIZE", "8")),
        shuffle=True,
        pin_memory=device.type != "cpu",
        drop_last=False,
        persistent_workers=True,
    )

    val_loader = None
    if VAL_ROOT:
        val_path = Path(VAL_ROOT)
        if not (val_path / "meta/info.json").exists():
            raise FileNotFoundError("검증용 시연도 수집하세요: OMY_SPLIT=val OMY_DEMOS=5 python collect_data.py")
        val_meta = LeRobotDatasetMetadata(REPO_ID, root=val_path)
        if val_meta.total_frames < 1:
            raise RuntimeError("검증 프레임이 없습니다.")
        val_dataset = LeRobotDataset(REPO_ID, root=val_path,
            delta_timestamps=resolve_delta_timestamps(cfg, val_meta))
        val_loader = torch.utils.data.DataLoader(val_dataset,
            batch_size=int(os.environ.get("OMY_BATCH_SIZE", "8")), shuffle=False, num_workers=0)
    run_config = {"task": TASK_MODE, "seed": seed, "train_root": str(dataset_directory),
                  "val_root": VAL_ROOT, "train_episodes": dataset_metadata.total_episodes,
                  "additional_epochs": training_epochs, "start_epoch": start_epoch,
                  "validation_selection": "minimum validation joint MAE (rad)",
                  "note": "validation loss is not a simulator task success rate"}
    (output_directory / "run_config.json").write_text(json.dumps(run_config, indent=2))
    metrics_csv = output_directory / "training_metrics.csv"
    best_file = output_directory / "best_validation.json"
    best_val = json.loads(best_file.read_text())["val_joint_mae_rad"] if PRETRAINED_POLICY_ROOT and best_file.exists() else float("inf")

    def save_checkpoint(save_dir, epoch_number):
        policy.save_pretrained(save_dir)
        save_loss_log_to_npz(loss_log, save_dir / "loss_log.npz")
        visualize_loss(loss_log, save_dir / "loss_log.png")
        torch.save({"epoch": epoch_number, "optimizer": optimizer.state_dict(),
                    "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                    "python_rng": random.getstate(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None},
                   save_dir / "training_state.pt")

    loss_log = defaultdict(list)
    if PRETRAINED_POLICY_ROOT:
        loss_log_path = Path(PRETRAINED_POLICY_ROOT) / "loss_log.npz"
        if loss_log_path.exists():
            print(f"Loading loss log from {loss_log_path}")
            loaded_log = np.load(loss_log_path)
            for key in loaded_log.files:
                loss_log[key] = list(loaded_log[key])
        else:
            print(f"Warning: loss_log.npz not found in {PRETRAINED_POLICY_ROOT}. Starting with an empty log.")

    tq = tqdm.tqdm(range(training_epochs))
    for epoch in tq:
        policy.train()
        epoch_sum = defaultdict(float)
        epoch_samples = 0
        for batch in dataloader:
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

            loss, loss_dict = policy.forward(batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            n = batch["observation.state"].shape[0]
            epoch_sum["total"] += float(loss.detach()) * n
            for key, value in loss_dict.items():
                epoch_sum[key] += float(value) * n
            epoch_samples += n
            tq.set_description(f"loss: {loss.item():.6f}")

        current_epoch = start_epoch + epoch + 1
        for k, value in epoch_sum.items():
            loss_log[k].append((current_epoch, value / epoch_samples))
        val_loss = None
        if val_loader:
            policy.eval()
            val_sum, val_elements = 0.0, 0
            with torch.inference_mode():
                for batch in val_loader:
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                    # LeRobot 0.3.3 ACT.forward assumes training-mode VAE statistics.
                    # Evaluate actual unnormalized action chunks in eval mode instead.
                    prediction = policy.predict_action_chunk(batch)
                    truth = batch["action"]
                    valid = (~batch["action_is_pad"]).unsqueeze(-1).expand_as(truth)
                    val_sum += float((prediction - truth).abs()[valid].sum())
                    val_elements += int(valid.sum())
            val_loss = val_sum / max(1, val_elements)
            loss_log["val_joint_mae_rad"].append((current_epoch, val_loss))
        row = {"epoch": current_epoch, "train_loss": epoch_sum["total"] / epoch_samples, "val_joint_mae_rad": val_loss}
        has_header = metrics_csv.exists() and metrics_csv.stat().st_size > 0
        with metrics_csv.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if not has_header:
                writer.writeheader()
            writer.writerow(row)
        print("Epoch metrics:", row, flush=True)
        if val_loss is not None and val_loss < best_val:
            best_val = val_loss
            save_checkpoint(output_directory / "best", current_epoch)
            best_file.write_text(json.dumps(row, indent=2))
        if (epoch+1) % checkpoint_epochs == 0:
            save_epoch = start_epoch + epoch + 1
            save_dir = output_directory / f"epoch_{save_epoch}"
            save_checkpoint(save_dir, save_epoch)
            print("Checkpoint saved:", save_dir, flush=True)
        
    save_dir = output_directory / "epoch_latest"
    save_checkpoint(save_dir, start_epoch + training_epochs)
    
    print("Train Done!")
    print(f"Save as {save_dir}")

if __name__ == "__main__":
    main()