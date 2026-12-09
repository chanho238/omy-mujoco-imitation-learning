"""Open an existing local dataset using LeRobot 0.3.3 and Rerun."""
import argparse
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts.visualize_dataset import visualize_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent / "dataset" / "hw7_demo_v2")
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    dataset = LeRobotDataset("local/omy_hw7", root=args.root.expanduser().resolve(), video_backend="pyav")
    if not 0 <= args.episode < dataset.num_episodes:
        parser.error(f"episode must be between 0 and {dataset.num_episodes - 1}")
    print(f"Episodes: {dataset.num_episodes}, frames: {dataset.num_frames}")
    visualize_dataset(dataset=dataset, episode_index=args.episode, num_workers=0, mode="local")


if __name__ == "__main__":
    main()
