"""Read the fixed forklift LeRobot v3 metadata and primitive seven-value targets."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq


@dataclass
class EpisodeIndex:
    root: Path
    episodes: list[dict]
    offsets: np.ndarray
    fingerprint: str
    fps: int


def load_index(root: str, max_episodes: int = 0) -> EpisodeIndex:
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    if info["fps"] != 10 or info["codebase_version"] != "v3.0":
        raise ValueError("Expected the fixed 10 Hz LeRobot v3 dataset")
    columns = [
        "episode_index", "length", "data/chunk_index", "data/file_index",
        "videos/undistorted_image/chunk_index",
        "videos/undistorted_image/file_index",
        "videos/undistorted_image/from_timestamp",
    ]
    files = sorted((root / "meta/episodes").rglob("*.parquet"))
    episodes = pq.read_table(files, columns=columns).to_pylist()
    episodes.sort(key=lambda item: item["episode_index"])
    if max_episodes:
        episodes = episodes[:max_episodes]
    inventory = []
    for episode in episodes:
        if episode["length"] < 9:
            raise ValueError("Each episode must contain at least nine frames")
        chunk = episode["data/chunk_index"]
        file = episode["data/file_index"]
        episode["parquet"] = str(root / f"data/chunk-{chunk:03d}/file-{file:03d}.parquet")
        prefix = "videos/undistorted_image/"
        chunk, file = episode[prefix + "chunk_index"], episode[prefix + "file_index"]
        episode["video"] = str(root / f"videos/undistorted_image/chunk-{chunk:03d}/file-{file:03d}.mp4")
        for path in (episode["parquet"], episode["video"]):
            stat = Path(path).stat()
            inventory.append((path, stat.st_size, stat.st_mtime_ns))
    payload = json.dumps([episodes, inventory], sort_keys=True).encode()
    lengths = [episode["length"] for episode in episodes]
    return EpisodeIndex(root, episodes, np.cumsum([0] + lengths),
                        hashlib.sha256(payload).hexdigest(), info["fps"])


def load_actions(episode: dict) -> np.ndarray:
    columns = ["episode_index", "frame_index",
               "robot_pose_in_current_trajectory.short", "fork_joint_trajectory.short"]
    table = pq.read_table(episode["parquet"], columns=columns)
    table = table.filter(pc.equal(
        table["episode_index"], episode["episode_index"]))
    order = np.argsort(table["frame_index"].to_numpy())
    if not np.array_equal(table["frame_index"].to_numpy()[order],
                          np.arange(episode["length"])):
        raise ValueError("Episode frame indices must be contiguous from zero")
    pose = np.asarray(table[columns[2]].to_pylist(), dtype=np.float32)[order]
    fork = np.asarray(table[columns[3]].to_pylist(), dtype=np.float32)[order]
    if pose.shape != (episode["length"], 16, 4):
        raise ValueError(f"Unexpected pose shape {pose.shape}")
    if fork.shape != (episode["length"], 16, 3):
        raise ValueError(f"Unexpected fork shape {fork.shape}")
    # Point one is the next state in the current robot frame, at t + 0.1 s.
    action = np.concatenate((pose[:, 1], fork[:, 1]), axis=-1)
    if not np.isfinite(action).all():
        raise ValueError("Trajectory actions contain non-finite values")
    return action


def split_episodes(index: EpisodeIndex, seed: int) -> dict[str, list[int]]:
    order = np.random.default_rng(seed).permutation(len(index.episodes))
    boundary = int(len(order) * 0.9)
    if boundary < 1 or boundary == len(order):
        raise ValueError("Episode split requires at least two episodes")
    return {"train": sorted(order[:boundary].tolist()),
            "val": sorted(order[boundary:].tolist())}
