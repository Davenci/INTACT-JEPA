"""Feed native eight-frame JEPA batches from rolling clip metadata and RGB memmaps."""

from dataclasses import dataclass

import numpy as np
import torch
from rolling_cache import RollingShardedDataset
from torch.utils.data import DataLoader

from forklift.cache_source import ClipSource, make_clip_cache
from utils import get_img_preprocessor


@dataclass
class RollingConfig:
    rolling_num_loaders: int = 1
    rolling_window_size: int = 4096
    wait_timeout_s: float = 600.0
    cache_ready_timeout_s: float = 7200.0


class ClipProcessor:
    def __init__(self, frames, statistics: dict):
        self.frames = frames
        self.mean = torch.tensor(statistics["mean"], dtype=torch.float32)
        self.std = torch.tensor(statistics["std"], dtype=torch.float32)
        self.image_transform = get_img_preprocessor("pixels", "pixels", img_size=224)

    def __call__(self, sample):
        images = np.stack([self.frames.get_item(int(i))["pixels"]
                           for i in sample["frame_indices"]])
        item = {"pixels": images}
        item = self.image_transform(item)
        for field in ("action", "previous_action"):
            raw = torch.from_numpy(sample[field].copy())
            item[field] = (raw - self.mean) / self.std
        return item


def slot_inputs(sample, global_step):
    return sample


@dataclass
class LoaderConfig:
    batch_size: int
    workers: int
    cache_root: str
    namespace: str


def make_loader(source: ClipSource, frames, statistics: dict, config: LoaderConfig):
    cache = make_clip_cache(source, config.cache_root)
    dataset = RollingShardedDataset(
        source, cache, ClipProcessor(frames, statistics),
        step_to_processor_inputs=slot_inputs,
        decoded_cache_cfg=RollingConfig(), batch_size=config.batch_size,
        seed=3072, namespace=config.namespace,
    )
    loader = DataLoader(
        dataset, batch_size=config.batch_size, num_workers=config.workers,
        pin_memory=True, drop_last=True,
        persistent_workers=config.workers > 0,
    )
    return loader
