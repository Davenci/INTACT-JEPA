"""Cache decoded frames once and stream self-contained training clip metadata."""

from bisect import bisect_right
from functools import partial
import hashlib

import av
import numpy as np
from rolling_cache import SampleSource, StepSampleCache

from forklift.index import EpisodeIndex, load_actions


class FrameSource(SampleSource):
    def __init__(self, index: EpisodeIndex):
        self.index = index
        self.container = None
        self.cursor = None
        self.decoder = None

    @property
    def num_steps(self):
        return int(self.index.offsets[-1])

    def field_specs(self):
        return {"pixels": {"frame_shape": [448, 448, 3], "dtype": "uint8"}}

    def episode_of(self, global_step):
        episode = bisect_right(self.index.offsets, global_step) - 1
        return episode, int(global_step - self.index.offsets[episode])

    def sample_mapping_digest(self):
        return self.index.fingerprint

    def decode_step(self, global_step, *, fields=None):
        episode, offset = self.episode_of(global_step)
        if self.cursor != (episode, offset):
            if self.container is not None:
                self.container.close()
            item = self.index.episodes[episode]
            self.container = av.open(item["video"])
            stream = self.container.streams.video[0]
            stream.thread_type = "AUTO"
            stream.thread_count = 2
            start = item["videos/undistorted_image/from_timestamp"]
            target = start + offset / self.index.fps
            self.container.seek(int(target / stream.time_base), stream=stream)
            self.decoder = self.container.decode(video=0)
            frame = next(self.decoder)
            while float(frame.pts * frame.time_base) < target - 0.5 / self.index.fps:
                frame = next(self.decoder)
        else:
            frame = next(self.decoder)
        image = frame.to_ndarray(format="rgb24")
        if image.shape != (448, 448, 3):
            raise ValueError(f"Unexpected decoded shape {image.shape}")
        self.cursor = (episode, offset + 1)
        return {"pixels": image}


class ClipSource(SampleSource):
    def __init__(self, index: EpisodeIndex, episode_ids: list[int]):
        self.index = index
        self.episode_ids = episode_ids
        self.actions = {}
        clips = [(i, start) for i in episode_ids
                 for start in range(index.episodes[i]["length"] - 7)]
        self.clips = np.asarray(clips, dtype=np.int64)

    @property
    def num_steps(self):
        return len(self.clips)

    def field_specs(self):
        return {
            "frame_indices": {"frame_shape": [8], "dtype": "int64"},
            "action": {"frame_shape": [8, 7], "dtype": "float32"},
            "previous_action": {"frame_shape": [8, 7], "dtype": "float32"},
        }

    def episode_of(self, global_step):
        return tuple(self.clips[global_step].tolist())

    def sample_mapping_digest(self):
        data = self.index.fingerprint.encode() + self.clips.tobytes() + b"next-point-v1"
        return hashlib.sha256(data).hexdigest()

    def episode_actions(self, episode):
        if episode not in self.actions:
            self.actions[episode] = load_actions(self.index.episodes[episode])
        return self.actions[episode]

    def decode_step(self, global_step, *, fields=None):
        episode, start = self.episode_of(global_step)
        raw = self.episode_actions(episode)
        previous = np.zeros((8, 7), dtype=np.float32)
        previous[1:] = raw[start:start + 7]
        if start:
            previous[0] = raw[start - 1]
        return {
            "frame_indices": self.index.offsets[episode] + np.arange(start, start + 8),
            "action": raw[start:start + 8].copy(),
            "previous_action": previous,
        }

    def get_dataset_statistics(self):
        values = np.concatenate([self.episode_actions(i)[:-1] for i in self.episode_ids])
        mean = values.mean(axis=0, dtype=np.float64)
        std = values.std(axis=0, ddof=1, dtype=np.float64)
        if np.any(std <= 0) or not np.isfinite(std).all():
            raise ValueError("Every action coordinate needs finite, positive variance")
        return {"mean": mean.tolist(), "std": std.tolist(),
                "count": len(values), "label": "short[1], one-step local pose and next fork state"}


def make_frame_cache(index: EpisodeIndex, root: str, workers: int):
    source = FrameSource(index)
    return StepSampleCache(
        source, dataset_path=index.root,
        source_config={"kind": "rgb448", "mapping": index.fingerprint}, root=root,
        source_factory=partial(FrameSource, index),
        frames_per_shard=2048, cache_build_workers=workers,
    )


def make_clip_cache(source: ClipSource, root: str):
    return StepSampleCache(
        source, dataset_path=source.index.root,
        source_config={"kind": "eight-frame-next-point-v1",
                       "mapping": source.sample_mapping_digest()},
        root=root, frames_per_shard=4096, cache_build_workers=1,
    )
