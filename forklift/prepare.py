"""Build the reusable RGB and clip caches before launching distributed training."""

import argparse
import json
import os
import tempfile

from forklift.cache_source import ClipSource, make_clip_cache, make_frame_cache
from forklift.index import load_index, split_episodes


def main():
    # 1. Read the fixed dataset and choose whole-episode train/validation splits.
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    index = load_index(args.data, args.max_episodes)
    splits = split_episodes(index, 3072)

    # 2. Decode every RGB frame once at its original resolution.
    frame_cache = make_frame_cache(index, args.cache, args.workers)
    frame_cache.build()

    # 3. Reuse training-only statistics when this exact dataset is already ready.
    path = frame_cache.cache_dir / "forklift_manifest.json"
    previous = json.loads(path.read_text()) if path.exists() else None
    if previous is not None and previous["fingerprint"] != index.fingerprint:
        raise ValueError("Prepared manifest and current dataset disagree")

    # 4. Cache overlapping clip indices and causal action pairs separately.
    manifest = {"fingerprint": index.fingerprint, "frames": int(index.offsets[-1]),
                "frame_cache": str(frame_cache.cache_dir), "splits": splits}
    for name, ids in splits.items():
        source = ClipSource(index, ids)
        cache = make_clip_cache(source, args.cache)
        cache.build()
        manifest[name] = {"clips": len(source.clips), "cache": str(cache.cache_dir)}
        if name == "train":
            manifest["action_statistics"] = (previous["action_statistics"]
                                             if previous is not None else
                                             source.get_dataset_statistics())
    path = frame_cache.cache_dir / "forklift_manifest.json"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(manifest, stream, indent=2)
        temporary = stream.name
    os.replace(temporary, path)
    print(f"FORKLIFT_CACHE_READY={path}", flush=True)


if __name__ == "__main__":
    main()
