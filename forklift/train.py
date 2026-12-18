"""Train the unmodified INTACT network on cached forklift seven-value transitions."""

import argparse
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
import tarfile

import lightning.pytorch as pl
import stable_pretraining as spt
from hydra import compose, initialize_config_dir
import torch

from forklift.cache_source import ClipSource, make_frame_cache
from forklift.checkpoint import StepWeights
from forklift.index import load_index, split_episodes
from forklift.inference import predict_trajectory
from forklift.rolling_data import LoaderConfig, make_loader
from forklift.tracking import TrainingArtifacts, make_logger
from sdpa_policy import sdpa_kernel_context
from train import (build_model, build_training_module, prepare_run_artifacts,
                   validate_training_config)
from utils import RunMetadataCallback, TrainingProgressCallback


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=-1)
    parser.add_argument("--steps", type=int, default=500000)
    parser.add_argument("--save-steps", type=int, default=50000)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs == 0 or args.epochs < -1 or args.steps == 0 or args.steps < -1:
        parser.error("epochs and steps must be positive integers or -1")
    if args.epochs == -1 and args.steps == -1:
        parser.error("epochs or steps must specify a finite training limit")
    if args.save_steps <= 0:
        parser.error("save-steps must be positive")
    return args


def training_config(args):
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(config_dir=str(root / "config/train"), version_base=None):
        cfg = compose(config_name="intact_forklift")
    cfg.output_model_name = args.run_name
    cfg.trainer.devices = args.gpus
    cfg.trainer.max_epochs = args.epochs
    cfg.trainer.max_steps = args.steps
    cfg.checkpoint_every_steps = args.save_steps
    cfg.loader.batch_size = args.batch_size
    cfg.loader.num_workers = args.workers
    cfg.loader.persistent_workers = args.workers > 0
    cfg.log_interval_steps = 1 if args.smoke else 100
    validate_training_config(cfg)
    return cfg


def load_training_data(args):
    index = load_index(args.data, args.max_episodes)
    frames_cache = make_frame_cache(index, args.cache, 1)
    frames = frames_cache.load()
    manifest_path = frames_cache.cache_dir / "forklift_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["fingerprint"] != index.fingerprint:
        raise ValueError("Prepared cache and current dataset disagree")
    sources = {key: ClipSource(index, ids) for key, ids in
               split_episodes(index, 3072).items()}
    stats = manifest["action_statistics"]
    loaders = {}
    for key, source in sources.items():
        config = LoaderConfig(args.batch_size, args.workers, args.cache,
                              args.run_name + "-" + key)
        loaders[key] = make_loader(source, frames, stats, config)
    return loaders, stats, manifest


def write_artifacts(run_dir, statistics, manifest):
    (run_dir / "action_statistics.json").write_text(json.dumps(statistics, indent=2))
    (run_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    root = Path(__file__).resolve().parents[1]
    rolling_commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={root / 'rolling_cache'}",
         "-C", str(root / "rolling_cache"), "rev-parse", "HEAD"], text=True).strip()
    environment = {"python": platform.python_version(),
                   "torch": torch.__version__, "cuda": torch.version.cuda,
                   "rolling_cache_commit": rolling_commit,
                   "packages": {d.metadata["Name"]: d.version
                                for d in distributions()},
                   "devices": [torch.cuda.get_device_name(i)
                               for i in range(torch.cuda.device_count())]}
    (run_dir / "environment.json").write_text(json.dumps(environment, indent=2))
    root = Path(__file__).resolve().parents[1]
    paths = ["forklift", "config/train", "jepa.py", "module.py", "train.py",
             "utils.py", "sdpa_policy.py", "scripts/train_forklift.sh",
             "scripts/dlc/intact_train.sh", "scripts/install_forklift_cloud.sh",
             "requirements.txt", "requirements-forklift-cu128.txt",
             "rolling_cache/pyproject.toml", "rolling_cache/README.md",
             "rolling_cache/rolling_cache"]
    with tarfile.open(run_dir / "source.tar.gz", "w:gz") as archive:
        for name in paths:
            path = root / name
            if path.is_dir():
                for source in sorted(path.rglob("*")):
                    if source.is_file() and "__pycache__" not in source.parts:
                        archive.add(source, arcname=str(source.relative_to(root)))
            else:
                archive.add(path, arcname=name)



def build_trainer(args, cfg, run_dir, logger):
    spt.set(default_callbacks={"env_dump": False, "wandb_checkpoint": False,
                               "hf_checkpoint": False, "trackio_checkpoint": False,
                               "swanlab_checkpoint": False})
    callbacks = [
        StepWeights(cfg.output_model_name, cfg.model, args.save_steps),
        RunMetadataCallback(run_dir / "run_metadata.json"),
        TrainingProgressCallback(run_dir / "metrics/train.jsonl",
                                 cfg.log_interval_steps, cfg.data.task_name),
        TrainingArtifacts(run_dir, args.save_steps),
    ]
    options = dict(cfg.trainer)
    if args.smoke:
        options.update(limit_train_batches=2, limit_val_batches=1)
    return pl.Trainer(
        **options,
        strategy="ddp" if args.gpus > 1 else "auto",
        callbacks=callbacks, logger=logger,
        log_every_n_steps=cfg.log_interval_steps,
        num_sanity_val_steps=0, enable_checkpointing=False,
        use_distributed_sampler=False, default_root_dir=str(run_dir),
    )


def validate_plan(model, loader, statistics, run_dir):
    dataset = loader.dataset
    sample = dataset.processor(dataset.sample_source.decode_step(0))
    batch = {key: torch.stack((value, value)) for key, value in sample.items()}
    device = next(model.parameters()).device
    inputs = {
        "pixels": batch["pixels"][:, :3].to(device),
        "action": batch["previous_action"][:, :3].to(device),
        "goal": batch["pixels"][:, -1:].to(device),
    }
    model.eval()
    prediction = predict_trajectory(model, inputs, statistics)
    if not torch.isfinite(prediction).all():
        raise ValueError("Direct eight-step prediction is non-finite")
    result = {"prediction_shape": list(prediction.shape), "finite": True,
              "coordinate_frame": "initial robot frame", "horizon": 8}
    (run_dir / "validation.json").write_text(json.dumps(result, indent=2))
    print("FORKLIFT_DIRECT=" + json.dumps(result), flush=True)


def main():
    # 1. Load fixed model settings and the prebuilt decoded caches on every rank.
    args = parse_args()
    os.environ["STABLEWM_HOME"] = str(Path(args.output).resolve())
    cfg = training_config(args)
    pl.seed_everything(cfg.seed, workers=True)
    loaders, statistics, manifest = load_training_data(args)
    model = build_model(cfg)
    module = build_training_module(cfg, model)

    # 2. Create reproducibility artifacts once and attach the existing metrics logger.
    run_dir = Path(args.output) / "checkpoints" / args.run_name
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        run_dir, _ = prepare_run_artifacts(cfg, training_mode="forklift_ddp")
        write_artifacts(run_dir, statistics, manifest)
    logger = make_logger(args.run_name)
    logger.log_hyperparams({"action_dim": 7, "num_frames": 8, "history_size": 3,
                           "frameskip": 1, "batch_per_gpu": args.batch_size,
                           "gpus": args.gpus, "seed": cfg.seed,
                           "max_steps": args.steps, "max_epochs": args.epochs,
                           "checkpoint_every_steps": args.save_steps,
                           "optimizer": dict(cfg.optimizer),
                           "loss": {"forward_weight": cfg.loss.forward_weight,
                                    "sigreg_weight": cfg.loss.sigreg.weight,
                                    "local_weight": cfg.loss.intent.local_weight,
                                    "goal_weight": cfg.loss.intent.goal_weight}})
    trainer = build_trainer(args, cfg, run_dir, logger)

    # 3. Execute native losses, forward prediction and optimizer under Math SDPA.
    try:
        with sdpa_kernel_context(cfg.sdpa_backend):
            trainer.fit(module, train_dataloaders=loaders["train"],
                        val_dataloaders=loaders["val"])
        if trainer.is_global_zero:
            with sdpa_kernel_context(cfg.sdpa_backend):
                validate_plan(model, loaders["val"], statistics, run_dir)
            callback = next(c for c in trainer.callbacks
                            if isinstance(c, TrainingArtifacts))
            callback.upload(trainer)
            print("MLFLOW_RUN_ID=" + logger.run_id, flush=True)
    except BaseException:
        if trainer.is_global_zero:
            logger.finalize("failed")
        raise
    finally:
        for loader in loaders.values():
            loader.dataset.close()


if __name__ == "__main__":
    main()
