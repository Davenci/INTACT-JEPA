"""Track native Lightning metrics and explicitly selected training artifacts."""

import os
from pathlib import Path

from lightning.pytorch import Callback
from lightning.pytorch.loggers import MLFlowLogger
from mlflow.tracking import MlflowClient


class TrainingArtifacts(Callback):
    def __init__(self, run_dir: Path, checkpoint_interval: int):
        self.run_dir = run_dir
        self.checkpoint_interval = checkpoint_interval
        self.uploaded = {}

    def on_train_epoch_start(self, trainer, pl_module):
        trainer.train_dataloader.dataset.set_epoch(trainer.current_epoch)

    def on_fit_start(self, trainer, pl_module):
        if trainer.is_global_zero:
            self.upload(trainer)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if trainer.is_global_zero and step > 0 and step % self.checkpoint_interval == 0:
            self.upload(trainer)

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.is_global_zero:
            self.upload(trainer)

    def on_fit_end(self, trainer, pl_module):
        if trainer.is_global_zero:
            self.upload(trainer)

    def on_exception(self, trainer, pl_module, exception):
        if trainer.is_global_zero:
            self.upload(trainer)

    def upload(self, trainer):
        logger = trainer.logger
        files = ["train_config.yaml", "run_metadata.json", "action_statistics.json",
                 "dataset_manifest.json", "environment.json", "source.tar.gz",
                 "validation.json", "metrics/train.jsonl", "config.json"]
        files += [p.name for p in self.run_dir.glob("weights_step_*.pt")]
        for name in files:
            path = self.run_dir / name
            if not path.is_file():
                continue
            stat = path.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
            if self.uploaded.get(name) == signature:
                continue
            parent = Path(name).parent.as_posix()
            artifact_path = None if parent == "." else parent
            logger.experiment.log_artifact(logger.run_id, str(path), artifact_path)
            self.uploaded[name] = signature
        logger.experiment.set_tag(logger.run_id, "global_step", str(trainer.global_step))


def make_logger(run_name: str):
    uri = os.environ["MLFLOW_TRACKING_URI"]
    experiment_id = os.environ["MLFLOW_EXPERIMENT_ID"]
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment(experiment_id)
    if experiment.lifecycle_stage != "active":
        raise ValueError("MLflow experiment must be active")
    return MLFlowLogger(
        experiment_name=experiment.name, tracking_uri=uri,
        run_name=run_name, log_model=False,
        tags={"method": "INTACT", "data": "container_unload_task",
              "action_contract": "one_step_local_pose_next_fork_v1"},
    )
