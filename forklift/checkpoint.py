"""Save native model weights at optimizer-step intervals."""

from lightning.pytorch import Callback
from stable_worldmodel.wm.utils import save_pretrained


class StepWeights(Callback):
    def __init__(self, run_name, config, interval):
        if interval <= 0:
            raise ValueError("Checkpoint interval must be positive")
        self.run_name = run_name
        self.config = config
        self.interval = interval
        self.last_saved_step = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if (not trainer.is_global_zero or step == 0
                or step % self.interval or step == self.last_saved_step):
            return
        save_pretrained(
            pl_module.model, run_name=self.run_name, config=self.config,
            filename=f"weights_step_{step}.pt",
        )
        self.last_saved_step = step
