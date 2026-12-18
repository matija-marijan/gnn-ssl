import os

import hydra
import pytorch_lightning as pl
import torch.cuda as torch_gpu
# import torch.backends.mps as torch_mps

from hydra.utils import get_class
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import (
    ModelCheckpoint, RichProgressBar, TQDMProgressBar,
    EarlyStopping
)

from gnn_ssl.models.base.utils import load_checkpoint

SAVE_DIR = "logs/"


class Trainer(pl.Trainer):
    def __init__(self, config):

        # 1. Load method (trainer type) specified in the config.yaml file
        method = get_class(config["class"])(config)

        accelerator = "cpu"
        if torch_gpu.is_available():
            accelerator = "cuda"
        # elif torch_mps.is_available():
        #     accelerator = "mps"
        # Currently disabled, as mps doesn't support fft
        
        training_config = config["training"]
        strategy = training_config["multi_gpu_strategy"]
        n_devices = torch_gpu.device_count()
        if (not training_config["multi_gpu"]) or (n_devices <= 1):
            # Strategy is only necessary when using multiple GPUs
            strategy = None
            n_devices = 1

        if training_config["progress_bar_type"] == "rich":
            progress_bar = RichProgressBar(
                refresh_rate=training_config["progress_bar_refresh_rate"])
        elif training_config["progress_bar_type"] == "tqdm":
            progress_bar = TQDMProgressBar(
                refresh_rate=training_config["progress_bar_refresh_rate"])

        # Create callbacks (Progress bar, early stopping and weight saving)
        callbacks=[
            progress_bar,
            ModelCheckpoint(monitor="validation_loss",
                            save_last=True,
                            filename='weights-{epoch:02d}-{validation_loss:.2f}'
            )
        ]
        early_stopping_config = training_config["early_stopping"]
        if early_stopping_config["enabled"]:
            callbacks.append(
                EarlyStopping(early_stopping_config["key_to_monitor"],
                              early_stopping_config["min_delta"],
                              early_stopping_config["patience_in_epochs"]
                )
            )

        super().__init__(
            max_epochs=training_config["n_epochs"],
            callbacks=callbacks,
            logger=_create_loggers(config),
            accelerator=accelerator,
            strategy=strategy,
            log_every_n_steps=25,
            check_val_every_n_epoch=training_config["check_val_every_n_epoch"],
            devices=n_devices,
        )

        ckpt_path = config["inputs_train"]["checkpoint_path"]
        if ckpt_path is not None:
            load_checkpoint(method.model, ckpt_path)
        
        self._method = method
        self.config = config

    def fit(self, train_dataloaders, val_dataloaders=None):
        super().fit(self._method, train_dataloaders,
                    val_dataloaders=val_dataloaders)
        _link_best_checkpoint(self.checkpoint_callback.best_model_path)

    def fit_multiple(self, train_dataloaders, val_dataloaders=None):
        """Fit the model sequentially for multiple datasets"""

        for i, train_dataloader in enumerate(train_dataloaders):
            val_dataloader = None
            if val_dataloaders is not None:
                val_dataloader = val_dataloaders[i]
            super().fit(self._method, train_dataloader,
                        val_dataloaders=val_dataloader)


    def test(self, test_dataloaders):
        super().test(self._method, test_dataloaders, ckpt_path="best")


def _create_torch_dataloaders(config):
    dataset_paths = config["inputs_train"]["dataset_paths"]
    dataloader = get_class(config["dataset"]["class"])

    batch_size = config["training"]["batch_size"]
    n_workers = config["training"]["n_workers"]
    training_dataloader = dataloader(config, dataset_paths["training"],
                                     batch_size=batch_size, n_workers=n_workers, shuffle=True)
    
    val_dataloader = None
    test_dataloader = None

    if dataset_paths["validation"]:
        # config/train.yaml: fixed per-sample crops; null = redrawn every epoch (released code).
        val_dataloader = dataloader(config, dataset_paths["validation"],
                                    batch_size=batch_size, n_workers=n_workers,
                                    crop_seed=config["training"]["validation_crop_seed"])
    
    if dataset_paths["test"]:
        test_dataloader = dataloader(config, dataset_paths["test"],
                                     batch_size=batch_size, n_workers=n_workers)

    return (
        training_dataloader,
        val_dataloader,
        test_dataloader
    )


def _link_best_checkpoint(best_model_path):
    """best.ckpt in the run dir (cwd): relative link to the best validation checkpoint,
    the one evaluate.py loads (config/evaluate.yaml inputs_eval.checkpoint_path)."""
    if not best_model_path:
        raise RuntimeError("No best checkpoint was saved")
    if os.path.lexists("best.ckpt"):
        os.remove("best.ckpt")
    os.symlink(os.path.relpath(best_model_path), "best.ckpt")
    print(f"best.ckpt -> {os.path.relpath(best_model_path)}")


def _create_loggers(config):
    training_config = config["training"]
    loggers = [pl_loggers.TensorBoardLogger(save_dir=SAVE_DIR)]

    if "wandb" in training_config and training_config["wandb"]["enabled"]:
        wandb_cfg = training_config["wandb"]
        # Grouping keys (config/train.yaml); passed to wandb.init
        extra = {}
        for key in ("group", "job_type"):
            if wandb_cfg.get(key) is not None:
                extra[key] = wandb_cfg[key]
        if wandb_cfg.get("tags") is not None:
            extra["tags"] = list(OmegaConf.to_container(wandb_cfg["tags"], resolve=True))
        extra["config"] = OmegaConf.to_container(config, resolve=True)
        loggers.append(
            pl_loggers.WandbLogger(
                project=wandb_cfg["project"],
                name=wandb_cfg["run_name"],
                save_dir=SAVE_DIR,
                log_model=wandb_cfg["log_model"],
                **extra,
            )
        )

    return loggers


@hydra.main(config_path="config", config_name="train", version_base="1.1")
def main(config: DictConfig):
    """Runs the training procedure using Pytorch lightning
    And tests the model with the best validation score against the test dataset. 

    Args:
        config (DictConfig): Configuration automatically loaded by Hydra.
                                        See the config/ directory for the configuration
    """

    seed = config["training"].get("seed", 0)
    pl.seed_everything(seed, workers=True)

    dataset_train, dataset_val, dataset_test = _create_torch_dataloaders(config)

    trainer = Trainer(config)

    if config["training"]["transfer_learning"]:
        trainer.fit_multiple(dataset_train, val_dataloaders=dataset_val)
    else:
        trainer.fit(dataset_train, val_dataloaders=dataset_val)

    trainer.test(dataset_test)


if __name__ == "__main__":
    main()
