import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint, RichModelSummary
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from model.model import Model
from utils.callbacks import ScriptBackupCallback
from utils.dataset_node import NodeDataset

pl.seed_everything(42, workers=True)

torch.set_float32_matmul_precision("medium")

def main(cfg):
    train_set = NodeDataset(cfg["train_path"], cfg["nlevel"])

    train_loader = DataLoader(
        dataset=train_set,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_worker"],
        drop_last=True,
        pin_memory=True
    )

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=cfg["devices"],
        max_epochs=cfg["epoch"],
        log_every_n_steps=cfg["log_interval"],
        logger=[
            TensorBoardLogger("./logs", name=cfg["exp_name"])
        ],
        enable_model_summary=False,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        callbacks=[
            RichModelSummary(max_depth=3),
            ScriptBackupCallback(),
            ModelCheckpoint(
                filename="model-{epoch:02d}",
                save_weights_only=True,
                save_top_k=-1,
            ),
        ],
    )

    model = Model(cfg)

    if cfg["ckpt_path"] is not None:
        missing_keys, unexpected_keys = model.load_pretrained(cfg["ckpt_path"])
        print(f"Missing keys: {missing_keys}")
        print(f"Unexpected keys: {unexpected_keys}")

    trainer.fit(model, train_dataloaders=train_loader)

if __name__ == "__main__":
    import yaml
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="kitti", choices=["kitti", "nuscenes", "ford", "qnx"])
    parser.add_argument("--devices", nargs="+", type=int, default=[0])
    parser.add_argument("--ckpt_path", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(f"configs/{args.dataset}.yaml", "r"))

    for k, v in vars(args).items():
        if v is not None:
            cfg[k] = v

    print(cfg)

    main(cfg)
