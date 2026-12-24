import math

import lightning as l
import torch
import torch.nn as nn

from model.network import Network
from utils.metrics import AverageMeter, accuracy


class Model(l.LightningModule):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg

        self.total_loss = AverageMeter()
        self.total_acc1 = AverageMeter()
        self.total_acc5 = AverageMeter()

        self.network = Network(cfg)

        self.criterion = nn.CrossEntropyLoss()

        self.save_hyperparameters(logger=False)

    def setup(self, stage=None):
        if self.training:
            self.network = torch.compile(self.network)

    def process_batch_data(self, batch):
        # batch: [b, l, h, nfeat]
        target = batch[:, :, -1, 0].clone()

        source = batch
        source[:, :, -1, 0] = 255

        return source, target

    def training_step(self, batch, batch_idx):
        src, tgt = self.process_batch_data(batch)

        out = self.network(src, tgt)
        out = out.reshape(-1, self.cfg["nout"])
        tgt = tgt.long().reshape(-1)

        loss = self.criterion(out, tgt) / math.log(2)

        acc_1, acc_5 = accuracy(out, tgt, topk=(1, 5))

        self.total_loss.update(loss.item())
        self.total_acc1.update(acc_1.item())
        self.total_acc5.update(acc_5.item())

        with torch.no_grad():
            if batch_idx % self.cfg["log_on_bar_interval"] == 0:
                self.log("loss", self.total_loss.avg, prog_bar=True)
                self.log("acc1", self.total_acc1.avg, prog_bar=True)
                self.log("acc5", self.total_acc5.avg, prog_bar=False)

                self.log("lr", self.trainer.optimizers[0].param_groups[0]["lr"], prog_bar=True)

                self.total_loss.reset()
                self.total_acc1.reset()
                self.total_acc5.reset()

        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.cfg["lr"])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.925)

        return [optimizer], [scheduler]

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        if self.trainer.global_step < self.cfg["warmup_steps"]:
            lr_scale = float(self.trainer.global_step + 1) / float(self.cfg["warmup_steps"])

            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * self.cfg["lr"]
        else:
            for pg in optimizer.param_groups:
                pg["lr"] = max(pg["lr"], self.cfg["lr_min"])

        optimizer.step(closure=optimizer_closure)

    def load_pretrained(self, path, device="cuda", strict=True):
        checkpoint = torch.load(path, map_location=device)
        state_dict_pre = checkpoint["state_dict"]
        state_dict_ref = self.state_dict()

        cleaned_dict = {}
        for key, value in state_dict_pre.items():
            clean_key = key.replace("_orig_mod.", "")
            cleaned_dict[clean_key] = value

        filtered_dict = {
            k: v for k, v in cleaned_dict.items()
            if k in state_dict_ref and v.shape == state_dict_ref[k].shape
        }

        return self.load_state_dict(filtered_dict, strict=strict)
