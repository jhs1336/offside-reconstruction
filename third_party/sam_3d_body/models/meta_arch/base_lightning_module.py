# Copyright (c) Meta Platforms, Inc. and affiliates.
# offside-reconstruction: replaced. Upstream subclasses PyTorch Lightning's
# LightningModule for training and logging; inference needs only a plain
# module with ``save_hyperparameters`` (a no-op here) and ``device``.

import torch
from torch import nn


class BaseLightningModule(nn.Module):
    def save_hyperparameters(self, *args, **kwargs):
        pass

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device
