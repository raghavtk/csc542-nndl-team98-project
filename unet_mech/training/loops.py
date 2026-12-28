from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from unet_mech.metrics.segmentation import dice, iou
from unet_mech.models.resnet18_unet import ResNet18UNet


def build_optimizer(
    model: ResNet18UNet,
    phase: int,
    encoder_lr: float,
    decoder_lr: float,
) -> torch.optim.Optimizer:
    """
    phase 1: decoder only (encoder should be frozen).
    phase 2: two param groups for encoder and decoder.
    """
    if phase == 1:
        return torch.optim.Adam(model.decoder_parameters(), lr=decoder_lr)
    return torch.optim.Adam(
        [
            {"params": model.encoder_parameters(), "lr": encoder_lr},
            {"params": model.decoder_parameters(), "lr": decoder_lr},
        ]
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> float:
    model.train()
    running_loss = 0.0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()
        preds = model(images)
        loss = criterion(preds, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> Tuple[float, float, float]:
    """Returns loss, IoU and Dice, weighting every image equally."""
    model.eval()
    total_loss = total_iou = total_dice = 0.0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        preds = model(images)
        total_loss += criterion(preds, masks).item() * images.size(0)

        pred_bin = (preds > 0.5).float()
        total_iou += iou(pred_bin, masks).item() * images.size(0)
        total_dice += dice(pred_bin, masks).item() * images.size(0)

    n_images = len(loader.dataset)
    return total_loss / n_images, total_iou / n_images, total_dice / n_images
