"""Contracts that the reported scores and ablation effects depend on."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from unet_mech.data import build_dataloaders
from unet_mech.interpret.ablation import ablation_sweep_bottleneck
from unet_mech.models import BabyUNet, ResNet18UNet
from unet_mech.training import DiceBCELoss, validate


@pytest.mark.parametrize(
    "model, channels",
    [(BabyUNet(), 1), (ResNet18UNet(pretrained=False), 3)],
    ids=["baby_unet", "resnet18_unet"],
)
def test_models_return_probabilities(model, channels):
    """Every metric thresholds at 0.5, which is only right for probabilities, not logits."""
    model.eval()
    x = torch.zeros(1, channels, 64, 64)
    with torch.no_grad():
        # A large final bias makes the model confident, whatever its random weights are.
        model.out_conv.bias.fill_(50.0)
        lung = model(x)
        model.out_conv.bias.fill_(-50.0)
        background = model(x)

    assert lung.shape == (1, 1, 64, 64)
    assert (lung > 0.5).all() and (lung <= 1).all()
    assert (background < 0.5).all() and (background >= 0).all()


def ablation_scores(model, loader):
    baseline = ablation_sweep_bottleneck(model, loader, "cpu", []).baseline
    return baseline.mean_iou, baseline.mean_dice


def training_scores(model, loader):
    _, mean_iou, mean_dice = validate(model, loader, DiceBCELoss(), "cpu")
    return mean_iou, mean_dice


@pytest.mark.parametrize("scores", [ablation_scores, training_scores])
def test_scores_weight_every_image_equally(scores):
    """Two perfect images in one batch, then one poor image alone in the last batch."""
    perfect = torch.tensor([0.9, 0.9, 0.1, 0.1]).view(1, 1, 2, 2)
    poor = torch.tensor([0.9, 0.1, 0.9, 0.1]).view(1, 1, 2, 2)
    mask = torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, 1, 2, 2)
    images = TensorDataset(torch.cat([perfect, perfect, poor]), torch.cat([mask, mask, mask]))
    loader = DataLoader(images, batch_size=2)

    # The poor image shares 1 of 3 marked pixels: IoU 1/3, Dice 2*1/(2+2) = 1/2.
    mean_iou, mean_dice = scores(nn.Identity(), loader)

    assert mean_iou == pytest.approx((1 + 1 + 1 / 3) / 3)
    assert mean_dice == pytest.approx((1 + 1 + 1 / 2) / 3)


class UsesOnlyChannelZero(nn.Module):
    def __init__(self):
        super().__init__()
        self.bottleneck = nn.Identity()

    def forward(self, x):
        return self.bottleneck(x)[:, :1]


def test_ablation_changes_only_what_the_channel_controls():
    model = UsesOnlyChannelZero()
    mask = torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, 1, 2, 2)
    loader = [(torch.cat([mask, mask], dim=1), mask)]

    result = ablation_sweep_bottleneck(model, loader, "cpu", [0, 1], layer_name="bottleneck")
    after = ablation_sweep_bottleneck(model, loader, "cpu", [], layer_name="bottleneck")

    assert result.baseline.mean_iou == pytest.approx(1.0)
    used, unused = (row["delta_iou"] for row in result.rows)
    assert used == pytest.approx(-1.0, abs=1e-5)
    assert unused == 0.0
    assert after.baseline == result.baseline, "ablation must not leave the model altered"


def test_splits_are_separate_repeatable_and_only_training_is_augmented(fake_montgomery):
    def splits():
        loaders = build_dataloaders(
            str(fake_montgomery), 8, 64, 0.70, 0.15, seed=42, num_workers=0, image_mode="L"
        )
        return [loader.dataset for loader in loaders]

    train, val, test = splits()
    used = [*train.indices, *val.indices, *test.indices]
    assert (len(train), len(val), len(test)) == (96, 20, 22)
    assert sorted(used) == list(range(138)), "every image is in exactly one split"
    assert [s.indices for s in splits()] == [train.indices, val.indices, test.indices]

    torch.manual_seed(0)
    assert not torch.equal(train[0][0], train[0][0])
    for held_out in (val, test):
        assert torch.equal(held_out[0][0], held_out[0][0])
