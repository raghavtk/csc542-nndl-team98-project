#!/usr/bin/env python3
"""Bottleneck (enc_layer4) feature visualisation for a few samples."""

import argparse
import copy
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
from loguru import logger

from unet_mech.config import DEFAULT_CFG
from unet_mech.data import build_dataloaders, download_montgomery
from unet_mech.interpret.bottleneck_viz import (
    save_bottleneck_channel_grid,
    save_bottleneck_with_overlay,
)
from unet_mech.models import BabyUNet, ResNet18UNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["baby_unet", "resnet18_unet"], default="baby_unet")
    p.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Checkpoint .pth (state_dict under 'state_dict')",
    )
    p.add_argument("--out-dir", type=str, default="outputs/rerun/bottleneck_viz")
    p.add_argument("--max-ch", type=int, default=32)
    p.add_argument(
        "--selection", choices=["first", "top_abs_mean"], default="top_abs_mean"
    )
    p.add_argument("--num-samples", type=int, default=3)
    p.add_argument("--layer-name", type=str, default=None)
    p.add_argument("--overlay-ch", type=int, default=0, help="Also save single-ch overlay; set -1 to skip")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = copy.deepcopy(DEFAULT_CFG)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    baby = args.model == "baby_unet"
    layer_name = args.layer_name or ("bottleneck" if baby else "enc_layer4")
    root = download_montgomery(cfg["data_dir"])
    _, val_loader, _ = build_dataloaders(
        root=str(root),
        batch_size=1,
        img_size=cfg["img_size"],
        train_frac=cfg["train_frac"],
        val_frac=cfg["val_frac"],
        seed=cfg["seed"],
        image_mode="L" if baby else "RGB",
        num_workers=0,
    )
    model = (BabyUNet() if baby else ResNet18UNet(pretrained=False)).to(device)
    ck = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    written = 0
    for image, _mask in val_loader:
        save_bottleneck_channel_grid(
            model,
            image[0],
            device,
            save_path=out / f"sample_{written:02d}_bottleneck_grid.png",
            layer_name=layer_name,
            max_channels=args.max_ch,
            selection=args.selection,  # type: ignore[arg-type]
        )
        if args.overlay_ch >= 0:
            save_bottleneck_with_overlay(
                model,
                image[0],
                device,
                save_path=out / f"sample_{written:02d}_overlay_ch{args.overlay_ch}.png",
                layer_name=layer_name,
                channel=args.overlay_ch,
            )
        written += 1
        if written >= args.num_samples:
            break
    logger.info(f"Wrote visualisations under {out}")


if __name__ == "__main__":
    main()
