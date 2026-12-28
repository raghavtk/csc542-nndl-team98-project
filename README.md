# Unpacking the U-Net Bottleneck

We trained a small U-Net to outline the lungs in chest X-rays, then looked inside its bottleneck to see which channels it relies on. The model scores **0.935 Dice** and **0.880 IoU** on 22 held-out test images.

<img src="outputs/bottleneck_viz/sample_00_overlay_ch118.png" width="380" alt="Chest X-ray with a heatmap of bottleneck channel 118, brightest over the center of the chest between the lungs">

*Where bottleneck channel 118 responds in one X-ray. Zeroing this channel hurts validation IoU more than zeroing any other single channel, but only by 0.001.*

This was a team project for CSC 542 Neural Networks and Deep Learning, Spring 2026, by Pranav Bhagwat, Raghav Kesari, and Tiehang Zhang.

## What we found

- **No single channel matters much.** We zeroed each of the 128 bottleneck channels in turn. No channel changed validation IoU by more than 0.0012 ([sweep results](outputs/ablation_sweep.csv)).
- **A group of related channels matters a lot.** Zeroing 42 channels with correlated activations lowered validation IoU by about 0.25, from 0.87 to 0.61 ([correlation report](correlation_analysis_report.md)).

These results come from one trained model and 20 validation images. Zeroing many channels at once also gives the decoder inputs that it never saw in training, which can overstate how important the group is. The [controlled study protocol](CONTROLLED_STUDY.md) describes how to test the group effect properly. We have not run that study.

## Who did what

- **Pranav Bhagwat, architecture and data:** [Baby U-Net notebook](baby_Unet.ipynb), [pretrained ResNet-18 baseline notebook](notebooks/resnet18_baseline_course.ipynb), and [project proposal](project_proposal.md).
- **Raghav Kesari, feature visualization:** [toy CNN prototype](Interpretability_ToyCNN.ipynb), [channel grids and overlays](outputs/bottleneck_viz), and [sparsity and lung selectivity scores](outputs/sparsity_scores.csv).
- **Tiehang Zhang, ablation and failure analysis:** [single-channel ablation](outputs/baby_unet_analysis_full/bottleneck_ablation_val.csv), [test predictions](outputs/baby_unet_analysis_full/test_predictions.png), and [correlation and group ablation report](correlation_analysis_report.md).

[How we assembled the project](FORK_HANDOFF.md) explains how the team's branches were merged.

## Reproduce locally

The pinned versions in `requirements.txt` are tested with Python 3.10. Run every command from the repository root.

1. Create a virtual environment with `python -m venv .venv` and activate it.
2. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Download the 138 Montgomery X-rays and their lung masks to `data/montgomery/MontgomerySet`. The command reuses a complete copy if you have one.

   ```bash
   python -c "from unet_mech.data import download_montgomery; download_montgomery()"
   ```

4. Get a checkpoint, which holds the model's learned weights. The course checkpoint is not in this repository.
   - If you have the course ZIP, extract `baby_unet_best.pth` to the repository root. Its SHA-256 is `b6d681f7ac139e81ddb837d1864c0109f5e967335ea04c716bde30b7607cb5ca`.
   - Otherwise, train a new model in [baby_Unet.ipynb](baby_Unet.ipynb). Run the notebook through the cell that calls `main()`. On Windows, first set `num_workers=0` in its three `DataLoader` calls. A new model will give different scores and channel numbers.

5. Run the analysis:

   ```bash
   # Test-set Dice and IoU
   python scripts/run_ablation.py --ckpt baby_unet_best.pth --split test --baseline-only --out-csv outputs/rerun/test_baseline.csv
   # Zero each channel in turn
   python scripts/run_ablation.py --ckpt baby_unet_best.pth --from-ch 0 --to-ch 128
   # Channel grids and overlays
   python scripts/run_bottleneck_viz.py --ckpt baby_unet_best.pth --num-samples 3 --overlay-ch 118
   # Sparsity and lung selectivity scores
   python scripts/run_sparsity.py --ckpt baby_unet_best.pth
   # Correlated groups, including the 42-channel group
   python scripts/run_channel_correlation.py --ckpt baby_unet_best.pth --corr-threshold 0.70 --ablation-csv outputs/rerun/ablation_sweep.csv
   ```

New outputs go to `outputs/rerun/`, so the saved course results stay unchanged. Except for the first command, the analysis uses the validation images.

To train the separate ResNet-18 model, run `python scripts/train_baseline.py`.

## Run the tests

The tests use small synthetic X-rays, so they need neither the dataset nor a checkpoint.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

## How to read the archived results

- **Test scores.** The [saved course metrics](outputs/baby_unet_analysis_full/baseline_metrics.csv) are Dice 0.9353 and IoU 0.8795. Rerunning the course checkpoint on a CPU gives the same scores to within 0.0001.
- **Corrected sweep.** We regenerated `outputs/ablation_sweep.csv`. The original run applied the 0.5 threshold to raw model outputs instead of probabilities, which gave channel 118 the wrong sign. The corrected file matches the separate [full ablation sweep](outputs/baby_unet_analysis_full/bottleneck_ablation_val.csv) to within 0.00005 IoU. The original file is in the Git history.
- **Group ablation.** The correlation report gives a change of −0.248 IoU for the 42-channel group. The current code gives −0.252, because it weights every image equally instead of every batch.
- **Sparsity and selectivity.** The Gini score measures how concentrated a channel's response is within the image. Lung selectivity compares the response inside and outside the lung mask. Neither score shows that a channel detects a specific anatomical feature. The anatomical labels in the [original handoff notes](HANDOFF.md) are hypotheses.
- **Missing folders.** The correlation report mentions two output folders that were never committed. The last analysis command creates equivalent output for the 0.70 threshold.
