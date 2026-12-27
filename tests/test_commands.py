"""Run the README's analysis commands as a user would, on synthetic X-rays."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from unet_mech.models import BabyUNet

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def run_script(fake_montgomery):
    workdir = fake_montgomery.parents[2]
    torch.manual_seed(0)
    torch.save({"state_dict": BabyUNet().state_dict()}, workdir / "untrained.pth")

    def run(script, *args):
        result = subprocess.run(
            [sys.executable, SCRIPTS / script, "--ckpt", "untrained.pth", *map(str, args)],
            cwd=workdir,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
        assert result.returncode == 0, f"{script} failed:\n{result.stderr[-3000:]}"

    return run


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_baseline_only_reports_one_score(run_script, tmp_path):
    out = tmp_path / "baseline.csv"
    run_script("run_ablation.py", "--split", "test", "--baseline-only", "--out-csv", out)

    (row,) = read_csv(out)
    assert 0 <= float(row["iou"]) <= float(row["dice"]) <= 1


def test_visualization_writes_grid_and_overlay(run_script, tmp_path):
    run_script("run_bottleneck_viz.py", "--num-samples", 1, "--overlay-ch", 118, "--out-dir", tmp_path)

    images = {p.name for p in tmp_path.glob("*.png") if p.stat().st_size > 0}
    assert images == {"sample_00_bottleneck_grid.png", "sample_00_overlay_ch118.png"}


def test_sparsity_scores_every_channel(run_script, tmp_path):
    out = tmp_path / "sparsity.csv"
    run_script("run_sparsity.py", "--out-csv", out)

    rows = read_csv(out)
    assert [int(r["channel"]) for r in rows] == list(range(128))
    assert all(0 <= float(r["gini_sparsity"]) <= 1 for r in rows)
    assert all(0 <= float(r["selectivity_index"]) <= 1 for r in rows)


def test_ablation_sweep_feeds_correlation_analysis(run_script, tmp_path):
    sweep = tmp_path / "sweep.csv"
    run_script("run_ablation.py", "--from-ch", 0, "--to-ch", 1, "--out-csv", sweep)
    assert [r["channel"] for r in read_csv(sweep)] == ["0"]

    run_script(
        "run_channel_correlation.py",
        "--ablation-csv", sweep,
        "--out-dir", tmp_path,
        "--focus-channels", "0",
        "--top-k-clusters", 1,
        "--highlight-top-clusters", 0,
    )  # fmt: skip

    clusters = read_csv(tmp_path / "channel_clusters.csv")
    clustered = sorted(int(c) for row in clusters for c in row["channels"].split())
    assert clustered == list(range(128)), "each channel belongs to exactly one cluster"
    summary = read_csv(tmp_path / "channel_correlation.csv")
    assert [r["channel"] for r in summary if r["delta_iou"]] == ["0"]
    assert read_csv(tmp_path / "cluster_ablation.csv")
