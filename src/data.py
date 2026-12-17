from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
DAY = 96


def load_electricity():
    DATA.mkdir(exist_ok=True)
    cache = DATA / "electricity.npz"
    if cache.exists():
        with np.load(cache) as saved:
            return saved["values"], saved["dates"]

    archive = DATA / "electricity.zip"
    if not archive.exists():
        partial = archive.with_suffix(".download")
        print("Downloading UCI electricity data (~249 MB)...", flush=True)
        urlretrieve(URL, partial)
        partial.replace(archive)

    print("Parsing 140,256 timestamps and 370 client series...", flush=True)
    with ZipFile(archive) as source, source.open("LD2011_2014.txt") as table:
        frame = pd.read_csv(table, sep=";", decimal=",")
    dates = frame.iloc[:, 0].to_numpy(dtype="datetime64[m]")
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float32, copy=True)
    if values.shape != (140_256, 370) or not np.isfinite(values).all():
        raise ValueError(f"Unexpected electricity data: {values.shape}")
    if not np.all(np.diff(dates) == np.timedelta64(15, "m")):
        raise ValueError("Expected strictly chronological rows with a 15-minute cadence")

    partial = cache.with_suffix(".tmp.npz")
    np.savez(partial, values=values, dates=dates)
    partial.replace(cache)
    return values, dates


@dataclass
class ForecastData:
    raw: torch.Tensor
    scaled: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    dates: np.ndarray
    train: torch.Tensor
    validation: torch.Tensor
    test: torch.Tensor

    def batch(self, targets, window):
        history = targets[:, None] + torch.arange(-window, 0)
        return self.scaled[history], self.scaled[targets]

    def split_summary(self):
        return {
            name: {
                "count": len(targets),
                "first": str(self.dates[int(targets[0])]),
                "last": str(self.dates[int(targets[-1])]),
            }
            for name in ("train", "validation", "test")
            for targets in (getattr(self, name),)
        }


def prepare(values, dates, windows):
    train_end = int(0.70 * len(values))
    validation_end = int(0.85 * len(values))
    first_target = max(DAY, max(windows))
    if first_target >= train_end:
        raise ValueError("History window is too long for the training period")

    train_values = values[:train_end]
    mean = train_values.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = train_values.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std == 0] = 1.0
    scaled = (values - mean) / std

    return ForecastData(
        torch.from_numpy(values), torch.from_numpy(scaled),
        torch.from_numpy(mean), torch.from_numpy(std), dates,
        torch.arange(first_target, train_end),
        torch.arange(train_end, validation_end),
        torch.arange(validation_end, len(values)),
    )
