import math

import torch

from src.models import BASELINES


class Errors:
    def __init__(self):
        self.absolute = 0.0
        self.squared = 0.0
        self.normalized_absolute = 0.0
        self.count = 0

    def add(self, predictions, actual, std):
        error = (predictions - actual).double()
        self.absolute += error.abs().sum().item()
        self.squared += error.square().sum().item()
        self.normalized_absolute += (error.abs() / std).sum().item()
        self.count += error.numel()

    def metrics(self):
        return {
            "mae_kw": self.absolute / self.count,
            "rmse_kw": math.sqrt(self.squared / self.count),
            "normalized_mae": self.normalized_absolute / self.count,
        }


@torch.inference_mode()
def predict_kw(model, data, targets, window, device):
    inputs, _ = data.batch(targets, window)
    forecast = model(inputs.to(device)).cpu() * data.std + data.mean
    return forecast.clamp_min(0)


@torch.inference_mode()
def evaluate(data, targets, batch_size, device, model=None, window=None):
    if model is not None:
        model.eval()
        errors = Errors()
        for indices in targets.split(batch_size):
            forecast = predict_kw(model, data, indices, window, device)
            errors.add(forecast, data.raw[indices], data.std)
        return errors.metrics()

    baseline_metrics = {}
    for kind, lag in BASELINES.items():
        errors = Errors()
        for indices in targets.split(batch_size):
            errors.add(data.raw[indices - lag], data.raw[indices], data.std)
        baseline_metrics[kind] = errors.metrics()
    return baseline_metrics
