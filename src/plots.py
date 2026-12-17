import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
import numpy as np
import torch

from src.evaluate import predict_kw
from src.models import load_forecaster


def plot_forecast_windows(output, data, target, windows, split, *, runs=(), device="cpu"):
    shortest = data.raw[target - min(windows):target].numpy()
    # Pick a typical changing client using only the shortest known input window.
    ranges = np.ptp(shortest, axis=0)
    ordered_clients = np.argsort(ranges, kind="stable")
    changing_clients = ordered_clients[ranges[ordered_clients] > 0]
    client = int(changing_clients[len(changing_clients) // 2]) if len(changing_clients) else 0
    target_date = data.dates[target]
    actual = float(data.raw[target, client])
    persistence = float(data.raw[target - 1, client])

    best_runs = {}
    for run in sorted(runs, key=lambda run: run["validation"]["mae_kw"]):
        best_runs.setdefault((run["model"], run["window"]), run)
    examples = [(run["window"], run) for run in best_runs.values()]
    if not examples:
        examples = [(window, None) for window in windows]

    for window, run in examples:
        history_dates = data.dates[target - window:target]
        history = data.raw[target - window:target, client].numpy()
        input_end = history_dates[-1] + (target_date - history_dates[-1]) / 2
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        subtitle = f"{split} · Client {client + 1} · Target {str(target_date).replace('T', ' ')}"
        title = f"Forecasting from a past window | {window} steps"
        filename = f"forecast_window_w{window}.png"
        error = f"Persistence absolute error: {abs(actual - persistence):.3f} kW"
        ax.axvspan(history_dates[0], input_end, color="#e7f0fb", label="Input window")
        ax.plot(history_dates, history, color="#2865a2", marker="o", markersize=3,
                label="Observed input")
        ax.scatter(target_date, actual, s=90, facecolors="none", edgecolors="#b63548",
                   linewidths=2, zorder=4, label=f"Actual target: {actual:.3f} kW")
        ax.scatter(target_date, persistence, s=55, color="#087867", marker="x",
                   linewidths=2, zorder=5, label=f"Persistence: {persistence:.3f} kW")
        if run is not None:
            model_name = run["model"].upper()
            model = load_forecaster(output / run["checkpoint"], data.raw.shape[1], device)
            forecast = float(predict_kw(model, data, torch.tensor([target]), window, device)[0, client])
            ax.scatter(target_date, forecast, s=190, facecolors="none", edgecolors="#694aa0",
                       marker="D", linewidths=1.6, zorder=6, label=f"{model_name} forecast: {forecast:.3f} kW")
            title = f"{model_name} forecast | {window} steps"
            subtitle += f" · Seed {run['seed']} · Epoch {run['validation']['epoch']}"
            filename = f"forecast_{run['model']}_w{window}.png"
            error = f"{model_name} absolute error: {abs(actual - forecast):.3f} kW · {error}"
        fig.suptitle(title, fontsize=16)
        ax.set_title(subtitle, fontsize=10)
        locator = AutoDateLocator(minticks=4, maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        ax.set_ylabel("Electricity load (kW)")
        ax.set_xlabel(f"Time · {error}")
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(loc="best")
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)


def plot_experiment(output, summary):
    ranking = sorted(summary["ranking"], key=lambda row: (row["window"], row["model"]))
    labels = [f"{row['model'].upper()}\n{row['window']} steps" for row in ranking]
    colors = {"rnn": "#3465a4", "lstm": "#6b4c9a", "gru": "#008477"}
    palette = [colors[row["model"]] for row in ranking]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle("Electricity load forecasting | 15-minute horizon", fontsize=16)
    for ax, key, title in zip(axes.flat, ("val_mae_kw", "train_seconds", "params"),
                              ("Validation MAE (kW, mean ± SD)", "Training time per seed (s)", "Trainable parameters")):
        values = [row[key] for row in ranking]
        spread = [row["val_mae_sd_kw"] for row in ranking] if key == "val_mae_kw" else None
        bars = ax.bar(labels, values, yerr=spread, capsize=3, color=palette)
        if key == "val_mae_kw":
            baseline = summary["validation_baselines"]["persistence"]["mae_kw"]
            ax.axhline(baseline, color="#242424", linestyle="--", label="Persistence")
            ax.legend(loc="upper left")
            ax.set_ylim(top=max(baseline, *values) * 1.28)
        else:
            ax.bar_label(bars, fmt="%.1f" if key == "train_seconds" else "%.0f", padding=3)
            ax.set_ylim(top=max(values) * 1.18)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)

    ax = axes[1, 1]
    if "test" in summary:
        test = summary["test"]
        selected = summary["selected"]
        model_label = (f"{selected['model'].upper()}\n"
                       f"{selected['window']} steps · Seed {selected['seed']}\n"
                       f"Checkpoint epoch {selected['validation']['epoch']}")
        named_metrics = {
            model_label: test["selected"],
            "Persistence\nLast observation": test["baselines"]["persistence"],
            "Daily seasonal\nSame time yesterday": test["baselines"]["seasonal_daily"],
        }
        x = np.arange(len(named_metrics))
        for index, (key, label) in enumerate((("mae_kw", "MAE"), ("rmse_kw", "RMSE"))):
            values = [metrics[key] for metrics in named_metrics.values()]
            bars = ax.bar(x + (index - 0.5) * 0.36, values, width=0.36, label=label)
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        ax.set_xticks(x, list(named_metrics), fontsize=9)
        ax.set_title("Final test errors (kW)")
        ax.margins(y=0.15)
        ax.legend()
    else:
        ax.axis("off")
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
