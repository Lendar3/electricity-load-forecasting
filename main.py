import argparse
import csv
from collections import defaultdict
from datetime import datetime
import json
import platform
from statistics import mean, stdev

import torch

from src.data import RESULTS, load_electricity, prepare
from src.evaluate import evaluate
from src.models import CELLS, load_forecaster
from src.train import train


def aggregate(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[run["model"], run["window"]].append(run)
    rows = []
    for (model, window), group in groups.items():
        mae = [run["validation"]["mae_kw"] for run in group]
        rows.append({
            "model": model, "window": window, "seeds": len(group),
            "params": group[0]["params"],
            "val_mae_kw": mean(mae), "val_mae_sd_kw": stdev(mae) if len(mae) > 1 else 0.0,
            "val_rmse_kw": mean(run["validation"]["rmse_kw"] for run in group),
            "val_normalized_mae": mean(run["validation"]["normalized_mae"] for run in group),
            "train_seconds": mean(run["training_seconds"] for run in group),
        })
    return sorted(rows, key=lambda row: row["val_mae_kw"])


def run_experiment(args, models, final_test):
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    prefix = "compare" if final_test else models[0]
    output = RESULTS / f"{prefix}_{args.epochs}ep_{name}"
    values, dates = load_electricity()
    data = prepare(values, dates, args.windows)
    if args.train_stride > len(data.train):
        raise ValueError("Training stride exceeds the number of training targets")
    output.mkdir(parents=True)
    validation = data.validation[::args.validation_stride]
    configuration = {
        **vars(args), "models": models, "client_count": data.raw.shape[1],
        "timestamps": len(data.raw), "torch": str(torch.__version__),
        "system": platform.platform(), "splits": data.split_summary(),
        "validation_targets_scored": len(validation),
    }
    (output / "config.json").write_text(json.dumps(configuration, indent=2))
    print(f"Results: {output}", flush=True)

    baselines = evaluate(data, validation, args.batch_size, args.device)
    runs = []
    for seed in args.seeds:
        for window in args.windows:
            for model in models:
                runs.append(train(data, validation, output, model, window, seed, args))

    ranking = aggregate(runs)
    winner = ranking[0]
    best = min(
        (run for run in runs if (run["model"], run["window"]) == (winner["model"], winner["window"])),
        key=lambda run: run["validation"]["mae_kw"],
    )
    summary = {"validation_baselines": baselines, "ranking": ranking, "runs": runs, "selected": best}
    if final_test:
        model = load_forecaster(output / best["checkpoint"], data.raw.shape[1], args.device)
        test_baselines = evaluate(data, data.test, args.batch_size, args.device)
        summary["test"] = {
            "selected": evaluate(data, data.test, args.batch_size, args.device, model, best["window"]),
            "baselines": test_baselines,
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    with (output / "comparison.csv").open("w", newline="") as table:
        writer = csv.DictWriter(table, fieldnames=ranking[0].keys())
        writer.writeheader()
        writer.writerows(ranking)

    from src.plots import plot_experiment, plot_forecast_windows
    plot_experiment(output, summary)
    split = "Test" if final_test else "Validation"
    target = int(data.test[0] if final_test else validation[0])
    plot_forecast_windows(output, data, target, args.windows, split)
    plot_forecast_windows(output, data, int(validation[0]), args.windows, "Validation",
                          runs=runs, device=args.device)
    print(f"Selected {best['model'].upper()} (window {best['window']}, seed {best['seed']}).")
    print(f"Report files: {output}")


def ask_epochs(default):
    while True:
        value = input(f"Number of epochs [{default}]: ").strip()
        try:
            epochs = int(value) if value else default
            if epochs > 0:
                return epochs
        except ValueError:
            pass
        print("Enter a positive whole number.")


def main():
    parser = argparse.ArgumentParser(description="Electricity load forecasting with RNN, LSTM and GRU")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true", help="compare all three cells and run final test")
    mode.add_argument("--model", choices=CELLS, help="custom validation-only run")
    parser.add_argument("--windows", type=int, nargs="+", default=[12, 96])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=8, help="training epochs per run (default: 8)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--validation-stride", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    positive = [*args.windows, args.epochs, args.batch_size, args.hidden, args.lr,
                args.train_stride, args.validation_stride, args.threads]
    if not all(value > 0 for value in positive):
        parser.error("windows and training settings must be positive")
    if len(set(args.windows)) != len(args.windows) or len(set(args.seeds)) != len(args.seeds):
        parser.error("windows and seeds must be unique")
    torch.set_num_threads(args.threads)

    if args.compare:
        run_experiment(args, list(CELLS), final_test=True)
        return
    if args.model:
        run_experiment(args, [args.model], final_test=False)
        return

    while True:
        print("\n1. Compare RNN, LSTM and GRU\n2. Train a custom model (validation only)"
              "\n3. Show saved experiments\n0. Exit")
        try:
            choice = input("Choose an option: ").strip()
        except EOFError:
            return
        if choice == "0":
            return
        if choice in {"1", "2"}:
            final_test = choice == "1"
            kind = None
            try:
                if not final_test:
                    kind = input("Model (rnn/lstm/gru): ").strip().lower()
                    if kind not in CELLS:
                        print("Choose rnn, lstm or gru.")
                        continue
                epochs = ask_epochs(args.epochs)
            except EOFError:
                return
            models = list(CELLS) if final_test else [kind]
            settings = vars(args) | {"epochs": epochs, "compare": final_test, "model": kind}
            run_experiment(argparse.Namespace(**settings), models, final_test)
        elif choice == "3":
            summaries = sorted(RESULTS.glob("*/summary.json"),
                               key=lambda path: path.stat().st_mtime, reverse=True)
            print("\n".join(str(path) for path in summaries) or "No completed experiments.")


if __name__ == "__main__":
    main()
