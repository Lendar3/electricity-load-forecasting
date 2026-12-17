import csv
from time import perf_counter

import torch
from torch import nn

from src.evaluate import evaluate
from src.models import RecurrentForecaster


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def train(data, validation, output, kind, window, seed, args):
    run = output / f"{kind}_w{window}_s{seed}"
    run.mkdir()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = RecurrentForecaster(kind, data.raw.shape[1], args.hidden).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_function = nn.L1Loss()
    metadata = {
        "model": kind, "window": window, "seed": seed, "hidden": args.hidden,
        "params": sum(parameter.numel() for parameter in model.parameters()),
    }
    best = None
    total_seconds = 0.0
    processed_windows = 0
    checkpoint = run / "best.pt"
    with (run / "history.csv").open("w", newline="") as history:
        log = None
        for epoch in range(1, args.epochs + 1):
            # Rotate the starting phase to expose every quarter-hour over a full stride cycle.
            offset = (epoch - 1) % args.train_stride
            targets = data.train[offset::args.train_stride]
            targets = targets[torch.randperm(len(targets), generator=generator)]

            model.train()
            synchronize(args.device)
            start = perf_counter()
            sum_loss = torch.zeros((), device=args.device)
            for batch in targets.split(args.batch_size):
                inputs, labels = data.batch(batch, window)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(inputs.to(args.device))
                loss = loss_function(prediction, labels.to(args.device))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                sum_loss += loss.detach() * len(batch)
            synchronize(args.device)
            seconds = perf_counter() - start
            total_seconds += seconds
            processed_windows += len(targets)
            metrics = evaluate(data, validation, args.batch_size, args.device, model, window)
            row = {
                "epoch": epoch, "train_loss": sum_loss.item() / len(targets),
                "train_seconds": seconds, **metrics,
            }
            if log is None:
                log = csv.DictWriter(history, fieldnames=row)
                log.writeheader()
            log.writerow(row)
            history.flush()
            if best is None or metrics["mae_kw"] < best["mae_kw"]:
                best = {"epoch": epoch, **metrics}
                torch.save({**metadata, "state": model.state_dict()}, checkpoint)
            print(f"{run.name} | {epoch}/{args.epochs} | "
                  f"val MAE {metrics['mae_kw']:.3f} kW | train {seconds:.1f} s", flush=True)

    return {
        **metadata, "training_seconds": total_seconds, "training_windows": processed_windows,
        "validation": best, "checkpoint": str(checkpoint.relative_to(output)),
    }
