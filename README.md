# Electricity Load Forecasting with RNN, LSTM and GRU

A PyTorch experiment that predicts electricity demand **15 minutes ahead for 370 clients**. It compares three recurrent architectures with two simple baselines on the UCI ElectricityLoadDiagrams20112014 dataset.

**The last observed load was the strongest baseline in this experiment.** LSTM with a 12-step window had the lowest validation MAE among the neural models. On the final test period, persistence achieved **36.17 kW MAE** versus **41.66 kW** for the selected LSTM in the 10-epoch comparison.

![Validation MAE, training time, parameter counts and final test errors for the 10-epoch comparison](docs/experiments/10-epochs/comparison.png)

## Experiment

| | Setup |
| --- | --- |
| Dataset | 140,256 timestamps × 370 client series, sampled every 15 minutes |
| Forecast | One step ahead for all 370 clients |
| Input windows | 12 steps (3 hours) and 96 steps (24 hours) |
| Neural models | Vanilla RNN, LSTM and GRU, each with a 32-dimensional hidden state |
| Baselines | Persistence copies the latest reading. Daily seasonal copies the reading at the target time on the previous day. |
| Runs | Three seeds (42, 43 and 44) for each architecture and window length |
| Training | Adam (learning rate 0.001), L1 loss on standardized targets, batch size 128 |

### Model

```text
L timestamps × 370 readings
    → linear projection: L × 16
    → RNN / LSTM / GRU: L × 32 hidden states
    → last hidden state: 32 values
    → linear head: 370 offsets
    → add the offsets to the last observed reading: 370 forecasts
```

The output head starts at zero, so the initial prediction is persistence. The network learns an adjustment for each client using the history of all 370 series. Both window lengths use the same recurrent weights at every step. A longer window increases computation while keeping the parameter count fixed.

### Chronological evaluation

The series is split into **70% training, 15% validation and 15% test** by target timestamp. Input windows end before their target, and per-client means and standard deviations are fitted on the training period. Evaluation uses observed history available before each prediction in a rolling one-step forecast.

Each training epoch processes one of eight interleaved sets of target timestamps. The starting offset rotates between epochs, and the windows in each set are shuffled. Eight epochs therefore cover all eligible training targets once. Validation uses the same 3,006 targets across runs. For each run, the checkpoint with the lowest validation MAE is saved. The architecture and window length are selected using the mean across seeds. The best seed in that configuration and both baselines are evaluated on all 21,039 test timestamps.

## Results

The table shows the 10-epoch comparison. Validation MAE is the mean of the three runs' best checkpoint scores, with the sample standard deviation across seeds. Training time is the mean per run on an Apple M4 Pro CPU using one thread; it covers the training batches.

| Architecture | Window | Validation MAE (kW) | Parameters | Training time (s) |
| --- | ---: | ---: | ---: | ---: |
| RNN | 12 | 38.17 ± 0.59 | 19,746 | 1.57 |
| RNN | 96 | 38.25 ± 0.50 | 19,746 | 7.51 |
| GRU | 12 | 37.38 ± 0.74 | 22,946 | 2.24 |
| GRU | 96 | 37.93 ± 0.56 | 22,946 | 12.84 |
| LSTM | 12 | **34.86 ± 0.48** | 24,546 | 2.46 |
| LSTM | 96 | 34.91 ± 0.86 | 24,546 | 15.45 |
| Persistence | 1 | **33.12** | 0 | 0 |

The 96-step window took **4.8–6.3×** as long to train and produced slightly higher mean validation MAE for all three architectures. For LSTM, the 0.05 kW gap between windows was small relative to the spread across seeds.

| Final test | MAE (kW) ↓ | RMSE (kW) ↓ |
| --- | ---: | ---: |
| Persistence | **36.17** | **423.36** |
| LSTM, 12 steps, seed 42, checkpoint at epoch 8 | 41.66 | 430.06 |
| Daily seasonal | 60.72 | 519.87 |

MAE is the average absolute error for a client at one timestamp. RMSE gives larger errors more influence. Both metrics aggregate all clients and test timestamps. In the 100-epoch comparison, the selected LSTM checkpoint came from epoch 16 and reached **44.16 kW** test MAE. These results describe one dataset and one chronological split.

[10-epoch experiment files](docs/experiments/10-epochs/) · [100-epoch experiment files](docs/experiments/100-epochs/)

### One forecast up close

The shaded region contains the 12 observed inputs for one client. At the target timestamp, the plot compares the actual load, the GRU forecast and persistence. In this example the GRU forecast lands closer to the observed value. The comparison above aggregates results over the full evaluation periods.

![A GRU forecast and persistence baseline compared with the actual load for one client](docs/experiments/10-epochs/forecast_gru_w12.png)

## Run locally

Use Python 3.12. The first run downloads the [UCI ElectricityLoadDiagrams20112014 dataset](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) and caches it in `data/`.

```sh
git clone https://github.com/Lendar3/electricity-load-forecasting.git
cd electricity-load-forecasting
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --compare --epochs 10 --device cpu
```

If Python reports a certificate error while downloading the dataset, use the system trust store to fetch the archive, then rerun the experiment.

```sh
mkdir -p data
curl --fail --location --retry 2 \
  https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip \
  --output data/electricity.zip.download
mv data/electricity.zip.download data/electricity.zip
```

Run `python main.py` for the interactive menu. To train one model and evaluate it on validation, use:

```sh
python main.py --model lstm --windows 12 --seeds 42 --epochs 10 --device cpu
```

A run writes its configuration, checkpoint, metrics and charts to `results/`. The experiment files bundled with this repository contain the saved configurations, metrics and selected figures. Running the commands above produces checkpoints locally.

## Project layout

| File | Role |
| --- | --- |
| [main.py](main.py) | CLI, experiment setup and checkpoint selection |
| [src/data.py](src/data.py) | Dataset download, chronological split, scaling and windows |
| [src/models.py](src/models.py) | Recurrent architectures and baselines |
| [src/train.py](src/train.py) | Training, validation and checkpointing |
| [src/evaluate.py](src/evaluate.py) | Forecast evaluation and error metrics |
| [src/plots.py](src/plots.py) | Comparison charts and individual forecasts |

Developed for the UGP course at the Polish-Japanese Academy of Information Technology.
