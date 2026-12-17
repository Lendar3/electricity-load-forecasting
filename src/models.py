import torch
from torch import nn

CELLS = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
BASELINES = {"persistence": 1, "seasonal_daily": 96}


class RecurrentForecaster(nn.Module):
    def __init__(self, kind, clients, hidden=32, features=16):
        super().__init__()
        self.projection = nn.Linear(clients, features)  # 370 → 16
        self.recurrent = CELLS[kind](features, hidden, batch_first=True)  # 16 → 32
        self.output = nn.Linear(hidden, clients)  # 32 → 370
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, history):
        states, _ = self.recurrent(self.projection(history))
        correction = self.output(states[:, -1])
        return history[:, -1] + correction


def load_forecaster(checkpoint, clients, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = RecurrentForecaster(saved["model"], clients, saved["hidden"]).to(device)
    model.load_state_dict(saved["state"])
    return model.eval()
