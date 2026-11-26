import torch
from torch import nn


class CaroPolicyNet(nn.Module):
    """Shared-trunk network producing move logits and a bounded state value."""

    def __init__(self, board_size=9, hidden_size=256):
        super().__init__()
        cell_count = board_size * board_size
        self.board_size = board_size
        self.network = nn.Sequential(
            nn.Linear(cell_count, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, cell_count),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Tanh(),
        )

    def forward(self, board_tensor):
        features = self.network[:4](board_tensor)
        return self.network[4](features), self.value_head(features).squeeze(-1)
