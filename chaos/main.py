"""Core simulation utilities for the chaosx package.

This module intentionally avoids work at import-time so it can be reused from
code, tests, and a command line entrypoint.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import random
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

DEFAULT_INDIVIDUALS = [
    "Person A", "Person B", "Person C", "Person D", "Person E", "Person F", "Person G", "Person H",
    "Person I", "Person J", "Person K", "Person L", "Person M", "Person N", "Person O", "Person P",
    "Person Q", "Person R", "Person S", "Person T", "Person U", "Person V", "Person W", "Person X",
    "Person Y", "Person Z", "Person AA", "Person AB", "Person AC", "Person AD", "Person AE", "Person AF",
    "Person AG", "Person AH", "Person AI", "Person AJ", "Person AK", "Person AL", "Person AM", "Person AN",
    "Person AO", "Person AP", "Person AQ", "Person AR", "Person AS", "Person AT", "Person AU", "Person AV",
    "Person AW", "Person AX",
]

DEFAULT_BEHAVIORS = [
    "Post", "Like", "Share", "Comment", "Follow", "Unfollow", "Block", "Unblock",
    "Message", "Reply", "Retweet", "Favorite", "Mention", "Tag", "Upload", "Download",
    "Stream", "Subscribe", "Unsubscribe", "Join", "Leave", "Check-in", "Rate", "Review",
    "Bookmark", "Report", "Mute", "Unmute", "Pin", "Unpin", "React", "Invite", "Accept",
    "Decline", "Edit", "Delete", "Create", "Update", "View", "Search", "Browse", "Purchase",
    "Sell", "Donate", "Volunteer", "Attend", "RSVP", "Cancel", "Save", "Share Story", "Vote",
]


@dataclass(frozen=True)
class SimulationConfig:
    time_steps: int = 180
    pca_components: int = 10
    hidden_size: int = 50
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 0.01
    epochs: int = 60
    seed: int = 7


class ChaoticSystemModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_sociological_tensor(time_steps: int, individuals: int, behaviors: int, device: torch.device) -> torch.Tensor:
    return torch.randn(time_steps, individuals, behaviors, device=device)


def reduce_with_pca(data: torch.Tensor, n_components: int) -> torch.Tensor:
    time_steps, individuals, num_behaviors = data.shape
    flattened = data.view(-1, num_behaviors).float()
    mean = flattened.mean(dim=0, keepdim=True)
    std = flattened.std(dim=0, keepdim=True).clamp_min(1e-6)
    standardized = (flattened - mean) / std

    # PCA via SVD (keep top principal components).
    _, _, v_t = torch.linalg.svd(standardized, full_matrices=False)
    projection = v_t[:n_components].T
    reduced = standardized @ projection
    return reduced.view(time_steps, individuals, -1)


def train_model(model: ChaoticSystemModel, features: torch.Tensor, targets: torch.Tensor, epochs: int, learning_rate: float) -> float:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    last_loss = 0.0
    for _ in range(epochs):
        model.train()
        outputs = model(features)
        loss = criterion(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())

    return last_loss


def find_pivotal_states(
    model: ChaoticSystemModel,
    features: torch.Tensor,
    behavior_index: int,
    min_ratio: float = 0.25,
    threshold: float = 0.05,
    max_perturbations: int = 300,
) -> tuple[int, list[tuple[int, int]]]:
    model.eval()
    perturbation_count = 0
    time_steps, individual_count, components = features.shape

    with torch.no_grad():
        baseline = model(features)

    while perturbation_count < max_perturbations:
        perturbation_count += 1
        perturbed = features.clone()
        t_idx = random.randint(0, time_steps - 1)
        i_idx = random.randint(0, individual_count - 1)
        c_idx = random.randint(0, components - 1)
        perturbed[t_idx, i_idx, c_idx] += random.uniform(0.1, 1.0)

        with torch.no_grad():
            perturbed_output = model(perturbed)

        difference_vote = torch.abs(perturbed_output - baseline)[:, :, behavior_index]
        pivotal = (difference_vote > threshold).nonzero(as_tuple=False)

        if pivotal.numel() == 0:
            continue

        unique_individuals = set(pivotal[:, 1].tolist())
        if len(unique_individuals) >= int(individual_count * min_ratio):
            return perturbation_count, [(int(t), int(i)) for t, i in pivotal.tolist()]

    return perturbation_count, []


def run_simulation(config: SimulationConfig, individuals: Iterable[str] = DEFAULT_INDIVIDUALS, behaviors: Iterable[str] = DEFAULT_BEHAVIORS) -> dict:
    individuals = list(individuals)
    behaviors = list(behaviors)
    if "Vote" not in behaviors:
        raise ValueError("behaviors must include 'Vote'")

    set_seed(config.seed)
    device = get_device()
    data = build_sociological_tensor(config.time_steps, len(individuals), len(behaviors), device)

    reduced = reduce_with_pca(data, config.pca_components).to(device)

    model = ChaoticSystemModel(
        input_size=reduced.shape[2],
        hidden_size=config.hidden_size,
        output_size=len(behaviors),
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)

    targets = torch.randn(config.time_steps, len(individuals), len(behaviors), device=device)
    final_loss = train_model(model, reduced, targets, epochs=config.epochs, learning_rate=config.learning_rate)

    perturbation_count, pivotal = find_pivotal_states(model, reduced, behaviors.index("Vote"))
    return {
        "device": str(device),
        "final_loss": final_loss,
        "perturbation_count": perturbation_count,
        "pivotal_states": pivotal,
        "num_pivotal_states": len(pivotal),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the chaosx simulation")
    parser.add_argument("--time-steps", type=int, default=SimulationConfig.time_steps)
    parser.add_argument("--epochs", type=int, default=SimulationConfig.epochs)
    parser.add_argument("--seed", type=int, default=SimulationConfig.seed)
    args = parser.parse_args()

    config = SimulationConfig(time_steps=args.time_steps, epochs=args.epochs, seed=args.seed)
    result = run_simulation(config)

    print(f"Device: {result['device']}")
    print(f"Final training loss: {result['final_loss']:.4f}")
    print(f"Perturbations tried: {result['perturbation_count']}")
    print(f"Pivotal states found: {result['num_pivotal_states']}")


if __name__ == "__main__":
    main()
