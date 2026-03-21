import torch
import torch.nn as nn

from .main import ChaoticSystemModel, SimulationConfig, find_pivotal_states, run_simulation


def test_forward_pass_shape():
    model = ChaoticSystemModel(input_size=3, hidden_size=20, output_size=1)
    data = torch.randn(10, 5, 3)
    output = model(data)
    assert output.shape == (10, 5, 1)


def test_training_step_changes_loss():
    model = ChaoticSystemModel(input_size=3, hidden_size=20, output_size=1)
    data = torch.randn(10, 5, 3)
    targets = torch.randn(10, 5, 1)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    initial_loss = criterion(model(data), targets).item()

    for _ in range(5):
        outputs = model(data)
        loss = criterion(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = criterion(model(data), targets).item()
    assert final_loss < initial_loss


def test_find_pivotal_states_returns_bounded_result():
    model = ChaoticSystemModel(input_size=3, hidden_size=8, output_size=2)
    features = torch.randn(8, 4, 3)
    perturbations, states = find_pivotal_states(model, features, behavior_index=1, max_perturbations=5)
    assert 1 <= perturbations <= 5
    assert isinstance(states, list)


def test_run_simulation_small_config():
    config = SimulationConfig(time_steps=12, pca_components=3, epochs=3, hidden_size=8)
    result = run_simulation(config, individuals=["A", "B", "C", "D"], behaviors=["Post", "Vote", "Share"])

    assert result["perturbation_count"] >= 1
    assert "final_loss" in result
    assert "num_pivotal_states" in result
