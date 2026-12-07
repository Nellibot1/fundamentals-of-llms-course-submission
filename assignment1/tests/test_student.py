"""Four understandable tests for the model, both experiments, and targets."""

from contextlib import nullcontext

import torch

from model import Config, GPT
from train import make_targets, train_step


def test_model_learns_one_fixed_batch():
    """Training repeatedly on one batch should clearly lower the loss."""

    torch.manual_seed(0)
    model = GPT(
        Config(vocab_size=32, context=8, layers=1, heads=2, width=16)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)

    windows = torch.tensor(
        [
            [1, 2, 3, 4, 5, 6, 7, 8, 9],
            [9, 8, 7, 6, 5, 4, 3, 2, 1],
        ]
    )
    inputs, targets = make_targets(windows)

    with torch.no_grad():
        _, loss_before_training = model(inputs, targets)

    for _ in range(100):
        train_step(model, optimizer, inputs, targets, nullcontext())

    with torch.no_grad():
        _, loss_after_training = model(inputs, targets)

    assert loss_after_training.item() < loss_before_training.item() * 0.1


def test_gelu_changes_the_output_without_adding_parameters():
    """GELU and SiLU should use the same weights but produce different logits."""

    settings = dict(vocab_size=32, context=8, layers=1, heads=2, width=16)

    torch.manual_seed(0)
    silu_model = GPT(Config(**settings, activation="silu"))
    gelu_model = GPT(Config(**settings, activation="gelu"))
    gelu_model.load_state_dict(silu_model.state_dict())

    token_ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        silu_logits, _ = silu_model(token_ids)
        gelu_logits, _ = gelu_model(token_ids)

    silu_parameters = sum(parameter.numel() for parameter in silu_model.parameters())
    gelu_parameters = sum(parameter.numel() for parameter in gelu_model.parameters())

    assert silu_parameters == gelu_parameters
    assert not torch.equal(silu_logits, gelu_logits)


def test_nope_changes_later_positions_without_adding_parameters():
    """RoPE and NoPE should agree at position zero and differ later."""

    settings = dict(vocab_size=32, context=8, layers=1, heads=2, width=16)

    torch.manual_seed(0)
    rope_model = GPT(Config(**settings, position_encoding="rope"))
    nope_model = GPT(Config(**settings, position_encoding="nope"))
    nope_model.load_state_dict(rope_model.state_dict())

    with torch.no_grad():
        rope_first, _ = rope_model(torch.tensor([[1]]))
        nope_first, _ = nope_model(torch.tensor([[1]]))
        rope_later, _ = rope_model(torch.tensor([[1, 2, 3]]))
        nope_later, _ = nope_model(torch.tensor([[1, 2, 3]]))

    rope_parameters = sum(parameter.numel() for parameter in rope_model.parameters())
    nope_parameters = sum(parameter.numel() for parameter in nope_model.parameters())

    assert rope_parameters == nope_parameters
    assert torch.equal(rope_first, nope_first)
    assert not torch.equal(rope_later, nope_later)


def test_targets_are_the_next_tokens():
    """Every target should be the token immediately after its input token."""

    windows = torch.tensor(
        [
            [4, 7, 2, 9, 3],
            [8, 1, 6, 5, 0],
        ]
    )
    inputs, targets = make_targets(windows)

    expected_inputs = torch.tensor([[4, 7, 2, 9], [8, 1, 6, 5]])
    expected_targets = torch.tensor([[7, 2, 9, 3], [1, 6, 5, 0]])

    inputs_are_correct = torch.equal(inputs, expected_inputs)
    targets_are_correct = torch.equal(targets, expected_targets)

    assert inputs_are_correct, "The input sequence should omit only the final token"
    assert targets_are_correct, "Every target should be the token after its input"
