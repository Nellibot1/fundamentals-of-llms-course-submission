"""Three understandable tests for the model, the NoPE experiment, and targets."""

from contextlib import nullcontext

import torch

from model import Config, GPT
from train import make_targets, train_step


def test_model_learns_one_fixed_batch():
    """Training repeatedly on one batch should clearly lower the loss."""
    #build small model and optimizer, and a fixed batch of inputs and targets
    torch.manual_seed(0)
    model = GPT(
        Config(vocab_size=32, context=8, layers=1, heads=2, width=16)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)

    #two sequences of 9 tokens, so the inputs are 8 tokens and the targets are the next token
    windows = torch.tensor(
        [
            [1, 2, 3, 4, 5, 6, 7, 8, 9],
            [9, 8, 7, 6, 5, 4, 3, 2, 1],
        ]
    )
    inputs, targets = make_targets(windows)
    #input -> question, target -> answer, so the model learns to predict the next token in the sequence

    # Check that the loss decreases after 100 training steps on the same batch
    with torch.no_grad():
        _, loss_before_training = model(inputs, targets)

    # Run 100 training steps on the same batch
    for _ in range(100):
        train_step(model, optimizer, inputs, targets, nullcontext())

    # Check the loss after training
    with torch.no_grad():
        _, loss_after_training = model(inputs, targets)

    #check whether loss after training dropped to less than 10% of where it started -> learning
    assert loss_after_training.item() < loss_before_training.item() * 0.1


def test_nope_changes_later_positions_without_adding_parameters():
    """RoPE and NoPE should agree at position zero and differ later."""

    settings = dict(vocab_size=32, context=8, layers=1, heads=2, width=16)
    # 2 models with identical weight 
    torch.manual_seed(0)
    rope_model = GPT(Config(**settings, position_encoding="rope"))
    nope_model = GPT(Config(**settings, position_encoding="nope"))
    nope_model.load_state_dict(rope_model.state_dict()) #copies rope weights to nope model, so they are identical at the start

    # run both models on the same inputs and check that they agree at position zero and differ later, one short one longer
    with torch.no_grad():
        rope_first, _ = rope_model(torch.tensor([[1]]))
        nope_first, _ = nope_model(torch.tensor([[1]]))
        rope_later, _ = rope_model(torch.tensor([[1, 2, 3]]))
        nope_later, _ = nope_model(torch.tensor([[1, 2, 3]]))

    #count parameters in both models, they should be the same since NoPE is just RoPE with a different position encoding, so it doesn't add any parameters
    rope_parameters = sum(parameter.numel() for parameter in rope_model.parameters())
    nope_parameters = sum(parameter.numel() for parameter in nope_model.parameters())

    assert rope_parameters == nope_parameters # should be same
    assert torch.equal(rope_first, nope_first) # they should be the same at position zero
    assert not torch.equal(rope_later, nope_later) # they should differ at later positions,NoPE doesn't use RoPE, so it doesn't have the same position encoding


def test_targets_are_the_next_tokens():
    """Every target should be the token immediately after its input token."""

    # create a batch of two sequences of 5 tokens, so the inputs are 4 tokens and the targets are the next token
    windows = torch.tensor(
        [
            [4, 7, 2, 9, 3],
            [8, 1, 6, 5, 0],
        ]
    )
    inputs, targets = make_targets(windows)

    # Check that the inputs and targets are as expected
    expected_inputs = torch.tensor([[4, 7, 2, 9], [8, 1, 6, 5]])
    expected_targets = torch.tensor([[7, 2, 9, 3], [1, 6, 5, 0]])

    inputs_are_correct = torch.equal(inputs, expected_inputs)
    targets_are_correct = torch.equal(targets, expected_targets)

    assert inputs_are_correct, "The input sequence should omit only the final token"
    assert targets_are_correct, "Every target should be the token after its input"
