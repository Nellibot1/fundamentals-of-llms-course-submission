"""Implement target construction and one optimizer update, then run the trainer."""

import torch

from helpers.infrastructure import parse_args, run_training


def make_targets(windows):
    """TODO 4: split integer windows [B, T+1] into inputs and next-token targets.

    Return two integer tensors [B, T] on the same device, preserving the
    original token order. See assignment.md for the next-token objective.
    """
    return windows[:, :-1], windows[:, 1:]



def train_step(model, optimizer, x, y, precision_context):
    """TODO 5: perform one optimizer update; return (loss, grad_norm) as floats.

    Enter training mode and clear old gradients. Within precision_context,
    run the model and obtain its loss. Reject a nonfinite loss. Backpropagate,
    clip the total gradient norm to 1.0 (reject nonfinite gradients), then
    update the parameters. grad_norm is the value returned by clip_grad_norm_:
    the total norm before clipping. The supplied caller sets the learning rate.
    precision_context is a context manager, including on CPU.
    """
    # 1. Set training mode
    model.train()

    # 2. Clear gradients from previous step
    optimizer.zero_grad(set_to_none=True)

    # 3. Forward pass inside precision context
    with precision_context:
        _, loss = model(x, y)

    # 4. Check for nonfinite loss
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Loss is not finite")

    # 5. Backpropagation
    loss.backward()

    # 6. Clip gradient norm and reject nonfinite gradients
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
        error_if_nonfinite=True
    )

    # 7. Update model parameters
    optimizer.step()

    # 8. Return Python floats
    return float(loss.item()), float(grad_norm.item())



if __name__ == "__main__":
    run_training(parse_args(), make_targets, train_step)
