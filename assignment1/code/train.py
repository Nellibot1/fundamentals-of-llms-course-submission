"""Implement target construction and one optimizer update, then run the trainer."""
import torch

from helpers.infrastructure import parse_args, run_training


def make_targets(windows):
    """TODO 4: split integer windows [B, T+1] into inputs and next-token targets.

    Return two integer tensors [B, T] on the same device, preserving the
    original token order. See assignment.md for the next-token objective.
    """

    # Split the windows into inputs and targets, all but the last token are inputs, and all but the first token are targets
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
    # Set training mode
    model.train()

    # Clear gradients from previous step 
    optimizer.zero_grad(set_to_none=True)

    #Forward pass inside precision context, run the model the inputs and get loss
    with precision_context:
        _, loss = model(x, y)

    # if loss is nan or infinity raise error 
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Loss is not finite")

    #Backpropagation, work out 
    loss.backward()

    # Clip gradient norm and reject nonfinite gradients
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
        error_if_nonfinite=True
    )

    # Update model parameters, using adamW changes weights using gradients 
    optimizer.step()

    # Return Python floats
    return float(loss.item()), float(grad_norm.item())



if __name__ == "__main__":
    run_training(parse_args(), make_targets, train_step)
