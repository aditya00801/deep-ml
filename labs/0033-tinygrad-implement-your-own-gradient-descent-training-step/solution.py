# --- cell 1 ---
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters

def train_step(model, x_batch, y_batch, lr):
    """Perform one step of manual gradient descent and return the loss as a float."""
    params = get_parameters(model)

    # 1. Enable and zero gradients
    for p in params:
        p.requires_grad = True
        p.grad = None

    # 2. Forward pass
    logits = model(x_batch)

    # 3. Loss
    loss = logits.sparse_categorical_crossentropy(y_batch)

    # 4. Backward pass
    loss.backward()
    loss_value = loss.item()

    # 5. Update parameters
    for p in params:
        p.assign(p.detach() - lr * p.grad.detach())

    # 6. Realize the updates
    Tensor.realize(*params)
    return loss_value