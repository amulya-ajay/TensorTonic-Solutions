import torch

def train_tiny_micrograd_mlp(inputs: torch.Tensor, targets: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], learning_rate: float, steps: int) -> tuple:
    """
    Returns final predictions, final loss, trained weights, trained biases, and pre-update loss history.
    """
    w_list = [w.clone() for w in weights]
    b_list = [b.clone() for b in biases]

    dtype = inputs.dtype
    device = inputs.device
    batch_size = inputs.shape[0]

    def foward(x: torch.Tensor):
        activation = [x]
        h = x
        for w, b in zip(w_list, b_list):
            h = torch.tanh(h @ w.transpose(0, 1) + b)
            activation.append(h)

        preds = h.squeeze(-1)
        if batch_size == 0:
            loss = torch.zeros((), dtype=dtype, device=device)
        else:
            diff = preds - targets
            loss = torch.sum(diff * diff)
        return preds, loss, activation

    loss_history = []
    targets_col = targets.unsqueeze(-1)

    for _ in range(steps):
        preds, loss, activation = foward(inputs)
        loss_history.append(loss)

        if batch_size == 0:
            continue

        grad_h = 2.0 * (activation[-1] - targets_col)
        
        grad_w_list = [None] * len(w_list)
        grad_b_list = [None] * len(b_list)

        for idx in range(len(w_list) - 1, -1, -1):
            h_curr = activation[idx + 1] 
            h_prev = activation[idx]

            grad_z = grad_h * (1.0 - h_curr * h_curr)

            grad_w_list[idx] = grad_z.transpose(0,1) @ h_prev

            grad_b_list[idx] = torch.sum(grad_z, dim=0)

            if idx > 0:
                grad_h = grad_z @ w_list[idx]

        for idx in range(len(w_list)):
            w_list[idx] = w_list[idx] - learning_rate * grad_w_list[idx]
            b_list[idx] = b_list[idx] - learning_rate * grad_b_list[idx]

    final_pred, final_loss, _ = foward(inputs)
    return final_pred, final_loss, w_list, b_list, loss_history
            
        
                
            
            
        
        
