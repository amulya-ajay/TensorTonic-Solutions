import math

def label_smoothing_loss(predictions: list, target: int, epsilon: float) -> float:
    """
    Returns cross-entropy loss for the smoothed target distribution.
    """
    # Write code here
    k = len(predictions)
    base_prob = epsilon / k

    loss = 0.0
    for i, p in enumerate(predictions):
        q = (1.0 - epsilon) +base_prob if i == target else base_prob
        loss -= q * math.log(p)

    return float(loss)