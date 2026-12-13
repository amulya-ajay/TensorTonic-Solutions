import numpy as np

def triplet_loss(anchor: list, positive: list, negative: list, margin: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    a = np.atleast_2d(np.asarray(anchor, dtype=float))
    p = np.atleast_2d(np.asarray(positive, dtype=float))
    n = np.atleast_2d(np.asarray(negative, dtype=float))

    pos = np.sum((a - p)**2, axis=1)
    neg = np.sum((a - n)**2, axis=1)

    loss = np.maximum(0.0, pos - neg + margin)
    return float(np.mean(loss))