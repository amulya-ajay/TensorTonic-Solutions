import math

def cosine_embedding_loss(x1: list, x2: list, label: int, margin: float) -> float:
    """
    Returns the cosine embedding loss as a float.
    """
    # Write code here
    dot = sum(a*b for a, b in zip(x1, x2))
    norm1 = math.sqrt(sum(a*a for a in x1))
    norm2 = math.sqrt(sum(b*b for b in x2))

    cos = dot / (norm1 * norm2)

    if label == 1:
        return float(1.0 - cos)
    else:
        return float(max(0, cos - margin))