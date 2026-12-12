import math

def elu(x: list, alpha: float = 1.0) -> list:
    """
    Returns ELU applied elementwise to the input values.
    """
    # Write code here
    return [float(val) if val > 0 else float((math.exp(val) - 1) * alpha) for val in x]