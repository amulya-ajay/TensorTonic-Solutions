import math

def selu(x: list) -> list:
    """
    Returns SELU values. Rounding to four decimal places is optional.
    """
    # Write code here
    lamda = 1.0507
    alpha = 1.6733
    ans = []

    for i in range(len(x)):
        term = x[i]
        if term > 0:
            ans.append(lamda * term)
        else:
            ans.append(lamda * alpha * (math.exp(term) - 1))

    return ans