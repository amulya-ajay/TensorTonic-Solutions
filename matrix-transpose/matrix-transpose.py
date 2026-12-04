import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    arr = np.array(A)
    n, m = arr.shape
    result = np.empty((m, n), dtype=arr.dtype)

    for i in range(n):
        for j in range(m):
            result[j, i] = arr[i, j]
            
    return result
