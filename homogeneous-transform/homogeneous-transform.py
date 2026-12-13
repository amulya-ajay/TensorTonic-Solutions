import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    t_arr = np.asarray(T, dtype=float)
    pts = np.asarray(points, dtype = float)

    is_single = pts.ndim == 1

    pts_2d = np.atleast_2d(pts)

    ones = np.ones((pts_2d.shape[0], 1), dtype=float)
    pts_h = np.hstack([pts_2d, ones])

    transformed = (pts_h @ t_arr.T)[:, :3]

    return transformed[0] if is_single else transformed