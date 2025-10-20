import numpy as np

def weighted_sq_distance(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    diff = (a - x)
    return float(np.sum(y * diff * diff))

def weighted_sq_distances_to_all(a: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    diff = (X - a[None, :])
    return np.sum(y[None, :] * diff * diff, axis=1)