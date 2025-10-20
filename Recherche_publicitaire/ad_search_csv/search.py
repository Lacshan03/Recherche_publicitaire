from __future__ import annotations
import numpy as np
from typing import List
from .distance import weighted_sq_distances_to_all

def search_radius_naive(A, X, Y, radius_D: float):
    """
    d2 = sum_i Y_i (A_i - X_i)^2  (distance pondérée au carré)
    On considère D comme seuil sur d_Y (déjà "au carré").
    -> Conserver si d2 <= D
    """
    d2 = weighted_sq_distances_to_all(A, X, Y)
    if np.isfinite(radius_D):
        idxs = np.where(d2 <= radius_D)[0]
    else:
        idxs = np.arange(X.shape[0])
    return idxs, d2

def search_radius_kdtree(A, X, Y, radius_D: float):
    """
    KDTree dans l'espace X' = X * sqrt(Y), A' = A * sqrt(Y).
    La distance euclidienne dans X' est sqrt(d_Y).
    Donc le rayon euclidien à requêter = sqrt(D).
    """
    from scipy.spatial import cKDTree
    s = np.sqrt(Y + 1e-12)
    Xs = X * s[None, :]
    As = A * s
    tree = cKDTree(Xs)
    if np.isfinite(radius_D):
        r = float(np.sqrt(max(radius_D, 0.0)))
        idxs = tree.query_ball_point(As, r=r)
        idxs = np.array(sorted(set(idxs)), dtype=int)
    else:
        idxs = np.arange(X.shape[0])
    d2 = weighted_sq_distances_to_all(A, X, Y)
    return idxs, d2

def search_graph_limited(A, X, Y, radius_D: float, adj: List[List[int]], start_idx: int, max_hops: int):
    """
    BFS sur le graphe (k-NN euclidien) pour limiter les candidats,
    puis filtre exact via d2 <= D.
    """
    seen = {start_idx}
    frontier = [start_idx]
    for _ in range(max_hops):
        nxt = []
        for u in frontier:
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); nxt.append(v)
        frontier = nxt
        if not frontier: break
    cand = np.array(sorted(seen), dtype=int)
    d2_all = weighted_sq_distances_to_all(A, X, Y)
    if np.isfinite(radius_D):
        mask = d2_all[cand] <= radius_D
        cand = cand[mask]
    return cand, d2_all
