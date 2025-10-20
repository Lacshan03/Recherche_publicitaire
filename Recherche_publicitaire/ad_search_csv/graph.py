from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors
from typing import List, Tuple

def build_knn_edges(X: np.ndarray, k_edges: int = 15, weights: np.ndarray | None = None):
    if weights is not None:
        s = np.sqrt(weights + 1e-12)
        X = X * s[None, :]
    nn = NearestNeighbors(n_neighbors=min(k_edges+1, X.shape[0]), algorithm="auto")
    nn.fit(X)
    dists, idxs = nn.kneighbors(X, return_distance=True)
    edges = []
    for i in range(X.shape[0]):
        for j in idxs[i,1:]:
            edges.append((i, int(j)))
    return edges

def neighbors_from_edges(n: int, edges: List[Tuple[int,int]]):
    adj = [[] for _ in range(n)]
    for u,v in edges:
        if v not in adj[u]: adj[u].append(v)
        if u not in adj[v]: adj[v].append(u)
    return adj