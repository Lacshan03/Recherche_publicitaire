from __future__ import annotations
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional
from collections import Counter

# ---------------------- utils ----------------------
def _parse_vector_field(val) -> np.ndarray:
    """
    Accepte :
      - "v1;v2;...;vk" (str)
      - [v1, v2, ...] (list/ndarray)
      - scalaire
    -> np.ndarray[float]
    """
    if isinstance(val, str):
        s = val.strip()
        if ";" in s:
            parts = [p.strip() for p in s.split(";") if p.strip() != ""]
            return np.array([float(p) for p in parts], dtype=float)
        try:
            return np.array([float(s)], dtype=float)
        except Exception:
            return np.array([], dtype=float)
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.array(val, dtype=float)
    try:
        return np.array([float(val)], dtype=float)
    except Exception:
        return np.array([], dtype=float)

def _pick_cols(prefixes: List[str], cols: List[str]) -> List[str]:
    res: List[str] = []
    for p in prefixes:
        res.extend([c for c in cols if c.lower().startswith(p)])
    # tri "A0,A1,... / a_0,a_1,..."
    import re
    def _key(c: str):
        m = re.search(r'(\d+)$', c.replace('_', ''))
        return (c.lower().split('_')[0], int(m.group(1)) if m else 10**9, c)
    # unique + tri
    seen = []
    for c in res:
        if c not in seen:
            seen.append(c)
    return sorted(seen, key=_key)

def _first_not_empty_length(vecs: List[np.ndarray]) -> Optional[int]:
    for v in vecs:
        if v.size > 0:
            return int(v.size)
    return None

def _mode_length(vecs: List[np.ndarray]) -> Optional[int]:
    lengths = [v.size for v in vecs if v.size > 0]
    if not lengths:
        return None
    (val, _cnt) = Counter(lengths).most_common(1)[0]
    return int(val)

def _pad_or_truncate(v: np.ndarray, d: int, pad_value: float = 0.0) -> np.ndarray:
    if v.size == d:
        return v.astype(float, copy=False)
    if v.size > d:
        return v[:d].astype(float, copy=False)
    # pad
    pad = np.full(d - v.size, pad_value, dtype=float)
    return np.concatenate([v.astype(float, copy=False), pad], axis=0)

# ---------------------- loaders ----------------------
def load_nodes_csv(path: str):
    """
    1ère colonne = id, autres colonnes numériques = features.
    """
    df = pd.read_csv(path)
    node_col = df.columns[0]
    node_ids = df[node_col].astype(str).to_numpy()
    feat_cols = [c for c in df.columns if c != node_col]
    X = df[feat_cols].astype(float).to_numpy()
    return node_ids, X, feat_cols, df

def load_queries_csv(path: str):
    """
    Supporte 3 formats :
    - Large : A0..A{d-1} (+ Y0..Y{d-1} optionnel)
    - Préfixes : a_0.. / y_0..
    - Compact : colonnes 'A' / 'Y' (chaînes "v1;...;vk")
    'D' (ou 'radius') = seuil sur d_Y (non raciné).
    Retour : List[(query_id, A:np.ndarray, Y:np.ndarray, D:float)]
    """
    df = pd.read_csv(path)
    cols = list(df.columns)

    # id de requête
    qid_col = next((c for c in cols if c.lower() in ("query_id","qid","id")), cols[0])

    # Colonnes rayon
    D_col = "D" if "D" in cols else next((c for c in cols if c.lower() == "radius"), None)

    # Détection format compact
    A_compact = None
    for cand in ("A","a","a_vec","a-vector","a_vector","avec"):
        if cand in cols:
            A_compact = cand
            break
    Y_compact = None
    for cand in ("Y","y","y_vec","y-vector","y_vector","yvec"):
        if cand in cols:
            Y_compact = cand
            break

    # Détection format large
    A_wide = _pick_cols(["A","A_","a","a_","x","x_"], cols)
    Y_wide = _pick_cols(["Y","Y_","y","y_","w","w_"], cols)
    A_wide = [c for c in A_wide if c != qid_col]
    Y_wide = [c for c in Y_wide if c != qid_col]

    # Heuristique : si on a une seule colonne 'A' avec des ';' => compact
    use_compact = False
    if A_compact is not None:
        if df[A_compact].dtype == object and df[A_compact].astype(str).str.contains(";").any():
            use_compact = True

    # Si pas compact explicite mais "wide" contient des strings avec ';' => compact aussi
    if not use_compact and A_wide:
        # S'il n'y a qu'UNE seule "A_wide" et que son contenu a des ';', c'est du compact déguisé
        if len(A_wide) == 1 and df[A_wide[0]].dtype == object and df[A_wide[0]].astype(str).str.contains(";").any():
            A_compact = A_wide[0]
            use_compact = True

    out: List[Tuple[str, np.ndarray, np.ndarray, float]] = []

    if use_compact:
        # ----------- FORMAT COMPACT -----------
        A_vecs: List[np.ndarray] = [_parse_vector_field(v) for v in df[A_compact].tolist()]
        # Déterminer dimension cible (mode des longueurs >0, sinon 1)
        d = _mode_length(A_vecs) or _first_not_empty_length(A_vecs) or 1

        if Y_compact and Y_compact in df.columns:
            Y_vecs: List[np.ndarray] = [_parse_vector_field(v) for v in df[Y_compact].tolist()]
        else:
            Y_vecs = [np.array([], dtype=float) for _ in range(len(df))]

        for i, r in df.iterrows():
            qid = str(r[qid_col])
            A = _pad_or_truncate(A_vecs[i], d, pad_value=0.0)
            Y_raw = Y_vecs[i]
            if Y_raw.size == 0:
                Y = np.ones(d, dtype=float)
            elif Y_raw.size == 1:
                Y = np.full(d, float(Y_raw[0]), dtype=float)
            else:
                Y = _pad_or_truncate(Y_raw, d, pad_value=1.0)

            D = float(r[D_col]) if (D_col and pd.notna(r[D_col])) else float("inf")
            out.append((qid, A, Y, D))

        return out

    # ----------- FORMAT LARGE (colonnes A0.., a_0.. etc.) -----------
    # Vérifier que les colonnes A_wide sont numériques; sinon lever en compact
    if A_wide:
        # Si une des colonnes A_wide contient des ';', bascule compact
        for c in A_wide:
            if df[c].dtype == object and df[c].astype(str).str.contains(";").any():
                # re-bascule en compact via cette colonne
                A_compact = c
                A_vecs = [_parse_vector_field(v) for v in df[A_compact].tolist()]
                d = _mode_length(A_vecs) or _first_not_empty_length(A_vecs) or 1
                if Y_compact and Y_compact in df.columns:
                    Y_vecs = [_parse_vector_field(v) for v in df[Y_compact].tolist()]
                else:
                    Y_vecs = [np.array([], dtype=float) for _ in range(len(df))]
                for i, r in df.iterrows():
                    qid = str(r[qid_col])
                    A = _pad_or_truncate(A_vecs[i], d, pad_value=0.0)
                    Y_raw = Y_vecs[i]
                    if Y_raw.size == 0:
                        Y = np.ones(d, dtype=float)
                    elif Y_raw.size == 1:
                        Y = np.full(d, float(Y_raw[0]), dtype=float)
                    else:
                        Y = _pad_or_truncate(Y_raw, d, pad_value=1.0)
                    D = float(r[D_col]) if (D_col and pd.notna(r[D_col])) else float("inf")
                    out.append((qid, A, Y, D))
                return out

        # Colonnes numériques classiques
        A_mat = df[A_wide].astype(float).to_numpy()
        d = A_mat.shape[1]
        if Y_wide:
            Y_mat = df[Y_wide].astype(float).to_numpy()
            if Y_mat.shape[1] != d:
                # harmoniser : si 1 col => broadcast, sinon tronquer/padder
                if Y_mat.shape[1] == 1:
                    Y_mat = np.repeat(Y_mat, d, axis=1)
                elif Y_mat.shape[1] > d:
                    Y_mat = Y_mat[:, :d]
                else:
                    pad = np.ones((Y_mat.shape[0], d - Y_mat.shape[1]), dtype=float)
                    Y_mat = np.concatenate([Y_mat, pad], axis=1)
        else:
            Y_mat = np.ones_like(A_mat, dtype=float)

        for i, r in df.iterrows():
            qid = str(r[qid_col])
            A = A_mat[i].astype(float, copy=False)
            Y = Y_mat[i].astype(float, copy=False)
            D = float(r[D_col]) if (D_col and pd.notna(r[D_col])) else float("inf")
            out.append((qid, A, Y, D))
        return out

    # ----------- FALLBACK : toutes numériques (sauf D/radius) sont A -----------
    num_df = df.select_dtypes(include="number").copy()
    if D_col in num_df:
        num_df = num_df.drop(columns=[D_col])
    A_mat = num_df.to_numpy(dtype=float)
    d = A_mat.shape[1] if A_mat.ndim == 2 else 1
    for i, r in df.iterrows():
        qid = str(r[qid_col])
        A = A_mat[i] if d > 1 else np.array([float(A_mat[i])], dtype=float)
        Y = np.ones_like(A, dtype=float)
        D = float(r[D_col]) if (D_col and pd.notna(r[D_col])) else float("inf")
        out.append((qid, A, Y, D))
    return out

def load_references_csv(path: str) -> Dict[str, Dict[str, list]]:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        return {}
    qid_col = next((c for c in df.columns if c.lower() in ("query_id","qid","id")), df.columns[0])
    nodes_col = next((c for c in df.columns if c.lower().startswith("nodes")), df.columns[-1])
    refs = {}
    for _, r in df.iterrows():
        qid = str(r[qid_col])
        s = str(r[nodes_col]) if pd.notna(r[nodes_col]) else ""
        nodes = [x.strip() for x in s.split(";") if x and x.strip()]
        refs[qid] = {"nodes": nodes}
    return refs
