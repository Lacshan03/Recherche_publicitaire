import argparse, os, time, numpy as np
from ad_search_csv.loaders import load_nodes_csv, load_queries_csv, load_references_csv
from ad_search_csv.search import search_radius_naive, search_radius_kdtree, search_graph_limited
from ad_search_csv.evaluate import compute_metrics, export_responses, export_summary
from ad_search_csv.graph import build_knn_edges, neighbors_from_edges
from ad_search_csv.plots import plot_metrics_bars, plot_pred_sizes, plot_pca_ball

def _pad_or_truncate(v: np.ndarray, d: int, pad_value: float) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    if v.size == d:
        return v
    if v.size > d:
        return v[:d]
    pad = np.full(d - v.size, pad_value, dtype=float)
    return np.concatenate([v, pad], axis=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes-csv", default="adsSim_data_nodes.csv")
    ap.add_argument("--queries-csv", default="queries_structured.csv")
    ap.add_argument("--references-csv", default="references.csv")
    ap.add_argument("--out-dir", default="out_csv")
    ap.add_argument("--method", choices=["naive","kdtree","graph"], default="kdtree")
    ap.add_argument("--k-edges", type=int, default=15, help="for graph method: build k-NN graph with k edges")
    ap.add_argument("--max-hops", type=int, default=2, help="for graph method: BFS hops")
    ap.add_argument("--auto_radius_quantile", type=float, default=None, help="if set, override D by quantile of d_Y distances for each query")
    ap.add_argument("--expand_if_empty", action="store_true", help="if no results, expand radius progressively")
    ap.add_argument("--expand-factor", type=float, default=1.2)
    ap.add_argument("--expand-steps", type=int, default=5)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    node_ids, X, feature_cols, nodes_df = load_nodes_csv(args.nodes_csv)
    id_from_idx = {i: nid for i, nid in enumerate(node_ids)}
    queries = load_queries_csv(args.queries_csv)
    refs = load_references_csv(args.references_csv) if os.path.exists(args.references_csv) else {}

    m = X.shape[1]  # dimension des features des nœuds

    # prebuild graph adjacency if needed
    adj = None
    if args.method == "graph":
        edges = build_knn_edges(X, k_edges=args.k_edges)
        adj = neighbors_from_edges(X.shape[0], edges)

    rows = []
    per_query_metrics = []
    t0 = time.perf_counter()

    for qi, (qid, A_vec, Y_vec, D) in enumerate(queries):
        # ------ harmonisation des dimensions ------
        A_vec = np.asarray(A_vec, dtype=float).ravel()
        Y_vec = np.asarray(Y_vec, dtype=float).ravel()
        # broadcast Y scalaire
        if Y_vec.size == 1:
            Y_vec = np.full(m, float(Y_vec[0]), dtype=float)
        # pad/tronque A (avec 0.0) et Y (avec 1.0) vers m
        A_vec = _pad_or_truncate(A_vec, m, pad_value=0.0)
        Y_vec = _pad_or_truncate(Y_vec, m, pad_value=1.0)

        # Option: calculer automatiquement D via quantile de d_Y
        if args.auto_radius_quantile is not None:
            from ad_search_csv.distance import weighted_sq_distances_to_all
            d2_all = weighted_sq_distances_to_all(A_vec, X, Y_vec)
            dfin = d2_all[np.isfinite(d2_all)]
            if dfin.size > 0:
                D = float(np.quantile(dfin, args.auto_radius_quantile))
            else:
                D = float("inf")

        def run_once(Dcur):
            if args.method == "naive":
                # D est un seuil sur d_Y (non raciné)
                return search_radius_naive(A_vec, X, Y_vec, Dcur)
            elif args.method == "kdtree":
                # KDTree utilise un rayon sqrt(D)
                return search_radius_kdtree(A_vec, X, Y_vec, Dcur)
            else:
                # point de départ BFS = plus proche au sens euclidien simple (non pondéré)
                start_idx = int(np.argmin(np.linalg.norm(X - A_vec[None,:], axis=1)))
                return search_graph_limited(A_vec, X, Y_vec, Dcur, adj, start_idx, args.max_hops)

        idxs, d2 = run_once(D)

        # expansion du rayon si vide
        if args.expand_if_empty and len(idxs)==0 and np.isfinite(D):
            Dcur = D
            for _ in range(args.expand_steps):
                Dcur *= args.expand_factor
                idxs, d2 = run_once(Dcur)
                if len(idxs)>0:
                    D = Dcur
                    break

        # tri par distance
        if len(idxs)>0 and np.ndim(d2)>0:
            order = np.argsort(d2 if d2.shape[0]==len(idxs) else d2[idxs])
            idxs = idxs[order]

        nodes = [id_from_idx[i] for i in idxs.tolist()]
        nodes_with_distance = []
        if len(idxs)>0 and np.ndim(d2)>0:
            used_d2 = d2 if d2.shape[0]==len(idxs) else d2[idxs]
            # afficher la distance pondérée (non racinée) — lisible et cohérente avec D
            nodes_with_distance = [f"{id_from_idx[i]}:{float(used_d2[k]):.6f}" for k,i in enumerate(idxs.tolist())]

        rows.append({"query_id": qid, "D": D, "num_matches": len(nodes),
                     "nodes": ";".join(nodes) if nodes else "",
                     "nodes_with_distance": ";".join(nodes_with_distance) if nodes_with_distance else ""})

        gt_nodes = refs.get(qid, {}).get("nodes", [])
        per_query_metrics.append({"query_id": qid, **compute_metrics(gt_nodes, nodes)})

        if qi == 0:
            plot_pca_ball(X, node_ids, A_vec, Y_vec, idxs, os.path.join(args.out_dir, "pca_ball_q0.png"))

    total_t = time.perf_counter() - t0

    resp_csv = os.path.join(args.out_dir, f"responses_{args.method}.csv")
    export_responses(resp_csv, rows)
    summary_csv = os.path.join(args.out_dir, f"summary_{args.method}.csv")
    export_summary(summary_csv, per_query_metrics)

    plot_metrics_bars(summary_csv, os.path.join(args.out_dir, f"metrics_macro_{args.method}.png"))
    plot_pred_sizes(resp_csv, os.path.join(args.out_dir, f"pred_sizes_{args.method}.png"))

    with open(os.path.join(args.out_dir, f"timing_{args.method}.txt"), "w", encoding="utf-8") as f:
        f.write(f"total_time_seconds={total_t:.6f}\n")

    print(f"[{args.method}] wrote: {resp_csv}")
    print(f"[{args.method}] wrote: {summary_csv}")
    print(f"[{args.method}] total time: {total_t:.6f}s")

if __name__ == "__main__":
    main()
