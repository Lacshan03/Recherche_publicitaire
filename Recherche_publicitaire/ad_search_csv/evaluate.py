from __future__ import annotations
import pandas as pd

def precision_recall_f1(true_set, pred_set):
    ts, ps = set(true_set), set(pred_set)
    if not ps and not ts: return 1.0, 1.0, 1.0
    if not ps: return 0.0, 0.0, 0.0 if ts else (1.0,1.0,1.0)
    tp = len(ts & ps)
    prec = tp / max(len(ps), 1)
    rec  = tp / max(len(ts), 1)
    f1 = 0.0 if (prec+rec)==0 else 2*prec*rec/(prec+rec)
    return prec, rec, f1

def compute_metrics(gt_nodes, pred_nodes):
    p,r,f = precision_recall_f1(gt_nodes, pred_nodes)
    return {"precision": p, "recall": r, "f1": f}

def export_responses(path_csv, rows):
    import pandas as pd
    pd.DataFrame(rows).to_csv(path_csv, index=False)

def export_summary(path_csv, per_query_metrics):
    import pandas as pd
    df = pd.DataFrame(per_query_metrics)
    df.to_csv(path_csv, index=False)
    return {"precision": df["precision"].mean(),
            "recall": df["recall"].mean(),
            "f1": df["f1"].mean()}