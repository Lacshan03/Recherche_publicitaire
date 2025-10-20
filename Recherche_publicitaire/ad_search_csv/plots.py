import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def plot_metrics_bars(summary_csv: str, out_png: str):
    df = pd.read_csv(summary_csv)
    vals = [df["precision"].mean(), df["recall"].mean(), df["f1"].mean()]
    plt.figure()
    plt.bar(["precision","recall","f1"], vals)
    plt.ylim(0, 1.0)
    plt.title("Macro-averaged metrics over queries")
    plt.ylabel("score")
    plt.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close()

def plot_pred_sizes(responses_csv: str, out_png: str):
    df = pd.read_csv(responses_csv)
    sizes = df["num_matches"]
    plt.figure()
    plt.hist(sizes, bins=20)
    plt.title("Distribution of predicted set sizes")
    plt.xlabel("#matches"); plt.ylabel("count")
    plt.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close()

def plot_pca_ball(X, node_ids, A_vec, Y_vec, inside_idxs, out_png: str):
    pca = PCA(n_components=2, random_state=0)
    Z = pca.fit_transform(X)
    src = pca.transform(A_vec[None,:])[0]
    plt.figure(figsize=(6,6))
    plt.scatter(Z[:,0], Z[:,1], s=10, alpha=0.3, label="outside")
    if len(inside_idxs) > 0:
        plt.scatter(Z[inside_idxs,0], Z[inside_idxs,1], s=20, alpha=0.8, label="inside")
    plt.scatter([src[0]], [src[1]], marker="*", s=200, label="source")
    plt.title("PCA(2) — ball d_Y(A, X)")
    plt.legend()
    plt.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close()