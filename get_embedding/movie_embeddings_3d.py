#!/usr/bin/env python3
"""
movie_embeddings_3d.py

Usage examples:
python movie_embeddings_3d.py --emb movie_emb_embeddings.npy --movies movie_emb_movies.csv --out_prefix movie_3d --method tsne --sample_size 10000 --color_by genre --interactive True

Requirements:
pip install numpy pandas scikit-learn matplotlib plotly tqdm

This script:
- loads embeddings (.npy) and movie metadata (.csv)
- reduces embeddings to 3d (PCA or PCA->t-SNE)
- saves a static matplotlib 3D PNG and an interactive plotly HTML
- supports coloring by movie main_genre or KMeans clusters
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3d projection)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import plotly.express as px
import inspect
from tqdm import tqdm

def load_data(emb_path, movies_path):
    emb = np.load(emb_path)
    movies = pd.read_csv(movies_path)
    return emb, movies

def reduce_to_3d(embeddings, method="tsne", pca_dim=50, tsne_perplexity=30, tsne_iter=1000, random_state=42):
    # If method == 'pca' -> pure PCA to 3d
    # If method == 'tsne' -> PCA to pca_dim (if needed) then TSNE to 3d
    if method not in ("tsne", "pca"):
        raise ValueError("method must be 'tsne' or 'pca'")

    if method == "pca":
        pca = PCA(n_components=3, random_state=random_state)
        emb3 = pca.fit_transform(embeddings)
        return emb3

    # for tsne: first PCA to pca_dim if embedding dim > pca_dim
    emb_for_tsne = embeddings
    if embeddings.shape[1] > pca_dim:
        pca = PCA(n_components=pca_dim, random_state=random_state)
        emb_for_tsne = pca.fit_transform(embeddings)

    # choose correct TSNE parameter name for iterations (compatibility)
    tsne_init_sig = inspect.signature(TSNE.__init__)
    tsne_kwargs = {"n_components": 3, "random_state": random_state, "perplexity": tsne_perplexity}
    if "n_iter" in tsne_init_sig.parameters:
        tsne_kwargs["n_iter"] = tsne_iter
    elif "max_iter" in tsne_init_sig.parameters:
        tsne_kwargs["max_iter"] = tsne_iter
    # else: use defaults

    tsne = TSNE(**tsne_kwargs)
    emb3 = tsne.fit_transform(emb_for_tsne)
    return emb3

def plot_matplotlib_3d(emb3, labels, titles, out_png, sample_idx=None, title="3D Movie Embeddings"):
    # sample_idx: indices to plot (None -> all)
    idx = sample_idx if sample_idx is not None else range(emb3.shape[0])
    xs = emb3[idx, 0]
    ys = emb3[idx, 1]
    zs = emb3[idx, 2]
    labs = [labels[i] for i in idx]
    titles_plot = [titles[i] for i in idx]

    # assign numeric colors to labels
    uniq = sorted(list(set(labs)))
    color_map = {lab: i for i, lab in enumerate(uniq)}
    colors = [color_map[l] for l in labs]

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(xs, ys, zs, c=colors, s=20, cmap="tab20", alpha=0.85)
    ax.set_xlabel("dim1")
    ax.set_ylabel("dim2")
    ax.set_zlabel("dim3")
    ax.set_title(title)

    # create legend
    handles = []
    for lab, idx_col in color_map.items():
        handles.append(plt.Line2D([0],[0], marker='o', color='w', label=lab,
                                   markerfacecolor=plt.cm.tab20(idx_col), markersize=8))
    ax.legend(handles=handles, bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"Saved matplotlib 3D PNG to {out_png}")

def plot_plotly_3d(emb3, labels, titles, out_html, sample_idx=None, hover_prefix=""):
    idx = sample_idx if sample_idx is not None else range(emb3.shape[0])
    data = {
        "x": emb3[idx, 0],
        "y": emb3[idx, 1],
        "z": emb3[idx, 2],
        "label": [labels[i] for i in idx],
        "title": [titles[i] for i in idx],
        "index": [int(i) for i in idx]
    }
    df = pd.DataFrame(data)
    fig = px.scatter_3d(df, x="x", y="y", z="z", color="label", hover_name="title",
                        hover_data=["index"], title="Interactive 3D Movie Embeddings")
    fig.write_html(out_html)
    print(f"Saved interactive plotly HTML to {out_html}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb", type=str, default="movie_emb_embeddings.npy", help="Path to embeddings .npy")
    parser.add_argument("--movies", type=str, default="movie_emb_movies.csv", help="Path to movies .csv")
    parser.add_argument("--out_prefix", type=str, default="movie_3d", help="Output file prefix")
    parser.add_argument("--method", type=str, default="tsne", choices=["tsne", "pca"], help="Dim reduction method")
    parser.add_argument("--pca_dim", type=int, default=50, help="PCA dim before TSNE")
    parser.add_argument("--tsne_perplexity", type=int, default=30)
    parser.add_argument("--tsne_iter", type=int, default=1000)
    parser.add_argument("--color_by", type=str, default="genre", choices=["genre", "kmeans"], help="Color points by main_genre or kmeans")
    parser.add_argument("--n_clusters", type=int, default=8, help="KMeans clusters if color_by==kmeans")
    parser.add_argument("--sample_size", type=int, default=None, help="If set, random sample this many points to visualize")
    parser.add_argument("--interactive", type=lambda s: s.lower() in ("true","1","yes"), default=True, help="Save interactive plotly html")
    args = parser.parse_args()

    emb, movies = load_data(args.emb, args.movies)
    print("Loaded embeddings:", emb.shape, "movies:", movies.shape)

    # optional sampling
    if args.sample_size is not None and args.sample_size < emb.shape[0]:
        rng = np.random.RandomState(42)
        sel = rng.choice(np.arange(emb.shape[0]), size=args.sample_size, replace=False)
        emb_sel = emb[sel]
        movies_sel = movies.iloc[sel].reset_index(drop=True)
        sample_idx = list(range(len(sel)))
    else:
        emb_sel = emb
        movies_sel = movies
        sample_idx = None

    # reduce to 3d
    print("Reducing embeddings to 3D using", args.method)
    emb3 = reduce_to_3d(emb_sel, method=args.method, pca_dim=args.pca_dim,
                        tsne_perplexity=args.tsne_perplexity, tsne_iter=args.tsne_iter)
    print("Reduced shape:", emb3.shape)

    # decide labels
    if args.color_by == "genre":
        if "main_genre" in movies_sel.columns:
            labels = movies_sel["main_genre"].astype(str).tolist()
        else:
            # fallback: if 'genres' column exists, take first
            if "genres" in movies_sel.columns:
                labels = movies_sel["genres"].apply(lambda g: eval(g)[0] if isinstance(g, str) and g.startswith("[") else (g[0] if isinstance(g, list) else "unknown")).tolist()
            else:
                labels = ["unknown"] * len(movies_sel)
    else:
        # KMeans clustering
        k = min(args.n_clusters, max(2, emb3.shape[0] // 10))
        km = KMeans(n_clusters=k, random_state=42)
        cluster_labels = km.fit_predict(emb3)
        labels = [f"cluster_{c}" for c in cluster_labels]
        movies_sel["kmeans_cluster"] = labels

    titles = movies_sel["title"].astype(str).tolist()

    # outputs
    png_path = f"{args.out_prefix}.png"
    html_path = f"{args.out_prefix}.html"

    plot_matplotlib_3d(emb3, labels, titles, png_path, sample_idx=sample_idx, title=f"3D Embeddings ({args.method})")
    if args.interactive:
        plot_plotly_3d(emb3, labels, titles, html_path, sample_idx=sample_idx)
    print("Done. Files:", png_path, html_path)

if __name__ == "__main__":
    main()
