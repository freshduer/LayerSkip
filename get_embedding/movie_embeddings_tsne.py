import os
import argparse
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from tqdm import tqdm
import inspect

GENRE_NAMES = [
    "unknown","Action","Adventure","Animation","Children","Comedy","Crime","Documentary",
    "Drama","Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi",
    "Thriller","War","Western"
]

def read_movielens(data_dir):
    item_path = os.path.join(data_dir, "u.item")
    cols = ["movieId","title","release_date","video_release_date","imdb_url"] + [f"g{i}" for i in range(19)]
    movies = pd.read_csv(item_path, sep="|", names=cols, encoding="ISO-8859-1", low_memory=False)
    def get_genres(row):
        gs = [GENRE_NAMES[i] for i in range(19) if int(row.get(f"g{i}", 0)) == 1]
        if len(gs) == 0:
            return ["unknown"]
        return gs
    movies["genres"] = movies.apply(get_genres, axis=1)
    movies["main_genre"] = movies["genres"].apply(lambda g: g[0] if isinstance(g, list) else "unknown")
    return movies

def build_texts(movies):
    texts = []
    for _, row in movies.iterrows():
        title = row["title"]
        genres = ", ".join(row["genres"])
        txt = f"Movie: {title}. Genres: {genres}."
        texts.append(txt)
    return texts

def filter_single_genre_movies(movies: pd.DataFrame) -> pd.DataFrame:
    """仅保留只有一个类型标签的电影。"""
    return movies[movies["genres"].apply(lambda g: isinstance(g, list) and len(g) == 1)].reset_index(drop=True)

def batch_encode_texts(texts, tokenizer, model, batch_size=8, max_length=64):
    model.eval()
    all_embs = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
            batch_texts = texts[i:i+batch_size]
            inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            input_ids = inputs["input_ids"]
            attn = inputs["attention_mask"]

            outputs = model.model(input_ids=input_ids, attention_mask=attn, return_dict=True)
            last_hidden = outputs.last_hidden_state  # B x T x H

            attn_device = attn.to(last_hidden.device)
            mask = attn_device.unsqueeze(-1).type_as(last_hidden)

            summed = (last_hidden * mask).sum(dim=1)
            lengths = mask.sum(dim=1).clamp(min=1e-9)
            pooled = summed / lengths

            all_embs.append(pooled.cpu().float())

    all_embs = torch.cat(all_embs, dim=0).numpy()
    return all_embs

def compute_tsne_plot(embeddings, labels, titles, out_png="movie_tsne.png", pca_dim=50, tsne_perplexity=30, tsne_iter=1000):
    # PCA 降维到 pca_dim（如果需要）
    if embeddings.shape[1] > pca_dim:
        pca = PCA(n_components=pca_dim, random_state=42)
        emb_pca = pca.fit_transform(embeddings)
    else:
        emb_pca = embeddings

    # 根据 sklearn 版本决定 param 名称：n_iter 或 max_iter
    tsne_init_sig = inspect.signature(TSNE.__init__)
    tsne_kwargs = {
        "n_components": 2,
        "random_state": 42,
        "perplexity": tsne_perplexity,
    }
    if "n_iter" in tsne_init_sig.parameters:
        tsne_kwargs["n_iter"] = tsne_iter
    elif "max_iter" in tsne_init_sig.parameters:
        tsne_kwargs["max_iter"] = tsne_iter
    else:
        # 如果两个都没有，就不传迭代参数（降级到默认值）
        pass

    tsne = TSNE(**tsne_kwargs)
    emb2 = tsne.fit_transform(emb_pca)

    unique_labels = sorted(list(set(labels)))
    color_map = {lab: idx for idx, lab in enumerate(unique_labels)}
    colors = [color_map[l] for l in labels]
    plt.figure(figsize=(10, 8))
    plt.scatter(emb2[:,0], emb2[:,1], c=colors, s=14, cmap="tab20", alpha=0.85)
    handles = []
    for lab, idx in color_map.items():
        handles.append(plt.Line2D([0],[0], marker='o', color='w', label=lab,
                       markerfacecolor=plt.cm.tab20(idx), markersize=8))
    plt.legend(handles=handles, bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.title("t-SNE of Movie Embeddings")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    print(f"Saved t-SNE plot to: {out_png}")
    return emb2

def compute_topk_similar(embeddings, titles, topk=10, out_csv="neighbors.csv", sample_idx=None):
    sim = cosine_similarity(embeddings)
    rows = []
    n = embeddings.shape[0]
    indices = sample_idx if sample_idx is not None else range(n)
    for i in indices:
        sims = sim[i]
        order = np.argsort(-sims)
        filtered = [j for j in order if j != i][:topk]
        row = {"movie_index": i, "movie_title": titles[i]}
        for k, j in enumerate(filtered):
            row[f"neighbor_{k+1}"] = titles[j]
            row[f"neighbor_{k+1}_score"] = float(sims[j])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Saved neighbors to {out_csv}")
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="datasets/ml-100k")
    parser.add_argument("--model", type=str, default="models/layerskip-llama2-7b")
    parser.add_argument("--sample_size", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=64)
    parser.add_argument("--out_prefix", type=str, default="movie_emb")
    parser.add_argument("--single_genre_only", action="store_true",
                        help="仅保留只有一个类型标签的电影再进行统计/可视化")
    args = parser.parse_args()

    movies = read_movielens(args.data)
    print("Total movies:", len(movies))

    # 先筛选“单一类型”的电影，再抽样
    if args.single_genre_only:
        movies = filter_single_genre_movies(movies)
        print("Only-single-genre movies:", len(movies))
        # 按类型打印统计
        counts = movies["main_genre"].value_counts().sort_index()
        print("Counts by genre (single-genre only):")
        for g, c in counts.items():
            print(f"{g}: {c}")

    if args.sample_size is not None and args.sample_size < len(movies):
        movies = movies.sample(args.sample_size, random_state=42).reset_index(drop=True)
    texts = build_texts(movies)
    titles = movies["title"].tolist()
    labels = movies["main_genre"].tolist()

    print("Loading tokenizer and model (device_map='auto') ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", torch_dtype=torch.float16)
    model.eval()

    embeddings = batch_encode_texts(texts, tokenizer, model, batch_size=args.batch_size, max_length=args.max_length)
    print("Embeddings shape:", embeddings.shape)

    np.save(f"{args.out_prefix}_embeddings.npy", embeddings)
    movies.to_csv(f"{args.out_prefix}_movies.csv", index=False)
    print("Saved embeddings and movie meta.")

    _ = compute_tsne_plot(embeddings, labels, titles, out_png=f"{args.out_prefix}_tsne.png")
    sample_idx = list(range(min(50, embeddings.shape[0])))
    _ = compute_topk_similar(embeddings, titles, topk=10, out_csv=f"{args.out_prefix}_neighbors.csv", sample_idx=sample_idx)
    print("Done.")

if __name__ == "__main__":
    main()
