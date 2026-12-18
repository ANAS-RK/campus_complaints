from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from umap import UMAP
import warnings
warnings.filterwarnings("ignore")
csv_path = Path(__file__).with_name("campus_complaints_15000.csv")
df = pd.read_csv(csv_path).dropna(subset=["category", "description"])
df = df.loc[df["description"].str.strip().ne("")]

cluster_counts = (2, 3, 4)
embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

for category, complaints in df.groupby("category", sort=False):
    count = len(complaints)
    print(f"\n=== {category} ({count} complaints) ===", flush=True)

    if count < 3:
        print("Skipped: fewer than 3 complaints.")
        continue

    embeddings = embedder.encode(
        complaints["description"].tolist(),
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    print("Fitting UMAP...", flush=True)
    reducer = UMAP(
        n_components=min(5, count - 2),
        n_neighbors=min(10, count - 1),
        min_dist=0.1,
        metric="cosine",
        init="random",
        random_state=42,
        n_jobs=1,
    )
    reduced_embeddings = reducer.fit_transform(embeddings)

    for k in cluster_counts:
        if k >= count:
            continue

        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(reduced_embeddings)
        groups = complaints.assign(cluster=labels).groupby("cluster")

        if groups.ngroups == k:
            score = silhouette_score(embeddings, labels, metric="euclidean")
            print(f"\nk={k} | Silhouette: {score:.3f}")
        else:
            print(f"\nk={k} | Formed only {groups.ngroups} groups")

        for cluster_id, group in groups:
            print(f"  Group {cluster_id + 1}: {len(group)} complaints")