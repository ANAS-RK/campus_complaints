from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from umap import UMAP
import warnings
warnings.filterwarnings("ignore")
# 1. Load the CSV next to this script.
csv_path = Path(__file__).with_name("campus_complaints_15364.csv")

if not csv_path.is_file():
    raise SystemExit(f"CSV file not found: {csv_path}")

df = pd.read_csv(csv_path).dropna(subset=["category", "description"])
df = df.loc[df["description"].str.strip().ne("")].reset_index(drop=True)

if df.empty:
    raise SystemExit("No valid complaints found in the CSV.")

# 2. Generate sentence embeddings.
print(f"Loaded {len(df):,} complaints. Generating embeddings...", flush=True)

embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
embeddings = embedder.encode(
    df["description"].tolist(),
    batch_size=16,
    normalize_embeddings=True,
    show_progress_bar=True,
)

# 3. Fit UMAP and K-means separately for each category.
cluster_models = {}
category_scores = []
df["sub_cluster"] = -1

print("\n=== UMAP + K-Means Sub-Clustering Results ===")

for category, group in df.groupby("category"):
    count = len(group)

    if count < 6:
        print(f"{category:<35} | Skipped: fewer than 6 complaints")
        continue

    k = min(6, count - 1)
    category_embeddings = embeddings[group.index.to_numpy()]

    print(f"Fitting UMAP for {category}...", flush=True)
    reducer = UMAP(
        n_components=min(5, count - 2),
        n_neighbors=min(10, count - 1),
        min_dist=0.1,
        metric="cosine",
        init="random",
        random_state=42,
        n_jobs=1,
    )
    reduced_embeddings = reducer.fit_transform(category_embeddings)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(reduced_embeddings)
    actual_clusters = len(set(clusters))

    df.loc[group.index, "sub_cluster"] = clusters
    cluster_models[category] = (reducer, kmeans)

    if 2 <= actual_clusters < count:
        # Score in the original space for comparison with the earlier model.
        score = silhouette_score(category_embeddings, clusters, metric="euclidean")
        category_scores.append(score)
        print(f"{category:<35} | Clusters: {actual_clusters} | Silhouette: {score:.3f}")
    else:
        print(f"{category:<35} | Silhouette unavailable")

# 4. Average the valid category scores.
print("\n=== Summary across categories ===")

if category_scores:
    average_score = sum(category_scores) / len(category_scores)
    print(f"Average silhouette score: {average_score:.3f}")
    print(f"Categories evaluated: {len(category_scores)}")
else:
    print("No categories had a valid silhouette score.")

# 5. Show the Wi-Fi cluster sizes.
sample_category = "Wi-Fi & IT Support"
subset = df.loc[
    (df["category"] == sample_category) & (df["sub_cluster"] >= 0)
]

print(f"\n=== Sub-clusters inside {sample_category} ===")

if subset.empty:
    print("No clusters available for this category.")

for cluster_id, group in subset.groupby("sub_cluster"):
    print(f"Cluster {cluster_id}: {len(group)} complaints")

# 6. Predict a cluster using the fitted reducer and K-means model.
def predict_subcluster(text, category):
    if category not in cluster_models:
        raise ValueError(f"No cluster model available for {category!r}")

    reducer, kmeans = cluster_models[category]
    embedding = embedder.encode([text], normalize_embeddings=True)
    reduced_embedding = reducer.transform(embedding)
    return int(kmeans.predict(reduced_embedding)[0])


if sample_category in cluster_models:
    example = "The library Wi-Fi keeps dropping during online classes."
    cluster_id = predict_subcluster(example, sample_category)
    print(f"\nNew complaint: {example}")
    print(f"Predicted cluster: {cluster_id}")