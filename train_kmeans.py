from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")
# Change these two lines to choose your category and example.
sample_category ="Bullying & Harassment"
example_complaint =  "Senior students threatened to exclude me from hostel activities unless I followed their orders during the first-year initiation."

# 1. Load the dataset.
csv_path = Path(__file__).with_name("campus_complaints_10k.csv")

if not csv_path.is_file():
    raise SystemExit(f"CSV file not found: {csv_path}")

df = pd.read_csv(csv_path).dropna(subset=["category", "description"])
df = df.loc[df["description"].str.strip().ne("")].reset_index(drop=True)

# Check the category name before generating embeddings.
categories = sorted(df["category"].unique())
if sample_category not in categories:
    raise SystemExit(
        f"Unknown category: {sample_category}\n"
        f"Available categories: {', '.join(categories)}"
    )

# 2. Generate sentence embeddings.
print(f"Generating embeddings for {len(df):,} complaints...")

embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
embeddings = embedder.encode(
    df["description"].tolist(),
    batch_size=16,
    normalize_embeddings=True,
    show_progress_bar=True,
)

# 3. Train K-means separately for each category.
cluster_models = {}
category_scores = []
df["sub_cluster"] = -1

print("\n=== K-Means results by category ===")

for category, group in df.groupby("category"):
    if len(group) < 6:
        print(f"{category:<35} | Skipped: fewer than 4 complaints")
        continue

    k = min(6, len(group) - 1)
    category_embeddings = embeddings[group.index.to_numpy()]

    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(category_embeddings)

    df.loc[group.index, "sub_cluster"] = labels
    cluster_models[category] = model

    actual_clusters = len(set(labels))
    if 2 <= actual_clusters < len(group):
        score = silhouette_score(category_embeddings, labels)
        category_scores.append(score)
        print(f"{category:<35} | Clusters: {actual_clusters} | Silhouette: {score:.3f}")
    else:
        print(f"{category:<35} | Silhouette unavailable")

# 4. Print the average across categories.
print("\n=== Overall summary ===")
if category_scores:
    average_score = sum(category_scores) / len(category_scores)
    print(f"Average silhouette score: {average_score:.3f}")
    print(f"Categories evaluated: {len(category_scores)}")
else:
    print("No valid silhouette scores.")

# 5. Name and display the clusters for the selected category.
subset = df.loc[
    (df["category"] == sample_category) & (df["sub_cluster"] >= 0)
].copy()

if subset.empty:
    raise SystemExit(f"No trained clusters available for {sample_category}.")

model = cluster_models[sample_category]

# Find candidate labels made of two or three words.
# Fit on individual complaints so phrases stay within each description.
vectorizer = TfidfVectorizer(
    ngram_range=(2, 3),
    stop_words="english",
    sublinear_tf=True,
)
phrase_scores = vectorizer.fit_transform(subset["description"])
phrases = vectorizer.get_feature_names_out()

cluster_names = {}

print(f"\n=== Clusters inside {sample_category} ===")

for cluster_id, group in subset.groupby("sub_cluster"):
    # Shortlist phrases that score highly among this cluster's complaints.
    mask = subset["sub_cluster"].eq(cluster_id).to_numpy()
        # Find phrases that are more common in this cluster than in its neighbors.
    inside_scores = phrase_scores[mask].mean(axis=0).A1

    if (~mask).any():
        outside_scores = phrase_scores[~mask].mean(axis=0).A1
        distinctive_scores = inside_scores - outside_scores
    else:
        distinctive_scores = inside_scores

    ranked = distinctive_scores.argsort()[::-1]
    top_indices = ranked[distinctive_scores[ranked] > 0][:30]

    name = "Needs review"
    suggestions = []

    if len(top_indices):
        candidates = phrases[top_indices].tolist()
        candidate_vectors = embedder.encode(
            candidates,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        center = model.cluster_centers_[cluster_id].reshape(1, -1)
        similarity = cosine_similarity(candidate_vectors, center).ravel()

        for index in similarity.argsort()[::-1]:
            phrase = candidates[index]
            # Skip overlapping options such as "initiation tasks" and
            # "humiliating initiation tasks" so staff see distinct choices.
            words = set(phrase.split())
            if any(
                words <= set(other.split()) or set(other.split()) <= words
                for other in suggestions
            ):
                continue

            suggestions.append(phrase)
            if len(suggestions) == 3:
                break

        name = suggestions[0].title()

    print("Label suggestions:", " | ".join(suggestions) or "Needs review")
    cluster_names[cluster_id] = name
    print(f"\nCluster {cluster_id} — {name} ({len(group)} complaints)")

    for description in group["description"].head(3):
        print(f"  - {description}")

# 6. Print the predicted cluster number and its generated name.
vector = embedder.encode(
    [example_complaint.strip()],
    normalize_embeddings=True,
    show_progress_bar=False,
)

cluster_id = int(cluster_models[sample_category].predict(vector)[0])
cluster_name = cluster_names.get(cluster_id, "Needs review")

print(f"\nPredicted cluster: {cluster_id}")
print(f"Cluster name: {cluster_name}")