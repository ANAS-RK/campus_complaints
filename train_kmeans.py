from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import joblib
import csv
import hashlib
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")
# 1. Load the dataset.
csv_path = Path(__file__).with_name("campus_complaints_11000_augmented.csv")

if not csv_path.is_file():
    raise SystemExit(f"CSV file not found: {csv_path}")

df = pd.read_csv(csv_path).dropna(subset=["category", "description"])
df = df.loc[df["description"].str.strip().ne("")].reset_index(drop=True)

# 2. Generate sentence embeddings.
print(f"Generating embeddings for {len(df):,} complaints...")

model_dir = Path(__file__).parent / "backend" / "models"
if not (model_dir / "embedder").is_dir():
    raise SystemExit("Run train_logistic.py first to save the shared embedder.")
embedder = SentenceTransformer(str(model_dir / "embedder"), device="cpu")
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
        print(f"{category:<35} | Skipped: fewer than 6 complaints")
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


# 5. Generate label suggestions for ALL trained categories.
label_rows = []
for category, model in cluster_models.items():
    subset = df.loc[(df["category"] == category) & (df["sub_cluster"] >= 0)].copy()
    vectorizer = TfidfVectorizer(
        ngram_range=(2, 3), stop_words="english", sublinear_tf=True
    )
    try:
        phrase_scores = vectorizer.fit_transform(subset["description"])
        phrases = vectorizer.get_feature_names_out()
    except ValueError:  # no usable 2-3 word phrases
        phrase_scores = None

    for cluster_index in range(model.n_clusters):
        mask = subset["sub_cluster"].eq(cluster_index).to_numpy()
        group = subset.loc[mask]
        name = "Needs review"
        suggestions = []
        if phrase_scores is not None and mask.any():
            inside = phrase_scores[mask].mean(axis=0).A1
            outside = phrase_scores[~mask].mean(axis=0).A1 if (~mask).any() else 0
            distinctive = inside - outside
            ranked = distinctive.argsort()[::-1]
            top = ranked[distinctive[ranked] > 0][:30]
            if len(top):
                candidates = phrases[top].tolist()
                vectors = embedder.encode(candidates, normalize_embeddings=True,
                                          show_progress_bar=False)
                center = model.cluster_centers_[cluster_index].reshape(1, -1)
                similarity = cosine_similarity(vectors, center).ravel()
                for index in similarity.argsort()[::-1]:
                    phrase = candidates[index]
                    words = set(phrase.split())
                    if any(words <= set(other.split()) or set(other.split()) <= words
                           for other in suggestions):
                        continue
                    suggestions.append(phrase)
                    if len(suggestions) == 3:
                        break
                if suggestions:
                    name = suggestions[0].title()
        label_rows.append({
            "category": category, "cluster_index": cluster_index,
            "cluster_label": name, "suggestions": " | ".join(suggestions),
            "complaint_count": len(group),
            "example_1": group["description"].iloc[0] if len(group) else "",
            "example_2": group["description"].iloc[1] if len(group) > 1 else "",
            "example_3": group["description"].iloc[2] if len(group) > 2 else "",
        })
        print(f"{category} | {cluster_index} | {name} | {len(group)} complaints")

# 6. Export models and reviewable label mapping.
model_path = model_dir / "kmeans_models.pkl"
joblib.dump(cluster_models, model_path)
version = hashlib.sha256(model_path.read_bytes()).hexdigest()
for row in label_rows:
    row["model_version"] = version
label_path = model_dir / "cluster_labels.csv"
if not label_rows:
    raise SystemExit("No clusters trained.")
with label_path.open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(label_rows[0]))
    writer.writeheader()
    writer.writerows(label_rows)
print("Saved models:", model_path)
print("Review suggested labels in:", label_path)
