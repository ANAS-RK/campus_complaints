from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")
csv_path = Path(__file__).with_name("campus_complaints_10059_cleaned.csv")
df = pd.read_csv(csv_path).dropna(subset=["category", "description"])

# Keep None to compare all categories, or list the ones you want.
selected_categories = None
# selected_categories = ["Wi-Fi & IT Support", "Academic Support", "Food Services"]

if selected_categories is not None:
    df = df.loc[df["category"].isin(selected_categories)]

if df.empty:
    raise SystemExit("No complaints found for the selected categories.")

embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
summary = []

for category, complaints in df.groupby("category", sort=False):
    print(f"\n=== {category} ({len(complaints)} complaints) ===")

    if len(complaints) < 3:
        print("Skipped: fewer than 3 complaints.")
        continue

    vectors = embedder.encode(
        complaints["description"].tolist(),
        batch_size=16,
        normalize_embeddings=True,
    )

    scores = {}

    # if category in {"Wi-Fi & IT Support", "Healthcare Support", "Other"}:
    #     chosen_k = 2
    # elif category == "Administration, Fees & Documents":
    #     chosen_k = 3
    # else:
    #     chosen_k = 4

    for k in (4, 5, 6):
        if k >= len(complaints):
            continue

        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(vectors)
        groups = complaints.assign(cluster=labels).groupby("cluster")

        if 2 <= groups.ngroups < len(complaints):
            score = silhouette_score(vectors, labels)
            scores[k] = score
            print(f"\nk={k} | Silhouette: {score:.3f}")
        else:
            print(f"\nk={k} | Silhouette unavailable")

        for cluster_id, group in groups:
            print(f"  Group {cluster_id + 1}: {len(group)} complaints")

            # Uncomment to inspect up to 3 complaints per group.
            # for description in group["description"].head(3):
            #     print(f"    - {description}")

    if scores:
        best_k = max(scores, key=scores.get)
        summary.append((category, best_k, scores[best_k]))

print("\n=== Highest silhouette score by category ===")
for category, best_k, score in summary:
    print(f"{category:<35} | Best k={best_k} | Silhouette: {score:.3f}")

