from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")
csv_path = Path(__file__).with_name("campus_complaints_10044_recurrent.csv")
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
    models = {}

    # if category in {"Wi-Fi & IT Support", "Healthcare Support", "Other"}:
    #     chosen_k = 2
    # elif category == "Administration, Fees & Documents":
    #     chosen_k = 3
    # else:
    #     chosen_k = 4

    for k in (2, 3, 4):
        if k >= len(complaints):
            continue

        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(vectors)
        models[k] = model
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
        if category == "Wi-Fi & IT Support":
            test_cases = [
                ("Slow internet", "A small PDF takes five minutes to download on campus Wi-Fi."),
                ("Slow internet", "The Wi-Fi stays connected, but webpages take ages to load."),
                ("Disconnection", "My laptop loses the Wi-Fi connection every few minutes."),
                ("Disconnection", "My online class cuts out whenever campus Wi-Fi drops."),
                ("Sign-in problem", "The Wi-Fi portal sends me back to the login screen."),
                ("Sign-in problem", "Campus Wi-Fi rejects my password even after I reset it."),
            ]

            test_vectors = embedder.encode(
                [text for _, text in test_cases],
                normalize_embeddings=True,
            )
            predictions = models[best_k].predict(test_vectors)

            print(f"\nPredictions for new Wi-Fi complaints (k={best_k})")
            for (issue, text), cluster_id in zip(test_cases, predictions):
                print(f"  Group {cluster_id + 1} | {issue} | {text}")

print("\n=== Highest silhouette score by category ===")
for category, best_k, score in summary:
    print(f"{category:<35} | Best k={best_k} | Silhouette: {score:.3f}")

if summary:
    average = sum(score for _, _, score in summary) / len(summary)
    print(f"\nAverage silhouette score: {average:.3f}")

