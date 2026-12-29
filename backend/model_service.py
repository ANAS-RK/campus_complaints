"""Inference only. No training happens during complaint submission."""
from functools import lru_cache
from pathlib import Path
import hashlib

MODEL_DIR = Path(__file__).resolve().parent / "models"


@lru_cache(maxsize=1)
def load_models():
    import joblib
    from sentence_transformers import SentenceTransformer

    classifier_bundle = joblib.load(MODEL_DIR / "logistic_regression.pkl")
    cluster_path = MODEL_DIR / "kmeans_models.pkl"
    cluster_models = joblib.load(cluster_path)
    embedder = SentenceTransformer(str(MODEL_DIR / "embedder"), device="cpu")
    model_version = hashlib.sha256(cluster_path.read_bytes()).hexdigest()[:30]
    return embedder, classifier_bundle, cluster_models, model_version


def predict_complaint(description):
    embedder, bundle, cluster_models, version = load_models()
    vector = embedder.encode([description.strip()], normalize_embeddings=True,
                             show_progress_bar=False)
    clf = bundle["classifier"]
    probabilities = clf.predict_proba(vector)[0]
    best_index = probabilities.argmax()
    score = float(probabilities[best_index])
    category = "Other" if score < bundle["threshold"] else str(clf.classes_[best_index])
    model = cluster_models.get(category)
    index = int(model.predict(vector)[0]) if model is not None else None
    return {"category": category, "score": score,
            "cluster_index": index, "model_version": version}


def resolve_prediction(cursor, prediction):
    """Resolve actual database IDs, never treat cluster index as a primary key."""
    cursor.execute("SELECT category_id FROM categories WHERE category_name = %s",
                   (prediction["category"],))
    rows = cursor.fetchall()
    if len(rows) != 1:
        raise LookupError("Predicted category must exist exactly once in categories")
    category_id = rows[0][0]
    index = prediction["cluster_index"]
    if index is None:
        return category_id, None
    cursor.execute("""
        SELECT cluster_id FROM clusters
        WHERE category_id = %s AND cluster_number = %s AND model_version = %s
    """, (category_id, index, prediction["model_version"]))
    rows = cursor.fetchall()
    if len(rows) != 1:
        raise LookupError("Cluster mapping is missing; run sync_clusters.py")
    return category_id, rows[0][0]


if __name__ == "__main__":
    text = input("Complaint description: ").strip()
    if text:
        print(predict_complaint(text))
