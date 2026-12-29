"""Import reviewed labels into existing PostgreSQL tables; never reassign old IDs."""
import csv
import hashlib
from pathlib import Path
import joblib
from backend.db import get_connection
from backend.model_service import MODEL_DIR

path = MODEL_DIR / "kmeans_models.pkl"
version = hashlib.sha256(path.read_bytes()).hexdigest()
models = joblib.load(path)
with (MODEL_DIR / "cluster_labels.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
expected = {(category, i) for category, model in models.items()
            for i in range(model.n_clusters)}
actual = {(row["category"], int(row["cluster_index"])) for row in rows}
if actual != expected or len(rows) != len(expected):
    raise SystemExit("CSV labels do not match trained models.")
if any(row["model_version"] != version or not row["cluster_label"].strip()
       for row in rows):
    raise SystemExit("CSV version mismatch or empty label.")
if any(len(row["cluster_label"].strip()) > 150 for row in rows):
    raise SystemExit("Cluster labels must be no longer than 150 characters.")
# CSV retains the full SHA-256; the existing database allows 30 characters.
db_version = version[:30]

conn = get_connection()
try:
    with conn.cursor() as cursor:
        # The query intentionally assumes the schema described in README.
        for row in rows:
            cursor.execute("SELECT category_id FROM categories WHERE category_name = %s",
                           (row["category"],))
            matches = cursor.fetchall()
            if len(matches) != 1:
                raise ValueError(f"Missing or duplicate category: {row['category']}")
            category_id = matches[0][0]
            cursor.execute("""
                INSERT INTO clusters(category_id, cluster_number, model_version, cluster_label)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (category_id, model_version, cluster_number)
                DO UPDATE SET cluster_label = EXCLUDED.cluster_label
            """, (category_id, int(row["cluster_index"]), db_version, row["cluster_label"].strip()))
    conn.commit()
    print(f"Synced {len(rows)} cluster labels.")
except Exception:
    conn.rollback()
    raise
finally:
    conn.close()
