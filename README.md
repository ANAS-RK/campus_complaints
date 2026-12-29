# Campus Complaint Organizer — model integration

This is an overlay, not a replacement for the entire project. Make a backup before copying files.
Your original training parameters are retained: all-MiniLM-L6-v2 on CPU, normalized sentence embeddings, LogisticRegression(max_iter=1000, C=5), 80/20 stratified test, refit on all labelled data, score threshold 0.30, and category-specific KMeans(n_clusters=min(6, n-1), random_state=42, n_init=10). Your original TF-IDF + centroid similarity label ranking is applied to every category.

## 1. Files and training
Copy train_logistic.py, train_kmeans.py, sync_clusters.py and model_schema.sql to your project root.
Copy backend/model_service.py into backend. Only replace backend/complaints.py after checking your database schema and confirming it is the same user complaints Blueprint as the supplied version. Keep your existing app.py, backend/db.py, admin routes, and frontend.
Place your exact campus_complaints_10k.csv beside the training scripts. The dataset and model weights are not included.

From your VS Code terminal, in your project root (Windows):
    .venv\Scripts\python.exe -m pip install joblib
    .venv\Scripts\python.exe train_logistic.py
    .venv\Scripts\python.exe train_kmeans.py

Use the same environment and package versions as the original training. The first run requires access to the SentenceTransformer model if not cached. Both scripts now use the same saved embedder. The files generated in backend/models are:
- embedder/ : local sentence transformer, used offline
- logistic_regression.pkl : classifier and threshold
- kmeans_models.pkl : category -> trained KMeans object
- cluster_labels.csv : category, index, suggested label, alternatives, example complaints, model version

Review cluster_labels.csv locally in a text editor or spreadsheet editor. Change ONLY cluster_label to a meaningful label after checking examples and alternatives. Do not change category, index, or model_version. "Needs review" is a placeholder, not a confirmed topic. Keep the file saved as CSV UTF-8; examples may contain sensitive complaint data, do not publish them.
If the dataset contains Other and >=6 examples, its clusters are also generated; otherwise Other has no cluster.

## 2. Test prediction BEFORE database setup
    .venv\Scripts\python.exe -m backend.model_service
Enter a fresh complaint description. The output includes category, score, cluster_index, and model_version. The score is not a guarantee of correctness; a low score (< 0.30) becomes Other, just as in your original script. KMeans returns a nearest learned cluster, not a confidence measure.
Only load pkl files you generated yourself; joblib files can execute code when loaded.

## 3. Verify PostgreSQL keys and category data (required before modifying it)
Run this read-only query in pgAdmin:
    SELECT table_name, column_name, data_type, is_nullable
    FROM information_schema.columns
    WHERE table_schema = 'public'
      AND table_name IN ('categories', 'clusters', 'complaints')
    ORDER BY table_name, ordinal_position;

Your exported schema confirms the following EXISTING columns:
- categories: category_id, category_name
- clusters: cluster_id (automatic primary key), category_id, cluster_number, cluster_label (varchar(150)), model_version (varchar(30)), created_at (default required)
- complaints: category_id, cluster_id, prediction_confidence (all nullable)

Your supplied exported schema confirms all column names, declared types, nullability, and defaults. Actual CHECK, UNIQUE and foreign key constraints and existing category rows remain unverified. Before running the index or import, check:
    SELECT conrelid::regclass AS table_name, conname, pg_get_constraintdef(oid) AS definition
    FROM pg_constraint
    WHERE conrelid IN ('public.categories'::regclass, 'public.clusters'::regclass, 'public.complaints'::regclass)
    ORDER BY table_name, conname;

If the constraints differ from the model mapping, STOP and share the query result so the SQL and Python can be adapted. Also check for a unique constraint on (category_id, cluster_label) or existing mandatory columns that might prevent new versioned cluster rows. Do not drop existing constraints or overwrite historical cluster records. Check that cluster_id is generated automatically, created_at has a default (or is nullable), and cluster_number permits 0. Ensure each dataset category exists exactly once in categories, including Other. Check:
    SELECT category_id, category_name FROM categories ORDER BY category_id;

If the schema matches, back up your database, run model_schema.sql in pgAdmin (it only creates a unique index, no duplicate columns), and then:
    .venv\Scripts\python.exe sync_clusters.py

This imports reviewed labels and creates a mapping by category_id + model_version + cluster_number (the zero-based cluster_index from KMeans). The first 30 characters of the model fingerprint fit the existing VARCHAR(30). The CSV still retains the full SHA-256 fingerprint. The model_version fingerprint helps prevent a retrained KMeans from silently reusing an old cluster ID. Same-version label edits are allowed; historical model mappings are preserved. Run sync again after correcting labels. Stop and share the error if your table has additional mandatory columns or uniqueness constraints.

## 4. Flask integration
Replace ONLY your user complaints.py with the supplied version if it matches your existing Blueprint. Its authority validation, confidential flag, complaint list and delete routes remain. New complaints call predict_complaint(description) and resolve_prediction(cursor, prediction) before inserting both foreign keys and the unrounded Logistic Regression top-class score (0–1) into prediction_confidence. For Other fallback the score describes the best known class before rejection, not a probability of Other. A missing database mapping raises an error instead of storing incorrect IDs. If your real complaints.py also includes other routes, merge just the new import and the changes inside submit_complaint().

Restart app.py after training or replacing artifacts (loaded once per process). Do not retrain while the web app is running. If training or mapping fails, keep the previous working files/database mappings and do not deploy the modified route until ready. No existing complaint is automatically relabelled. Prediction failures currently return the existing generic submission error; that should be improved with a pending-review intake flow if required.

## 5. Admin display (next integration)
The existing admin endpoint and dashboard are not changed here; column names and current admin route must be confirmed. To obtain human-readable labels alongside the existing complaint IDs, add these fields to its existing SELECT:
    cat.category_name AS category_name, cl.cluster_label AS cluster_label
and these joins:
    LEFT JOIN categories AS cat ON c.category_id = cat.category_id
    LEFT JOIN clusters AS cl ON c.cluster_id = cl.cluster_id
Then return these fields in the JSON and display them as plain text in the admin dashboard. Preserve the existing admin authorization and confidential complaint handling.

## Validation
All source files were syntax-checked. Offline tests use mocked model outputs to check classification threshold, Other fallback, cluster index 0, database ID lookup and missing mappings. Real training and live PostgreSQL integration require your dataset, installed dependencies, actual table schema, and database connection. No new accuracy or silhouette score is claimed.

If you already trained models from the previous bundle, keep your existing .pkl files, embedder, and cluster_labels.csv. Replace model_service.py, complaints.py (or merge its submit route), sync_clusters.py, model_schema.sql, and the README. You do not have to retrain just to use the revised database mapping. Restart Flask after replacing the service.
