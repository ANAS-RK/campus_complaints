-- Existing columns already match; no ALTER TABLE required.
-- Check for duplicate rows and existing constraints before running.
CREATE UNIQUE INDEX IF NOT EXISTS clusters_model_number_unique
ON clusters (category_id, model_version, cluster_number);
