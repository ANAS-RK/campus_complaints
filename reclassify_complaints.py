import sys

from backend.db import get_connection
from backend.model_service import (
    load_models,
    predict_complaint,
    resolve_prediction
)

apply_changes = "--apply" in sys.argv

_, _, _, current_version = load_models()

conn = get_connection()

updated = 0
skipped = 0

try:
    with conn.cursor() as cursor:

        cursor.execute("""
            SELECT
                c.complaint_id,
                c.description,
                c.category_id,
                c.cluster_id
            FROM complaints c
            JOIN clusters cl
                ON c.cluster_id = cl.cluster_id
            WHERE cl.model_version <> %s
              AND LOWER(c.status::text) = 'pending'
        """, (current_version,))

        complaints = cursor.fetchall()

        print("Current model version:", current_version)
        print("Complaints to check:", len(complaints))

        for complaint_id, description, old_category, old_cluster in complaints:

            # Flag short descriptions for manual review
            if len((description or "").strip().split()) < 3:
                print(f"Complaint {complaint_id}: Review description")
                skipped += 1
                continue

            prediction = predict_complaint(description)

            category_id, cluster_id = resolve_prediction(
                cursor,
                prediction
            )

            # Avoid affecting existing authority routing
            if category_id != old_category:
                print(f"Complaint {complaint_id}: Review category change")
                skipped += 1
                continue

            if apply_changes:
                cursor.execute("""
                    UPDATE complaints
                    SET category_id = %s,
                        cluster_id = %s,
                        prediction_confidence = %s
                    WHERE complaint_id = %s
                      AND cluster_id = %s
                      AND category_id = %s
                      AND description = %s
                      AND LOWER(status::text) = 'pending'
                """, (
                    category_id,
                    cluster_id,
                    prediction["score"],
                    complaint_id,
                    old_cluster,
                    old_category,
                    description
                ))

                if cursor.rowcount != 1:
                    raise RuntimeError(
                        f"Complaint {complaint_id} changed during migration"
                    )

            print(
                f"Complaint {complaint_id}: "
                f"Cluster {old_cluster} -> {cluster_id}"
            )

            updated += 1

    if apply_changes:
        conn.commit()
        print("Database updated successfully.")
    else:
        conn.rollback()
        print("Preview only. No database changes.")

    print("Eligible complaints:", updated)
    print("Skipped complaints:", skipped)

except Exception:
    conn.rollback()
    raise

finally:
    conn.close()