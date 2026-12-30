from flask import Blueprint, request, jsonify, session, current_app
from psycopg2 import errors
from backend.db import get_connection
from backend.model_service import predict_complaint, resolve_prediction

complaints = Blueprint("complaints", __name__)


def student_required():
    if "user_id" not in session:
        return jsonify(success=False, message="Please login first"), 401
    if session.get("role") != "user":
        return jsonify(success=False, message="Access denied"), 403
    return None


@complaints.after_request
def disable_cache(response):
    response.headers["Cache-Control"] = "no-store"
    return response


@complaints.get("/authorities")
def get_authorities():
    denied = student_required()
    if denied:
        return denied

    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT authority_id, name, designation
                FROM authorities
                ORDER BY name, designation
            """)
            rows = cursor.fetchall()

        return jsonify(success=True, authorities=[
            {"authority_id": row[0], "name": row[1], "designation": row[2]}
            for row in rows
        ])
    except Exception:
        current_app.logger.exception("Could not load authorities")
        return jsonify(success=False, message="Could not load authorities"), 500
    finally:
        if conn is not None:
            conn.close()


@complaints.get("/mine")
def my_complaints():
    denied = student_required()
    if denied:
        return denied

    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT c.complaint_id, c.description, c.complaint_type,
                       c.status, a.name
                FROM complaints AS c
                LEFT JOIN authorities AS a
                    ON c.against_authority_id = a.authority_id
                WHERE c.user_id = %s
                ORDER BY c.complaint_id DESC
            """, (session["user_id"],))
            rows = cursor.fetchall()

        return jsonify(success=True, complaints=[
            {
                "complaint_id": row[0],
                "description": row[1],
                "complaint_type": row[2],
                "status": row[3],
                "authority_name": row[4],
            }
            for row in rows
        ])
    except Exception:
        current_app.logger.exception("Could not load complaints")
        return jsonify(success=False, message="Could not load complaints"), 500
    finally:
        if conn is not None:
            conn.close()


@complaints.post("/submit")
def submit_complaint():
    denied = student_required()
    if denied:
        return denied

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(success=False, message="Invalid request"), 400

    description = data.get("description")
    complaint_type = data.get("complaint_type", "general")

    if not isinstance(description, str) or not description.strip():
        return jsonify(success=False, message="Description is required"), 400
    description = description.strip()
    if len(description) > 2000:
        return jsonify(success=False, message="Description must be 2000 characters or fewer"), 400

    if not isinstance(complaint_type, str):
        return jsonify(success=False, message="Invalid complaint type"), 400
    complaint_type = complaint_type.strip().lower()
    if complaint_type not in ("general", "authority_related"):
        return jsonify(success=False, message="Invalid complaint type"), 400

    against_authority_id = None
    is_confidential = complaint_type == "authority_related"

    if is_confidential:
        try:
            against_authority_id = int(str(data.get("against_authority_id")))
            if not 0 < against_authority_id <= 2147483647:
                raise ValueError
        except (TypeError, ValueError):
            return jsonify(success=False, message="Please select a valid authority"), 400

    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            if is_confidential:
                cursor.execute("""
                    SELECT authority_id FROM authorities
                    WHERE authority_id = %s
                """, (against_authority_id,))
                if cursor.fetchone() is None:
                    return jsonify(success=False, message="Selected authority does not exist"), 400
            description = description.strip()

            if len(description.split()) < 3:
                return jsonify({
                    "error": "Please enter a meaningful complaint description."
                }), 400
                            
            # Predict locally using only the complaint description.
            prediction = predict_complaint(description)
            category_id, cluster_id = resolve_prediction(cursor, prediction)

            cursor.execute("""
    INSERT INTO complaints (
        user_id,
        description,
        complaint_type,
        against_authority_id,
        is_confidential,
        category_id,
        cluster_id,
        prediction_confidence
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    RETURNING complaint_id
""", (
    session["user_id"],
    description,
    complaint_type,
    against_authority_id,
    is_confidential,
    category_id,
    cluster_id,
    prediction["score"]
))

            complaint_id = cursor.fetchone()[0]

        conn.commit()
        return jsonify(
            success=True,
            message="Complaint submitted successfully",
            complaint_id=complaint_id,
        ), 201

    except errors.ForeignKeyViolation:
        if conn is not None:
            conn.rollback()
        return jsonify(success=False, message="The selected authority or user no longer exists"), 400
    except Exception:
        if conn is not None:
            conn.rollback()
        current_app.logger.exception("Complaint submission failed")
        return jsonify(success=False, message="Failed to submit complaint"), 500
    finally:
        if conn is not None:
            conn.close()


@complaints.get("/admin")
def admin_complaints():
    if "user_id" not in session:
        return jsonify(
            success=False,
            message="Please login first"
        ), 401

    if session.get("role") != "admin":
        return jsonify(
            success=False,
            message="Access denied"
        ), 403

    conn = None

    try:
        conn = get_connection()

        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT
                    c.complaint_id,
                    c.description,
                    c.complaint_type,
                    c.status,
                    c.category_id,
                    c.cluster_id,
                    c.is_confidential,
                    c.created_at,
                    target.name,
                    assigned.name,
                    cat.category_name,
                    cl.cluster_label,
                    c.prediction_confidence

                FROM complaints AS c

                LEFT JOIN authorities AS target
                    ON c.against_authority_id = target.authority_id

                LEFT JOIN authorities AS assigned
                    ON c.assigned_authority_id = assigned.authority_id

                LEFT JOIN categories AS cat
                    ON c.category_id = cat.category_id

                LEFT JOIN clusters AS cl
                    ON c.cluster_id = cl.cluster_id

                ORDER BY c.complaint_id DESC
            """)

            rows = cursor.fetchall()

        return jsonify(success=True, complaints=[
            {
                "complaint_id": row[0],
                "description": row[1],
                "complaint_type": row[2],
                "status": row[3],
                "category_id": row[4],
                "cluster_id": row[5],
                "is_confidential": row[6],
                "created_at": row[7].isoformat() if row[7] else None,
                "authority_name": row[8],
                "assigned_authority_name": row[9],
                "category_name": row[10],
                "cluster_label": row[11],
                "prediction_confidence": row[12]
            }
            for row in rows
        ])

    except Exception:
        current_app.logger.exception(
            "Could not load admin complaints"
        )

        return jsonify(
            success=False,
            message="Could not load complaints"
        ), 500

    finally:
        if conn is not None:
            conn.close()

@complaints.delete("/<int:complaint_id>")
def delete_complaint(complaint_id):
    denied = student_required()
    if denied:
        return denied

    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            # Check ownership and delete in the same SQL statement.
            cursor.execute("""
                DELETE FROM complaints
                WHERE complaint_id = %s AND user_id = %s
                RETURNING complaint_id
            """, (complaint_id, session["user_id"]))
            if cursor.fetchone() is None:
                conn.rollback()
                return jsonify(
                    success=False,
                    message="Complaint not found"
                ), 404

        conn.commit()
        return jsonify(success=True, message="Complaint deleted successfully")

    except errors.ForeignKeyViolation:
        if conn is not None:
            conn.rollback()
        return jsonify(
            success=False,
            message="This complaint cannot be deleted because it has related records."
        ), 409
    except Exception:
        if conn is not None:
            conn.rollback()
        current_app.logger.exception("Complaint deletion failed")
        return jsonify(success=False, message="Failed to delete complaint"), 500
    finally:
        if conn is not None:
            conn.close()
