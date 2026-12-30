"""Admin-only assignment API. This stage DOES NOT send an email or approve."""
import hmac
import secrets

from flask import Blueprint, current_app, jsonify, request, session
from backend.db import get_connection
from backend.authority_service import load_case, load_authorities, authority_options

authority_admin = Blueprint("authority_admin", __name__)


@authority_admin.after_request
def no_store(response):
    response.headers["Cache-Control"] = "no-store"
    return response


def admin_required():
    if "user_id" not in session:
        return jsonify(success=False, message="Please login first"), 401
    if session.get("role") != "admin":
        return jsonify(success=False, message="Access denied"), 403
    return None


def get_options(cursor, case):
    configured = current_app.config.get("INDEPENDENT_REVIEWER_IDS", ())
    return authority_options(case, load_authorities(cursor), configured)


@authority_admin.get("/<int:complaint_id>/authority-options")
def options(complaint_id):
    denied = admin_required()
    if denied:
        return denied
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            case = load_case(cursor, complaint_id)
            if case is None:
                return jsonify(success=False, message="Complaint not found"), 404
            result = get_options(cursor, case)
        token = session.get("authority_assignment_csrf")
        if not token:
            token = secrets.token_urlsafe(32)
            session["authority_assignment_csrf"] = token
        return jsonify(success=True, csrf_token=token, **result)
    except Exception:
        current_app.logger.error("Could not load authority options")
        return jsonify(success=False, message="Could not load authority options"), 500
    finally:
        if conn is not None:
            conn.close()


@authority_admin.post("/<int:complaint_id>/assign-authority")
def assign_authority(complaint_id):
    denied = admin_required()
    if denied:
        return denied
    token = request.headers.get("X-CSRF-Token", "")
    expected = session.get("authority_assignment_csrf", "")
    if not expected or not hmac.compare_digest(token.encode(), expected.encode()):
        return jsonify(success=False, message="Invalid request token. Reopen the complaint."), 403
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(success=False, message="Invalid request"), 400
    selected = data.get("authority_id")
    if type(selected) is not int or not 0 < selected <= 2147483647:
        return jsonify(success=False, message="Select a valid authority"), 400

    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            case = load_case(cursor, complaint_id, lock=True)
            if case is None:
                return jsonify(success=False, message="Complaint not found"), 404
            result = get_options(cursor, case)
            if not result["can_assign"]:
                return jsonify(success=False, message="This complaint is not open for assignment"), 409
            allowed = {a["authority_id"]: a for a in result["options"]}
            if selected not in allowed:
                return jsonify(success=False, message="The selected authority is not eligible"), 400
            if result["confidential"] and data.get("conflict_checked") is not True:
                return jsonify(success=False, message="Confirm that the reviewer has no conflict of interest"), 400
            cursor.execute("""
                UPDATE complaints
                SET assigned_authority_id = %s,
                    reviewed_by = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE complaint_id = %s
                RETURNING status
            """, (selected, session["user_id"], complaint_id))
            status = cursor.fetchone()[0]
        conn.commit()
        return jsonify(success=True, assigned_authority=allowed[selected],
                       status=status, message="Authority selected. No approval email has been sent.")
    except Exception:
        if conn is not None:
            conn.rollback()
        current_app.logger.error("Could not assign authority")
        return jsonify(success=False, message="Could not assign authority"), 500
    finally:
        if conn is not None:
            conn.close()
