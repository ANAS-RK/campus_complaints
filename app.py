import os
from pathlib import Path

from dotenv import load_dotenv
from flask import (
    Flask, abort, jsonify, make_response, redirect, render_template,
    send_from_directory, session,
)

from backend.auth import auth
from backend.db import get_connection
from backend.complaints import complaints
from backend.authority_admin import authority_admin

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
load_dotenv()
app = Flask(__name__, static_folder=None, template_folder="frontend")

# Session configuration
app.secret_key = os.environ["SECRET_KEY"]
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Register authentication routes
app.register_blueprint(auth, url_prefix="/api/auth")
app.register_blueprint(
    authority_admin,
    url_prefix="/api/admin/authorities"
)

# Redirect to login page
@app.route("/")
def home():
    return redirect("/login.html")


# Only public pages and their assets can be served without a session.
@app.get("/<filename>")
def frontend(filename):
    if filename not in {"login.html", "register.html", "auth.css", "auth.js", "campus.svg"}:
        abort(404)
    return send_from_directory(FRONTEND_DIR, filename)

app.register_blueprint(
    complaints,
    url_prefix="/api/complaints"
)
# Test database connection
@app.route("/api/test-db")
def test_db():
    try:
        conn = get_connection()
        conn.close()

        return jsonify({
            "success": True,
            "message": "Database connected successfully"
        })

    except Exception:
        app.logger.exception("Database connection failed")

        return jsonify({
            "success": False,
            "message": "Database connection failed"
        }), 500


@app.get("/index.html", defaults={"role": "user"})
@app.get("/admin.html", defaults={"role": "admin"})
def dashboard(role):
    if "user_id" not in session:
        return redirect("/login.html")
    if session.get("role") != role:
        abort(403)

    workspace = "staff" if role == "admin" else "student"
    response = make_response(render_template("index.html", workspace=workspace))
    response.cache_control.no_store = True
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
