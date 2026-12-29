from flask import Blueprint, request, jsonify, session
from backend.db import get_connection
from contextlib import closing
from psycopg2 import IntegrityError

auth = Blueprint("auth", __name__)


# New user registration
@auth.route("/register", methods=["POST"])
def register():

    data = request.get_json(silent=True) or {}

    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")
    phone = data.get("phone") or None

    if not name or not email or not password:
        return jsonify({
            "success": False,
            "message": "Fill all required fields"
        }), 400

    if len(password) < 8 or len(password.encode("utf-8")) > 72:
        return jsonify({
            "success": False,
            "message": "Use a password of at least 8 characters"
        }), 400

    try:
        with closing(get_connection()) as conn:
            with conn:
                with conn.cursor() as cursor:

                    cursor.execute("""
                        INSERT INTO users
                        (name, email, password_hash, phone, role, is_active)
                        VALUES (
                            %s, %s,
                            crypt(%s, gen_salt('bf', 12)),
                            %s, 'user', TRUE
                        )
                    """, (name, email, password, phone))

        return jsonify({
            "success": True,
            "message": "Registration successful"
        }), 201

    except IntegrityError:
        return jsonify({
            "success": False,
            "message": "Email already registered or invalid user details"
        }), 409


# Login for both admin and user
@auth.route("/login", methods=["POST"])
def login():

    data = request.get_json(silent=True) or {}

    email = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if not email or not password:
        return jsonify({
            "success": False,
            "message": "Enter email and password"
        }), 400

    with closing(get_connection()) as conn:
        with conn.cursor() as cursor:

            cursor.execute("""
                SELECT user_id, name, email, role
                FROM users
                WHERE email = %s
                AND password_hash = crypt(%s, password_hash)
                AND is_active = TRUE
            """, (email, password))

            user = cursor.fetchone()

    if user is None:
        return jsonify({
            "success": False,
            "message": "Invalid email or password"
        }), 401

    session.clear()

    session["user_id"] = user[0]
    session["name"] = user[1]
    session["role"] = user[3]

    return jsonify({
        "success": True,
        "message": "Login successful",
        "user_id": user[0],
        "name": user[1],
        "email": user[2],
        "role": user[3]
    })


# Logout
@auth.route("/logout", methods=["POST"])
def logout():

    if not request.is_json:
        return jsonify({"message": "Invalid request"}), 400

    session.clear()

    return jsonify({
        "success": True,
        "message": "Logout successful"
    })


# Get current logged-in user
@auth.route("/me", methods=["GET"])
def current_user():

    if "user_id" not in session:
        return jsonify({
            "authenticated": False
        }), 401

    return jsonify({
        "authenticated": True,
        "user_id": session["user_id"],
        "name": session["name"],
        "role": session["role"]
    })