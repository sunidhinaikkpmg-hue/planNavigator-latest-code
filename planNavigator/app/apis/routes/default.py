from flask import Blueprint, jsonify

default_bp = Blueprint("default", __name__)


@default_bp.route("/")
def home():
    return jsonify(
        {
            "message": "Plan Navigator API",
            "endpoints": {
                "/health": "Health check",
                "/query": "POST - Submit a query",
                "/chat": "POST - Chat with conversation memory",
            },
        }
    )


@default_bp.route("/health")
def health():
    return jsonify({"status": "healthy"})
