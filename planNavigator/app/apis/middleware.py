from flask_cors import CORS


def register_middleware(app) -> None:
    """Register all application-level middleware."""
    CORS(app)
