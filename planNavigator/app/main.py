from flask import Flask

from app.apis.middleware import register_middleware
from app.apis.route import register_routes


def create_app() -> Flask:
    """Application factory."""
    flask_app = Flask(__name__)
    register_middleware(flask_app)
    register_routes(flask_app)
    return flask_app


# WSGI-compatible instance used by gunicorn / Cloud Run
app = create_app()

if __name__ == "__main__":
    from app.configs.setting_env import PORT
    from app.services.agent_service import get_orchestrator

    print("Initializing Plan Navigator API...")
    get_orchestrator()
    print("Initialization complete!")

    app.run(host="0.0.0.0", port=PORT, debug=False)
