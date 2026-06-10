from flask import jsonify

from app.apis.routes.agent import agent_bp
from app.apis.routes.auth import auth_bp
from app.apis.routes.configs import configs_bp
from app.apis.routes.default import default_bp
from app.apis.routes.role import role_bp


def register_routes(app) -> None:
    """Register all API blueprints and application-level error handlers."""
    app.register_blueprint(default_bp)
    app.register_blueprint(agent_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(role_bp)
    app.register_blueprint(configs_bp)

    @app.errorhandler(404)
    def not_found(error):
        return jsonify({"error": "Endpoint not found"}), 404

    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({"error": "Internal server error"}), 500
