import asyncio
from datetime import datetime, timezone

from flask import Blueprint, jsonify, request

from app.services.agent_service import get_orchestrator

agent_bp = Blueprint("agent", __name__)


@agent_bp.route("/query", methods=["POST"])
def query():
    try:
        data = request.get_json()
        if not data or "query" not in data:
            return jsonify({"error": "Query field is required"}), 400

        user_query = data["query"]
        thread_id = data.get("thread_id", "default")

        orch = get_orchestrator()
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(orch.process_query(user_query, thread_id))
        loop.close()

        return jsonify(
            {
                "query": user_query,
                "response": result.get("final_response", "No response generated"),
                "thread_id": thread_id,
                "details": {
                    "sql_results": result.get("sql_results"),
                    "recommendations": result.get("recommendations"),
                    "vector_results": result.get("vector_results"),
                    "messages": result.get("messages", []),
                },
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@agent_bp.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        if not data or "message" not in data:
            return jsonify({"error": "Message field is required"}), 400

        message = data["message"]
        session_id = data.get("session_id", "default_session")

        orch = get_orchestrator()
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(orch.process_query(message, session_id))
        loop.close()

        return jsonify(
            {
                "message": result.get(
                    "final_response",
                    "I apologize, but I encountered an issue processing your request.",
                ),
                "session_id": session_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
    except Exception as e:
        return jsonify(
            {
                "error": "An error occurred processing your request",
                "details": str(e),
            }
        ), 500
