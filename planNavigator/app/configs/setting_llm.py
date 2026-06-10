import vertexai
from google.cloud import dlp_v2
from langchain_google_genai import ChatGoogleGenerativeAI

from app.configs.setting_env import GCP_LOCATION, GCP_PROJECT, GCP_PROJECT_ID, GOOGLE_API_KEY


def init_vertexai() -> None:
    """Initialise the Vertex AI SDK (call once at application startup)."""
    vertexai.init(project=GCP_PROJECT, location=GCP_LOCATION)


def get_llm() -> ChatGoogleGenerativeAI:
    """Return a configured Gemini chat model instance."""
    if not GOOGLE_API_KEY:
        raise ValueError(
            "Google API key not found. Set GOOGLE_API_KEY or GEMINI_API_KEY."
        )
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=GOOGLE_API_KEY)


def get_dlp_client() -> dlp_v2.DlpServiceClient | None:
    """Return a Cloud DLP client, or None if GCP_PROJECT_ID is not configured."""
    if GCP_PROJECT_ID:
        return dlp_v2.DlpServiceClient()
    print("CRITICAL: GCP_PROJECT_ID not set. DLP guardrails are currently BYPASSED.")
    return None
