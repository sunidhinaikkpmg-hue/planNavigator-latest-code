import os

from dotenv import load_dotenv

load_dotenv()

# GCP / Vertex AI
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCP_PROJECT = os.getenv("GCP_PROJECT_ID", "adv-lighthouse-plnv")
GCP_LOCATION = os.getenv("GCP_LOCATION", "us-central1")

# LLM keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

# Database – primary URL takes precedence over Cloud SQL connector
DATABASE_URL = os.getenv("DATABASE_URL")
INSTANCE_CONNECTION_NAME = os.getenv("INSTANCE_CONNECTION_NAME")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "postgres")
PRIVATE_IP = os.getenv("PRIVATE_IP")

# Connection pool tuning
DB_POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "5"))
DB_MAX_OVERFLOW = int(os.getenv("DB_MAX_OVERFLOW", "2"))
DB_POOL_TIMEOUT = int(os.getenv("DB_POOL_TIMEOUT", "30"))
DB_POOL_RECYCLE = int(os.getenv("DB_POOL_RECYCLE", "1800"))

# Vector search / RAG
VECTOR_INDEX_ENDPOINT = os.getenv(
    "VECTOR_INDEX_ENDPOINT",
    "projects/127510819679/locations/us-central1/indexEndpoints/3776015399875772416",
)
VECTOR_BUCKET = os.getenv("VECTOR_BUCKET", "plnv-vector-bucket")
VECTOR_METADATA_FILE = os.getenv(
    "VECTOR_METADATA_FILE",
    "metadata/metadata_20260512_060948.json",
)

# Server
PORT = int(os.getenv("PORT", "8080"))
