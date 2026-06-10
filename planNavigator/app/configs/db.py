import sqlalchemy
import pg8000
from sqlalchemy import create_engine
from google.cloud.sql.connector import Connector, IPTypes

from app.configs.setting_env import (
    DATABASE_URL,
    DB_HOST,
    DB_MAX_OVERFLOW,
    DB_NAME,
    DB_PASSWORD,
    DB_POOL_RECYCLE,
    DB_POOL_SIZE,
    DB_POOL_TIMEOUT,
    DB_PORT,
    DB_USER,
    INSTANCE_CONNECTION_NAME,
    PRIVATE_IP,
)

_engine = None
_connector = None


def get_engine() -> sqlalchemy.engine.Engine:
    """Return a (cached) SQLAlchemy engine.

    Connection strategy priority:
    1. ``DATABASE_URL`` env var – direct URL (local dev or any reachable host).
    2. ``INSTANCE_CONNECTION_NAME`` env var – Cloud SQL Python Connector (Cloud Run).
    3. Fallback – manual host / port construction.
    """
    global _engine, _connector

    if _engine is not None:
        return _engine

    if DATABASE_URL:
        _engine = create_engine(DATABASE_URL)
        return _engine

    if INSTANCE_CONNECTION_NAME:
        ip_type = IPTypes.PRIVATE if PRIVATE_IP else IPTypes.PUBLIC
        _connector = Connector(refresh_strategy="LAZY")

        def getconn() -> pg8000.dbapi.Connection:
            return _connector.connect(
                INSTANCE_CONNECTION_NAME,
                "pg8000",
                user=DB_USER,
                password=DB_PASSWORD,
                db=DB_NAME,
                ip_type=ip_type,
            )

        _engine = sqlalchemy.create_engine(
            "postgresql+pg8000://",
            creator=getconn,
            pool_size=DB_POOL_SIZE,
            max_overflow=DB_MAX_OVERFLOW,
            pool_timeout=DB_POOL_TIMEOUT,
            pool_recycle=DB_POOL_RECYCLE,
        )
        return _engine

    # Fallback: direct host / port
    db_url = f"postgresql+pg8000://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    _engine = create_engine(db_url)
    return _engine
