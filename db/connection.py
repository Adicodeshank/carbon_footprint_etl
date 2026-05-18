# =============================================================================
# db/connection.py — Database connection using SQLAlchemy
# =============================================================================

import os
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv
import logging

load_dotenv()
logger = logging.getLogger(__name__)


def get_engine():
    """
    Build and return a SQLAlchemy engine from .env credentials.
    """
    host     = os.getenv("DB_HOST", "localhost")
    port     = os.getenv("DB_PORT", "5432")
    name     = os.getenv("DB_NAME", "carbon_etl")
    user     = os.getenv("DB_USER", "postgres")
    password = os.getenv("DB_PASSWORD", "")

    url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{name}"

    engine = create_engine(
        url,
        pool_pre_ping=True,   # drops stale connections automatically
        echo=False,           # set True to log every SQL statement
    )

    logger.info(f"Database engine created — {host}:{port}/{name}")
    return engine


def get_session(engine=None):
    """
    Return a SQLAlchemy Session bound to the given engine.
    """
    if engine is None:
        engine = get_engine()
    Session = sessionmaker(bind=engine)
    return Session()


def test_connection():
    """
    Quick connectivity check — prints 'Connection OK' or the error.
    Run directly: python -m db.connection
    """
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("Connection OK")
    except Exception as e:
        print(f"Connection FAILED: {e}")


if __name__ == "__main__":
    test_connection()