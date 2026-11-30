"""Database engine, session, and base for SQLAlchemy ORM."""

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from sqlalchemy.exc import OperationalError
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


def _make_engine():
    db_url = settings.database_url
    if "sqlite" in db_url:
        return create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            echo=(settings.APP_ENV == "development"),
        )
    return create_engine(
        db_url,
        pool_pre_ping=True,
        pool_recycle=3600,
        echo=(settings.APP_ENV == "development"),
    )


engine = _make_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    """FastAPI dependency — yields a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create all tables. Call at application startup."""
    # Import all models so SQLAlchemy discovers them
    from app.models import dataset, video, pose, motion, cvae_run, experiment  # noqa: F401

    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created/verified.")
    except OperationalError as e:
        logger.error(
            "Cannot connect to MySQL. Ensure MySQL is running and .env credentials are correct.\n%s",
            e,
        )


def check_db_connection() -> bool:
    """Returns True if the database is reachable."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False

