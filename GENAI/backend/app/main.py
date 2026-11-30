"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from app.core.config import settings
from app.core.database import init_db, check_db_connection

# Import routers
from app.api.routes import (
    datasets, videos, pose, motion, cvae, augmentation,
    evaluation, experiments, assistant, jobs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info("MotionAugment AI backend starting up...")

    # Ensure storage directories exist
    for subdir in ["uploads", "extracted", "generated", "checkpoints", "experiments"]:
        settings.storage_dir(subdir)

    # Initialize database
    db_ok = check_db_connection()
    if db_ok:
        init_db()
        logger.info("Database connected and initialized.")
    else:
        logger.warning(
            "Cannot connect to MySQL. Database features will be unavailable. "
            "Check your .env configuration."
        )

    yield  # App runs

    logger.info("MotionAugment AI backend shutting down.")


app = FastAPI(
    title="MotionAugment AI",
    description=(
        "GenAI-Powered Athlete Motion Data Augmentation & Robustness Platform. "
        "Uses a Conditional Variational Autoencoder (CVAE) to generate synthetic "
        "motion sequences from athlete sports videos."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount storage for file serving (extracted previews, etc.)
storage_path = Path(settings.STORAGE_ROOT)
if storage_path.exists():
    app.mount("/storage", StaticFiles(directory=str(storage_path)), name="storage")

# Include routers
app.include_router(datasets.router, prefix="/api/datasets", tags=["Datasets"])
app.include_router(videos.router, prefix="/api/videos", tags=["Videos"])
app.include_router(pose.router, prefix="/api/pose", tags=["Pose Extraction"])
app.include_router(motion.router, prefix="/api/motion", tags=["Motion Sequences"])
app.include_router(cvae.router, prefix="/api/cvae", tags=["CVAE Generation"])
app.include_router(augmentation.router, prefix="/api/augmentation", tags=["Augmentation"])
app.include_router(evaluation.router, prefix="/api/evaluation", tags=["ML Evaluation"])
app.include_router(experiments.router, prefix="/api/experiments", tags=["Experiments"])
app.include_router(assistant.router, prefix="/api/assistant", tags=["Gemini Assistant"])
app.include_router(jobs.router, prefix="/api/jobs", tags=["Background Jobs"])


@app.get("/", tags=["Health"])
def root():
    return {
        "app": "MotionAugment AI",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/api/health", tags=["Health"])
def health():
    db_ok = check_db_connection()
    return {
        "status": "healthy" if db_ok else "degraded",
        "database": "connected" if db_ok else "disconnected",
        "storage": str(settings.storage_path),
    }

