"""Background jobs status router.

Prefix: /api/jobs  (set in main.py)
"""

from fastapi import APIRouter, HTTPException
from typing import Optional

from app.utils.job_tracker import get_job, list_jobs

router = APIRouter()


@router.get("/", summary="List all background jobs")
def list_all_jobs(job_type: Optional[str] = None):
    """Return all tracked background jobs, optionally filtered by job_type."""
    return list_jobs(job_type)


@router.get("/{job_id}", summary="Get a specific job by ID")
def get_job_status(job_id: str):
    """Return the status of a single background job."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job
