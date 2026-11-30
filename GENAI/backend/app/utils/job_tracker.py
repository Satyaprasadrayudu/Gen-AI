"""Simple in-memory job status tracker for background tasks."""

import threading
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

_jobs: Dict[str, dict] = {}
_lock = threading.Lock()


def create_job(job_type: str, metadata: Optional[Dict[str, Any]] = None) -> str:
    """Create a new job and return its ID."""
    job_id = str(uuid.uuid4())
    with _lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "job_type": job_type,
            "status": "pending",
            "progress": 0,
            "message": "Queued",
            "result": None,
            "error": None,
            "created_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
            **(metadata or {}),
        }
    return job_id


def update_job(job_id: str, **kwargs: Any) -> None:
    """Update fields on an existing job."""
    with _lock:
        if job_id in _jobs:
            _jobs[job_id].update(kwargs)
            _jobs[job_id]["updated_at"] = datetime.utcnow().isoformat()


def get_job(job_id: str) -> Optional[dict]:
    """Return the job dict or None if not found."""
    return _jobs.get(job_id)


def list_jobs(job_type: Optional[str] = None) -> List[dict]:
    """Return all jobs, optionally filtered by job_type, newest first."""
    with _lock:
        jobs = list(_jobs.values())
    if job_type:
        jobs = [j for j in jobs if j.get("job_type") == job_type]
    return sorted(jobs, key=lambda j: j["created_at"], reverse=True)
