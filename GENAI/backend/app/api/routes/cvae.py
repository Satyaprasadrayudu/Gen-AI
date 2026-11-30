"""CVAE training, generation and management routes.

Prefix: /api/cvae  (set in main.py)
"""

import csv
import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import SessionLocal, get_db
from app.ml.cvae.generate import generate_sequences
from app.ml.cvae.train import train_cvae
from app.models.cvae_run import CVAERun, GeneratedSequence
from app.schemas.cvae import (
    CVAERunCreate,
    CVAERunRead,
    GenerateRequest,
    GeneratedSequenceRead,
)
from app.utils import job_tracker

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_sequences(dataset_id: int):
    """Load sequences.npz and return (sequences, labels, label_map) or raise."""
    seq_path = (
        Path(settings.storage_dir(f"extracted/{dataset_id}")) / "sequences.npz"
    )
    if not seq_path.exists():
        raise FileNotFoundError(
            f"sequences.npz not found for dataset {dataset_id}. "
            "Run POST /api/motion/prepare first."
        )
    data = np.load(str(seq_path), allow_pickle=True)
    sequences = data["sequences"]
    labels = data["labels"]

    label_map: dict = {}
    if "label_map" in data:
        raw_map = data["label_map"]
        if isinstance(raw_map, np.ndarray) and raw_map.ndim == 0:
            raw_map = raw_map.item()
        if isinstance(raw_map, str):
            try:
                label_map = json.loads(raw_map)
            except Exception:
                pass
        elif isinstance(raw_map, dict):
            label_map = raw_map
        elif isinstance(raw_map, (list, np.ndarray)):
            for entry in raw_map:
                parts = str(entry).split(":", 1)
                if len(parts) == 2:
                    label_map[parts[0]] = int(parts[1])

    if not label_map and len(labels) > 0:
        unique = sorted(np.unique(labels).tolist())
        label_map = {f"class_{i}": i for i in unique}

    return sequences, labels, label_map


def _extract_labels_from_run(run: CVAERun) -> List[str]:
    """Inspect checkpoint or sequences to return available activity labels."""
    labels: List[str] = []
    if run.checkpoint_path and Path(run.checkpoint_path).exists():
        try:
            ckpt = torch.load(run.checkpoint_path, map_location="cpu")
            metadata = ckpt.get("metadata", {})
            if "label_map" in metadata and metadata["label_map"]:
                return sorted(list(metadata["label_map"].keys()))
        except Exception:
            pass
    # Fallback to dataset sequences.npz
    try:
        _, _, lm = _load_sequences(run.dataset_id)
        if lm:
            return sorted(list(lm.keys()))
    except Exception:
        pass
    return labels


# ---------------------------------------------------------------------------
# Background CVAE training
# ---------------------------------------------------------------------------

def _run_cvae_training(job_id: str, run_id: int) -> None:
    """Background thread: train CVAE, update DB and job tracker."""
    db: Session = SessionLocal()
    try:
        job_tracker.update_job(job_id, status="running", message="Loading sequences…")

        run = db.query(CVAERun).filter(CVAERun.id == run_id).first()
        if not run:
            raise ValueError(f"CVAERun {run_id} not found")

        run.status = "running"
        run.started_at = datetime.utcnow()
        db.commit()

        sequences, labels, label_map = _load_sequences(run.dataset_id)

        if not label_map:
            # Fallback: derive label_map from unique label indices
            unique = sorted(np.unique(labels).tolist())
            label_map = {f"class_{i}": i for i in unique}

        job_tracker.update_job(job_id, message="Training CVAE…", progress=5)

        checkpoint_dir = str(settings.storage_dir(f"checkpoints/{run_id}"))

        def _progress(info: dict) -> None:
            job_tracker.update_job(
                job_id,
                progress=info.get("percent", 0),
                message=f"Epoch {info['epoch']}/{info['total_epochs']} — "
                        f"train_loss={info.get('train_total', 0):.4f} "
                        f"val_loss={info.get('val_total', 0):.4f}",
            )

        result = train_cvae(
            sequences=sequences,
            labels=labels.astype(np.int64),
            label_map=label_map,
            checkpoint_dir=checkpoint_dir,
            run_name=run.name,
            latent_dim=run.latent_dim,
            hidden_dim=run.hidden_dim,
            epochs=run.epochs,
            batch_size=run.batch_size,
            learning_rate=run.learning_rate,
            beta=run.beta,
            random_seed=run.random_seed,
            progress_callback=_progress,
        )

        run.status = "done"
        run.best_val_loss = result["best_val_loss"]
        run.final_train_loss = result["final_train_loss"]
        run.final_val_loss = result["final_val_loss"]
        run.training_history = json.dumps(result["training_history"])
        run.checkpoint_path = result["best_checkpoint_path"]
        run.num_classes = result["num_classes"]
        run.completed_at = datetime.utcnow()
        db.commit()

        job_tracker.update_job(
            job_id,
            status="done",
            progress=100,
            message="CVAE training complete",
            result={
                "run_id": run_id,
                "best_val_loss": result["best_val_loss"],
                "checkpoint_path": result["best_checkpoint_path"],
            },
        )
        logger.info("CVAE training complete for run %d", run_id)

    except Exception as exc:
        logger.exception("CVAE training failed for run %d", run_id)
        db.rollback()
        try:
            run = db.query(CVAERun).filter(CVAERun.id == run_id).first()
            if run:
                run.status = "failed"
                run.error_message = str(exc)
                run.completed_at = datetime.utcnow()
                db.commit()
        except Exception:
            pass
        job_tracker.update_job(
            job_id,
            status="failed",
            message="CVAE training failed",
            error=str(exc),
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/train", summary="Start CVAE training (background job)")
def start_training(payload: CVAERunCreate, db: Session = Depends(get_db)):
    """
    Create a CVAERun record and launch background CVAE training.
    Returns {job_id, run_id}.
    """
    # Validate sequences exist
    seq_path = (
        Path(settings.storage_dir(f"extracted/{payload.dataset_id}")) / "sequences.npz"
    )
    if not seq_path.exists():
        raise HTTPException(
            status_code=422,
            detail="Prepared sequences not found for this dataset. "
                   "Run POST /api/motion/prepare first.",
        )

    run = CVAERun(
        dataset_id=payload.dataset_id,
        name=payload.name,
        latent_dim=payload.latent_dim,
        sequence_length=payload.sequence_length,
        epochs=payload.epochs,
        batch_size=payload.batch_size,
        learning_rate=payload.learning_rate,
        beta=payload.beta,
        random_seed=payload.random_seed,
        hidden_dim=payload.hidden_dim,
        status="pending",
    )
    db.add(run)
    try:
        db.commit()
        db.refresh(run)
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc

    job_id = job_tracker.create_job(
        job_type="cvae_training",
        metadata={"run_id": run.id, "dataset_id": payload.dataset_id},
    )

    thread = threading.Thread(
        target=_run_cvae_training,
        args=(job_id, run.id),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id, "run_id": run.id}


@router.get("/runs", response_model=List[CVAERunRead], summary="List all CVAE runs")
def list_runs(dataset_id: Optional[int] = None, db: Session = Depends(get_db)):
    """Return all CVAE training runs, optionally filtered by dataset_id."""
    q = db.query(CVAERun).order_by(CVAERun.created_at.desc())
    if dataset_id is not None:
        q = q.filter(CVAERun.dataset_id == dataset_id)
    runs = q.all()
    out = []
    for r in runs:
        item = CVAERunRead.model_validate(r)
        item.available_labels = _extract_labels_from_run(r)
        out.append(item)
    return out


@router.get("/runs/{run_id}", response_model=CVAERunRead, summary="Get a single CVAE run")
def get_run(run_id: int, db: Session = Depends(get_db)):
    """Return a single CVAE run including its training history."""
    run = db.query(CVAERun).filter(CVAERun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="CVAERun not found")
    item = CVAERunRead.model_validate(run)
    item.available_labels = _extract_labels_from_run(run)
    return item


@router.get("/runs/{run_id}/labels", summary="Get available activity labels for a CVAE run")
def get_run_labels(run_id: int, db: Session = Depends(get_db)):
    """Return available activity labels and class mapping for a run."""
    run = db.query(CVAERun).filter(CVAERun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="CVAERun not found")
    labels = _extract_labels_from_run(run)
    return {
        "run_id": run_id,
        "labels": labels,
    }


@router.delete("/runs/{run_id}", status_code=204, summary="Delete a CVAE run")
def delete_run(run_id: int, db: Session = Depends(get_db)):
    """Delete a CVAERun and its checkpoint file."""
    run = db.query(CVAERun).filter(CVAERun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="CVAERun not found")

    checkpoint_path = run.checkpoint_path
    try:
        db.delete(run)
        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc

    if checkpoint_path:
        p = Path(checkpoint_path)
        if p.exists():
            try:
                p.unlink()
            except OSError:
                logger.warning("Could not delete checkpoint: %s", checkpoint_path)


@router.post("/generate", summary="Generate synthetic motion sequences from a trained CVAE")
def generate(payload: GenerateRequest, db: Session = Depends(get_db)):
    """
    Generate synthetic motion sequences using a trained CVAE checkpoint.
    Saves NPZ + CSV, creates a GeneratedSequence record.
    Returns the record plus a preview of the first generated sequence.
    """
    run = db.query(CVAERun).filter(CVAERun.id == payload.cvae_run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="CVAERun not found")
    if run.status != "done":
        raise HTTPException(
            status_code=422,
            detail=f"CVAERun is not complete (status={run.status}). Train the model first.",
        )
    if not run.checkpoint_path or not Path(run.checkpoint_path).exists():
        raise HTTPException(status_code=422, detail="Checkpoint file not found on disk")

    try:
        result = generate_sequences(
            checkpoint_path=run.checkpoint_path,
            activity_label=payload.activity_label,
            n_samples=payload.n_samples,
            temperature=payload.temperature,
            random_seed=payload.random_seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=f"Generation error: {exc}") from exc

    sequences_flat: np.ndarray = result["sequences_flat"]  # [n, input_dim]
    validation = result["validation"]

    # Save NPZ
    gen_dir = settings.storage_dir(f"generated/{run.id}")
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    npz_path = gen_dir / f"{payload.activity_label}_{ts}.npz"
    csv_path = gen_dir / f"{payload.activity_label}_{ts}.csv"

    np.savez(
        str(npz_path),
        sequences=sequences_flat,
        label=np.array(payload.activity_label),
        label_idx=np.array(result["label_idx"]),
        random_seed=np.array(payload.random_seed if payload.random_seed is not None else -1),
    )

    # Save CSV (flat rows)
    with open(str(csv_path), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([f"feature_{i}" for i in range(sequences_flat.shape[1])])
        for row in sequences_flat:
            writer.writerow(row.tolist())

    # Infer sequence_length and latent_dim from run record
    seq_len = run.sequence_length
    latent_dim = run.latent_dim

    gen_rec = GeneratedSequence(
        cvae_run_id=run.id,
        activity_label=payload.activity_label,
        count=payload.n_samples,
        sequence_length=seq_len,
        latent_dim=latent_dim,
        random_seed=payload.random_seed,
        npz_path=str(npz_path),
        csv_path=str(csv_path),
        validation_passed=validation["passed"],
        validation_notes=validation["notes"],
    )
    db.add(gen_rec)
    try:
        db.commit()
        db.refresh(gen_rec)
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to save GeneratedSequence record")
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc

    # Preview: first sequence (first row of sequences_flat)
    preview = sequences_flat[0].tolist() if len(sequences_flat) > 0 else []

    # Reshape preview into frames of 33 landmarks with 3 coords for the frontend skeleton viewer
    preview_sequence = []
    if len(sequences_flat) > 0:
        flat_first = sequences_flat[0]
        # input_dim = seq_len * 33 * 3
        # Attempt reshape if dimensions align
        if len(flat_first) % (33 * 3) == 0:
            calc_len = len(flat_first) // (33 * 3)
            reshaped = flat_first.reshape(calc_len, 33, 3)
            for f in range(calc_len):
                frame_lms = []
                for lm in range(33):
                    frame_lms.append({
                        "x": float(reshaped[f, lm, 0]),
                        "y": float(reshaped[f, lm, 1]),
                        "z": float(reshaped[f, lm, 2]),
                    })
                preview_sequence.append(frame_lms)

    return {
        "generated_sequence": GeneratedSequenceRead.model_validate(gen_rec),
        "validation": validation,
        "preview_first_sequence_flat": preview,
        "preview_sequence": preview_sequence,
        "label": payload.activity_label,
        "count": payload.n_samples,
        "label_map": result["label_map"],
    }


@router.get("/generated", summary="List all generated sequence batches")
def list_generated(db: Session = Depends(get_db)):
    """Return all GeneratedSequence batch records."""
    records = db.query(GeneratedSequence).order_by(GeneratedSequence.created_at.desc()).all()
    return [GeneratedSequenceRead.model_validate(r) for r in records]


@router.get("/generated/{gen_id}", summary="Get a generated sequence batch with preview")
def get_generated(gen_id: int, db: Session = Depends(get_db)):
    """Return a GeneratedSequence record plus a data preview."""
    rec = db.query(GeneratedSequence).filter(GeneratedSequence.id == gen_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="GeneratedSequence not found")

    preview: Optional[List] = None
    if rec.npz_path and Path(rec.npz_path).exists():
        try:
            data = np.load(rec.npz_path, allow_pickle=False)
            seqs = data["sequences"]
            preview = seqs[0].tolist() if len(seqs) > 0 else []
        except Exception:
            pass

    return {
        "record": GeneratedSequenceRead.model_validate(rec),
        "preview_first_sequence_flat": preview,
    }


@router.get("/generated/{gen_id}/download/npz", summary="Download generated sequence NPZ")
def download_generated_npz(gen_id: int, db: Session = Depends(get_db)):
    """FileResponse for generated sequence NPZ archive."""
    rec = db.query(GeneratedSequence).filter(GeneratedSequence.id == gen_id).first()
    if not rec or not rec.npz_path or not Path(rec.npz_path).exists():
        raise HTTPException(status_code=404, detail="Generated NPZ file not found on disk")
    return FileResponse(
        path=rec.npz_path,
        media_type="application/octet-stream",
        filename=Path(rec.npz_path).name,
    )


@router.get("/generated/{gen_id}/download/csv", summary="Download generated sequence CSV")
def download_generated_csv(gen_id: int, db: Session = Depends(get_db)):
    """FileResponse for generated sequence CSV file."""
    rec = db.query(GeneratedSequence).filter(GeneratedSequence.id == gen_id).first()
    if not rec or not rec.csv_path or not Path(rec.csv_path).exists():
        raise HTTPException(status_code=404, detail="Generated CSV file not found on disk")
    return FileResponse(
        path=rec.csv_path,
        media_type="text/csv",
        filename=Path(rec.csv_path).name,
    )
