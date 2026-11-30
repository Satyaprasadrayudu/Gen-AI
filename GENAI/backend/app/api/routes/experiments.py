"""Experiments management API routes."""

import json
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.experiment import Experiment

router = APIRouter()


@router.get("/")
def list_all_experiments(db: Session = Depends(get_db)):
    """List all experiments across datasets."""
    experiments = db.query(Experiment).order_by(Experiment.created_at.desc()).all()
    out = []
    for e in experiments:
        res = e.results[0] if e.results else None
        out.append({
            "id": e.id,
            "dataset_id": e.dataset_id,
            "name": e.name,
            "condition": e.condition,
            "classifier": e.classifier,
            "cvae_run_id": e.cvae_run_id,
            "status": e.status,
            "created_at": e.created_at,
            "completed_at": e.completed_at,
            "accuracy": res.accuracy if res else None,
            "f1_macro": res.f1_macro if res else None,
            "train_samples": res.train_samples if res else None,
            "test_samples": res.test_samples if res else None,
        })
    return out


@router.get("/{exp_id}")
def get_experiment(exp_id: int, db: Session = Depends(get_db)):
    """Get single experiment by ID."""
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    res = exp.results[0] if exp.results else None
    return {
        "id": exp.id,
        "dataset_id": exp.dataset_id,
        "name": exp.name,
        "description": exp.description,
        "condition": exp.condition,
        "classifier": exp.classifier,
        "cvae_run_id": exp.cvae_run_id,
        "status": exp.status,
        "random_seed": exp.random_seed,
        "created_at": exp.created_at,
        "started_at": exp.started_at,
        "completed_at": exp.completed_at,
        "error_message": exp.error_message,
        "results": {
            "accuracy": res.accuracy if res else None,
            "precision_macro": res.precision_macro if res else None,
            "recall_macro": res.recall_macro if res else None,
            "f1_macro": res.f1_macro if res else None,
            "train_samples": res.train_samples if res else None,
            "test_samples": res.test_samples if res else None,
            "confusion_matrix": json.loads(res.confusion_matrix) if (res and res.confusion_matrix) else None,
            "per_class_metrics": json.loads(res.per_class_metrics) if (res and res.per_class_metrics) else None,
            "class_labels": json.loads(res.class_labels) if (res and res.class_labels) else None,
        } if res else None,
    }


@router.delete("/{exp_id}")
def delete_experiment(exp_id: int, db: Session = Depends(get_db)):
    """Delete an experiment and its results."""
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    db.delete(exp)
    db.commit()
    return {"message": "Experiment deleted successfully"}

