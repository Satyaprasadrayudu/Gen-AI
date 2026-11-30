"""ML Evaluation API routes."""

import ast
import json
import logging
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import SessionLocal, get_db
from app.models.cvae_run import CVAERun
from app.models.dataset import Dataset
from app.models.experiment import EvaluationResult, Experiment
from app.schemas.experiment import ExperimentCreate, ExperimentRead
from app.utils.job_tracker import create_job, update_job
from app.ml.classifiers.random_forest import evaluate_random_forest
from app.ml.classifiers.svm import evaluate_svm
from app.ml.cvae.model import CVAE
from app.ml.preprocessing.augmentation import augment_dataset

logger = logging.getLogger(__name__)
router = APIRouter()


def _run_experiment_thread(exp_id: int, job_id: str, payload: dict):
    """Background worker executing the complete 4-condition experiment."""
    db = SessionLocal()
    try:
        update_job(job_id, status="running", progress=10, message="Loading dataset sequences...")
        exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
        if not exp:
            return

        exp.status = "running"
        exp.started_at = datetime.utcnow()
        db.commit()

        dataset_id = payload["dataset_id"]
        condition = payload["condition"]
        classifier_type = payload["classifier"]
        cvae_run_id = payload.get("cvae_run_id")
        random_seed = payload.get("random_seed", 42)

        # 1. Load prepared sequences
        seq_path = Path(settings.STORAGE_ROOT) / "extracted" / str(dataset_id) / "sequences.npz"
        if not seq_path.exists():
            raise FileNotFoundError(f"Prepared sequences not found at {seq_path}. Please run Motion Prep first.")

        data = np.load(str(seq_path), allow_pickle=True)
        sequences = data["sequences"]
        labels = data["labels"]
        splits = data["splits"] if "splits" in data else np.array(["train"] * len(sequences))

        label_map: dict = {}
        if "label_map" in data:
            raw_map = data["label_map"]
            if isinstance(raw_map, np.ndarray) and raw_map.ndim == 0:
                raw_map = raw_map.item()
            if isinstance(raw_map, str):
                try:
                    label_map = json.loads(raw_map)
                except Exception:
                    try:
                        label_map = ast.literal_eval(raw_map)
                    except Exception:
                        pass
            elif isinstance(raw_map, dict):
                label_map = raw_map
            elif isinstance(raw_map, (list, np.ndarray)):
                for entry in raw_map:
                    parts = str(entry).split(":", 1)
                    if len(parts) == 2:
                        try:
                            label_map[parts[0]] = int(parts[1])
                        except Exception:
                            pass

        if label_map:
            class_labels = list(label_map.keys())
        else:
            unique = sorted(np.unique(labels).tolist())
            class_labels = [f"class_{i}" for i in unique]

        train_mask = (splits == "train")
        test_mask = (splits == "test")
        if not test_mask.any() or not train_mask.any():
            # If no explicit test split or all in train, create an untouched 20% test set
            np.random.seed(random_seed)
            n_total = len(sequences)
            indices = np.random.permutation(n_total)
            n_test = max(2, int(0.2 * n_total))
            test_idx, train_idx = indices[:n_test], indices[n_test:]
            X_train_orig = sequences[train_idx]
            y_train_orig = labels[train_idx]
            X_test = sequences[test_idx]
            y_test = labels[test_idx]
        else:
            X_train_orig = sequences[train_mask]
            y_train_orig = labels[train_mask]
            X_test = sequences[test_mask]
            y_test = labels[test_mask]

        update_job(job_id, progress=30, message=f"Assembling data for condition: {condition}...")

        # 2. Assemble training data per experimental condition
        # (CRITICAL: untouched test set is identical for all conditions)
        X_train = X_train_orig.copy()
        y_train = y_train_orig.copy()

        # Traditional augmentation
        if condition in ("original+traditional", "original+traditional+cvae"):
            aug_cfg = payload.get("augmentation_config") or {
                "translate": {"max_shift": 0.05},
                "rotate_2d": {"max_angle_deg": 10.0},
                "add_landmark_noise": {"std": 0.01},
            }
            X_train, y_train = augment_dataset(X_train, y_train, config=aug_cfg, multiplier=1, random_seed=random_seed)

        # CVAE generated synthetic data
        if condition in ("original+cvae", "original+traditional+cvae"):
            if not cvae_run_id:
                raise ValueError("CVAE run ID must be provided for CVAE conditions.")
            run = db.query(CVAERun).filter(CVAERun.id == cvae_run_id).first()
            if not run or not run.checkpoint_path or not Path(run.checkpoint_path).exists():
                raise FileNotFoundError(f"CVAE checkpoint not found for run {cvae_run_id}")

            model, meta = CVAE.load_checkpoint(run.checkpoint_path, device="cpu")
            model.eval()

            # Generate synthetic samples balanced across classes
            synth_seqs = []
            synth_labels = []
            n_synth_per_class = max(5, int(len(X_train_orig) / max(len(class_labels), 1)))
            model_num_classes = meta.get("num_classes", len(class_labels))

            for c_idx, c_name in enumerate(class_labels):
                lbl_idx = c_idx
                if "label_map" in meta and c_name in meta["label_map"]:
                    lbl_idx = meta["label_map"][c_name]
                if lbl_idx >= model_num_classes:
                    lbl_idx = lbl_idx % max(model_num_classes, 1)

                lbl_t = torch.tensor([lbl_idx], dtype=torch.long)
                # Flat generation
                flat_gen = model.generate(lbl_t, n_samples=n_synth_per_class).cpu().numpy()
                # Reshape back to original sequence shape if dimensions match
                expected_flat_len = int(np.prod(X_train_orig.shape[1:]))
                if flat_gen.shape[1] == expected_flat_len:
                    seq_shape = (n_synth_per_class,) + X_train_orig.shape[1:]
                    synth_seqs.append(flat_gen.reshape(seq_shape))
                    synth_labels.append(np.full(n_synth_per_class, c_idx))
                else:
                    logger.warning(
                        "CVAE output dimension %d does not match sequence feature dimension %d; skipping CVAE synth injection.",
                        flat_gen.shape[1], expected_flat_len
                    )

            if synth_seqs:
                synth_X = np.concatenate(synth_seqs, axis=0)
                synth_y = np.concatenate(synth_labels, axis=0)
                X_train = np.concatenate([X_train, synth_X], axis=0)
                y_train = np.concatenate([y_train, synth_y], axis=0)

        update_job(job_id, progress=60, message=f"Training {classifier_type} classifier...")

        # 3. Train & Evaluate Classifier
        # Preprocessing: StandardScaler fitted only on training data (done inside wrapper)
        if classifier_type == "random_forest":
            metrics = evaluate_random_forest(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                class_labels=class_labels,
                random_seed=random_seed,
            )
        elif classifier_type == "svm":
            metrics = evaluate_svm(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                class_labels=class_labels,
                random_seed=random_seed,
            )
        else:
            raise ValueError(f"Unsupported classifier: {classifier_type}")

        update_job(job_id, progress=90, message="Saving evaluation results...")

        # 4. Save results to DB
        eval_result = EvaluationResult(
            experiment_id=exp_id,
            accuracy=metrics["accuracy"],
            precision_macro=metrics["precision_macro"],
            recall_macro=metrics["recall_macro"],
            f1_macro=metrics["f1_macro"],
            train_samples=metrics["train_samples"],
            test_samples=metrics["test_samples"],
            per_class_metrics=json.dumps(metrics["per_class_metrics"]),
            confusion_matrix=json.dumps(metrics["confusion_matrix"]),
            class_labels=json.dumps(metrics["class_labels"]),
        )
        db.add(eval_result)

        exp.status = "done"
        exp.completed_at = datetime.utcnow()
        db.commit()

        update_job(
            job_id,
            status="done",
            progress=100,
            message="Evaluation complete.",
            result={
                "experiment_id": exp_id,
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "train_samples": metrics["train_samples"],
                "test_samples": metrics["test_samples"],
            },
        )
    except Exception as e:
        logger.exception("Experiment failed: %s", e)
        update_job(job_id, status="failed", error=str(e), message="Evaluation failed.")
        try:
            exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
            if exp:
                exp.status = "failed"
                exp.error_message = str(e)
                exp.completed_at = datetime.utcnow()
                db.commit()
        except Exception:
            pass
    finally:
        db.close()


@router.post("/run")
def run_evaluation(req: ExperimentCreate, db: Session = Depends(get_db)):
    """Launch downstream ML evaluation experiment comparing augmentation conditions."""
    dataset = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    valid_conditions = ["original", "original+traditional", "original+cvae", "original+traditional+cvae"]
    if req.condition not in valid_conditions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid condition: '{req.condition}'. Must be one of {valid_conditions}",
        )

    if req.classifier not in ["random_forest", "svm"]:
        raise HTTPException(status_code=400, detail="Classifier must be 'random_forest' or 'svm'")

    exp = Experiment(
        dataset_id=req.dataset_id,
        name=req.name,
        description=req.description,
        condition=req.condition,
        classifier=req.classifier,
        cvae_run_id=req.cvae_run_id,
        augmentation_config=json.dumps(req.augmentation_config) if req.augmentation_config else None,
        hyperparameters=json.dumps(req.hyperparameters) if req.hyperparameters else None,
        random_seed=req.random_seed,
        status="pending",
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)

    payload = req.model_dump()
    job_id = create_job("experiment_evaluation", {"experiment_id": exp.id, "dataset_id": req.dataset_id})

    thread = threading.Thread(
        target=_run_experiment_thread,
        args=(exp.id, job_id, payload),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id, "experiment_id": exp.id}


@router.get("/experiments")
def list_experiments(dataset_id: int = None, db: Session = Depends(get_db)):
    """List experiments, optionally filtered by dataset."""
    q = db.query(Experiment)
    if dataset_id:
        q = q.filter(Experiment.dataset_id == dataset_id)
    experiments = q.order_by(Experiment.created_at.desc()).all()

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
            "accuracy": res.accuracy if res else None,
            "f1_macro": res.f1_macro if res else None,
            "train_samples": res.train_samples if res else None,
            "test_samples": res.test_samples if res else None,
        })
    return out


@router.get("/experiments/{exp_id}")
def get_experiment_detail(exp_id: int, db: Session = Depends(get_db)):
    """Get full details and metrics for an experiment."""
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


@router.get("/compare")
def compare_experiments(ids: str, db: Session = Depends(get_db)):
    """Compare multiple completed experiments side by side."""
    exp_ids = [int(i.strip()) for i in ids.split(",") if i.strip().isdigit()]
    if not exp_ids:
        raise HTTPException(status_code=400, detail="Provide comma-separated experiment IDs")

    experiments = db.query(Experiment).filter(Experiment.id.in_(exp_ids)).all()
    out = []
    for exp in experiments:
        res = exp.results[0] if exp.results else None
        out.append({
            "id": exp.id,
            "name": exp.name,
            "condition": exp.condition,
            "classifier": exp.classifier,
            "status": exp.status,
            "accuracy": res.accuracy if res else None,
            "precision_macro": res.precision_macro if res else None,
            "recall_macro": res.recall_macro if res else None,
            "f1_macro": res.f1_macro if res else None,
            "train_samples": res.train_samples if res else None,
            "test_samples": res.test_samples if res else None,
        })
    return out

