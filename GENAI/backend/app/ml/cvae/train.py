"""CVAE training loop with progress tracking and checkpoint saving."""

import json
import logging
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from app.ml.cvae.loss import compute_cvae_loss
from app.ml.cvae.model import CVAE

logger = logging.getLogger(__name__)


def train_cvae(
    sequences: np.ndarray,     # [N, seq_len, landmarks, features]
    labels: np.ndarray,        # [N] integer class indices
    label_map: dict,           # {str_label: int_index}
    checkpoint_dir: str,
    run_name: str,
    latent_dim: int = 64,
    hidden_dim: int = 256,
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    beta: float = 1.0,
    random_seed: int = 42,
    val_split: float = 0.1,
    progress_callback: Optional[Callable[[dict], None]] = None,
    stop_flag: Optional[Callable[[], bool]] = None,
) -> dict:
    """
    Train the CVAE and return a training summary dict.

    The training summary includes:
      - 'best_checkpoint_path': path to the best saved checkpoint
      - 'training_history': list of per-epoch loss dicts
      - 'best_val_loss': float
      - 'label_map': the class label mapping
    """
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("CVAE training on device: %s", device)

    # Flatten sequences: [N, seq_len * landmarks * features]
    N = sequences.shape[0]
    flat = sequences.reshape(N, -1).astype(np.float32)
    input_dim = flat.shape[1]
    num_classes = len(label_map)

    # Train / val split
    idx = np.random.permutation(N)
    n_val = max(1, int(N * val_split))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    X_train = torch.tensor(flat[train_idx], dtype=torch.float32)
    y_train = torch.tensor(labels[train_idx], dtype=torch.long)
    X_val = torch.tensor(flat[val_idx], dtype=torch.float32)
    y_val = torch.tensor(labels[val_idx], dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(X_train) > batch_size),
    )

    model = CVAE(input_dim, latent_dim, num_classes, hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint = checkpoint_dir / f"{run_name}_best.pt"

    history = []
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        if stop_flag and stop_flag():
            logger.info("Training stopped by user at epoch %d", epoch)
            break

        # --- Training ---
        model.train()
        train_losses = {"total": 0.0, "recon": 0.0, "kl": 0.0}
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            x_rec, mu, logvar = model(xb, yb)
            loss_out = compute_cvae_loss(xb, x_rec, mu, logvar, beta)
            loss_out.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses["total"] += loss_out.total.item()
            train_losses["recon"] += loss_out.reconstruction.item()
            train_losses["kl"] += loss_out.kl_divergence.item()

        n_batches = max(len(train_loader), 1)
        for k in train_losses:
            train_losses[k] /= n_batches

        # --- Validation ---
        model.eval()
        with torch.no_grad():
            X_val_d = X_val.to(device)
            y_val_d = y_val.to(device)
            x_rec_val, mu_val, logvar_val = model(X_val_d, y_val_d)
            val_loss_out = compute_cvae_loss(X_val_d, x_rec_val, mu_val, logvar_val, beta)
            val_loss = val_loss_out.total.item()

        scheduler.step(val_loss)

        epoch_record = {
            "epoch": epoch,
            "train_total": round(train_losses["total"], 6),
            "train_recon": round(train_losses["recon"], 6),
            "train_kl": round(train_losses["kl"], 6),
            "val_total": round(val_loss, 6),
        }
        history.append(epoch_record)

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            metadata = {
                "input_dim": input_dim,
                "latent_dim": latent_dim,
                "num_classes": num_classes,
                "hidden_dim": hidden_dim,
                "label_map": label_map,
                "best_val_loss": best_val_loss,
                "epoch": epoch,
                "run_name": run_name,
            }
            model.save_checkpoint(str(best_checkpoint), metadata)

        if progress_callback:
            progress_callback({
                "epoch": epoch,
                "total_epochs": epochs,
                "percent": int(100 * epoch / epochs),
                **epoch_record,
            })

        if epoch % 10 == 0:
            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f",
                epoch, epochs, train_losses["total"], val_loss,
            )

    return {
        "best_checkpoint_path": str(best_checkpoint),
        "training_history": history,
        "best_val_loss": best_val_loss,
        "final_train_loss": history[-1]["train_total"] if history else None,
        "final_val_loss": history[-1]["val_total"] if history else None,
        "label_map": label_map,
        "input_dim": input_dim,
        "num_classes": num_classes,
    }

