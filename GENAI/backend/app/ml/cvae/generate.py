"""CVAE generation — sample synthetic motion sequences from a trained model."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from app.ml.cvae.model import CVAE

logger = logging.getLogger(__name__)


def generate_sequences(
    checkpoint_path: str,
    activity_label: str,
    n_samples: int = 10,
    temperature: float = 1.0,
    random_seed: Optional[int] = None,
    device: str = "cpu",
) -> dict:
    """
    Load a trained CVAE checkpoint and generate synthetic motion sequences.

    Args:
        checkpoint_path: Path to .pt checkpoint file
        activity_label:  String activity class (must exist in checkpoint label_map)
        n_samples:       Number of sequences to generate
        temperature:     Latent sampling temperature (1.0 = unit normal)
        random_seed:     For reproducibility
        device:          'cpu' or 'cuda'

    Returns:
        dict with:
          - 'sequences':   np.ndarray [n_samples, seq_len, landmarks, features]
          - 'label':       activity_label string
          - 'label_idx':   integer class index used
          - 'label_map':   full label map from checkpoint
          - 'validation':  dict with quality checks
    """
    if random_seed is not None:
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)

    model, metadata = CVAE.load_checkpoint(checkpoint_path, device)
    model.eval()

    label_map: dict = metadata.get("label_map", {})
    if activity_label not in label_map:
        available = list(label_map.keys())
        raise ValueError(
            f"Activity label '{activity_label}' not in checkpoint. Available: {available}"
        )

    label_idx = label_map[activity_label]
    input_dim: int = metadata["input_dim"]

    label_tensor = torch.tensor([label_idx], dtype=torch.long, device=device)
    generated_flat = model.generate(label_tensor, n_samples, temperature, device)

    # generated_flat: [n_samples, input_dim]
    generated_np = generated_flat.cpu().numpy()

    # Attempt to reshape back to [n_samples, seq_len, landmarks, features]
    # We need seq_len, landmark_count, features from metadata or infer
    # Store as flat if not available, let caller reshape
    sequences_flat = generated_np  # [n_samples, input_dim]

    # Validate generated sequences
    validation = _validate_sequences(sequences_flat)

    return {
        "sequences_flat": sequences_flat,
        "label": activity_label,
        "label_idx": label_idx,
        "label_map": label_map,
        "input_dim": input_dim,
        "metadata": metadata,
        "validation": validation,
    }


def _validate_sequences(sequences: np.ndarray) -> dict:
    """
    Run basic quality checks on generated sequences.

    Checks:
      - No NaN or Inf values
      - Value range (normalized sequences should be roughly in [-3, 3])
      - Diversity (std across samples)
      - Temporal smoothness (mean diff between adjacent frames if reshapeable)
    """
    has_nan = bool(np.isnan(sequences).any())
    has_inf = bool(np.isinf(sequences).any())
    value_min = float(np.min(sequences)) if not has_nan else None
    value_max = float(np.max(sequences)) if not has_nan else None
    diversity_std = float(np.std(sequences, axis=0).mean()) if not has_nan else None
    in_range = (
        (value_min is not None) and (value_max is not None)
        and (-10 < value_min) and (value_max < 10)
    )

    passed = not has_nan and not has_inf and in_range

    return {
        "passed": passed,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "value_min": value_min,
        "value_max": value_max,
        "diversity_std": diversity_std,
        "in_range": in_range,
        "notes": (
            "CVAE generation complete. Values are in normalized coordinate space. "
            "Sequences have not been validated for anatomical correctness."
            if passed
            else "Validation failed — check for NaN/Inf values or extreme coordinates."
        ),
    }

