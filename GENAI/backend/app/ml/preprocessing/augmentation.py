"""Traditional pose-coordinate augmentation for motion sequences.

Augmentations operate on pose landmark coordinates [seq_len, landmarks, features].
Features are typically (x, y, z) normalized coordinates.

Important notes:
- All augmentations are applied to training data only.
- These are coordinate-space transforms, not genuine 3D camera-angle changes.
- Landmark masking sets visibility to zero; it does NOT remove joints.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# --- Individual augmentation functions ---

def translate(seq: np.ndarray, max_shift: float = 0.05) -> np.ndarray:
    """Apply random 2D translation to all landmarks (x, y)."""
    shift = np.random.uniform(-max_shift, max_shift, size=(1, 1, 2))
    out = seq.copy()
    out[:, :, :2] += shift
    return out


def scale(seq: np.ndarray, min_scale: float = 0.9, max_scale: float = 1.1) -> np.ndarray:
    """Scale all landmarks around their centroid."""
    out = seq.copy()
    s = np.random.uniform(min_scale, max_scale)
    centroid = out[:, :, :2].mean(axis=(0, 1), keepdims=True)
    out[:, :, :2] = (out[:, :, :2] - centroid) * s + centroid
    return out


def rotate_2d(seq: np.ndarray, max_angle_deg: float = 15.0) -> np.ndarray:
    """Rotate all landmarks around the centroid in the xy plane."""
    angle = np.radians(np.random.uniform(-max_angle_deg, max_angle_deg))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    out = seq.copy()
    centroid = out[:, :, :2].mean(axis=(0, 1), keepdims=True)
    xy = out[:, :, :2] - centroid
    out[:, :, :2] = (R @ xy.reshape(-1, 2).T).T.reshape(xy.shape) + centroid
    return out


def add_landmark_noise(seq: np.ndarray, std: float = 0.01) -> np.ndarray:
    """Add Gaussian noise to all landmark coordinates."""
    noise = np.random.normal(0, std, size=seq.shape)
    return seq + noise


def temporal_speed(seq: np.ndarray, min_factor: float = 0.8, max_factor: float = 1.2) -> np.ndarray:
    """
    Resample the temporal axis to simulate speed variation.
    Output has the same length as input (resampled via linear interpolation).
    """
    seq_len = seq.shape[0]
    factor = np.random.uniform(min_factor, max_factor)
    orig_indices = np.linspace(0, seq_len - 1, seq_len)
    new_length = max(2, int(seq_len * factor))
    new_indices = np.linspace(0, seq_len - 1, new_length)
    # Resample then crop/pad to original length
    resampled = np.array([
        np.interp(orig_indices, new_indices, new_indices[..., np.newaxis].squeeze()[:, None].squeeze())
        for _ in range(1)  # placeholder
    ])
    # Properly interpolate each feature
    out = np.zeros_like(seq)
    for lm in range(seq.shape[1]):
        for feat in range(seq.shape[2]):
            vals = seq[:, lm, feat]
            new_vals = np.interp(new_indices, np.arange(seq_len), vals)
            # Crop/pad back to seq_len
            if new_length >= seq_len:
                out[:, lm, feat] = new_vals[:seq_len]
            else:
                out[:new_length, lm, feat] = new_vals
                out[new_length:, lm, feat] = new_vals[-1]  # pad with last frame
    return out


def temporal_crop(seq: np.ndarray, min_keep: float = 0.7) -> np.ndarray:
    """
    Crop a contiguous temporal segment and stretch back to original length.
    """
    seq_len = seq.shape[0]
    keep = np.random.uniform(min_keep, 1.0)
    crop_len = max(2, int(seq_len * keep))
    start = np.random.randint(0, seq_len - crop_len + 1)
    cropped = seq[start:start + crop_len]
    # Stretch back to original length via interpolation
    orig_t = np.linspace(0, 1, seq_len)
    crop_t = np.linspace(0, 1, crop_len)
    out = np.zeros_like(seq)
    for lm in range(seq.shape[1]):
        for feat in range(seq.shape[2]):
            out[:, lm, feat] = np.interp(orig_t, crop_t, cropped[:, lm, feat])
    return out


def temporal_warp(seq: np.ndarray, num_knots: int = 4, sigma: float = 0.1) -> np.ndarray:
    """
    Non-linear temporal warping using random smooth time distortion.
    """
    seq_len = seq.shape[0]
    knot_times = np.linspace(0, seq_len - 1, num_knots + 2)
    knot_warp = knot_times + np.random.normal(0, sigma * seq_len, size=knot_times.shape)
    knot_warp[0] = 0
    knot_warp[-1] = seq_len - 1
    knot_warp = np.sort(knot_warp)
    orig_t = np.linspace(0, seq_len - 1, seq_len)
    warped_t = np.interp(orig_t, knot_times, knot_warp)
    warped_t = np.clip(warped_t, 0, seq_len - 1)
    out = np.zeros_like(seq)
    for lm in range(seq.shape[1]):
        for feat in range(seq.shape[2]):
            out[:, lm, feat] = np.interp(warped_t, orig_t, seq[:, lm, feat])
    return out


def drop_frames(seq: np.ndarray, drop_prob: float = 0.1) -> np.ndarray:
    """
    Randomly drop frames and interpolate over gaps to maintain length.
    """
    seq_len = seq.shape[0]
    mask = np.random.random(seq_len) > drop_prob
    if mask.sum() < 2:
        return seq  # Too many drops — skip
    keep_idx = np.where(mask)[0]
    all_idx = np.arange(seq_len)
    out = np.zeros_like(seq)
    for lm in range(seq.shape[1]):
        for feat in range(seq.shape[2]):
            out[:, lm, feat] = np.interp(all_idx, keep_idx, seq[keep_idx, lm, feat])
    return out


def mask_landmarks(
    seq: np.ndarray,
    mask_prob: float = 0.1,
    mask_value: float = 0.0,
) -> np.ndarray:
    """
    Randomly zero out entire landmark tracks.
    Simulates occlusion or low-confidence detections.
    """
    out = seq.copy()
    num_landmarks = seq.shape[1]
    for lm in range(num_landmarks):
        if np.random.random() < mask_prob:
            out[:, lm, :] = mask_value
    return out


# --- Augmentation pipeline ---

AUGMENTATION_REGISTRY = {
    "translate": translate,
    "scale": scale,
    "rotate_2d": rotate_2d,
    "add_landmark_noise": add_landmark_noise,
    "temporal_speed": temporal_speed,
    "temporal_crop": temporal_crop,
    "temporal_warp": temporal_warp,
    "drop_frames": drop_frames,
    "mask_landmarks": mask_landmarks,
}


def augment_sequence(
    seq: np.ndarray,
    config: dict,
    random_seed: Optional[int] = None,
) -> np.ndarray:
    """
    Apply a chain of augmentations from a config dict.

    Config example:
    {
        "translate": {"max_shift": 0.05},
        "rotate_2d": {"max_angle_deg": 10.0},
        "add_landmark_noise": {"std": 0.01}
    }

    Args:
        seq:    [seq_len, landmarks, features] numpy array
        config: dict of {augmentation_name: kwargs}

    Returns:
        Augmented sequence of same shape.
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    out = seq.copy()
    for aug_name, kwargs in config.items():
        if aug_name in AUGMENTATION_REGISTRY:
            try:
                out = AUGMENTATION_REGISTRY[aug_name](out, **(kwargs or {}))
            except Exception as e:
                logger.warning("Augmentation '%s' failed: %s", aug_name, e)
        else:
            logger.warning("Unknown augmentation: '%s'", aug_name)
    return out


def augment_dataset(
    sequences: np.ndarray,  # [N, seq_len, landmarks, features]
    labels: np.ndarray,     # [N]
    config: dict,
    multiplier: int = 1,
    random_seed: int = 42,
) -> tuple:
    """
    Augment a whole dataset by applying augmentations to each sequence.

    Returns the original + augmented sequences concatenated.

    Args:
        sequences:   [N, seq_len, landmarks, features]
        labels:      [N]
        config:      augmentation config dict
        multiplier:  how many augmented copies per original sequence
        random_seed: base random seed

    Returns:
        (augmented_sequences, augmented_labels) — includes originals
    """
    rng = np.random.default_rng(random_seed)
    aug_seqs = [sequences]
    aug_labels = [labels]

    for m in range(multiplier):
        copies = []
        for i, seq in enumerate(sequences):
            seed = int(rng.integers(0, 2**31))
            copies.append(augment_sequence(seq, config, random_seed=seed))
        aug_seqs.append(np.array(copies))
        aug_labels.append(labels.copy())

    return np.concatenate(aug_seqs, axis=0), np.concatenate(aug_labels, axis=0)

