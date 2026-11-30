"""Tests for traditional augmentation."""

import numpy as np
import pytest

from app.ml.preprocessing.augmentation import (
    translate, scale, rotate_2d, add_landmark_noise,
    temporal_speed, temporal_crop, temporal_warp,
    drop_frames, mask_landmarks, augment_sequence, augment_dataset,
)

SEQ_LEN = 20
N_LANDMARKS = 33
N_FEATURES = 3


@pytest.fixture
def sample_seq():
    rng = np.random.default_rng(42)
    return rng.random((SEQ_LEN, N_LANDMARKS, N_FEATURES)).astype(np.float32)


@pytest.fixture
def sample_dataset():
    rng = np.random.default_rng(42)
    seqs = rng.random((10, SEQ_LEN, N_LANDMARKS, N_FEATURES)).astype(np.float32)
    labels = np.array([i % 4 for i in range(10)])
    return seqs, labels


class TestAugmentations:
    def test_translate_shape(self, sample_seq):
        out = translate(sample_seq)
        assert out.shape == sample_seq.shape

    def test_scale_shape(self, sample_seq):
        out = scale(sample_seq)
        assert out.shape == sample_seq.shape

    def test_rotate_shape(self, sample_seq):
        out = rotate_2d(sample_seq)
        assert out.shape == sample_seq.shape

    def test_noise_shape(self, sample_seq):
        out = add_landmark_noise(sample_seq)
        assert out.shape == sample_seq.shape

    def test_temporal_speed_shape(self, sample_seq):
        out = temporal_speed(sample_seq)
        assert out.shape == sample_seq.shape

    def test_temporal_crop_shape(self, sample_seq):
        out = temporal_crop(sample_seq)
        assert out.shape == sample_seq.shape

    def test_temporal_warp_shape(self, sample_seq):
        out = temporal_warp(sample_seq)
        assert out.shape == sample_seq.shape

    def test_drop_frames_shape(self, sample_seq):
        out = drop_frames(sample_seq)
        assert out.shape == sample_seq.shape

    def test_mask_landmarks_shape(self, sample_seq):
        out = mask_landmarks(sample_seq)
        assert out.shape == sample_seq.shape

    def test_augmentation_changes_data(self, sample_seq):
        """Augmented data should differ from original (most of the time)."""
        out = add_landmark_noise(sample_seq, std=0.1)
        assert not np.allclose(out, sample_seq), "Noise augmentation had no effect"

    def test_augment_sequence_pipeline(self, sample_seq):
        config = {
            "translate": {"max_shift": 0.05},
            "rotate_2d": {"max_angle_deg": 10.0},
            "add_landmark_noise": {"std": 0.01},
        }
        out = augment_sequence(sample_seq, config, random_seed=42)
        assert out.shape == sample_seq.shape
        assert not np.allclose(out, sample_seq), "Pipeline had no effect"


class TestAugmentDataset:
    def test_augmented_size(self, sample_dataset):
        seqs, labels = sample_dataset
        aug_seqs, aug_labels = augment_dataset(
            seqs, labels, config={"add_landmark_noise": {"std": 0.01}}, multiplier=2
        )
        # 1 original + 2 augmented copies = 3x
        assert aug_seqs.shape[0] == 3 * len(seqs), f"Expected {3 * len(seqs)}, got {aug_seqs.shape[0]}"
        assert aug_labels.shape[0] == 3 * len(labels)

    def test_labels_preserved(self, sample_dataset):
        seqs, labels = sample_dataset
        aug_seqs, aug_labels = augment_dataset(
            seqs, labels, config={"translate": {}}, multiplier=1
        )
        # First N labels should be the originals
        np.testing.assert_array_equal(aug_labels[:len(labels)], labels)

