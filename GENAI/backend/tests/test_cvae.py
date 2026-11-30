"""Tests for the CVAE architecture — forward pass, reparameterization, loss."""

import pytest
import torch
import numpy as np

from app.ml.cvae.encoder import CVAEEncoder
from app.ml.cvae.decoder import CVAEDecoder
from app.ml.cvae.model import CVAE
from app.ml.cvae.loss import compute_cvae_loss


# --- Fixtures ---

@pytest.fixture
def dims():
    return {
        "batch": 8,
        "seq_len": 10,
        "landmarks": 33,
        "features": 3,
        "latent_dim": 16,
        "num_classes": 4,
        "hidden_dim": 64,
    }


@pytest.fixture
def model(dims):
    input_dim = dims["seq_len"] * dims["landmarks"] * dims["features"]
    return CVAE(
        input_dim=input_dim,
        latent_dim=dims["latent_dim"],
        num_classes=dims["num_classes"],
        hidden_dim=dims["hidden_dim"],
    )


@pytest.fixture
def sample_batch(dims):
    input_dim = dims["seq_len"] * dims["landmarks"] * dims["features"]
    x = torch.randn(dims["batch"], input_dim)
    y = torch.randint(0, dims["num_classes"], (dims["batch"],))
    return x, y


# --- Encoder tests ---

class TestCVAEEncoder:
    def test_output_shapes(self, dims):
        input_dim = dims["seq_len"] * dims["landmarks"] * dims["features"]
        encoder = CVAEEncoder(input_dim, dims["latent_dim"], dims["num_classes"], dims["hidden_dim"])
        x = torch.randn(dims["batch"], input_dim)
        y = torch.randint(0, dims["num_classes"], (dims["batch"],))
        mu, logvar = encoder(x, y)
        assert mu.shape == (dims["batch"], dims["latent_dim"]), "mu shape mismatch"
        assert logvar.shape == (dims["batch"], dims["latent_dim"]), "logvar shape mismatch"

    def test_no_nan_in_output(self, dims):
        input_dim = dims["seq_len"] * dims["landmarks"] * dims["features"]
        encoder = CVAEEncoder(input_dim, dims["latent_dim"], dims["num_classes"], dims["hidden_dim"])
        x = torch.randn(dims["batch"], input_dim)
        y = torch.randint(0, dims["num_classes"], (dims["batch"],))
        mu, logvar = encoder(x, y)
        assert not torch.isnan(mu).any(), "NaN in mu"
        assert not torch.isnan(logvar).any(), "NaN in logvar"


# --- Decoder tests ---

class TestCVAEDecoder:
    def test_output_shape(self, dims):
        input_dim = dims["seq_len"] * dims["landmarks"] * dims["features"]
        decoder = CVAEDecoder(input_dim, dims["latent_dim"], dims["num_classes"], dims["hidden_dim"])
        z = torch.randn(dims["batch"], dims["latent_dim"])
        y = torch.randint(0, dims["num_classes"], (dims["batch"],))
        out = decoder(z, y)
        assert out.shape == (dims["batch"], input_dim), "Decoder output shape mismatch"


# --- Reparameterization tests ---

class TestReparameterization:
    def test_training_mode_samples(self, model, sample_batch, dims):
        """In training mode, z should differ from mu."""
        x, y = sample_batch
        model.train()
        mu = torch.randn(dims["batch"], dims["latent_dim"])
        logvar = torch.zeros(dims["batch"], dims["latent_dim"])  # sigma = 1
        z1 = model.reparameterize(mu, logvar)
        z2 = model.reparameterize(mu, logvar)
        # Different samples due to stochastic epsilon
        assert not torch.allclose(z1, z2), "Reparameterization should be stochastic in training mode"

    def test_eval_mode_deterministic(self, model, dims):
        """In eval mode, reparameterize returns mu."""
        model.eval()
        mu = torch.randn(dims["batch"], dims["latent_dim"])
        logvar = torch.randn(dims["batch"], dims["latent_dim"])
        z = model.reparameterize(mu, logvar)
        assert torch.allclose(z, mu), "Eval mode should return mu directly"

    def test_z_shape(self, model, dims):
        mu = torch.randn(dims["batch"], dims["latent_dim"])
        logvar = torch.zeros(dims["batch"], dims["latent_dim"])
        model.train()
        z = model.reparameterize(mu, logvar)
        assert z.shape == (dims["batch"], dims["latent_dim"]), "z shape mismatch"


# --- Full forward pass tests ---

class TestCVAEForward:
    def test_output_shapes(self, model, sample_batch, dims):
        input_dim = dims["seq_len"] * dims["landmarks"] * dims["features"]
        x, y = sample_batch
        model.train()
        x_rec, mu, logvar = model(x, y)
        assert x_rec.shape == (dims["batch"], input_dim), "Reconstruction shape mismatch"
        assert mu.shape == (dims["batch"], dims["latent_dim"]), "mu shape mismatch"
        assert logvar.shape == (dims["batch"], dims["latent_dim"]), "logvar shape mismatch"

    def test_no_nan_in_reconstruction(self, model, sample_batch):
        x, y = sample_batch
        model.train()
        x_rec, mu, logvar = model(x, y)
        assert not torch.isnan(x_rec).any(), "NaN in reconstruction"


# --- Loss function tests ---

class TestCVAELoss:
    def test_loss_is_scalar(self, dims):
        batch = dims["batch"]
        input_dim = dims["seq_len"] * dims["landmarks"] * dims["features"]
        x = torch.randn(batch, input_dim)
        x_rec = torch.randn(batch, input_dim)
        mu = torch.zeros(batch, dims["latent_dim"])
        logvar = torch.zeros(batch, dims["latent_dim"])
        loss = compute_cvae_loss(x, x_rec, mu, logvar, beta=1.0)
        assert loss.total.shape == (), "Loss should be scalar"
        assert loss.reconstruction.shape == (), "Recon loss should be scalar"
        assert loss.kl_divergence.shape == (), "KL loss should be scalar"

    def test_kl_zero_for_prior(self, dims):
        """KL divergence should be ~0 when mu=0 and logvar=0 (i.e., N(0,1))."""
        batch = dims["batch"]
        input_dim = 10
        x = torch.randn(batch, input_dim)
        x_rec = x.clone()
        mu = torch.zeros(batch, dims["latent_dim"])
        logvar = torch.zeros(batch, dims["latent_dim"])
        loss = compute_cvae_loss(x, x_rec, mu, logvar, beta=1.0)
        # KL(N(0,1) || N(0,1)) = 0
        assert abs(loss.kl_divergence.item()) < 1e-4, f"KL should be ~0, got {loss.kl_divergence.item()}"
        # Reconstruction should be near 0 for identical inputs
        assert loss.reconstruction.item() < 1e-5, "Reconstruction loss should be ~0 for identical inputs"

    def test_total_loss_eq_recon_plus_beta_kl(self, dims):
        batch = dims["batch"]
        input_dim = 10
        x = torch.randn(batch, input_dim)
        x_rec = torch.randn(batch, input_dim)
        mu = torch.randn(batch, dims["latent_dim"])
        logvar = torch.randn(batch, dims["latent_dim"])
        beta = 2.0
        loss = compute_cvae_loss(x, x_rec, mu, logvar, beta=beta)
        expected = loss.reconstruction + beta * loss.kl_divergence
        assert torch.allclose(loss.total, expected, atol=1e-5), "Total loss != recon + beta * KL"

    def test_loss_decreases_with_training(self, model, dims):
        """A short training loop should reduce loss."""
        input_dim = dims["seq_len"] * dims["landmarks"] * dims["features"]
        x = torch.randn(4, input_dim)
        y = torch.randint(0, dims["num_classes"], (4,))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        model.train()

        initial_loss = None
        for _ in range(20):
            optimizer.zero_grad()
            x_rec, mu, logvar = model(x, y)
            loss = compute_cvae_loss(x, x_rec, mu, logvar, beta=1.0)
            loss.total.backward()
            optimizer.step()
            if initial_loss is None:
                initial_loss = loss.total.item()

        final_loss = loss.total.item()
        assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss:.4f} -> {final_loss:.4f}"


# --- Generation tests ---

class TestCVAEGeneration:
    def test_generate_shape(self, model, dims):
        input_dim = dims["seq_len"] * dims["landmarks"] * dims["features"]
        label = torch.tensor([0])
        n = 5
        generated = model.generate(label, n_samples=n, device="cpu")
        assert generated.shape == (n, input_dim), "Generated shape mismatch"

    def test_generate_no_nan(self, model, dims):
        label = torch.tensor([1])
        generated = model.generate(label, n_samples=4, device="cpu")
        assert not torch.isnan(generated).any(), "NaN in generated sequences"

    def test_generate_diversity(self, model, dims):
        """Different samples should not be identical."""
        label = torch.tensor([0])
        generated = model.generate(label, n_samples=10, device="cpu")
        std = generated.std(dim=0).mean().item()
        assert std > 0, "Generated sequences have zero diversity — all identical"

