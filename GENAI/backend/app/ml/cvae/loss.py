"""CVAE loss function.

Total Loss = Reconstruction Loss + beta * KL Divergence

Reconstruction loss: Mean Squared Error between original and reconstructed sequence.
KL divergence: Closed-form KL between learned N(mu, sigma^2) and N(0, I).

Academic reference:
  Kingma & Welling (2013), Auto-Encoding Variational Bayes.
  Higgins et al. (2017), beta-VAE.
"""

import torch
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class CVAELossOutput:
    total: torch.Tensor
    reconstruction: torch.Tensor
    kl_divergence: torch.Tensor
    beta: float


def compute_cvae_loss(
    x_original: torch.Tensor,
    x_reconstructed: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> CVAELossOutput:
    """
    Compute the CVAE ELBO loss.

    Reconstruction loss:
        MSE(x_original, x_reconstructed)

    KL Divergence (closed-form for diagonal Gaussian):
        KLD = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        normalized per dimension.

    Args:
        x_original:      [batch, input_dim]
        x_reconstructed: [batch, input_dim]
        mu:              [batch, latent_dim]
        logvar:          [batch, latent_dim]
        beta:            Weight on KL divergence (beta-VAE)

    Returns:
        CVAELossOutput with scalar loss tensors
    """
    # Reconstruction loss — mean over batch and feature dimensions
    reconstruction_loss = F.mse_loss(x_reconstructed, x_original, reduction="mean")

    # KL divergence — closed form for N(mu, sigma^2) vs N(0, I)
    # KLD = -0.5 * mean over batch of sum_d(1 + logvar - mu^2 - exp(logvar))
    kl_divergence = -0.5 * torch.mean(
        torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    )

    total_loss = reconstruction_loss + beta * kl_divergence

    return CVAELossOutput(
        total=total_loss,
        reconstruction=reconstruction_loss,
        kl_divergence=kl_divergence,
        beta=beta,
    )

