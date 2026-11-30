"""CVAE Encoder network.

The encoder maps an input motion sequence (and optionally an activity label)
to a latent distribution parameterized by mu and log-variance.
"""

import torch
import torch.nn as nn


class CVAEEncoder(nn.Module):
    """
    Encoder for the Conditional Variational Autoencoder.

    Architecture:
        Input: [batch, seq_len * features] (flattened motion sequence)
        + one-hot activity label embedding
        -> MLP -> mu, logvar (each of shape [batch, latent_dim])
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        # Condition embedding
        self.condition_embedding = nn.Embedding(num_classes, hidden_dim // 4)
        condition_dim = hidden_dim // 4

        self.encoder = nn.Sequential(
            nn.Linear(input_dim + condition_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.LeakyReLU(0.2),
        )

        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

    def forward(self, x: torch.Tensor, label: torch.Tensor):
        """
        Args:
            x:     [batch, input_dim] — flattened motion sequence
            label: [batch] — integer activity class indices

        Returns:
            mu:     [batch, latent_dim]
            logvar: [batch, latent_dim]
        """
        cond = self.condition_embedding(label)  # [batch, condition_dim]
        x_cond = torch.cat([x, cond], dim=-1)  # [batch, input_dim + condition_dim]
        h = self.encoder(x_cond)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

