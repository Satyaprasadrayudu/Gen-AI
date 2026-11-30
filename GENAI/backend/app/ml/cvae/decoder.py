"""CVAE Decoder network.

The decoder reconstructs a motion sequence from a latent vector z
conditioned on an activity label.
"""

import torch
import torch.nn as nn


class CVAEDecoder(nn.Module):
    """
    Decoder for the Conditional Variational Autoencoder.

    Architecture:
        Input: z [batch, latent_dim] + activity label embedding
        -> MLP -> reconstructed motion sequence [batch, seq_len * features]
    """

    def __init__(
        self,
        output_dim: int,
        latent_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        # Condition embedding (same size as encoder for symmetry)
        self.condition_embedding = nn.Embedding(num_classes, hidden_dim // 4)
        condition_dim = hidden_dim // 4

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z:     [batch, latent_dim]
            label: [batch] — integer activity class indices

        Returns:
            x_reconstructed: [batch, output_dim]
        """
        cond = self.condition_embedding(label)   # [batch, condition_dim]
        z_cond = torch.cat([z, cond], dim=-1)    # [batch, latent_dim + condition_dim]
        return self.decoder(z_cond)

