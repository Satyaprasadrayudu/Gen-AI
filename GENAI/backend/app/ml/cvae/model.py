"""Complete CVAE model combining Encoder, Reparameterization, and Decoder."""

import torch
import torch.nn as nn
from app.ml.cvae.encoder import CVAEEncoder
from app.ml.cvae.decoder import CVAEDecoder


class CVAE(nn.Module):
    """
    Conditional Variational Autoencoder for athlete motion sequences.

    The model learns a conditional latent distribution p(z | x, c)
    where x is the motion sequence and c is the activity class label.

    During generation, new sequences are sampled from the prior p(z | c) ~ N(0, I)
    and decoded through the learned decoder.

    Latent space uses the reparameterization trick:
        z = mu + sigma * epsilon,  epsilon ~ N(0, I)
    which allows gradients to flow through the sampling step.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 64,
        num_classes: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        """
        Args:
            input_dim:   Flattened sequence dimension = seq_len * num_landmarks * features_per_lm
            latent_dim:  Dimensionality of the latent space z
            num_classes: Number of activity categories for conditioning
            hidden_dim:  Width of hidden layers
            dropout:     Dropout rate during training
        """
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        self.encoder = CVAEEncoder(input_dim, latent_dim, num_classes, hidden_dim, dropout)
        self.decoder = CVAEDecoder(input_dim, latent_dim, num_classes, hidden_dim, dropout)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick:  z = mu + sigma * epsilon

        During evaluation (inference/generation), we can either:
          - Sample from N(0, I): epsilon ~ N(0, I)
          - Use mu directly (mean estimate)

        Args:
            mu:     [batch, latent_dim]
            logvar: [batch, latent_dim]

        Returns:
            z: [batch, latent_dim]
        """
        if self.training:
            std = torch.exp(0.5 * logvar)
            epsilon = torch.randn_like(std)
            return mu + std * epsilon
        else:
            # At inference, return mean for deterministic reconstruction
            return mu

    def forward(self, x: torch.Tensor, label: torch.Tensor):
        """
        Full forward pass: encode -> reparameterize -> decode.

        Args:
            x:     [batch, input_dim] — flattened motion sequence
            label: [batch] — integer activity class indices

        Returns:
            x_reconstructed: [batch, input_dim]
            mu:              [batch, latent_dim]
            logvar:          [batch, latent_dim]
        """
        mu, logvar = self.encoder(x, label)
        z = self.reparameterize(mu, logvar)
        x_reconstructed = self.decoder(z, label)
        return x_reconstructed, mu, logvar

    @torch.no_grad()
    def generate(
        self,
        label: torch.Tensor,
        n_samples: int = 1,
        temperature: float = 1.0,
        device: str = "cpu",
    ) -> torch.Tensor:
        """
        Generate new motion sequences by sampling from the prior.

        z ~ N(0, temperature * I)   (temperature controls diversity)
        x_generated = decode(z, label)

        Args:
            label:       [1] or [n_samples] — activity class index tensor
            n_samples:   Number of sequences to generate
            temperature: Sampling temperature (1.0 = standard normal)
            device:      torch device string

        Returns:
            generated: [n_samples, input_dim]
        """
        self.eval()
        if label.shape[0] == 1 and n_samples > 1:
            label = label.expand(n_samples)

        z = torch.randn(n_samples, self.latent_dim, device=device) * temperature
        generated = self.decoder(z, label)
        return generated

    def save_checkpoint(self, path: str, metadata: dict = None):
        """Save model weights and architecture config."""
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "config": {
                "input_dim": self.input_dim,
                "latent_dim": self.latent_dim,
                "num_classes": self.num_classes,
                "hidden_dim": self.encoder.encoder[0].out_features,
            },
            "metadata": metadata or {},
        }
        torch.save(checkpoint, path)

    @classmethod
    def load_checkpoint(cls, path: str, device: str = "cpu") -> "CVAE":
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        config = checkpoint["config"]
        model = cls(
            input_dim=config["input_dim"],
            latent_dim=config["latent_dim"],
            num_classes=config["num_classes"],
            hidden_dim=config.get("hidden_dim", 256),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        return model, checkpoint.get("metadata", {})

