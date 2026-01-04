"""scVI baseline implementation for comparison.

Key difference from GraphVI:
- Batch information IS input to both encoder and decoder
- No Harmony correction stage
- Batch correction done by setting all cells to reference batch during decoding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict

# Import GraphVI components
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))
from scdistill.nn.zinb import zinb_nll


class scVIEncoder(nn.Module):
    """Encoder with batch as input (scVI-style)."""

    def __init__(
        self,
        n_genes: int,
        n_batches: int,
        n_covariates: int,
        latent_dim: int = 10,
        hidden_dims: Tuple[int, ...] = (128, 128),
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True
    ):
        super().__init__()
        self.n_genes = n_genes
        self.n_batches = n_batches
        self.n_covariates = n_covariates
        self.latent_dim = latent_dim

        # Input: [x, batch_onehot, covariates, log_lib]
        input_dim = n_genes + n_batches + n_covariates + 1

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        self.hidden = nn.Sequential(*layers)
        self.z_mean = nn.Linear(prev_dim, latent_dim)
        self.z_log_var = nn.Linear(prev_dim, latent_dim)
        self.lib_mean = nn.Linear(prev_dim, 1)
        self.lib_log_var = nn.Linear(prev_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        batch_indices: torch.Tensor,
        covariates: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # One-hot encode batch
        batch_onehot = F.one_hot(batch_indices.long(), num_classes=self.n_batches).float()

        # Compute library size
        lib_size = torch.log(x.sum(dim=1, keepdim=True) + 1e-6)

        # Concatenate inputs
        if covariates is not None:
            encoder_input = torch.cat([x, batch_onehot, covariates, lib_size], dim=1)
        else:
            encoder_input = torch.cat([x, batch_onehot, lib_size], dim=1)

        hidden = self.hidden(encoder_input)
        z_mean = self.z_mean(hidden)
        z_log_var = self.z_log_var(hidden)
        lib_mean = self.lib_mean(hidden)
        lib_log_var = self.lib_log_var(hidden)

        return z_mean, z_log_var, lib_mean, lib_log_var


class scVIDecoder(nn.Module):
    """Decoder with batch as input (scVI-style)."""

    def __init__(
        self,
        n_genes: int,
        n_batches: int,
        n_covariates: int,
        latent_dim: int = 10,
        hidden_dims: Tuple[int, ...] = (128, 128),
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True
    ):
        super().__init__()
        self.n_genes = n_genes
        self.n_batches = n_batches

        # Input: [z, batch_onehot, covariates, log_lib]
        input_dim = latent_dim + n_batches + n_covariates + 1

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        self.hidden = nn.Sequential(*layers)
        self.rho = nn.Linear(prev_dim, n_genes)
        self.pi = nn.Linear(prev_dim, n_genes)
        self.log_theta = nn.Parameter(torch.zeros(n_genes))

    def forward(
        self,
        z: torch.Tensor,
        batch_indices: torch.Tensor,
        log_lib: torch.Tensor,
        covariates: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # One-hot encode batch
        batch_onehot = F.one_hot(batch_indices.long(), num_classes=self.n_batches).float()

        # Concatenate inputs
        if covariates is not None:
            decoder_input = torch.cat([z, batch_onehot, covariates, log_lib], dim=1)
        else:
            decoder_input = torch.cat([z, batch_onehot, log_lib], dim=1)

        hidden = self.hidden(decoder_input)
        rho = F.softmax(self.rho(hidden), dim=1)
        lib = torch.exp(log_lib)
        mu = lib * rho
        theta = torch.exp(self.log_theta)
        pi = torch.sigmoid(self.pi(hidden))

        return mu, theta, pi


class scVIBaseline:
    """scVI baseline for comparison with GraphVI.

    Main differences:
    1. Batch IS input to encoder/decoder
    2. No Harmony stage
    3. Correction by setting batch to reference during inference
    """

    def __init__(
        self,
        n_genes: int,
        n_batches: int,
        n_covariates: int = 0,
        latent_dim: int = 10,
        hidden_dims: Tuple[int, ...] = (128, 128),
        dropout_rate: float = 0.1,
        device: str = "cpu"
    ):
        self.n_genes = n_genes
        self.n_batches = n_batches
        self.n_covariates = n_covariates
        self.device = device

        self.encoder = scVIEncoder(
            n_genes, n_batches, n_covariates, latent_dim,
            hidden_dims, dropout_rate
        ).to(device)

        self.decoder = scVIDecoder(
            n_genes, n_batches, n_covariates, latent_dim,
            hidden_dims, dropout_rate
        ).to(device)

    def fit(
        self,
        adata,
        batch_key: str,
        covariate_keys: Optional[list] = None,
        epochs: int = 20,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        kl_warmup_epochs: int = 10,
        verbose: bool = True
    ):
        """Train scVI model."""
        from scdistill.data.preprocessing import preprocess_anndata, create_dataloaders

        if verbose:
            print("\n" + "=" * 60)
            print("scVI Baseline Training")
            print("=" * 60)

        data = preprocess_anndata(
            adata, batch_key=batch_key,
            covariate_keys=covariate_keys, use_log1p=True
        )

        x = data["x"]
        batch_labels = data["batch_labels"]
        covariates = data["covariates"]

        train_loader, _ = create_dataloaders(
            x, covariates, batch_size=batch_size, train_ratio=0.9
        )

        optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=learning_rate
        )

        for epoch in range(epochs):
            self.encoder.train()
            self.decoder.train()
            epoch_loss = 0

            for batch_data in train_loader:
                if len(batch_data) == 2:
                    x_batch, cov_batch = batch_data
                    x_batch = x_batch.to(self.device)
                    cov_batch = cov_batch.to(self.device) if cov_batch is not None else None
                else:
                    x_batch = batch_data[0].to(self.device)
                    cov_batch = None

                # Get batch indices for this batch
                batch_idx = torch.randint(0, self.n_batches, (x_batch.size(0),)).to(self.device)

                # Forward
                z_mean, z_log_var, lib_mean, lib_log_var = self.encoder(
                    x_batch, batch_idx, cov_batch
                )

                eps = torch.randn_like(z_mean)
                z = z_mean + torch.exp(0.5 * z_log_var) * eps

                eps_lib = torch.randn_like(lib_mean)
                log_lib = lib_mean + torch.exp(0.5 * lib_log_var) * eps_lib

                mu, theta, pi = self.decoder(z, batch_idx, log_lib, cov_batch)

                # Loss
                recon_loss = zinb_nll(x_batch, mu, theta, pi, reduction="mean")
                kl_z = -0.5 * torch.sum(1 + z_log_var - z_mean.pow(2) - z_log_var.exp(), dim=1).mean()
                kl_lib = -0.5 * torch.sum(1 + lib_log_var - lib_mean.pow(2) - lib_log_var.exp(), dim=1).mean()

                kl_weight = min(1.0, epoch / kl_warmup_epochs)
                loss = recon_loss + kl_weight * (kl_z + kl_lib)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/len(train_loader):.4f}")

    def get_corrected_expression(
        self,
        adata,
        batch_key: str,
        covariate_keys: Optional[list] = None,
        reference_batch: int = 0,
        use_log1p: bool = True
    ) -> np.ndarray:
        """Generate batch-corrected expression by setting all cells to reference batch."""
        from scdistill.data.preprocessing import preprocess_anndata

        data = preprocess_anndata(
            adata, batch_key=batch_key,
            covariate_keys=covariate_keys, use_log1p=use_log1p
        )

        x = torch.from_numpy(data["x"]).float().to(self.device)
        batch_labels = torch.from_numpy(data["batch_labels"]).to(self.device)
        covariates = torch.from_numpy(data["covariates"]).float().to(self.device) if data["covariates"] is not None else None

        self.encoder.eval()
        self.decoder.eval()

        with torch.no_grad():
            z_mean, _, lib_mean, _ = self.encoder(x, batch_labels, covariates)

            # KEY: Set all cells to reference batch
            ref_batch = torch.full_like(batch_labels, reference_batch)

            mu, _, _ = self.decoder(z_mean, ref_batch, lib_mean, covariates)

        return mu.cpu().numpy()
