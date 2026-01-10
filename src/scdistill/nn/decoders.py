"""Decoder abstractions for scDistill.

This module provides a unified interface for different decoder types
used in the distillation framework.

Available Decoders:
- RidgeDecoder: Linear Ridge regression (fast, preserves LFC)
- MLPDecoder: Multi-layer perceptron decoder
"""

from abc import ABC, abstractmethod
import numpy as np
import torch
import torch.nn as nn
from typing import Optional
from sklearn.linear_model import Ridge


class BaseDecoder(ABC):
    """Abstract base class for decoders.

    Decoders map latent embeddings back to gene expression space.
    Different decoders have different trade-offs:
    - RidgeDecoder: Fast, linear, good LFC preservation
    - MLPDecoder: Non-linear, more expressive, may distort LFC

    Attributes
    ----------
    is_fitted : bool
        Whether the decoder has been fitted/trained.
    n_latent : int
        Latent dimension (input to decoder).
    n_genes : int
        Number of output genes.
    """

    def __init__(self):
        self.is_fitted = False
        self.n_latent = None
        self.n_genes = None

    @abstractmethod
    def fit(self, Z: np.ndarray, X: np.ndarray) -> "BaseDecoder":
        """Fit the decoder.

        Parameters
        ----------
        Z : np.ndarray
            Latent embeddings (n_cells, n_latent)
        X : np.ndarray
            Target expression matrix (n_cells, n_genes)

        Returns
        -------
        self
        """
        pass

    @abstractmethod
    def predict(self, Z: np.ndarray) -> np.ndarray:
        """Predict expression from latent embeddings.

        Parameters
        ----------
        Z : np.ndarray
            Latent embeddings (n_cells, n_latent)

        Returns
        -------
        X_pred : np.ndarray
            Predicted expression (n_cells, n_genes)
        """
        pass

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        return f"{self.__class__.__name__}({status})"


class RidgeDecoder(BaseDecoder):
    """Linear Ridge decoder for gene expression reconstruction.

    A simple linear decoder using Ridge regression. This provides better
    preservation of log fold change (LFC) signals compared to MLP decoders,
    as it doesn't introduce non-linear distortions.

    Advantages over MLP:
    - No overfitting on training data
    - Better preservation of LFC signal
    - Faster training (closed-form solution)

    Parameters
    ----------
    alpha : float, default=1.0
        Ridge regularization strength.

    Examples
    --------
    >>> decoder = RidgeDecoder(alpha=1.0)
    >>> decoder.fit(Z_latent, X_expression)
    >>> X_reconstructed = decoder.predict(Z_new)
    """

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self._model = None

    def fit(self, Z: np.ndarray, X: np.ndarray) -> "RidgeDecoder":
        """Fit Ridge regression from latent Z to expression X.

        Parameters
        ----------
        Z : np.ndarray
            Latent embeddings (n_cells, n_latent)
        X : np.ndarray
            Target expression matrix (n_cells, n_genes)

        Returns
        -------
        self
        """
        self._model = Ridge(alpha=self.alpha)
        self._model.fit(Z, X)
        self.n_latent = Z.shape[1]
        self.n_genes = X.shape[1]
        self.is_fitted = True
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        """Predict expression from latent embeddings.

        Parameters
        ----------
        Z : np.ndarray
            Latent embeddings (n_cells, n_latent)

        Returns
        -------
        X_pred : np.ndarray
            Predicted expression (n_cells, n_genes)
        """
        if not self.is_fitted:
            raise RuntimeError("RidgeDecoder not fitted yet. Call fit() first.")
        return self._model.predict(Z)


class MLPDecoder(BaseDecoder, nn.Module):
    """MLP decoder for gene expression reconstruction.

    A multi-layer perceptron decoder. More expressive than Ridge,
    but may introduce non-linear distortions to LFC signals.

    Parameters
    ----------
    n_latent : int
        Input dimension (latent size)
    n_genes : int
        Output dimension (number of genes)
    n_hidden : int, default=128
        Hidden layer size
    n_layers : int, default=2
        Number of layers
    dropout : float, default=0.1
        Dropout rate

    Examples
    --------
    >>> decoder = MLPDecoder(n_latent=50, n_genes=2000)
    >>> decoder.to(device)
    >>> decoder.train_decoder(Z_latent, X_expression)
    >>> X_reconstructed = decoder.predict(Z_new)
    """

    def __init__(
        self,
        n_latent: int,
        n_genes: int,
        n_hidden: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        BaseDecoder.__init__(self)
        nn.Module.__init__(self)

        self.n_latent = n_latent
        self.n_genes = n_genes
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.dropout_rate = dropout

        # Build MLP layers
        layers = []
        if n_layers == 1:
            layers.append(nn.Linear(n_latent, n_genes))
        else:
            # Input layer
            layers.append(nn.Linear(n_latent, n_hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

            # Hidden layers
            for _ in range(n_layers - 2):
                layers.append(nn.Linear(n_hidden, n_hidden))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))

            # Output layer
            layers.append(nn.Linear(n_hidden, n_genes))

        self.decoder = nn.Sequential(*layers)
        self.is_fitted = False

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        z : torch.Tensor
            Latent embeddings (batch, n_latent)

        Returns
        -------
        x_recon : torch.Tensor
            Reconstructed expression (batch, n_genes)
        """
        return self.decoder(z)

    def fit(
        self,
        Z: np.ndarray,
        X: np.ndarray,
        n_epochs: int = 100,
        lr: float = 1e-3,
        device: str = "cpu",
        verbose: bool = False,
    ) -> "MLPDecoder":
        """Train the MLP decoder.

        Parameters
        ----------
        Z : np.ndarray
            Latent embeddings (n_cells, n_latent)
        X : np.ndarray
            Target expression matrix (n_cells, n_genes)
        n_epochs : int, default=100
            Training epochs
        lr : float, default=1e-3
            Learning rate
        device : str, default="cpu"
            Device for training
        verbose : bool, default=False
            Print progress

        Returns
        -------
        self
        """
        self.to(device)
        self.train()

        z_tensor = torch.from_numpy(Z).float().to(device)
        x_tensor = torch.from_numpy(X).float().to(device)

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        for epoch in range(n_epochs):
            optimizer.zero_grad()
            x_recon = self.forward(z_tensor)
            loss = nn.functional.mse_loss(x_recon, x_tensor)
            loss.backward()
            optimizer.step()

            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{n_epochs}, Loss: {loss.item():.4f}")

        self.eval()
        self.is_fitted = True
        return self

    def predict(self, Z: np.ndarray, device: str = "cpu") -> np.ndarray:
        """Predict expression from latent embeddings.

        Parameters
        ----------
        Z : np.ndarray
            Latent embeddings (n_cells, n_latent)
        device : str, default="cpu"
            Device for prediction

        Returns
        -------
        X_pred : np.ndarray
            Predicted expression (n_cells, n_genes)
        """
        if not self.is_fitted:
            raise RuntimeError("MLPDecoder not fitted yet. Call fit() first.")

        self.eval()
        self.to(device)
        z_tensor = torch.from_numpy(Z).float().to(device)

        with torch.no_grad():
            x_recon = self.forward(z_tensor)

        return x_recon.cpu().numpy()


def create_decoder(
    decoder_type: str,
    n_latent: Optional[int] = None,
    n_genes: Optional[int] = None,
    **kwargs,
) -> BaseDecoder:
    """Factory function to create decoder instances.

    Parameters
    ----------
    decoder_type : str
        Type of decoder: "ridge" or "mlp"
    n_latent : int, optional
        Latent dimension (required for MLP)
    n_genes : int, optional
        Number of genes (required for MLP)
    **kwargs
        Additional arguments for decoder constructor

    Returns
    -------
    decoder : BaseDecoder
        Decoder instance

    Examples
    --------
    >>> decoder = create_decoder("ridge", alpha=1.0)
    >>> decoder = create_decoder("mlp", n_latent=50, n_genes=2000)
    """
    decoder_type = decoder_type.lower()

    if decoder_type == "ridge":
        alpha = kwargs.get("alpha", 1.0)
        return RidgeDecoder(alpha=alpha)

    elif decoder_type == "mlp":
        if n_latent is None or n_genes is None:
            raise ValueError("n_latent and n_genes required for MLP decoder")
        return MLPDecoder(
            n_latent=n_latent,
            n_genes=n_genes,
            n_hidden=kwargs.get("n_hidden", 128),
            n_layers=kwargs.get("n_layers", 2),
            dropout=kwargs.get("dropout", 0.1),
        )

    else:
        raise ValueError(
            f"Unknown decoder_type: '{decoder_type}'. "
            f"Options: 'ridge', 'mlp'"
        )
