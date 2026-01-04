"""scVI wrapper with Distiller-compatible interface."""
import numpy as np
import pandas as pd
from typing import Optional, Literal
from anndata import AnnData


class ScVIWrapper:
    """Wraps scVI to provide Distiller-compatible interface.

    This wrapper allows scVI to be evaluated using the same metrics
    as scDistill for fair comparison.

    Parameters
    ----------
    adata : AnnData
        AnnData with raw counts in adata.X
    batch_key : str
        Key in adata.obs for batch labels
    n_latent : int
        Latent dimension
    n_hidden : int
        Hidden layer size
    n_layers : int
        Number of hidden layers

    Examples
    --------
    >>> wrapper = ScVIWrapper(adata, batch_key="batch")
    >>> wrapper.train(max_epochs=200)
    >>> latent = wrapper.get_latent_representation()
    >>> expr = wrapper.get_normalized_expression()
    """

    def __init__(
        self,
        adata: AnnData,
        batch_key: str = "batch",
        n_latent: int = 10,
        n_hidden: int = 128,
        n_layers: int = 2,
    ):
        try:
            import scvi
        except ImportError:
            raise ImportError(
                "scvi-tools is required for ScVIWrapper. "
                "Install with: pip install scvi-tools"
            )

        self.adata = adata
        self.batch_key = batch_key
        self.n_latent = n_latent
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self._gene_names = adata.var_names.values

        # Setup anndata for scVI (uses raw counts)
        scvi.model.SCVI.setup_anndata(adata, batch_key=batch_key)

        # Create model
        self.model = scvi.model.SCVI(
            adata,
            n_latent=n_latent,
            n_hidden=n_hidden,
            n_layers=n_layers,
        )

        self.is_trained = False

    def train(
        self,
        max_epochs: int = 200,
        early_stopping: bool = True,
        **kwargs
    ):
        """Train the scVI model.

        Parameters
        ----------
        max_epochs : int
            Maximum number of training epochs
        early_stopping : bool
            Whether to use early stopping
        **kwargs
            Additional arguments to pass to scVI.train()
        """
        self.model.train(
            max_epochs=max_epochs,
            early_stopping=early_stopping,
            **kwargs
        )
        self.is_trained = True

    def get_latent_representation(self) -> np.ndarray:
        """Get scVI latent representation.

        Returns
        -------
        latent : np.ndarray
            Latent representation (n_cells, n_latent)
        """
        return self.model.get_latent_representation()

    def get_normalized_expression(self, library_size: float = 1e4) -> np.ndarray:
        """Get batch-corrected normalized expression.

        Parameters
        ----------
        library_size : float
            Library size for normalization (default: 10000)

        Returns
        -------
        X_corrected : np.ndarray
            Log-normalized expression (n_cells, n_genes)
        """
        # Get normalized expression from scVI (log1p scaled)
        expr = self.model.get_normalized_expression(
            library_size=library_size,
            return_numpy=True,
        )
        return expr

    def differential_expression(
        self,
        adata: Optional[AnnData] = None,
        groupby: str = "condition",
        group1: str = None,
        group2: str = None,
        sample_key: str = "sample",
        how: Literal["pseudobulk"] = "pseudobulk",
        min_cells_per_sample: int = 5,
        lfc_threshold: float = 0.0,
        fdr_threshold: float = 1.0,
        method: str = "wilcox",
        verbose: bool = True,
        **kwargs
    ) -> pd.DataFrame:
        """Perform differential expression analysis using scVI's native method.

        Uses scVI's built-in differential_expression() for fair comparison.

        Parameters
        ----------
        adata : AnnData, optional
            AnnData to use (default: self.adata)
        groupby : str
            Column in obs for grouping
        group1 : str
            Reference group name
        group2 : str
            Comparison group name
        sample_key : str
            Column in obs for sample/replicate IDs (not used by scVI, kept for interface)
        how : str
            DE method (not used by scVI, kept for interface)
        min_cells_per_sample : int
            Minimum cells per sample (not used by scVI, kept for interface)
        lfc_threshold : float
            Minimum |LFC| for DE calling
        fdr_threshold : float
            FDR threshold for significance
        method : str
            Statistical test (not used by scVI, kept for interface)
        verbose : bool
            Print progress

        Returns
        -------
        results : pd.DataFrame
            DE results with columns: gene, lfc, lfc_std, pval, fdr, is_de, direction
        """
        if adata is None:
            adata = self.adata

        if verbose:
            idx1 = (adata.obs[groupby] == group1).values
            idx2 = (adata.obs[groupby] == group2).values
            print(f"  Group 1 ({group1}): {idx1.sum()} cells")
            print(f"  Group 2 ({group2}): {idx2.sum()} cells")

        # Use scVI's native differential_expression
        # scVI uses Bayesian approach for DE analysis
        de_df = self.model.differential_expression(
            groupby=groupby,
            group1=group1,
            group2=group2,
        )

        # Convert scVI output format to match scDistill output
        # scVI returns: proba_m1, bayes_factor, scale1, scale2, raw_normalized_mean1, raw_normalized_mean2
        # LFC is computed from normalized means: log2(mean1 / mean2)

        # Compute LFC from normalized means
        # group1 = control (reference), group2 = treated (comparison)
        # LFC = log2(treated / control) = log2(mean2 / mean1)
        mean1 = de_df["raw_normalized_mean1"].values  # group1 = control
        mean2 = de_df["raw_normalized_mean2"].values  # group2 = treated
        # Add small epsilon to avoid log(0)
        lfc = np.log2((mean2 + 1e-10) / (mean1 + 1e-10))

        # proba_m1 is probability that gene is DE (model1 preferred over null)
        proba_de = de_df["proba_m1"].values if "proba_m1" in de_df.columns else np.nan

        results = pd.DataFrame({
            "gene": de_df.index.values,
            "lfc": lfc,
            "lfc_std": np.nan,  # scVI doesn't provide LFC uncertainty directly
            "pval": proba_de,  # Use proba_m1 as probability of DE
            "fdr": 1.0 - proba_de,  # Convert to FDR-like value (lower = more significant)
        })

        # Compute is_de based on thresholds
        # For scVI, proba_m1 > 0.95 is typically used as DE threshold
        proba_threshold = 1.0 - fdr_threshold  # e.g., fdr=0.05 -> proba=0.95
        results["is_de"] = (
            (results["pval"] > proba_threshold) &
            (np.abs(results["lfc"]) > lfc_threshold)
        )

        # Add direction
        results["direction"] = np.where(
            results["lfc"] > 0, "up",
            np.where(results["lfc"] < 0, "down", "none")
        )

        if verbose:
            n_de = results["is_de"].sum()
            n_up = ((results["is_de"]) & (results["direction"] == "up")).sum()
            n_down = ((results["is_de"]) & (results["direction"] == "down")).sum()
            print(f"  DE genes: {n_de} ({n_up} up, {n_down} down)")

        return results

    def save(self, dir_path: str, overwrite: bool = True):
        """Save the scVI model.

        Parameters
        ----------
        dir_path : str
            Directory path to save the model
        overwrite : bool
            Whether to overwrite existing model
        """
        self.model.save(dir_path, overwrite=overwrite)

    @classmethod
    def load(
        cls,
        dir_path: str,
        adata: AnnData,
        batch_key: str = "batch",
    ) -> "ScVIWrapper":
        """Load a saved scVI model.

        Parameters
        ----------
        dir_path : str
            Directory path where model is saved
        adata : AnnData
            AnnData for the model
        batch_key : str
            Batch key used during training

        Returns
        -------
        wrapper : ScVIWrapper
            Loaded wrapper
        """
        try:
            import scvi
        except ImportError:
            raise ImportError(
                "scvi-tools is required. Install with: pip install scvi-tools"
            )

        # Setup anndata (required before loading)
        scvi.model.SCVI.setup_anndata(adata, batch_key=batch_key)

        # Load model
        model = scvi.model.SCVI.load(dir_path, adata=adata)

        # Create wrapper without reinitializing model
        wrapper = cls.__new__(cls)
        wrapper.adata = adata
        wrapper.batch_key = batch_key
        wrapper.model = model
        wrapper._gene_names = adata.var_names.values
        wrapper.n_latent = model.module.n_latent
        wrapper.n_hidden = model.module.n_hidden
        wrapper.n_layers = model.module.n_layers
        wrapper.is_trained = True

        return wrapper

    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "not trained"
        return f"ScVIWrapper(n_latent={self.n_latent}, {status})"
