"""Generic model caching for batch correction methods.

Provides caching with configuration validation to avoid using stale models
when training parameters change.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Callable, TypeVar
from datetime import datetime

T = TypeVar("T")

logger = logging.getLogger(__name__)


class ModelCache:
    """Generic model caching with configuration validation.

    Caches trained models to disk and validates that cached models
    were trained with compatible configuration.

    Parameters
    ----------
    cache_dir : Path
        Base directory for cached models.
    config : Dict[str, Any]
        Training configuration to validate against cached configs.
    config_keys : list, optional
        Keys from config to use for validation. If None, uses all keys.

    Examples
    --------
    >>> cache = ModelCache(
    ...     cache_dir=Path("results/cache"),
    ...     config={"max_epochs": 200, "n_hidden": 128},
    ... )
    >>> if cache.has_cached_model("scenario1"):
    ...     model = cache.load_model("scenario1", loader_fn)
    >>> else:
    ...     model = train_model(...)
    ...     cache.save_model("scenario1", model, saver_fn)
    """

    CONFIG_FILENAME = "train_config.json"
    METADATA_FILENAME = "cache_metadata.json"

    def __init__(
        self,
        cache_dir: Path,
        config: Dict[str, Any],
        config_keys: Optional[list] = None,
    ):
        self.cache_dir = Path(cache_dir)
        self.config = config
        self.config_keys = config_keys
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_model_dir(self, name: str) -> Path:
        """Get directory for cached model."""
        return self.cache_dir / name / "model"

    def _get_config_path(self, name: str) -> Path:
        """Get path for training config."""
        return self.cache_dir / name / self.CONFIG_FILENAME

    def _get_metadata_path(self, name: str) -> Path:
        """Get path for cache metadata."""
        return self.cache_dir / name / self.METADATA_FILENAME

    def _get_validation_config(self) -> Dict[str, Any]:
        """Get config subset used for validation."""
        if self.config_keys is None:
            return self.config
        return {k: self.config[k] for k in self.config_keys if k in self.config}

    def has_cached_model(
        self,
        name: str,
        check_files: Optional[list] = None,
    ) -> bool:
        """Check if valid cached model exists.

        Parameters
        ----------
        name : str
            Cache name (e.g., scenario name).
        check_files : list, optional
            List of files that must exist in model directory.
            Default checks for encoder.pt and decoder.pt (scDistill format).

        Returns
        -------
        bool
            True if valid cached model exists.
        """
        model_dir = self._get_model_dir(name)
        config_path = self._get_config_path(name)

        # Check model files exist
        if check_files is None:
            # Default: check for scDistill format
            check_files = ["encoder.pt", "decoder.pt"]

        for filename in check_files:
            if not (model_dir / filename).exists():
                return False

        if not config_path.exists():
            return False

        # Validate config matches
        try:
            with open(config_path, "r") as f:
                cached_config = json.load(f)

            validation_config = self._get_validation_config()
            for key, value in cached_config.items():
                if key in validation_config and validation_config[key] != value:
                    return False
        except Exception:
            return False

        return True

    def load_model(
        self,
        name: str,
        loader_fn: Callable[[Path, Any], T],
        **loader_kwargs,
    ) -> T:
        """Load cached model.

        Parameters
        ----------
        name : str
            Cache name.
        loader_fn : Callable
            Function that takes (model_dir, **kwargs) and returns loaded model.
        **loader_kwargs
            Additional arguments passed to loader_fn.

        Returns
        -------
        T
            Loaded model.

        Examples
        --------
        >>> def load_scdistill(path, adata):
        ...     from scdistill import Distiller
        ...     return Distiller.load(str(path), adata=adata)
        >>> model = cache.load_model("scenario1", load_scdistill, adata=adata)
        """
        model_dir = self._get_model_dir(name)
        logger.info(f"  Loading cached model from {model_dir}")

        model = loader_fn(model_dir, **loader_kwargs)

        # Update access time in metadata
        self._update_metadata(name, accessed=True)

        return model

    def save_model(
        self,
        name: str,
        model: Any,
        saver_fn: Callable[[Any, Path], None],
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save trained model to cache.

        Parameters
        ----------
        name : str
            Cache name.
        model : Any
            Model to save.
        saver_fn : Callable
            Function that takes (model, path) and saves the model.
        extra_metadata : Dict, optional
            Additional metadata to store.

        Examples
        --------
        >>> def save_scdistill(model, path):
        ...     model.save(str(path), overwrite=True)
        >>> cache.save_model("scenario1", model, save_scdistill)
        """
        model_dir = self._get_model_dir(name)
        config_path = self._get_config_path(name)

        model_dir.parent.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        saver_fn(model, model_dir)
        logger.info(f"  Saved model to {model_dir}")

        # Save training config for validation
        validation_config = self._get_validation_config()
        with open(config_path, "w") as f:
            json.dump(validation_config, f, indent=2)

        # Save metadata
        self._update_metadata(name, created=True, extra=extra_metadata)

    def _update_metadata(
        self,
        name: str,
        created: bool = False,
        accessed: bool = False,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Update cache metadata."""
        metadata_path = self._get_metadata_path(name)

        # Load existing metadata
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
        else:
            metadata = {}

        now = datetime.now().isoformat()

        if created:
            metadata["created_at"] = now
        if accessed:
            metadata["last_accessed"] = now
        if extra:
            metadata.update(extra)

        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

    def get_metadata(self, name: str) -> Optional[Dict[str, Any]]:
        """Get cache metadata.

        Parameters
        ----------
        name : str
            Cache name.

        Returns
        -------
        Dict or None
            Metadata dictionary if exists.
        """
        metadata_path = self._get_metadata_path(name)
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                return json.load(f)
        return None

    def clear_cache(self, name: str) -> bool:
        """Clear cache for a specific name.

        Parameters
        ----------
        name : str
            Cache name to clear.

        Returns
        -------
        bool
            True if cache was cleared.
        """
        import shutil

        cache_dir = self.cache_dir / name
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
            logger.info(f"  Cleared cache: {cache_dir}")
            return True
        return False

    def list_cached(self) -> list:
        """List all cached model names.

        Returns
        -------
        list
            List of cache names.
        """
        if not self.cache_dir.exists():
            return []
        return [
            d.name
            for d in self.cache_dir.iterdir()
            if d.is_dir() and (d / self.CONFIG_FILENAME).exists()
        ]


# Convenience functions for scDistill model caching


def create_scdistill_loader(adata):
    """Create a loader function for scDistill models.

    Parameters
    ----------
    adata : AnnData
        AnnData object for model loading.

    Returns
    -------
    Callable
        Loader function.
    """
    def loader(path: Path):
        from scdistill import Distiller
        return Distiller.load(str(path), adata=adata)
    return loader


def scdistill_saver(model, path: Path) -> None:
    """Save scDistill model.

    Parameters
    ----------
    model : Distiller
        scDistill model.
    path : Path
        Save path.
    """
    model.save(str(path), overwrite=True)
