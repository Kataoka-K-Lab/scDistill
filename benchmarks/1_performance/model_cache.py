"""Model caching strategy for trained scDistill models."""
import json
import sys
from pathlib import Path
from typing import Optional

from anndata import AnnData

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))


class ModelCache:
    """Cache trained models to avoid retraining."""

    def __init__(self, cache_dir: Path, config: dict):
        self.cache_dir = Path(cache_dir)
        self.config = config
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_model_path(self, scenario_name: str) -> Path:
        """Get path for cached model."""
        return self.cache_dir / scenario_name / "model"

    def _get_config_path(self, scenario_name: str) -> Path:
        """Get path for training config."""
        return self.cache_dir / scenario_name / "train_config.json"

    def has_cached_model(self, scenario_name: str) -> bool:
        """Check if valid cached model exists."""
        model_path = self._get_model_path(scenario_name)
        config_path = self._get_config_path(scenario_name)

        if not (model_path / "model.pt").exists():
            return False
        if not config_path.exists():
            return False

        # Verify config matches (cached config keys must match current config)
        with open(config_path, "r") as f:
            cached_config = json.load(f)

        # Check that all cached keys match current config
        # (allows current config to have additional keys for backward compatibility)
        for key, value in cached_config.items():
            if key not in self.config or self.config[key] != value:
                return False

        return True

    def load_model(self, scenario_name: str, adata: AnnData):
        """Load cached model."""
        from scdistill.distiller import Distiller

        model_path = self._get_model_path(scenario_name)

        # Load model
        model = Distiller.load(str(model_path), adata=adata)
        print(f"  Loaded cached model from {model_path}")
        return model

    def save_model(self, scenario_name: str, model) -> None:
        """Save trained model to cache."""
        model_path = self._get_model_path(scenario_name)
        config_path = self._get_config_path(scenario_name)

        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(model_path), overwrite=True)

        # Save training config for validation
        with open(config_path, "w") as f:
            json.dump(self.config, f, indent=2)

        print(f"  Saved model to {model_path}")

    def train_or_load(
        self,
        scenario_name: str,
        adata: AnnData,
        use_cache: bool = True,
    ):
        """Train new model or load from cache."""
        from scdistill import scDistill

        if use_cache and self.has_cached_model(scenario_name):
            return self.load_model(scenario_name, adata)

        print(f"  Training new model for {scenario_name}...")

        # Setup and train
        scDistill.setup_anndata(
            adata,
            batch_key="batch",
            covariate_key=None,  # No covariate protection for benchmarks
        )

        model = scDistill(
            adata,
            n_hidden=self.config.get("n_hidden", 128),
            n_layers_encoder=self.config.get("n_layers_encoder", 2),
            n_layers_decoder=self.config.get("n_layers_decoder", 2),
        )

        model.train(
            max_epochs=self.config.get("max_epochs", 200),
            lr=self.config.get("learning_rate", 1e-3),
            early_stopping=self.config.get("early_stopping", True),
            patience=self.config.get("patience", 10),
            verbose=True,
        )

        self.save_model(scenario_name, model)
        return model
