"""Configuration for real data benchmark (Mouse Hypothalamus)."""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RealDataConfig:
    """Configuration for the real data benchmark."""

    # Base paths
    base_dir: Path = field(
        default_factory=lambda: Path(__file__).parent
    )

    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"

    @property
    def results_dir(self) -> Path:
        return self.base_dir / "results"

    # Dataset info
    datasets: dict = field(default_factory=lambda: {
        "campbell": {
            "geo_accession": "GSE93374",
            "description": "Arcuate hypothalamus + Median eminence",
            "publication": "Campbell et al. 2017, Nature Neuroscience",
            "n_cells_expected": 21000,
            "ftp_url": "ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE93nnn/GSE93374/suppl/GSE93374_Merged_all_020816_DGE.txt.gz",
        },
        "chen": {
            "geo_accession": "GSE87544",
            "description": "Hypothalamus (whole)",
            "publication": "Chen et al. 2017, Cell Reports",
            "n_cells_expected": 14000,
            "ftp_url": "ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87544/suppl/",
            "has_condition": True,  # normal vs food-deprived
        },
    })

    # QC parameters
    min_genes_per_cell: int = 200
    min_cells_per_gene: int = 3
    max_mt_pct: float = 20.0
    n_top_genes: int = 2000  # HVGs to select

    # Model training parameters
    max_epochs: int = 200
    n_latent: int = 10
    n_hidden: int = 128
    n_layers: int = 2
    learning_rate: float = 1e-3

    # DE analysis
    fdr_threshold: float = 0.05
    lfc_threshold: float = 0.25

    # Caching
    use_cached_models: bool = True
