#!/bin/bash
# Run 3_RealData benchmark for COVID PBMC data
# Compares scDistill vs scVI/scANVI/scDisInFact on real data
#
# Features:
# - QC with Scrublet doublet removal
# - All genes (no HVG selection) for DE analysis
# - Per-celltype DE detection (Monocyte, CD8_T, NK, CD4_T, B)
# - Uses harmonized cell type labels across studies
# - Uses cached models if available (pass --force-rerun to retrain)
#
# Usage: ./run_all.sh [--force-rerun] [--repreprocess] [--metrics]

set -e  # Exit on error

cd "$(dirname "$0")/../.."  # Go to project root

# Parse arguments
FORCE_RERUN=""
REPREPROCESS=""
METRICS=""
for arg in "$@"; do
    case $arg in
        --force-rerun)
            FORCE_RERUN="--force-rerun"
            echo "Force rerun mode: will retrain all models"
            ;;
        --repreprocess)
            REPREPROCESS="1"
            echo "Repreprocess mode: will regenerate QC'd data"
            ;;
        --metrics)
            METRICS="--metrics"
            echo "Metrics mode: will compute scib-metrics"
            ;;
    esac
done

echo "============================================================"
echo "3_RealData Benchmark - COVID PBMC"
echo "============================================================"
echo ""
echo "Methods: scDistill, scVI, scANVI, scDisInFact"
echo "Data: Wilk (GSE150728) + Stephenson (E-MTAB-10026)"
echo "QC: Scrublet doublet removal, MT% < 20%, no HVG selection"
echo "Per-celltype DE: Monocyte, CD8_T, NK, CD4_T, B"
echo ""

# Use QC'd data with Scrublet and celltype_major
DATA_PATH="benchmarks/3_RealData/data/covid/combined_qc.h5ad"

# Run preprocessing if data not found or --repreprocess flag
if [ ! -f "$DATA_PATH" ] || [ -n "$REPREPROCESS" ]; then
    echo "Running preprocessing with Scrublet QC..."
    PYTHONPATH=. uv run python benchmarks/3_RealData/preprocess_covid.py
fi

if [ ! -f "$DATA_PATH" ]; then
    echo "ERROR: Could not create QC'd data: $DATA_PATH"
    exit 1
fi

echo "Input data: $DATA_PATH"
echo ""

# Run benchmark with per-celltype DE (uses cache by default)
PYTHONPATH=. uv run python benchmarks/3_RealData/run_benchmark.py \
    --input "$DATA_PATH" \
    --output-dir benchmarks/3_RealData/results/covid \
    --methods scdistill,scvi,scanvi,scdisinfact \
    --per-celltype-de \
    $FORCE_RERUN \
    $METRICS

echo ""
echo "============================================================"
echo "Benchmark completed!"
echo "============================================================"
echo ""
echo "Results saved to: benchmarks/3_RealData/results/covid/"
echo ""
echo "Per-celltype DE results:"
echo "  benchmarks/3_RealData/results/covid/*/de_per_celltype/"
echo ""
