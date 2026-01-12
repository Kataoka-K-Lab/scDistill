#!/bin/bash
# Run 2_Teachers benchmark for all scenarios (1-6)
# Usage: ./run_all_scenarios.sh

set -e  # Exit on error

cd "$(dirname "$0")/../.."  # Go to project root

TEACHERS="harmony,combat,scanorama,fastmnn,symphony,liger"

echo "============================================================"
echo "2_Teachers Benchmark - All Scenarios"
echo "============================================================"

# Scenario 1
echo ""
echo "[Scenario 1] Starting..."
PYTHONPATH=. uv run python benchmarks/2_Teachers/run_benchmark.py \
    --input simulation/results/scenario1/data.h5ad \
    --output-dir benchmarks/2_Teachers/results/scenario1 \
    --teachers $TEACHERS \
    --force-rerun

# Scenario 2
echo ""
echo "[Scenario 2] Starting..."
PYTHONPATH=. uv run python benchmarks/2_Teachers/run_benchmark.py \
    --input simulation/results/scenario2/data.h5ad \
    --output-dir benchmarks/2_Teachers/results/scenario2 \
    --teachers $TEACHERS \
    --force-rerun

# Scenario 3
echo ""
echo "[Scenario 3] Starting..."
PYTHONPATH=. uv run python benchmarks/2_Teachers/run_benchmark.py \
    --input simulation/results/scenario3/data.h5ad \
    --output-dir benchmarks/2_Teachers/results/scenario3 \
    --teachers $TEACHERS \
    --force-rerun

# Scenario 4
echo ""
echo "[Scenario 4] Starting..."
PYTHONPATH=. uv run python benchmarks/2_Teachers/run_benchmark.py \
    --input simulation/results/scenario4/data.h5ad \
    --output-dir benchmarks/2_Teachers/results/scenario4 \
    --teachers $TEACHERS \
    --force-rerun

# Scenario 5
echo ""
echo "[Scenario 5] Starting..."
PYTHONPATH=. uv run python benchmarks/2_Teachers/run_benchmark.py \
    --input simulation/results/scenario5/data.h5ad \
    --output-dir benchmarks/2_Teachers/results/scenario5 \
    --teachers $TEACHERS \
    --force-rerun

# Scenario 6 (Pearson Residuals)
echo ""
echo "[Scenario 6] Starting (with Pearson Residuals PCA)..."
PYTHONPATH=. uv run python benchmarks/2_Teachers/run_benchmark.py \
    --input simulation/results/scenario6/data.h5ad \
    --output-dir benchmarks/2_Teachers/results/scenario6 \
    --teachers $TEACHERS \
    --pca-method pearson_residuals \
    --force-rerun

echo ""
echo "============================================================"
echo "All scenarios completed!"
echo "============================================================"
