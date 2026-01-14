#!/bin/bash
# Run batch correction benchmarks for all scenarios using the CLI

set -e

cd "$(dirname "$0")/../.."

# All available methods
METHODS="scdistill,scvi,scanvi,harmonypy,bbknn,scdisinfact,fastmnn,liger,symphony"

# Scenarios to run (default: 1-6)
SCENARIOS="${1:-1 2 3 4 5 6}"

echo "========================================"
echo "BATCH CORRECTION BENCHMARK - ALL SCENARIOS"
echo "========================================"
echo "Methods: $METHODS"
echo "Scenarios: $SCENARIOS"
echo ""

for scenario in $SCENARIOS; do
    echo ""
    echo "========================================"
    echo "Running Scenario $scenario"
    echo "========================================"

    PYTHONPATH=. uv run python benchmarks/run_benchmark.py \
        --input simulation/results/scenario${scenario}/data.h5ad \
        --output-dir benchmarks/1_Method_Comparison/results/scenario${scenario} \
        --methods "$METHODS"
done

echo ""
echo "========================================"
echo "ALL SCENARIOS COMPLETE"
echo "========================================"
