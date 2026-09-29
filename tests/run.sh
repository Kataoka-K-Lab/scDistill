#!/bin/bash
# Run benchmarks for scenarios 1-6
# Usage: bash tests/run.sh

cd /mnt/work3/yuyasato/libs/scDistill

# Scenario 1-5: Standard PCA
for s in 1 2 3 4 5; do
    echo "=== Benchmark scenario${s} ==="
    PYTHONPATH=. uv run python benchmarks/run_benchmark.py \
        --input simulation/results/scenario${s}/data.h5ad \
        --output-dir benchmarks/1_Method_Comparison/results/scenario${s} \
        --methods raw,scdistill,scdistill_fastmnn,scvi,scanvi,scdisinfact,harmonypy,bbknn,fastmnn,liger,symphony
done

# Scenario 6 (ZINB): Pearson residual PCA
echo "=== Benchmark scenario6 (ZINB with Pearson residuals) ==="
PYTHONPATH=. uv run python benchmarks/run_benchmark.py \
    --input simulation/results/scenario6/data.h5ad \
    --output-dir benchmarks/1_Method_Comparison/results/scenario6 \
    --methods raw,scdistill,scdistill_fastmnn,scvi,scanvi,scdisinfact,harmonypy,bbknn,fastmnn,liger,symphony \
    --pca-method pearson_residuals

# Generate figures
cd /mnt/work3/yuyasato/libs/scDistill/benchmarks/1_Method_Comparison/figures
for script in src/0*.R src/1*.R; do
    echo "=== Running $script ==="
    Rscript "$script"
done
