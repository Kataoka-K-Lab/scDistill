#!/bin/bash
# Sequential benchmark execution for all scenarios (cov version)
# Usage: nohup bash run_all_scenarios.sh > run_all.log 2>&1 &

set -e

BASE_DIR="/mnt/work3/yuyasato/libs/scDistill/benchmarks/4_bench_others/cov"
LOG_DIR="${BASE_DIR}/logs"
mkdir -p "${LOG_DIR}"

echo "=========================================="
echo "Starting sequential benchmark execution (COV)"
echo "Start time: $(date)"
echo "=========================================="

for i in 1 2 3 4 5 6; do
    SCENARIO_DIR="${BASE_DIR}/${i}_scenario${i}"
    LOG_FILE="${LOG_DIR}/scenario${i}.log"

    echo ""
    echo "=========================================="
    echo "[$(date)] Starting Scenario ${i}"
    echo "=========================================="

    cd "${SCENARIO_DIR}"
    python run_benchmark.py > "${LOG_FILE}" 2>&1

    echo "[$(date)] Scenario ${i} completed"

    # Generate visualization
    echo "[$(date)] Generating figures for Scenario ${i}"
    Rscript visualize.R >> "${LOG_FILE}" 2>&1 || echo "Warning: visualize.R failed for scenario ${i}"

    echo "[$(date)] Scenario ${i} done"
done

echo ""
echo "=========================================="
echo "All scenarios completed"
echo "End time: $(date)"
echo "=========================================="
