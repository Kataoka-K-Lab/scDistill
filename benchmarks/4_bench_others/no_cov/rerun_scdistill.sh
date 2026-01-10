#!/bin/bash
# Re-run scDistill only for all scenarios (1-6)
# Usage: nohup bash rerun_scdistill.sh > rerun_scdistill.log 2>&1 &

set -e

BASE_DIR="/mnt/work3/yuyasato/libs/scDistill/benchmarks/4_bench_others"
LOG_DIR="${BASE_DIR}/logs"
mkdir -p "${LOG_DIR}"

echo "=========================================="
echo "Re-running scDistill for all scenarios"
echo "Start time: $(date)"
echo "=========================================="

for i in 1 2 3 4 5 6; do
    SCENARIO_DIR="${BASE_DIR}/${i}_scenario${i}"
    CACHE_DIR="${SCENARIO_DIR}/results/cache/scdistill"
    LOG_FILE="${LOG_DIR}/scdistill_scenario${i}.log"

    echo ""
    echo "=========================================="
    echo "[$(date)] Scenario ${i}: Clearing scDistill cache"
    echo "=========================================="

    # Remove only scDistill cache (keep other methods)
    if [ -d "${CACHE_DIR}" ]; then
        rm -rf "${CACHE_DIR}"
        echo "  Removed ${CACHE_DIR}"
    fi

    echo "[$(date)] Scenario ${i}: Running scDistill"
    cd "${SCENARIO_DIR}"
    python run_benchmark.py --methods scdistill > "${LOG_FILE}" 2>&1

    echo "[$(date)] Scenario ${i}: scDistill completed"

    # Regenerate visualization
    echo "[$(date)] Scenario ${i}: Generating figures"
    Rscript visualize.R >> "${LOG_FILE}" 2>&1 || echo "Warning: visualize.R failed for scenario ${i}"

    echo "[$(date)] Scenario ${i}: Done"
done

echo ""
echo "=========================================="
echo "All scenarios completed"
echo "End time: $(date)"
echo "=========================================="
