#!/usr/bin/env Rscript
# ==============================================================================
# render_all.R - Master script to generate all benchmark figures
# ==============================================================================

# Set working directory to project root
setwd(here::here())

message("========================================")
message("Generating Benchmark Figures")
message("========================================\n")

scripts <- c(
  "01_lfc_scatter.R",
  "02_residual_plot.R",
  "03_heatmap.R",
  "04_umap.R",
  "05_execution_time.R",
  "06_metrics_comparison.R",
  "07_volcano.R",
  "10_grid_sweep.R"
)

src_dir <- here::here("benchmarks/1_Method_Comparison/figures/src")

for (script in scripts) {
  script_path <- file.path(src_dir, script)
  message("\n========================================")
  message("Running: ", script)
  message("========================================")

  tryCatch({
    source(script_path)
  }, error = function(e) {
    message("ERROR in ", script, ": ", e$message)
  })
}

message("\n========================================")
message("All figures generated!")
message("Output directory: benchmarks/1_Method_Comparison/figures/")
message("========================================")
