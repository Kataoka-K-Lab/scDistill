#!/usr/bin/env Rscript
# ==============================================================================
# render_all.R - Master script to generate all Teacher Ablation figures
# ==============================================================================

# Set working directory to project root
setwd(here::here())

message("========================================")
message("Generating Teacher Ablation Figures")
message("========================================\n")

scripts <- c(
  "01_lfc_scatter.R",
  "02_heatmap.R",
  "03_umap.R",
  "04_execution_time.R",
  "05_metrics_comparison.R",
  "06_de_summary.R",
  "07_grid_scenarios.R"
)

src_dir <- here::here("benchmarks/2_Teachers/figures/src")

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
message("Output directory: benchmarks/2_Teachers/figures/")
message("========================================")
