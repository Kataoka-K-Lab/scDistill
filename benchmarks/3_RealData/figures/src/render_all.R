#!/usr/bin/env Rscript
# ==============================================================================
# render_all.R - Master script to generate all COVID benchmark figures
# ==============================================================================

# Set working directory to project root
setwd(here::here())

message("========================================")
message("Generating COVID Benchmark Figures")
message("========================================\n")

scripts <- c(
  "01_scvi_vs_scdistill.R",
  "02_venn_diagram.R",
  "03_raw_unique_genes.R",
  "04_venn_intersections.R"
)

src_dir <- here::here("benchmarks/3_RealData/figures/src")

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
message("Output directory: benchmarks/3_RealData/figures/")
message("========================================")
