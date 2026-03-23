#!/usr/bin/env Rscript
# ==============================================================================
# render_all.R - Generate all paper figures
# Output: visualization/figures/main/ and visualization/figures/supplementary/
# ==============================================================================

setwd(here::here())

message("========================================")
message("Generating Paper Figures")
message("========================================\n")

scripts <- c(
  # Main figures
  "fig1_method_comparison.R",   # Dotplot + DE sweep + Confidence
  "fig2_teacher_comparison.R",  # Teacher dotplot + Grid sweep
  "fig3_real_data.R",           # UMAP + COVID recall + FP rate
  # Supplementary figures
  "figS1_execution_time.R",
  "figS2_umap_scenarios.R",
  "figS3_grid_sweep.R",
  "figS4_covid_supplementary.R"
)

src_dir <- here::here("visualization/figures/src")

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
message("All paper figures generated!")
message("Main:          visualization/figures/main/")
message("Supplementary: visualization/figures/supplementary/")
message("========================================")
