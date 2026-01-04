# Render All Figures
# Master script to generate all benchmark visualization figures

#!/usr/bin/env Rscript

# ============================================================
# Setup
# ============================================================

sep_line <- paste(rep("=", 60), collapse = "")
dash_line <- paste(rep("-", 50), collapse = "")

message(sep_line)
message("scDistill Benchmark Visualization - Rendering All Figures")
message(sep_line)

# Set working directory to script location
args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("--file=", "", args[grep("--file=", args)])
if (length(script_path) > 0) {
  script_dir <- dirname(script_path)
} else if (interactive()) {
  script_dir <- getwd()  # Use current working directory
} else {
  script_dir <- getwd()
}
setwd(script_dir)

message("Working directory: ", getwd())

# ============================================================
# Render Each Figure
# ============================================================

figures <- c(
  "01_metrics_overview.R",
  "02_de_performance.R",
  "03_effect_scatter.R",
  "04_umap_comparison.R",
  "05_before_after.R"
)

results <- list()

for (fig in figures) {
  message("\n", dash_line)
  message("Rendering: ", fig)
  message(dash_line)

  tryCatch({
    source(fig, local = new.env())
    results[[fig]] <- "SUCCESS"
  }, error = function(e) {
    message("ERROR in ", fig, ": ", e$message)
    results[[fig]] <- paste("FAILED:", e$message)
  })
}

# ============================================================
# Summary
# ============================================================

message("\n", sep_line)
message("RENDERING COMPLETE")
message(sep_line)

for (fig in names(results)) {
  status <- results[[fig]]
  icon <- ifelse(status == "SUCCESS", "[OK]", "[FAIL]")
  message(sprintf("%-35s %s", fig, icon))
}

# Count results
n_success <- sum(sapply(results, function(x) x == "SUCCESS"))
n_fail <- length(results) - n_success

message("\nTotal: ", n_success, "/", length(results), " figures rendered successfully")

if (n_fail > 0) {
  message("\nFailed figures:")
  for (fig in names(results)) {
    if (results[[fig]] != "SUCCESS") {
      message("  - ", fig, ": ", results[[fig]])
    }
  }
}

# ============================================================
# Output Location
# ============================================================

base_dir <- normalizePath(file.path(script_dir, "../.."))
output_dir <- file.path(base_dir, "results/figures_r")

message("\nOutput directory: ", output_dir)
message("\nGenerated files:")
if (dir.exists(output_dir)) {
  files <- list.files(output_dir, pattern = "\\.(pdf|png)$")
  for (f in sort(files)) {
    message("  ", f)
  }
}

message("\nDone!")
