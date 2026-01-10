#!/usr/bin/env Rscript
# Covariate Benchmark Visualization - Rendering Wrapper
#
# This script renders the same 5 figures as the parent r_plots directory,
# but uses covariate benchmark data from covariate/results/for_r_viz.
#
# Usage:
#   Rscript render_covariate.R
#
# Output:
#   covariate/results/figures_r/
#     - fig1_metrics_overview.pdf/png
#     - fig2_de_performance.pdf/png
#     - fig3_effect_scatter.pdf/png
#     - fig4_umap_comparison.pdf/png
#     - fig5_before_after.pdf/png

# ============================================================
# Setup
# ============================================================

sep_line <- paste(rep("=", 60), collapse = "")
dash_line <- paste(rep("-", 50), collapse = "")

message(sep_line)
message("Covariate Benchmark Visualization")
message(sep_line)

# Get script directory
args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("--file=", "", args[grep("--file=", args)])
if (length(script_path) > 0) {
  script_dir <- dirname(normalizePath(script_path))
} else if (interactive()) {
  script_dir <- getwd()
} else {
  script_dir <- getwd()
}

message("Script directory: ", script_dir)

# Paths for covariate benchmark
covariate_dir <- script_dir
data_dir <- file.path(covariate_dir, "results/for_r_viz")
output_dir <- file.path(covariate_dir, "results/figures_r")

# Parent R scripts directory
parent_r_dir <- normalizePath(file.path(covariate_dir, "../visualizations/r_plots"))

message("Data directory: ", data_dir)
message("Output directory: ", output_dir)
message("Parent R scripts: ", parent_r_dir)

# Verify data directory exists
if (!dir.exists(data_dir)) {
  stop("Data directory not found: ", data_dir,
       "\nRun export_for_r.py first to generate data.")
}

# Create output directory
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# ============================================================
# Load packages and setup (from parent)
# ============================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(ggplot2)
  library(patchwork)
  library(viridis)
  library(cowplot)
  library(scales)
})

# Color palettes (same as parent)
scenario_colors <- c(
  "scenario1" = "#1f77b4",
  "scenario2" = "#ff7f0e",
  "scenario3" = "#2ca02c",
  "scenario4" = "#d62728",
  "scenario5" = "#9467bd",
  "scenario6" = "#8c564b"
)

model_colors <- c(
  "Teacher" = "#3498db",
  "Student" = "#e74c3c"
)

de_colors <- c(
  "DE" = "#e74c3c",
  "Non-DE" = "#bdc3c7"
)

batch_palette <- c(
  "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
  "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
)

condition_colors <- c(
  "control" = "#3498db",
  "treated" = "#e74c3c"
)

# Theme
theme_benchmark <- function(font_size = 12) {
  theme_cowplot(font_size = font_size) +
    theme(
      plot.title = element_text(face = "bold", size = font_size * 1.2),
      strip.background = element_rect(fill = "gray95", color = NA),
      strip.text = element_text(face = "bold"),
      legend.position = "bottom",
      legend.box = "horizontal",
      panel.grid.major = element_line(color = "gray90", linewidth = 0.3),
      panel.grid.minor = element_blank()
    )
}

theme_set(theme_benchmark())

# Utility functions
load_metrics_long <- function() {
  read_csv(file.path(data_dir, "metrics_long.csv"), show_col_types = FALSE)
}

load_umap <- function(scenario) {
  read_csv(file.path(data_dir, paste0(scenario, "_umap.csv")), show_col_types = FALSE)
}

load_lfc <- function(scenario) {
  read_csv(file.path(data_dir, paste0(scenario, "_lfc.csv")), show_col_types = FALSE)
}

get_available_scenarios <- function() {
  files <- list.files(data_dir, pattern = "_umap\\.csv$")
  gsub("_umap\\.csv$", "", files)
}

save_figure <- function(plot, name, width = 10, height = 8, dpi = 300) {
  pdf_path <- file.path(output_dir, paste0(name, ".pdf"))
  ggsave(pdf_path, plot, width = width, height = height, device = "pdf")
  message("Saved: ", pdf_path)

  png_path <- file.path(output_dir, paste0(name, ".png"))
  ggsave(png_path, plot, width = width, height = height, dpi = dpi, device = "png")
  message("Saved: ", png_path)

  invisible(list(pdf = pdf_path, png = png_path))
}

format_pval <- function(p) {
  ifelse(p < 0.001, "< 0.001", sprintf("%.3f", p))
}

cor_with_ci <- function(x, y, conf.level = 0.95) {
  test <- cor.test(x, y, method = "pearson", conf.level = conf.level)
  list(
    estimate = test$estimate,
    ci_low = test$conf.int[1],
    ci_high = test$conf.int[2],
    p.value = test$p.value
  )
}

message("\nSetup complete.")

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

  fig_path <- file.path(parent_r_dir, fig)
  if (!file.exists(fig_path)) {
    message("WARNING: Script not found: ", fig_path)
    results[[fig]] <- "SKIPPED: File not found"
    next
  }

  tryCatch({
    # Read the script content
    script_content <- readLines(fig_path, warn = FALSE)

    # Remove the source("00_setup.R") line since we've already set up
    script_content <- script_content[!grepl('source\\("00_setup.R"\\)', script_content)]

    # Parse and evaluate the modified script
    expr <- parse(text = paste(script_content, collapse = "\n"))
    eval(expr, envir = globalenv())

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
# Output Files
# ============================================================

message("\nOutput directory: ", output_dir)
message("\nGenerated files:")
if (dir.exists(output_dir)) {
  files <- list.files(output_dir, pattern = "\\.(pdf|png|csv)$")
  for (f in sort(files)) {
    message("  ", f)
  }
}

message("\nDone!")
