# scDistill Benchmark Visualization - Setup
# Common packages, themes, and utility functions

# ============================================================
# Package Loading
# ============================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(ggplot2)
  library(patchwork)
  library(viridis)
  library(cowplot)
  library(scales)
})

# ============================================================
# Paths
# ============================================================

# Base directories (relative to this script)
# Try multiple methods to get script directory
get_script_dir <- function() {
  # Method 1: sys.frame
  tryCatch({
    if (!is.null(sys.frame(1)$ofile)) {
      return(dirname(sys.frame(1)$ofile))
    }
  }, error = function(e) {})

  # Method 2: commandArgs
  args <- commandArgs(trailingOnly = FALSE)
  script_path <- sub("--file=", "", args[grep("--file=", args)])
  if (length(script_path) > 0) {
    return(dirname(script_path))
  }

  # Method 3: Use current working directory
  return(getwd())
}

script_dir <- get_script_dir()
base_dir <- normalizePath(file.path(script_dir, "../.."))

data_dir <- file.path(base_dir, "results/for_r_viz")
output_dir <- file.path(base_dir, "results/figures_r")

# Create output directory if needed
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# ============================================================
# Color Palettes
# ============================================================

# Scenario colors (consistent across figures)
scenario_colors <- c(
  "scenario1" = "#1f77b4",
  "scenario2" = "#ff7f0e",
  "scenario3" = "#2ca02c",
  "scenario4" = "#d62728",
  "scenario5" = "#9467bd",
  "scenario6" = "#8c564b"
)

# Model type colors (Teacher vs Student)
model_colors <- c(
  "Teacher" = "#3498db",
  "Student" = "#e74c3c"
)

# DE/Non-DE colors
de_colors <- c(
  "DE" = "#e74c3c",
  "Non-DE" = "#bdc3c7"
)

# Batch colors
batch_palette <- c(
  "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
  "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
)

# Condition colors
condition_colors <- c(
  "control" = "#3498db",
  "treated" = "#e74c3c"
)

# ============================================================
# Theme
# ============================================================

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

# Set default theme
theme_set(theme_benchmark())

# ============================================================
# Utility Functions
# ============================================================

#' Load metrics in long format
load_metrics_long <- function() {
  read_csv(file.path(data_dir, "metrics_long.csv"), show_col_types = FALSE)
}

#' Load UMAP data for a scenario
load_umap <- function(scenario) {
  read_csv(file.path(data_dir, paste0(scenario, "_umap.csv")), show_col_types = FALSE)
}

#' Load LFC data for a scenario
load_lfc <- function(scenario) {
  read_csv(file.path(data_dir, paste0(scenario, "_lfc.csv")), show_col_types = FALSE)
}

#' Load all available scenarios
get_available_scenarios <- function() {
  files <- list.files(data_dir, pattern = "_umap\\.csv$")
  gsub("_umap\\.csv$", "", files)
}

#' Save figure in both PDF and PNG formats
save_figure <- function(plot, name, width = 10, height = 8, dpi = 300) {
  # PDF
  pdf_path <- file.path(output_dir, paste0(name, ".pdf"))
  ggsave(pdf_path, plot, width = width, height = height, device = "pdf")
  message("Saved: ", pdf_path)

  # PNG
  png_path <- file.path(output_dir, paste0(name, ".png"))
  ggsave(png_path, plot, width = width, height = height, dpi = dpi, device = "png")
  message("Saved: ", png_path)

  invisible(list(pdf = pdf_path, png = png_path))
}

#' Format p-value for display
format_pval <- function(p) {
  ifelse(p < 0.001, "< 0.001", sprintf("%.3f", p))
}

#' Calculate correlation with confidence interval
cor_with_ci <- function(x, y, conf.level = 0.95) {
  test <- cor.test(x, y, method = "pearson", conf.level = conf.level)
  list(
    estimate = test$estimate,
    ci_low = test$conf.int[1],
    ci_high = test$conf.int[2],
    p.value = test$p.value
  )
}

message("Setup complete. Data directory: ", data_dir)
message("Output directory: ", output_dir)
