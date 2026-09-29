# ==============================================================================
# 00_setup.R - Common setup for Method Comparison benchmark figures
# ==============================================================================

library(tidyverse)
library(jsonlite)
library(patchwork)
source(here::here("benchmarks/figure_config.R"))

# ------------------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------------------
RESULTS_DIR <- here::here("benchmarks/1_Method_Comparison/results")
FIGURES_DIR <- here::here("benchmarks/1_Method_Comparison/figures")

dir.create(file.path(FIGURES_DIR, "main"), showWarnings = FALSE, recursive = TRUE)
dir.create(file.path(FIGURES_DIR, "data"), showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------------------
# Method definitions
# ------------------------------------------------------------------------------
METHODS <- c("raw", "scdistill", "scvi", "scanvi", "scdisinfact",
             "scgen", "fastmnn", "harmonypy", "bbknn", "liger", "symphony")

METHOD_LABELS <- c(
  "raw" = "Raw",
  "scdistill" = "scDistill",
  "scvi" = "scVI",
  "scanvi" = "scANVI",
  "scdisinfact" = "scDisInFact",
  "scgen" = "scGen",
  "fastmnn" = "FastMNN",
  "harmonypy" = "Harmony",
  "bbknn" = "BBKNN",
  "liger" = "LIGER",
  "symphony" = "Symphony"
)

METHOD_COLORS <- c(
  "raw" = "#808080",
  "scdistill" = "#E64B35",
  "scvi" = "#4DBBD5",
  "scanvi" = "#00A087",
  "scdisinfact" = "#3C5488",
  "scgen" = "#7E6148",
  "fastmnn" = "#F39B7F",
  "harmonypy" = "#91D1C2",
  "bbknn" = "#B09C85",
  "liger" = "#8491B4",
  "symphony" = "#DC0000"
)

# Methods that output corrected gene expression (can compute DE)
DE_METHODS <- c("scdistill", "scvi", "scanvi", "scdisinfact", "scgen")

# ------------------------------------------------------------------------------
# Grid sweep scenarios (8-16): batch × bio strength combinations
# ------------------------------------------------------------------------------
GRID_SCENARIOS <- c(8, 9, 10, 11, 12, 13, 14, 15, 16)

GRID_SCENARIO_INFO <- tibble::tribble(
  ~scenario, ~batch_strength, ~bio_strength,
  8,  "medium", "weak",
  9,  "weak",   "weak",
  10, "weak",   "medium",
  11, "weak",   "strong",
  12, "medium", "medium",
  13, "strong", "weak",
  14, "strong", "medium",
  15, "strong", "strong",
  16, "medium", "strong",
)

message("Setup complete: ", length(METHODS), " methods defined")
