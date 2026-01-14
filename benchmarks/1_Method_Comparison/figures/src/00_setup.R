# ==============================================================================
# 00_setup.R - Common setup for benchmark visualizations
# ==============================================================================

library(tidyverse)
library(jsonlite)
library(ggsci)
library(patchwork)
library(ggrepel)
library(pheatmap)
library(RColorBrewer)

# ------------------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------------------
BASE_DIR <- here::here("benchmarks/1_Method_Comparison")
RESULTS_DIR <- file.path(BASE_DIR, "results")
FIGURES_DIR <- file.path(BASE_DIR, "figures")
DATA_DIR <- here::here("simulation/results")

dir.create(FIGURES_DIR, showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------------------
# Method definitions with custom colors
# ------------------------------------------------------------------------------
# NPG palette from ggsci as base
npg_colors <- pal_npg("nrc")(10)

METHODS <- c(
  "raw",  # Baseline (no batch correction)
  "scdistill", "scdistill_fastmnn", "scvi", "scanvi", "scdisinfact",
  "harmonypy", "bbknn", "fastmnn", "liger", "symphony"
)

METHOD_LABELS <- c(
  "raw" = "Raw (no correction)",
  "scdistill" = "scDistill (Harmony)",
  "scdistill_fastmnn" = "scDistill (fastMNN)",
  "scvi" = "scVI",
  "scanvi" = "scANVI",
  "scdisinfact" = "scDisInFact",
  "harmonypy" = "Harmony",
  "bbknn" = "BBKNN",
  "fastmnn" = "FastMNN",
  "liger" = "LIGER",
  "symphony" = "Symphony"
)

# Custom colors for better distinction
# LIGER uses purple instead of default to avoid overlap with scDistill (red)
METHOD_COLORS <- c(
  "raw" = "#808080",              # Gray (baseline)
  "scdistill" = npg_colors[1],    # Red
  "scdistill_fastmnn" = "#8B0000", # Dark red (distinguish from scDistill)
  "scvi" = npg_colors[2],         # Blue
  "scanvi" = npg_colors[3],       # Orange
  "scdisinfact" = npg_colors[4],  # Green
  "harmonypy" = npg_colors[5],    # Purple
  "bbknn" = npg_colors[6],        # Brown
  "fastmnn" = npg_colors[7],      # Pink
  "liger" = "#9467BD",            # Distinct purple/violet
  "symphony" = npg_colors[9]      # Gray
)

# DE-capable methods
DE_METHODS <- c("raw", "scdistill", "scdistill_fastmnn", "scvi", "scanvi", "scdisinfact")

# ------------------------------------------------------------------------------
# Scenario definitions
# ------------------------------------------------------------------------------
SCENARIOS <- c(1:6)

SCENARIO_NAMES <- c(
  "1" = "Scenario 1:\nBalanced",
  "2" = "Scenario 2:\nMultiple covariates",
  "3" = "Scenario 3:\nImbalanced batches",
  "4" = "Scenario 4:\nWeak confounding",
  "5" = "Scenario 5:\nStrong confounding",
  "6" = "Scenario 6:\nZINB"
)

SCENARIO_NAMES_SHORT <- c(
  "1" = "S1: Balanced",
  "2" = "S2: Multi-cov",
  "3" = "S3: Imbalanced",
  "4" = "S4: Weak conf",
  "5" = "S5: Strong conf",
  "6" = "S6: ZINB"
)

# ------------------------------------------------------------------------------
# Grid scenarios: batch_effect_strength × biological_effect_strength
# ------------------------------------------------------------------------------
GRID_SCENARIOS <- c(9:16)

# Grid scenarios 8-16:
#   8: Medium batch / Weak bio (M/W)
#   9-15: Full grid combinations
#   16: Medium batch / Strong bio (M/S) - restored from backup

GRID_SCENARIO_INFO <- tibble::tribble(
  ~scenario, ~batch_strength, ~bio_strength, ~label,
  8,  "medium", "weak",   "M/W",
  9,  "weak",   "weak",   "W/W",
  10, "weak",   "medium", "W/M",
  11, "weak",   "strong", "W/S",
  12, "medium", "medium", "M/M",
  13, "strong", "weak",   "S/W",
  14, "strong", "medium", "S/M",
  15, "strong", "strong", "S/S",
  16, "medium", "strong", "M/S"
)

# Factor levels for ordered plotting
BATCH_LEVELS <- c("weak", "medium", "strong")
BIO_LEVELS <- c("weak", "medium", "strong")

# ------------------------------------------------------------------------------
# Data loading functions
# ------------------------------------------------------------------------------

#' Load all metrics from JSON files
load_all_metrics <- function() {
  records <- list()

  for (scenario in SCENARIOS) {
    for (method in METHODS) {
      metrics_path <- file.path(
        RESULTS_DIR,
        paste0("scenario", scenario),
        method,
        "metrics",
        "metrics.json"
      )

      if (file.exists(metrics_path)) {
        data <- fromJSON(metrics_path)
        metrics <- data$metrics
        # Convert NULL values to NA (for proper bind_rows handling)
        metrics <- lapply(metrics, function(x) if (is.null(x)) NA else x)
        metrics$scenario <- scenario
        metrics$scenario_name <- SCENARIO_NAMES[as.character(scenario)]
        metrics$method <- method
        metrics$method_label <- METHOD_LABELS[method]
        records[[length(records) + 1]] <- as_tibble(metrics)
      }
    }
  }

  bind_rows(records)
}

#' Load DE results for a specific method and scenario
load_de_results <- function(scenario, method) {
  de_path <- file.path(
    RESULTS_DIR,
    paste0("scenario", scenario),
    method,
    "de_results.csv"
  )

  if (!file.exists(de_path)) {
    return(NULL)
  }

  read_csv(de_path, show_col_types = FALSE)
}

#' Load ground truth DE from h5ad (requires reticulate)
load_ground_truth <- function(scenario) {
  # Use absolute path via DATA_DIR
  data_path <- file.path(DATA_DIR, paste0("scenario", scenario), "data.h5ad")

  # Use Python to extract ground truth
  py_script <- sprintf('
import scanpy as sc
import pandas as pd
adata = sc.read_h5ad("%s")
gt = pd.DataFrame({
    "gene": adata.var_names.values,
    "gt_is_de": adata.var["is_de_gene"].values,
    "gt_lfc": adata.var["de_log2fc"].values
})
gt.to_csv("/tmp/gt_scenario%d.csv", index=False)
', data_path, scenario)

  system(paste("uv run python -c", shQuote(py_script)), intern = TRUE)
  read_csv(sprintf("/tmp/gt_scenario%d.csv", scenario), show_col_types = FALSE)
}

#' Load all DE results with ground truth
load_all_de_with_gt <- function() {
  records <- list()

  for (scenario in SCENARIOS) {
    # Load ground truth
    gt <- load_ground_truth(scenario)

    for (method in DE_METHODS) {
      de <- load_de_results(scenario, method)

      if (!is.null(de)) {
        # Merge with ground truth
        merged <- gt %>%
          left_join(de, by = "gene") %>%
          mutate(
            scenario = scenario,
            scenario_name = SCENARIO_NAMES[as.character(scenario)],
            method = method,
            method_label = METHOD_LABELS[method]
          )

        # Standardize confidence column
        # Higher confidence = more likely DE for all methods
        if ("proba_de" %in% names(merged)) {
          merged$confidence <- merged$proba_de
        } else if ("bayes_factor" %in% names(merged)) {
          merged$confidence <- merged$bayes_factor
        } else if ("gene_score" %in% names(merged)) {
          merged$confidence <- merged$gene_score
        } else if ("fdr" %in% names(merged)) {
          # For FDR: lower is better, so use -log10(fdr) as confidence
          merged$confidence <- -log10(pmax(merged$fdr, 1e-300))
        } else {
          merged$confidence <- NA_real_
        }

        records[[length(records) + 1]] <- merged
      }
    }
  }

  bind_rows(records)
}

# ------------------------------------------------------------------------------
# Common captions
# ------------------------------------------------------------------------------
DE_THRESHOLD_CAPTION <- "DE detection: FDR < 0.05, |LFC| >= 0.2"

# ------------------------------------------------------------------------------
# Plotting theme
# ------------------------------------------------------------------------------
theme_benchmark <- function(base_size = 11) {
  theme_bw(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      strip.background = element_rect(fill = "grey95", color = NA),
      strip.text = element_text(face = "bold"),
      legend.position = "bottom",
      plot.title = element_text(face = "bold", hjust = 0.5)
    )
}

# ------------------------------------------------------------------------------
# Save plot function
# ------------------------------------------------------------------------------
save_plot <- function(p, filename, width = 10, height = 8) {
  ggsave(
    file.path(FIGURES_DIR, paste0(filename, ".pdf")),
    p, width = width, height = height
  )
  ggsave(
    file.path(FIGURES_DIR, paste0(filename, ".png")),
    p, width = width, height = height, dpi = 300
  )
  message("Saved: ", filename, ".pdf/png")
}

message("Setup complete. Methods: ", paste(METHODS, collapse = ", "))
