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
# Method definitions with NPG colors
# ------------------------------------------------------------------------------
# NPG palette from ggsci
npg_colors <- pal_npg("nrc")(10)

METHODS <- c(
  "scdistill", "scvi", "scanvi", "scdisinfact",
  "harmonypy", "bbknn", "fastmnn", "liger", "symphony"
)

METHOD_LABELS <- c(
  "scdistill" = "scDistill",
  "scvi" = "scVI",
  "scanvi" = "scANVI",
  "scdisinfact" = "scDisInFact",
  "harmonypy" = "Harmony",
  "bbknn" = "BBKNN",
  "fastmnn" = "FastMNN",
  "liger" = "LIGER",
  "symphony" = "Symphony"
)

METHOD_COLORS <- setNames(
  npg_colors[1:length(METHODS)],
  METHODS
)

# DE-capable methods
DE_METHODS <- c("scdistill", "scvi", "scanvi", "scdisinfact")

# ------------------------------------------------------------------------------
# Scenario definitions
# ------------------------------------------------------------------------------
SCENARIOS <- 1:6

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
  # Use Python to extract ground truth
  py_script <- sprintf('
import scanpy as sc
import pandas as pd
adata = sc.read_h5ad("simulation/results/scenario%d/data.h5ad")
gt = pd.DataFrame({
    "gene": adata.var_names.values,
    "gt_is_de": adata.var["is_de_gene"].values,
    "gt_lfc": adata.var["de_log2fc"].values
})
gt.to_csv("/tmp/gt_scenario%d.csv", index=False)
', scenario, scenario)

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
