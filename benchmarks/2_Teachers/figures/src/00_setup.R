# ==============================================================================
# 00_setup.R - Common setup for Teacher Ablation Study visualizations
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
BASE_DIR <- here::here("benchmarks/2_Teachers")
RESULTS_DIR <- file.path(BASE_DIR, "results")
FIGURES_DIR <- file.path(BASE_DIR, "figures")
DATA_DIR <- here::here("simulation/results")

dir.create(FIGURES_DIR, showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------------------
# Teacher definitions with colors
# ------------------------------------------------------------------------------
# Use a distinct color palette for teachers
teacher_colors <- c(
  "#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4"
)

TEACHERS <- c(

  "scdistill_harmony", "scdistill_combat", "scdistill_scanorama",
  "scdistill_fastmnn", "scdistill_symphony", "scdistill_liger"
)

TEACHER_LABELS <- c(
  "scdistill_harmony" = "Harmony",
  "scdistill_combat" = "ComBat",
  "scdistill_scanorama" = "Scanorama",
  "scdistill_fastmnn" = "FastMNN",
  "scdistill_symphony" = "Symphony",
  "scdistill_liger" = "LIGER"
)

TEACHER_COLORS <- setNames(
  teacher_colors[1:length(TEACHERS)],
  TEACHERS
)

# Short labels for plots
TEACHER_LABELS_SHORT <- c(
  "scdistill_harmony" = "Harmony",
  "scdistill_combat" = "ComBat",
  "scdistill_scanorama" = "Scanorama",
  "scdistill_fastmnn" = "FastMNN",
  "scdistill_symphony" = "Symphony",
  "scdistill_liger" = "LIGER"
)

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
# Grid scenario definitions (batch_effect × bio_effect)
# ------------------------------------------------------------------------------
GRID_SCENARIOS <- 8:16

# Grid scenario mapping: scenario -> (batch_effect, bio_effect)
GRID_SCENARIO_INFO <- tibble::tribble(
  ~scenario, ~batch_effect, ~bio_effect, ~label,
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

#' Helper to safely convert to numeric (handles NULL)
safe_numeric <- function(x) {
  if (is.null(x) || length(x) == 0) NA_real_ else as.numeric(x)
}

#' Load all metrics from JSON files
load_all_metrics <- function() {
  records <- list()

  for (scenario in SCENARIOS) {
    for (teacher in TEACHERS) {
      metrics_path <- file.path(
        RESULTS_DIR,
        paste0("scenario", scenario),
        teacher,
        "metrics",
        "metrics.json"
      )

      if (file.exists(metrics_path)) {
        data <- fromJSON(metrics_path, flatten = TRUE)
        metrics <- data$metrics
        # Convert to data.frame with scalar values (handle NULL -> NA)
        metrics_df <- data.frame(
          method = as.character(metrics$method),
          training_time = safe_numeric(metrics$training_time),
          isolated_labels = safe_numeric(metrics$isolated_labels),
          kmeans_nmi = safe_numeric(metrics$kmeans_nmi),
          kmeans_ari = safe_numeric(metrics$kmeans_ari),
          silhouette_label = safe_numeric(metrics$silhouette_label),
          clisi = safe_numeric(metrics$clisi),
          bras = safe_numeric(metrics$bras),
          ilisi = safe_numeric(metrics$ilisi),
          kbet = safe_numeric(metrics$kbet),
          graph_connectivity = safe_numeric(metrics$graph_connectivity),
          pcr_comparison = safe_numeric(metrics$pcr_comparison),
          batch_correction = safe_numeric(metrics$batch_correction),
          bio_conservation = safe_numeric(metrics$bio_conservation),
          total = safe_numeric(metrics$total),
          de_precision = safe_numeric(metrics$de_precision),
          de_recall = safe_numeric(metrics$de_recall),
          de_f1 = safe_numeric(metrics$de_f1),
          de_accuracy = safe_numeric(metrics$de_accuracy),
          de_direction = safe_numeric(metrics$de_direction),
          de_n_pred = safe_numeric(metrics$de_n_pred),
          de_n_true = safe_numeric(metrics$de_n_true),
          de_n_tp = safe_numeric(metrics$de_n_tp),
          scenario = scenario,
          scenario_name = SCENARIO_NAMES[as.character(scenario)],
          teacher = teacher,
          teacher_label = TEACHER_LABELS[teacher],
          stringsAsFactors = FALSE
        )
        records[[length(records) + 1]] <- metrics_df
      }
    }
  }

  bind_rows(records)
}

#' Load metrics for grid scenarios (8-16)
load_grid_metrics <- function() {
  records <- list()

  for (scenario in GRID_SCENARIOS) {
    for (teacher in TEACHERS) {
      metrics_path <- file.path(
        RESULTS_DIR,
        paste0("scenario", scenario),
        teacher,
        "metrics",
        "metrics.json"
      )

      if (file.exists(metrics_path)) {
        data <- fromJSON(metrics_path, flatten = TRUE)
        metrics <- data$metrics
        # Convert to data.frame with scalar values (handle NULL -> NA)
        metrics_df <- data.frame(
          method = as.character(metrics$method),
          training_time = safe_numeric(metrics$training_time),
          isolated_labels = safe_numeric(metrics$isolated_labels),
          kmeans_nmi = safe_numeric(metrics$kmeans_nmi),
          kmeans_ari = safe_numeric(metrics$kmeans_ari),
          silhouette_label = safe_numeric(metrics$silhouette_label),
          clisi = safe_numeric(metrics$clisi),
          bras = safe_numeric(metrics$bras),
          ilisi = safe_numeric(metrics$ilisi),
          kbet = safe_numeric(metrics$kbet),
          graph_connectivity = safe_numeric(metrics$graph_connectivity),
          pcr_comparison = safe_numeric(metrics$pcr_comparison),
          batch_correction = safe_numeric(metrics$batch_correction),
          bio_conservation = safe_numeric(metrics$bio_conservation),
          total = safe_numeric(metrics$total),
          de_precision = safe_numeric(metrics$de_precision),
          de_recall = safe_numeric(metrics$de_recall),
          de_f1 = safe_numeric(metrics$de_f1),
          de_accuracy = safe_numeric(metrics$de_accuracy),
          de_direction = safe_numeric(metrics$de_direction),
          de_n_pred = safe_numeric(metrics$de_n_pred),
          de_n_true = safe_numeric(metrics$de_n_true),
          de_n_tp = safe_numeric(metrics$de_n_tp),
          scenario = scenario,
          teacher = teacher,
          teacher_label = TEACHER_LABELS[teacher],
          stringsAsFactors = FALSE
        )
        records[[length(records) + 1]] <- metrics_df
      }
    }
  }

  # Join with grid scenario info
  result <- bind_rows(records) %>%
    left_join(GRID_SCENARIO_INFO, by = "scenario") %>%
    mutate(
      batch_effect = factor(batch_effect, levels = BATCH_LEVELS),
      bio_effect = factor(bio_effect, levels = BIO_LEVELS)
    )

  result
}

#' Load DE results for a specific teacher and scenario
load_de_results <- function(scenario, teacher) {
  de_path <- file.path(
    RESULTS_DIR,
    paste0("scenario", scenario),
    teacher,
    "de_results.csv"
  )

  if (!file.exists(de_path)) {
    return(NULL)
  }

  read_csv(de_path, show_col_types = FALSE)
}

#' Load ground truth DE from h5ad (requires Python)
#' No caching - always loads fresh from h5ad
load_ground_truth <- function(scenario) {
  # Use tempfile to avoid cache issues
  tmp_file <- tempfile(pattern = sprintf("gt_scenario%d_", scenario), fileext = ".csv")

  py_script <- sprintf('
import scanpy as sc
import pandas as pd
adata = sc.read_h5ad("simulation/results/scenario%d/data.h5ad")
gt = pd.DataFrame({
    "gene": adata.var_names.values,
    "gt_is_de": adata.var["is_de_gene"].values,
    "gt_lfc": adata.var["de_log2fc"].values
})
gt.to_csv("%s", index=False)
', scenario, tmp_file)

  system(paste("uv run python -c", shQuote(py_script)), intern = TRUE)
  result <- read_csv(tmp_file, show_col_types = FALSE)
  unlink(tmp_file)  # Clean up temp file
  result
}

#' Load all DE results with ground truth
load_all_de_with_gt <- function() {
  records <- list()

  for (scenario in SCENARIOS) {
    # Load ground truth
    gt <- load_ground_truth(scenario)

    for (teacher in TEACHERS) {
      de <- load_de_results(scenario, teacher)

      if (!is.null(de)) {
        # Merge with ground truth
        merged <- gt %>%
          left_join(de, by = "gene") %>%
          mutate(
            scenario = scenario,
            scenario_name = SCENARIO_NAMES[as.character(scenario)],
            teacher = teacher,
            teacher_label = TEACHER_LABELS[teacher]
          )

        # Standardize confidence column
        if ("fdr" %in% names(merged)) {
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

message("Setup complete. Teachers: ", paste(TEACHER_LABELS, collapse = ", "))
