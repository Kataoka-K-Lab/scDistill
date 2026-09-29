# ==============================================================================
# 00_setup.R - Common setup for Teacher Ablation Study visualizations
# ==============================================================================

library(tidyverse)
library(jsonlite)
library(patchwork)
source(here::here("benchmarks/figure_config.R"))

# ------------------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------------------
BASE_DIR <- here::here("benchmarks/2_Teachers")
RESULTS_DIR <- file.path(BASE_DIR, "results")
FIGURES_DIR <- file.path(BASE_DIR, "figures")

dir.create(file.path(FIGURES_DIR, "main"), showWarnings = FALSE, recursive = TRUE)
dir.create(file.path(FIGURES_DIR, "supplementary"), showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------------------
# Teacher definitions
# ------------------------------------------------------------------------------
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

teacher_colors <- c(
  "#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4"
)

TEACHER_COLORS <- setNames(teacher_colors[1:length(TEACHERS)], TEACHERS)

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

# Grid scenarios (8-16): batch × bio strength combinations
GRID_SCENARIOS <- 8:16

GRID_SCENARIO_INFO <- tibble::tribble(
  ~scenario, ~batch_effect, ~bio_effect,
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

# Ordered factor levels for grid panels (batch x bio effect strength)
BATCH_LEVELS <- c("weak", "medium", "strong")
BIO_LEVELS   <- c("weak", "medium", "strong")

# ------------------------------------------------------------------------------
# Helper: safely convert to numeric
# ------------------------------------------------------------------------------
safe_numeric <- function(x) {
  if (is.null(x) || length(x) == 0) NA_real_ else as.numeric(x)
}

# ------------------------------------------------------------------------------
# Data loading functions
# ------------------------------------------------------------------------------

#' Load benchmark results from CSV (scenarios 1-6)
load_all_metrics <- function() {
  records <- list()
  for (scenario in SCENARIOS) {
    csv_path <- file.path(RESULTS_DIR, paste0("scenario", scenario),
                          "benchmark_summary.csv")
    if (file.exists(csv_path)) {
      data <- read_csv(csv_path, show_col_types = FALSE) %>%
        mutate(
          scenario = scenario,
          scenario_name = SCENARIO_NAMES[as.character(scenario)],
          teacher = method,
          teacher_label = TEACHER_LABELS[method]
        ) %>%
        filter(method %in% TEACHERS)
      records[[length(records) + 1]] <- data
    }
  }
  bind_rows(records)
}

#' Load grid scenario metrics (scenarios 8-16)
load_grid_metrics <- function() {
  records <- list()
  for (scenario in GRID_SCENARIOS) {
    csv_path <- file.path(RESULTS_DIR, paste0("scenario", scenario),
                          "benchmark_summary.csv")
    if (file.exists(csv_path)) {
      data <- read_csv(csv_path, show_col_types = FALSE) %>%
        mutate(
          scenario = scenario,
          teacher = method,
          teacher_label = TEACHER_LABELS[method]
        ) %>%
        filter(method %in% TEACHERS)
      records[[length(records) + 1]] <- data
    }
  }

  df <- bind_rows(records) %>%
    left_join(GRID_SCENARIO_INFO, by = "scenario") %>%
    mutate(
      batch_effect = factor(batch_effect, levels = c("weak", "medium", "strong")),
      bio_effect = factor(bio_effect, levels = c("weak", "medium", "strong")),
      label = paste0(batch_effect, " / ", bio_effect)
    )
  df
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
save_plot <- function(p, filename, width = 10, height = 8, subdir = NULL) {
  outdir <- if (!is.null(subdir)) file.path(FIGURES_DIR, subdir) else FIGURES_DIR
  dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
  ggsave(file.path(outdir, paste0(filename, ".pdf")), p, width = width, height = height)
  ggsave(file.path(outdir, paste0(filename, ".png")), p, width = width, height = height, dpi = 300)
  message("Saved: ", filename, ".pdf/png")
}

message("Setup complete. Teachers: ", paste(TEACHER_LABELS, collapse = ", "))
