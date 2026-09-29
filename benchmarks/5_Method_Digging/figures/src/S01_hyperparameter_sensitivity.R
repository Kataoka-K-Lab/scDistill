#!/usr/bin/env Rscript
# ==============================================================================
# S01_hyperparameter_sensitivity.R - Supplementary Figure 7
# Hyperparameter sensitivity analysis for scDistill.
# Defaults: n_hidden=128, n_layers=2, dropout_rate=0.1, n_pca=50.
# ==============================================================================

library(tidyverse)
library(patchwork)
source(here::here("benchmarks/figure_config.R"))

BASE_DIR <- here::here("benchmarks/5_Method_Digging")
DATA_DIR <- file.path(BASE_DIR, "data")
OUTPUT_DIR <- file.path(BASE_DIR, "figures/supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

# ------------------------------------------------------------------------------
# Load sweep results
# ------------------------------------------------------------------------------
message("Loading hyperparameter sweep results...")

sweep_path <- file.path(DATA_DIR, "hyperparameter_sweep.csv")
stopifnot(file.exists(sweep_path))

df <- read_csv(sweep_path, show_col_types = FALSE)
message(sprintf("Loaded %d configurations", nrow(df)))

DEFAULTS <- list(n_hidden = 128, n_layers = 2, dropout_rate = 0.1, n_pca = 50)

PARAM_LABELS <- c(
  "n_hidden" = "Hidden units",
  "n_layers" = "Encoder/decoder layers",
  "dropout_rate" = "Dropout rate",
  "n_pca" = "PCA components"
)

# Augment sweep results with the default-parameter row so every sweep
# includes the default point (otherwise the default value can appear missing
# from the x-axis for parameters whose sweep grid omits it).
default_row <- df %>%
  filter(n_hidden == DEFAULTS$n_hidden, n_layers == DEFAULTS$n_layers,
         dropout_rate == DEFAULTS$dropout_rate, n_pca == DEFAULTS$n_pca) %>%
  slice(1)

if (nrow(default_row) > 0) {
  augmented <- list()
  for (p in names(PARAM_LABELS)) {
    add <- default_row %>% mutate(sweep_param = p,
                                  sweep_value = DEFAULTS[[p]])
    augmented[[p]] <- add
  }
  df <- bind_rows(df, bind_rows(augmented)) %>%
    distinct(sweep_param, sweep_value, .keep_all = TRUE)
}

METRIC_COLORS <- c(
  "DE F1" = "#E64B35",
  "Batch Correction" = "#4DBBD5",
  "Bio Conservation" = "#00A087"
)

# ==============================================================================
# Plot helper
# ==============================================================================
create_sweep_plot <- function(data, param_name, param_label, default_val) {
  plot_df <- data %>%
    filter(sweep_param == param_name) %>%
    select(sweep_value, de_f1, batch_correction, bio_conservation) %>%
    pivot_longer(
      cols = c(de_f1, batch_correction, bio_conservation),
      names_to = "metric",
      values_to = "value"
    ) %>%
    mutate(
      metric_label = case_when(
        metric == "de_f1" ~ "DE F1",
        metric == "batch_correction" ~ "Batch Correction",
        metric == "bio_conservation" ~ "Bio Conservation"
      ),
      metric_label = factor(metric_label,
                            levels = c("DE F1", "Batch Correction", "Bio Conservation"))
    ) %>%
    arrange(sweep_value)

  # Ensure numeric order on the x-axis even when values are discrete
  plot_df <- plot_df %>%
    mutate(sweep_value_f = factor(sweep_value, levels = sort(unique(sweep_value))))

  default_x <- factor(default_val, levels = levels(plot_df$sweep_value_f))

  ggplot(plot_df, aes(x = sweep_value_f, y = value,
                      color = metric_label, group = metric_label)) +
    geom_vline(xintercept = as.numeric(default_x),
               linetype = "dashed", color = "grey50", alpha = 0.7) +
    geom_line(linewidth = 1.4) +
    geom_point(size = 4) +
    scale_color_manual(values = METRIC_COLORS, name = NULL) +
    labs(
      title = param_label,
      x = param_label,
      y = "Score",
      caption = sprintf("Default: %s", default_val)
    ) +
    theme_bw(base_size = BASE_SIZE) +
    theme(
      legend.position = "bottom",
      legend.text = element_text(size = BASE_SIZE - 1),
      plot.title = element_text(face = "bold", hjust = 0.5,
                                size = BASE_SIZE + 1),
      plot.caption = element_text(size = BASE_SIZE - 2,
                                  color = "grey40", hjust = 0.5),
      axis.text = element_text(size = BASE_SIZE - 2),
      axis.title = element_text(size = BASE_SIZE - 1),
      panel.grid.minor = element_blank()
    ) +
    ylim(0, 1)
}

message("Creating individual sweep plots...")

p_hidden <- create_sweep_plot(df, "n_hidden", "Hidden units",
                              DEFAULTS$n_hidden)
p_layers <- create_sweep_plot(df, "n_layers", "Encoder/decoder layers",
                              DEFAULTS$n_layers)
p_dropout <- create_sweep_plot(df, "dropout_rate", "Dropout rate",
                               DEFAULTS$dropout_rate)
p_pca <- create_sweep_plot(df, "n_pca", "PCA components",
                           DEFAULTS$n_pca)

# ==============================================================================
# Combined panel
# ==============================================================================
message("Creating combined panel...")

p_combined <- (p_hidden + p_layers) / (p_dropout + p_pca) +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")

p_combined <- p_combined +
  plot_annotation(
    title = "scDistill hyperparameter sensitivity",
    subtitle = "Dashed line marks the default value (n_hidden=128, layers=2, dropout=0.1, PCA=50).",
    theme = theme(
      plot.title = element_text(face = "bold", size = BASE_SIZE + 3, hjust = 0.5),
      plot.subtitle = element_text(size = BASE_SIZE - 1, hjust = 0.5, color = "grey30")
    )
  )

ggsave(file.path(OUTPUT_DIR, "figS7_hyperparameter_sensitivity.pdf"),
       p_combined, width = fig_dim("figS3")$w, height = fig_dim("figS3")$h)
ggsave(file.path(OUTPUT_DIR, "figS7_hyperparameter_sensitivity.png"),
       p_combined, width = fig_dim("figS3")$w, height = fig_dim("figS3")$h, dpi = fig_dim("figS3")$dpi)
message("Saved: figS7_hyperparameter_sensitivity.pdf/png")

message("\nSupplementary Figure 7 complete!")
