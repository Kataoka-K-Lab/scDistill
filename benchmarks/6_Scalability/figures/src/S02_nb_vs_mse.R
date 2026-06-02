#!/usr/bin/env Rscript
# ==============================================================================
# S02_nb_vs_mse.R - Supplementary Figure 8
# scDistill DE performance under MSE vs Negative Binomial reconstruction loss.
# Three metrics: AUROC (threshold-free), best F1, and training runtime.
# ==============================================================================

library(tidyverse)
library(patchwork)

BASE_DIR    <- here::here("benchmarks/6_Scalability")
DATA_PATH   <- file.path(BASE_DIR, "results/nb_vs_mse.csv")
OUTPUT_DIR  <- file.path(BASE_DIR, "figures/supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

LOSS_COLORS <- c("MSE" = "#3C5488", "NB" = "#E64B35")

df <- read_csv(DATA_PATH, show_col_types = FALSE) %>%
  filter(!is.na(de_f1)) %>%
  mutate(
    loss = recode(reconstruction_loss, "mse" = "MSE", "nb" = "NB"),
    loss = factor(loss, levels = c("MSE", "NB")),
    scenario_label = paste0("S", scenario, ": ", recode(scenario,
      `1` = "Balanced", `2` = "Multi-cov", `3` = "Imbalanced",
      `4` = "Weak conf", `5` = "Strong conf", `6` = "ZINB"
    )),
    scenario_label = factor(scenario_label, levels = unique(scenario_label[order(scenario)]))
  )

nb_theme <- theme_bw(base_size = BASE_SIZE) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    plot.subtitle = element_text(size = BASE_SIZE - 2, hjust = 0.5, color = "grey30"),
    legend.position = "bottom",
    legend.title = element_text(face = "bold", size = BASE_SIZE - 1),
    legend.text = element_text(size = BASE_SIZE - 1),
    axis.title = element_text(size = BASE_SIZE - 1),
    axis.text = element_text(size = BASE_SIZE - 2),
    axis.text.x = element_text(angle = 30, hjust = 1, face = "bold")
  )

bar_panel <- function(value_col, title, y_lab, ymax = 1.05, fmt = "%.2f") {
  ggplot(df, aes(x = scenario_label, y = .data[[value_col]], fill = loss)) +
    geom_col(position = position_dodge(width = 0.8), width = 0.74, alpha = 0.92) +
    geom_text(aes(label = sprintf(fmt, .data[[value_col]])),
              position = position_dodge(width = 0.8),
              vjust = -0.4, size = 4.0, fontface = "bold") +
    scale_fill_manual(values = LOSS_COLORS, name = "Reconstruction loss") +
    scale_y_continuous(limits = c(0, ymax), expand = expansion(mult = c(0, 0.05))) +
    labs(title = title, x = NULL, y = y_lab) +
    nb_theme
}

p_auroc <- bar_panel("auroc", "AUROC (threshold-free)", "AUROC")
p_f1    <- bar_panel("de_f1", "Best Covariate DE F1 (Youden-optimal threshold)", "F1")
p_rt    <- bar_panel("runtime_s", "Training runtime", "Runtime (s)",
                     ymax = max(df$runtime_s) * 1.18, fmt = "%.0fs")

p_combined <- (p_auroc / p_f1 / p_rt) +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")

p_combined <- p_combined +
  plot_annotation(
    title = "scDistill: MSE vs NB reconstruction loss",
    subtitle = "Six simulation scenarios; ground truth from scDesign3 (400 DE genes / 2,000 total).",
    theme = theme(
      plot.title = element_text(face = "bold", size = BASE_SIZE + 3, hjust = 0.5),
      plot.subtitle = element_text(size = BASE_SIZE - 1, hjust = 0.5, color = "grey30")
    )
  )

ggsave(file.path(OUTPUT_DIR, "figS8_nb_vs_mse.pdf"),
       p_combined, width = 14, height = 14)
ggsave(file.path(OUTPUT_DIR, "figS8_nb_vs_mse.png"),
       p_combined, width = 14, height = 14, dpi = 300)

message("Saved: figS8_nb_vs_mse.pdf/png")
