#!/usr/bin/env Rscript
# ==============================================================================
# 04_confidence_distribution.R
# Plot confidence/reliability metric distributions for each method
# ==============================================================================

library(tidyverse)
library(patchwork)
source(here::here("benchmarks/figure_config.R"))
library(ggsci)

# ------------------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------------------
BASE_DIR <- here::here("benchmarks/5_Method_Digging")
RESULTS_DIR <- here::here("benchmarks/1_Method_Comparison/results/scenario1")
FIGURES_DIR <- file.path(BASE_DIR, "figures")
DATA_DIR <- file.path(BASE_DIR, "data")

dir.create(FIGURES_DIR, showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------------------
# Load gene info (ground truth)
# ------------------------------------------------------------------------------
gene_info <- read_csv(file.path(DATA_DIR, "gene_info.csv"), show_col_types = FALSE)
true_de_genes <- gene_info %>% filter(is_de) %>% pull(gene)

message("True DE genes: ", length(true_de_genes))

# ------------------------------------------------------------------------------
# Load DE results for each method
# ------------------------------------------------------------------------------

# scVI
scvi_de <- read_csv(file.path(RESULTS_DIR, "scvi", "de_results.csv"), show_col_types = FALSE) %>%
  mutate(
    method = "scVI",
    true_de = gene %in% true_de_genes,
    confidence = proba_de  # proba_de is the confidence metric
  ) %>%
  select(gene, method, confidence, true_de)

# scANVI
scanvi_de <- read_csv(file.path(RESULTS_DIR, "scanvi", "de_results.csv"), show_col_types = FALSE) %>%
  mutate(
    method = "scANVI",
    true_de = gene %in% true_de_genes,
    confidence = proba_de
  ) %>%
  select(gene, method, confidence, true_de)

# scDisInFact
scdisinfact_de <- read_csv(file.path(RESULTS_DIR, "scdisinfact", "de_results.csv"), show_col_types = FALSE) %>%
  mutate(
    method = "scDisInFact",
    true_de = gene %in% true_de_genes,
    confidence = gene_score  # gene_score is the confidence metric
  ) %>%
  select(gene, method, confidence, true_de)

# scDistill - use 1-fdr as confidence
scdistill_de <- read_csv(file.path(RESULTS_DIR, "scdistill", "de_results.csv"), show_col_types = FALSE) %>%
  mutate(
    method = "scDistill",
    true_de = gene %in% true_de_genes,
    confidence = 1 - fdr  # Simple: 1 - fdr
  ) %>%
  select(gene, method, confidence, true_de)

# Combine all
all_de <- bind_rows(scvi_de, scanvi_de, scdisinfact_de, scdistill_de) %>%
  mutate(
    method = factor(method, levels = c("scVI", "scANVI", "scDisInFact", "scDistill")),
    de_status = ifelse(true_de, "True DE", "Non-DE")
  )

message("Total records: ", nrow(all_de))

# ------------------------------------------------------------------------------
# Calculate S/N ratio for each method
# ------------------------------------------------------------------------------
snr_stats <- all_de %>%
  group_by(method, de_status) %>%
  summarise(
    mean_conf = mean(confidence, na.rm = TRUE),
    sd_conf = sd(confidence, na.rm = TRUE),
    median_conf = median(confidence, na.rm = TRUE),
    n = n(),
    .groups = "drop"
  ) %>%
  pivot_wider(
    names_from = de_status,
    values_from = c(mean_conf, sd_conf, median_conf, n)
  ) %>%
  mutate(
    # S/N ratio: (mean_signal - mean_noise) / pooled_sd
    signal_mean = `mean_conf_True DE`,
    noise_mean = `mean_conf_Non-DE`,
    signal_sd = `sd_conf_True DE`,
    noise_sd = `sd_conf_Non-DE`,
    pooled_sd = sqrt((signal_sd^2 + noise_sd^2) / 2),
    snr = (signal_mean - noise_mean) / pooled_sd,
    # Also compute Cohen's d
    cohens_d = (signal_mean - noise_mean) / pooled_sd
  )

message("\nS/N Ratio by method:")
print(snr_stats %>% select(method, signal_mean, noise_mean, snr))

# ------------------------------------------------------------------------------
# Create distribution plot
# ------------------------------------------------------------------------------

# NPG colors
method_colors <- c(
  "scVI" = "#4DBBD5",
  "scANVI" = "#00A087",
  "scDisInFact" = "#3C5488",
  "scDistill" = "#E64535"
)

# Define confidence derivation labels for each method
confidence_labels <- c(
  "scVI" = "Confidence Score\n(proba_de)",
  "scANVI" = "Confidence Score\n(proba_de)",
  "scDisInFact" = "Confidence Score\n(gene_score)",
  "scDistill" = "Confidence Score\n(1 - FDR)"
)

# Create histogram for each method
create_histogram <- function(method_name) {
  # Reorder so True DE is plotted on top (last)
  df <- all_de %>%
    filter(method == method_name) %>%
    mutate(de_status = factor(de_status, levels = c("Non-DE", "True DE")))

  snr_val <- snr_stats %>% filter(method == method_name) %>% pull(snr)
  x_label <- confidence_labels[method_name]

  p <- ggplot(df, aes(x = confidence, fill = de_status)) +
    geom_histogram(
      bins = 40,
      alpha = 0.7,
      position = "dodge",  # Side by side instead of overlapping
      color = "white",
      linewidth = 0.1
    ) +
    scale_fill_manual(
      values = c("Non-DE" = "gray70", "True DE" = "#E64535"),
      name = ""
    ) +
    labs(
      title = method_name,
      x = x_label,
      y = "Count"
    ) +
    # Add S/N ratio annotation
    annotate(
      "text",
      x = 0.05, y = Inf,
      label = sprintf("S/N = %.2f", snr_val),
      hjust = 0, vjust = 1.5,
      size = 4, fontface = "bold"
    ) +
    theme_bw(base_size = 12) +
    theme(
      legend.position = "bottom",
      plot.title = element_text(face = "bold", hjust = 0.5)
    ) +
    scale_x_continuous(limits = c(0, 1.02), breaks = seq(0, 1, 0.2))

  p
}

# Create individual plots
p_scvi <- create_histogram("scVI")
p_scanvi <- create_histogram("scANVI")
p_scdisinfact <- create_histogram("scDisInFact")
p_scdistill <- create_histogram("scDistill")

# Combine with patchwork
p_combined <- (p_scvi | p_scanvi | p_scdisinfact | p_scdistill) +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")

# Save
ggsave(
  file.path(FIGURES_DIR, "fig02_confidence_distribution.pdf"),
  p_combined, width = 14, height = 4
)
ggsave(
  file.path(FIGURES_DIR, "fig02_confidence_distribution.png"),
  p_combined, width = 14, height = 4, dpi = 600
)

message("\nSaved: fig02_confidence_distribution.pdf/png")

# ------------------------------------------------------------------------------
# Alternative: Density plot with S/N bar on the right
# ------------------------------------------------------------------------------

# Density plot
create_density_with_snr <- function() {
  # Create individual density plots with custom x-axis labels
  create_single_density <- function(method_name, x_label) {
    df_m <- all_de %>% filter(method == method_name)

    ggplot(df_m, aes(x = confidence, fill = de_status, color = de_status)) +
      geom_density(alpha = 0.5, linewidth = 0.8) +
      scale_fill_manual(
        values = c("True DE" = "#E64535", "Non-DE" = "gray60"),
        name = ""
      ) +
      scale_color_manual(
        values = c("True DE" = "#E64535", "Non-DE" = "gray40"),
        name = ""
      ) +
      labs(
        title = method_name,
        x = x_label,
        y = "Density"
      ) +
      theme_bw(base_size = 12) +
      theme(
        legend.position = "bottom",
        plot.title = element_text(face = "bold", hjust = 0.5, size = 11),
        axis.text.y = element_blank(),
        axis.ticks.y = element_blank()
      ) +
      scale_x_continuous(limits = c(0, 1), breaks = c(0, 0.5, 1)) +
      scale_y_continuous(expand = expansion(mult = c(0, 0.05)))
  }

  p1 <- create_single_density("scVI", "Score\n(proba_de)")
  p2 <- create_single_density("scANVI", "Score\n(proba_de)")
  p3 <- create_single_density("scDisInFact", "Score\n(gene_score)")
  p4 <- create_single_density("scDistill", "Score\n(1 - FDR)")

  # S/N bar plot
  p_snr <- ggplot(snr_stats, aes(x = method, y = snr, fill = method)) +
    geom_col(width = 0.7) +
    geom_text(aes(label = sprintf("%.2f", snr)), vjust = -0.3, size = 3.5, fontface = "bold") +
    scale_fill_manual(values = method_colors) +
    labs(
      x = NULL,
      y = "S/N Ratio",
      title = NULL
    ) +
    theme_bw(base_size = 12) +
    theme(
      legend.position = "none",
      plot.title = element_text(face = "bold", hjust = 0.5, size = 11),
      axis.text.x = element_text(angle = 45, hjust = 1)
    ) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.15)))

  # Density: 2x2 grid
  p_density <- wrap_plots(p1, p2, p3, p4, ncol = 2) +
    plot_layout(guides = "collect") &
    theme(legend.position = "bottom")

  list(density = p_density, snr = p_snr, d1 = p1, d2 = p2, d3 = p3, d4 = p4)
}

plots <- create_density_with_snr()

OUT_DIR <- file.path(FIGURES_DIR, "main")
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# Density plot (2x2)
ggsave(file.path(OUT_DIR, "fig03_confidence_density.pdf"),
       plots$density, width = fig_dim("fig2c")$w, height = fig_dim("fig2c")$h)
ggsave(file.path(OUT_DIR, "fig03_confidence_density.png"),
       plots$density, width = fig_dim("fig2c")$w, height = fig_dim("fig2c")$h, dpi = fig_dim("fig2c")$dpi)
message("Saved: fig03_confidence_density.pdf/png")

# S/N Ratio bar plot
ggsave(file.path(OUT_DIR, "fig03_snr_barplot.pdf"),
       plots$snr, width = fig_dim("fig2d")$w, height = fig_dim("fig2d")$h)
ggsave(file.path(OUT_DIR, "fig03_snr_barplot.png"),
       plots$snr, width = fig_dim("fig2d")$w, height = fig_dim("fig2d")$h, dpi = fig_dim("fig2d")$dpi)
message("Saved: fig03_snr_barplot.pdf/png")

# ------------------------------------------------------------------------------
# Save S/N statistics
# ------------------------------------------------------------------------------
write_csv(
  snr_stats %>% select(method, signal_mean, noise_mean, snr, cohens_d),
  file.path(DATA_DIR, "confidence_snr_stats.csv")
)
message("Saved: confidence_snr_stats.csv")

message("\nDone!")
