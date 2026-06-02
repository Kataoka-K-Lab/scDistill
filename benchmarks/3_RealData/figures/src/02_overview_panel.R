# ==============================================================================
# 02_overview_panel.R - Fig 1: UMAP + DE Overview
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Creating overview panel (UMAP + DE summary)...")

# ------------------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------------------
latent_all <- load_all_latent()
de_summary <- load_de_summary()

# Check data
if (is.null(latent_all) || nrow(latent_all) == 0) {
  stop("No latent data found")
}

# ------------------------------------------------------------------------------
# Panel A: UMAP colored by study (batch)
# ------------------------------------------------------------------------------
# Subsample for faster plotting
set.seed(42)
latent_sample <- latent_all %>%
  group_by(method) %>%
  slice_sample(n = 20000, replace = FALSE) %>%
  ungroup()

# Create UMAP plots
umap_plots <- list()

for (m in METHODS) {
  df <- latent_sample %>% filter(method == m)

  p <- ggplot(df, aes(x = UMAP1, y = UMAP2, color = study)) +
    geom_point(size = 0.3, alpha = 0.5) +
    scale_color_npg() +
    labs(
      title = METHOD_LABELS[m],
      x = "UMAP1", y = "UMAP2",
      color = "Study"
    ) +
    theme_covid() +
    theme(
      legend.position = "none",
      plot.title = element_text(size = 10)
    ) +
    guides(color = guide_legend(override.aes = list(size = 2, alpha = 1)))

  umap_plots[[m]] <- p
}

# Add legend to the last plot
umap_plots[[length(umap_plots)]] <- umap_plots[[length(umap_plots)]] +
  theme(legend.position = "right")

# Combine UMAP plots
umap_row <- wrap_plots(umap_plots, nrow = 1)

# ------------------------------------------------------------------------------
# Panel B: UMAP colored by condition
# ------------------------------------------------------------------------------
umap_cond_plots <- list()

for (m in METHODS) {
  df <- latent_sample %>% filter(method == m)

  p <- ggplot(df, aes(x = UMAP1, y = UMAP2, color = condition)) +
    geom_point(size = 0.3, alpha = 0.5) +
    scale_color_manual(
      values = c("covid" = "#E64B35", "healthy" = "#4DBBD5"),
      labels = c("covid" = "COVID-19", "healthy" = "Healthy")
    ) +
    labs(
      title = METHOD_LABELS[m],
      x = "UMAP1", y = "UMAP2",
      color = "Condition"
    ) +
    theme_covid() +
    theme(
      legend.position = "none",
      plot.title = element_text(size = 10)
    ) +
    guides(color = guide_legend(override.aes = list(size = 2, alpha = 1)))

  umap_cond_plots[[m]] <- p
}

# Add legend to the last plot
umap_cond_plots[[length(umap_cond_plots)]] <- umap_cond_plots[[length(umap_cond_plots)]] +
  theme(legend.position = "right")

# Combine condition UMAP plots
umap_cond_row <- wrap_plots(umap_cond_plots, nrow = 1)

# ------------------------------------------------------------------------------
# Panel C: DE gene count barplot
# ------------------------------------------------------------------------------
de_summary_clean <- de_summary %>%
  filter(!is.na(n_de_genes))

p_de_count <- ggplot(de_summary_clean,
       aes(x = celltype_label, y = n_de_genes, fill = method_label)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  scale_fill_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.1))) +
  labs(
    title = "DE Genes Detected per Cell Type",
    x = NULL, y = "Number of DE genes",
    fill = "Method"
  ) +
  theme_covid() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "bottom"
  )

# ------------------------------------------------------------------------------
# Combine all panels
# ------------------------------------------------------------------------------
# Layout:
# Row 1: UMAP by study
# Row 2: UMAP by condition
# Row 3: DE barplot

combined <- (umap_row / umap_cond_row / p_de_count) +
  plot_layout(heights = c(1, 1, 1.2)) +
  plot_annotation(
    title = "COVID-19 Benchmark: Batch Correction and DE Detection",
    theme = theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 14))
  )

save_plot(combined, "fig01_overview_panel", width = 14, height = 12)

message("Done!")
