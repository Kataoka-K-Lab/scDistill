# ==============================================================================
# 03_gsea_comparison.R - Fig 2: GSEA Pathway Comparison
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Creating GSEA comparison heatmap...")

# ------------------------------------------------------------------------------
# Load GSEA results
# ------------------------------------------------------------------------------
gsea_results <- load_gsea_results()

if (is.null(gsea_results)) {
  stop("GSEA results not found. Run 01_run_gsea.py first.")
}

# Rename columns for easier handling
gsea_results <- gsea_results %>%
  rename(
    nes = NES,
    fdr = `FDR q-val`,
    pathway = Term
  )

# ------------------------------------------------------------------------------
# COVID-relevant pathways to highlight
# ------------------------------------------------------------------------------
COVID_PATHWAYS <- c(
  "Interferon Alpha Response",
  "Interferon Gamma Response",
  "Inflammatory Response",
  "Complement",
  "Coagulation",
  "Hypoxia",
  "TNF-alpha Signaling via NF-kB",
  "IL-6/JAK/STAT3 Signaling",
  "Apoptosis",
  "Oxidative Phosphorylation"
)

# Filter to COVID-relevant pathways
gsea_covid <- gsea_results %>%
  filter(pathway %in% COVID_PATHWAYS) %>%
  mutate(
    pathway = factor(pathway, levels = rev(COVID_PATHWAYS)),
    sig = case_when(
      fdr < 0.01 ~ "***",
      fdr < 0.05 ~ "**",
      fdr < 0.25 ~ "*",
      TRUE ~ ""
    )
  )

# ------------------------------------------------------------------------------
# Panel A: Heatmap for Monocytes (most relevant for COVID)
# ------------------------------------------------------------------------------
gsea_mono <- gsea_covid %>%
  filter(celltype == "Monocyte")

p_mono <- ggplot(gsea_mono, aes(x = method_label, y = pathway, fill = nes)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sig), size = 4, vjust = 0.5) +
  scale_fill_gradient2(
    low = "#3C5488", mid = "white", high = "#E64B35",
    midpoint = 0,
    limits = c(-3, 3),
    oob = scales::squish,
    name = "NES"
  ) +
  labs(
    title = "GSEA: Monocytes",
    x = NULL, y = NULL
  ) +
  theme_covid() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "right",
    panel.grid = element_blank()
  )

# ------------------------------------------------------------------------------
# Panel B: Heatmap across all cell types (faceted)
# ------------------------------------------------------------------------------
p_all <- ggplot(gsea_covid, aes(x = method_label, y = pathway, fill = nes)) +
  geom_tile(color = "white", linewidth = 0.3) +
  geom_text(aes(label = sig), size = 2.5, vjust = 0.5) +
  facet_wrap(~ celltype_label, nrow = 1) +
  scale_fill_gradient2(
    low = "#3C5488", mid = "white", high = "#E64B35",
    midpoint = 0,
    limits = c(-3, 3),
    oob = scales::squish,
    name = "NES"
  ) +
  labs(
    title = "GSEA: COVID-Relevant Pathways Across Cell Types",
    subtitle = "* FDR < 0.25, ** FDR < 0.05, *** FDR < 0.01",
    x = NULL, y = NULL
  ) +
  theme_covid() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
    axis.text.y = element_text(size = 8),
    strip.text = element_text(size = 9),
    legend.position = "right",
    panel.grid = element_blank()
  )

# Save individual plots
save_plot(p_mono, "fig02a_gsea_monocyte", width = 8, height = 6)
save_plot(p_all, "fig02b_gsea_all_celltypes", width = 16, height = 8)

# ------------------------------------------------------------------------------
# Panel C: Summary - average NES across cell types
# ------------------------------------------------------------------------------
gsea_summary <- gsea_covid %>%
  group_by(method, method_label, pathway) %>%
  summarize(
    mean_nes = mean(nes, na.rm = TRUE),
    n_sig = sum(fdr < 0.25),
    .groups = "drop"
  ) %>%
  mutate(
    sig_label = ifelse(n_sig >= 3, paste0("(", n_sig, "/5)"), "")
  )

p_summary <- ggplot(gsea_summary, aes(x = method_label, y = pathway, fill = mean_nes)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sig_label), size = 3, vjust = 0.5) +
  scale_fill_gradient2(
    low = "#3C5488", mid = "white", high = "#E64B35",
    midpoint = 0,
    limits = c(-3, 3),
    oob = scales::squish,
    name = "Mean NES"
  ) +
  labs(
    title = "GSEA: Average Across All Cell Types",
    subtitle = "Numbers in parentheses = significant cell types (FDR < 0.25)",
    x = NULL, y = NULL
  ) +
  theme_covid() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "right",
    panel.grid = element_blank()
  )

save_plot(p_summary, "fig02c_gsea_summary", width = 8, height = 6)

# ------------------------------------------------------------------------------
# Combined figure
# ------------------------------------------------------------------------------
combined <- (p_mono | p_summary) / p_all +
  plot_layout(heights = c(1, 1.5)) +
  plot_annotation(
    title = "Pathway Enrichment Analysis: COVID-19 Response",
    theme = theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 14))
  )

save_plot(combined, "fig02_gsea_comparison", width = 16, height = 14)

message("Done!")
