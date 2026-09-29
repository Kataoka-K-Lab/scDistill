# ==============================================================================
# S01_topk_recovery.R - COVID gene Top-K recovery (Supplementary Fig 4)
# Produces only the per-celltype version (the averaged variant duplicated this).
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 12

DETECTION_DIR <- file.path(RESULTS_DIR, "covid_gene_detection")

topk <- read_csv(file.path(DETECTION_DIR, "topk_enrichment.csv"),
                 show_col_types = FALSE)

method_order <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")

topk <- topk %>%
  mutate(
    method_label = factor(method_label, levels = method_order),
    celltype_display = CELLTYPE_LABELS[as.character(celltype)],
    celltype_display = factor(celltype_display, levels = CELLTYPE_LABELS)
  )

# ------------------------------------------------------------------------------
# Per-celltype Top-K recovery curves
# ------------------------------------------------------------------------------
message("Creating per-celltype Top-K recovery curves...")

p_topk <- topk %>%
  ggplot(aes(x = k, y = recovery_at_k * 100, color = method_label)) +
  geom_line(linewidth = 1.4) +
  geom_point(size = 3.5) +
  scale_color_manual(values = METHOD_COLORS) +
  facet_wrap(~celltype_display, nrow = 1) +
  scale_x_continuous(breaks = c(50, 100, 200, 500)) +
  scale_y_continuous(limits = c(0, 100)) +
  labs(
    title = "COVID gene recovery at top-K ranked genes",
    subtitle = "Threshold-free evaluation: % of known COVID genes found in top-K",
    x = "K (number of top-ranked genes)",
    y = "Recovery (%)",
    color = NULL
  ) +
  theme_covid(base_size = BASE_SIZE) +
  theme(
    legend.position = "bottom",
    axis.text.x = element_text(angle = 45, hjust = 1, size = BASE_SIZE - 2),
    axis.text.y = element_text(size = BASE_SIZE - 2),
    axis.title = element_text(size = BASE_SIZE - 1),
    strip.text = element_text(face = "bold", size = BASE_SIZE - 1),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    plot.subtitle = element_text(size = BASE_SIZE - 2, hjust = 0.5, color = "grey30"),
    legend.text = element_text(size = BASE_SIZE - 2),
    legend.key.width = unit(1.0, "cm")
  )

ggsave(file.path(OUTPUT_DIR, "figS4_topk_recovery.pdf"),
       p_topk, width = fig_dim("figS6d")$w, height = fig_dim("figS6d")$h)
ggsave(file.path(OUTPUT_DIR, "figS4_topk_recovery.png"),
       p_topk, width = fig_dim("figS6d")$w, height = fig_dim("figS6d")$h, dpi = fig_dim("figS6d")$dpi)
message("Saved: figS4_topk_recovery.pdf/png")

# Cleanup deprecated outputs
for (stem in c("figS_topk_recovery", "figS_topk_recovery_avg")) {
  for (ext in c("pdf", "png")) {
    fp <- file.path(OUTPUT_DIR, paste0(stem, ".", ext))
    if (file.exists(fp)) { file.remove(fp); message("Removed: ", basename(fp)) }
  }
}

message("\nTop-K recovery figure (figS4) complete!")
