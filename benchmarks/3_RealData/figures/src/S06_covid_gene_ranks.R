# ==============================================================================
# S06_covid_gene_ranks.R - COVID gene signal strength (Supplementary Fig 4)
# -log10(FDR) distribution of known COVID genes per cell type and method.
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

DETECTION_DIR <- file.path(RESULTS_DIR, "covid_gene_detection")
gene_ranks_path <- file.path(DETECTION_DIR, "gene_ranks.csv")
stopifnot(file.exists(gene_ranks_path))

gene_ranks <- read_csv(gene_ranks_path, show_col_types = FALSE)

method_order <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")

rank_sig <- gene_ranks %>%
  filter(!is.na(fdr)) %>%
  mutate(
    neg_log10_fdr = -log10(pmax(fdr, 1e-300)),
    method_label = factor(method_label, levels = method_order),
    celltype_display = CELLTYPE_LABELS[as.character(celltype)],
    celltype_display = factor(celltype_display, levels = CELLTYPE_LABELS)
  )

p_ranks <- rank_sig %>%
  ggplot(aes(x = method_label, y = neg_log10_fdr, color = method_label)) +
  geom_jitter(width = 0.2, height = 0, alpha = 0.7, size = 2.8) +
  stat_summary(fun = median, geom = "crossbar",
               width = 0.55, linewidth = 0.9, color = "black") +
  scale_color_manual(values = METHOD_COLORS, guide = "none") +
  facet_wrap(~celltype_display, nrow = 1, scales = "free_y") +
  labs(
    title = "COVID gene signal strength",
    subtitle = "Higher = more significant (median shown as black crossbar).",
    x = NULL,
    y = expression(-log[10](FDR))
  ) +
  theme_covid(base_size = BASE_SIZE) +
  theme(
    axis.text.x = element_text(angle = 30, hjust = 1, size = BASE_SIZE - 2),
    axis.text.y = element_text(size = BASE_SIZE - 2),
    axis.title.y = element_text(size = BASE_SIZE - 1),
    strip.background = element_rect(fill = "grey92", color = NA),
    strip.text = element_text(face = "bold", size = BASE_SIZE - 1),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    plot.subtitle = element_text(size = BASE_SIZE - 2, hjust = 0.5, color = "grey30")
  )

ggsave(file.path(OUTPUT_DIR, "figS4_covid_gene_ranks.pdf"),
       p_ranks, width = fig_dim("figS6b")$w, height = fig_dim("figS6b")$h)
ggsave(file.path(OUTPUT_DIR, "figS4_covid_gene_ranks.png"),
       p_ranks, width = fig_dim("figS6b")$w, height = fig_dim("figS6b")$h, dpi = fig_dim("figS6b")$dpi)
message("Saved: figS4_covid_gene_ranks.pdf/png")

for (stem in c("fig_covid_gene_ranks")) {
  for (ext in c("pdf", "png")) {
    fp <- file.path(OUTPUT_DIR, paste0(stem, ".", ext))
    if (file.exists(fp)) { file.remove(fp); message("Removed: ", basename(fp)) }
  }
}

message("\nCOVID gene ranks figure (figS4) complete!")
