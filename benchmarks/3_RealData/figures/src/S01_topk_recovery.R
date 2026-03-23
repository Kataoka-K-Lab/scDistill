# ==============================================================================
# S01_topk_recovery.R - Top-K Recovery Curve (Supplementary)
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

DETECTION_DIR <- file.path(RESULTS_DIR, "covid_gene_detection")

# Load data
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
# 1. Per-celltype Top-K Recovery Curve
# ------------------------------------------------------------------------------
message("Creating per-celltype Top-K recovery curves...")

p_topk <- topk %>%
  ggplot(aes(x = k, y = recovery_at_k * 100, color = method_label)) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2) +
  scale_color_manual(values = METHOD_COLORS) +
  facet_wrap(~celltype_display, nrow = 1) +
  scale_x_continuous(breaks = c(50, 100, 200, 500)) +
  scale_y_continuous(limits = c(0, 100)) +
  labs(
    title = "COVID Gene Recovery at Top-K Ranked Genes",
    subtitle = "Threshold-free evaluation: % of COVID genes found in top-K ranked genes",
    x = "K (number of top-ranked genes)",
    y = "Recovery (%)",
    color = NULL
  ) +
  theme_covid(base_size = 11) +
  theme(
    legend.position = "bottom",
    axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
    strip.text = element_text(size = 9)
  )

ggsave(file.path(OUTPUT_DIR, "figS_topk_recovery.pdf"),
       p_topk, width = 14, height = 4.5)
ggsave(file.path(OUTPUT_DIR, "figS_topk_recovery.png"),
       p_topk, width = 14, height = 4.5, dpi = 300)
message("Saved: figS_topk_recovery.pdf/png")

# ------------------------------------------------------------------------------
# 2. Average Top-K Recovery Curve
# ------------------------------------------------------------------------------
message("Creating average Top-K recovery curve...")

topk_avg <- topk %>%
  group_by(method_label, k) %>%
  summarise(
    recovery_at_k = mean(recovery_at_k),
    .groups = "drop"
  )

p_topk_avg <- topk_avg %>%
  ggplot(aes(x = k, y = recovery_at_k * 100, color = method_label)) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 3) +
  geom_text(
    data = topk_avg %>% filter(k == max(k)),
    aes(label = sprintf("%.0f%%", recovery_at_k * 100)),
    hjust = -0.2, vjust = 0.5, size = 3.5, fontface = "bold", show.legend = FALSE
  ) +
  scale_color_manual(values = METHOD_COLORS) +
  scale_x_continuous(breaks = c(50, 100, 200, 500), limits = c(50, 600)) +
  scale_y_continuous(limits = c(0, 100)) +
  labs(
    title = "Average COVID Gene Recovery at Top-K",
    subtitle = "Mean recovery across 5 cell types (threshold-free)",
    x = "K (number of top-ranked genes)",
    y = "Recovery (%)",
    color = NULL
  ) +
  theme_covid(base_size = 12) +
  theme(legend.position = "right")

ggsave(file.path(OUTPUT_DIR, "figS_topk_recovery_avg.pdf"),
       p_topk_avg, width = 7, height = 5)
ggsave(file.path(OUTPUT_DIR, "figS_topk_recovery_avg.png"),
       p_topk_avg, width = 7, height = 5, dpi = 300)
message("Saved: figS_topk_recovery_avg.pdf/png")

message("\nTop-K recovery figures complete!")
