# ==============================================================================
# S04_recall_vs_fp.R - Per-celltype Recall vs FP tradeoff (Supplementary Fig 4)
# Only the per-celltype panel is produced; the averaged variant duplicated
# information in the main figure 4a.
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

DETECTION_DIR <- file.path(RESULTS_DIR, "covid_gene_detection")
method_order <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")

# ------------------------------------------------------------------------------
# Load recall and FP data
# ------------------------------------------------------------------------------
detection <- read_csv(file.path(DETECTION_DIR, "detection_summary.csv"),
                      show_col_types = FALSE)

# Use the SAME canonical null-DEG source as the main Fig 4a / S03 panel
# (null_deg_unified.csv) so per-celltype FP values are consistent across panels.
fp_path <- file.path(RESULTS_DIR, "null_deg_unified", "null_deg_unified.csv")
fp_ct <- read_csv(fp_path, show_col_types = FALSE) %>%
  mutate(method_id = case_when(
    method == "Raw" ~ "raw",
    method == "scDistill" ~ "scdistill_pearson",
    method == "scVI" ~ "scvi",
    method == "scANVI" ~ "scanvi",
    method == "scDisInFact" ~ "scdisinfact",
    TRUE ~ tolower(method)
  ))

recall_ct <- detection %>%
  filter(celltype != "Average") %>%
  select(method, method_label, celltype, recall)

# Use cell types that have both recall and FP data
common_cts <- intersect(unique(recall_ct$celltype), unique(fp_ct$celltype))
message("Cell types with paired recall+FP data: ", paste(common_cts, collapse = ", "))

combined_ct <- recall_ct %>%
  filter(celltype %in% common_cts) %>%
  left_join(fp_ct %>% select(method_id, celltype, pct_fp),
            by = c("method" = "method_id", "celltype")) %>%
  filter(!is.na(pct_fp)) %>%
  mutate(
    method_label = factor(method_label, levels = method_order),
    celltype_display = CELLTYPE_LABELS[as.character(celltype)],
    celltype_display = factor(celltype_display, levels = CELLTYPE_LABELS)
  )

# ------------------------------------------------------------------------------
# Per-celltype scatter
# ------------------------------------------------------------------------------
message("Creating per-celltype recall vs FP scatter...")

p_tradeoff_ct <- combined_ct %>%
  ggplot(aes(x = pct_fp, y = recall * 100, color = method_label)) +
  geom_hline(yintercept = 50, linetype = "dotted", color = "grey60") +
  geom_vline(xintercept = 50, linetype = "dotted", color = "grey60") +
  geom_point(size = 5.5) +
  geom_text(aes(label = method_label),
            vjust = -1.2, size = 4.0, fontface = "bold", show.legend = FALSE) +
  scale_color_manual(values = METHOD_COLORS) +
  facet_wrap(~celltype_display, nrow = 1) +
  scale_x_continuous(limits = c(-5, 100), breaks = c(0, 25, 50, 75, 100)) +
  scale_y_continuous(limits = c(0, 115), breaks = c(0, 25, 50, 75, 100)) +
  labs(
    title = "Per-celltype recall vs false positive rate",
    subtitle = "Top-left is ideal (high recall, low FP).",
    x = "False positive rate (%)",
    y = "COVID gene recall (%)",
    color = NULL
  ) +
  theme_covid(base_size = BASE_SIZE) +
  theme(
    legend.position = "bottom",
    strip.background = element_rect(fill = "grey92", color = NA),
    strip.text = element_text(face = "bold", size = BASE_SIZE - 1),
    axis.text = element_text(size = BASE_SIZE - 2),
    axis.title = element_text(size = BASE_SIZE - 1),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    plot.subtitle = element_text(size = BASE_SIZE - 2, hjust = 0.5, color = "grey30"),
    legend.text = element_text(size = BASE_SIZE - 2)
  )

ggsave(file.path(OUTPUT_DIR, "figS4_recall_vs_fp_celltype.pdf"),
       p_tradeoff_ct, width = 18, height = 6)
ggsave(file.path(OUTPUT_DIR, "figS4_recall_vs_fp_celltype.png"),
       p_tradeoff_ct, width = 18, height = 6, dpi = 300)
message("Saved: figS4_recall_vs_fp_celltype.pdf/png")

# Cleanup deprecated outputs (incl. averaged variant)
for (stem in c("figS_recall_vs_fp", "figS_recall_vs_fp_celltype")) {
  for (ext in c("pdf", "png")) {
    fp <- file.path(OUTPUT_DIR, paste0(stem, ".", ext))
    if (file.exists(fp)) { file.remove(fp); message("Removed: ", basename(fp)) }
  }
}

message("\nRecall vs FP figure (figS4) complete!")
