# ==============================================================================
# S04_recall_vs_fp.R - Recall vs FP Tradeoff, 5 methods (Supplementary)
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

DETECTION_DIR <- file.path(RESULTS_DIR, "covid_gene_detection")

method_order <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")

# ------------------------------------------------------------------------------
# Load recall data (all 5 methods)
# ------------------------------------------------------------------------------
detection <- read_csv(file.path(DETECTION_DIR, "detection_summary.csv"),
                      show_col_types = FALSE)

recall_avg <- detection %>%
  filter(celltype == "Average") %>%
  select(method, method_label, recall)

# ------------------------------------------------------------------------------
# Load FP data (all 5 methods)
# ------------------------------------------------------------------------------
fp_path <- file.path(RESULTS_DIR, "null_deg_5methods", "null_deg_with_average.csv")
if (!file.exists(fp_path)) stop("Not found: ", fp_path)

fp_data <- read_csv(fp_path, show_col_types = FALSE) %>%
  filter(celltype == "Average") %>%
  select(method, pct_fp)

# Map method names
fp_data <- fp_data %>%
  mutate(method_id = case_when(
    method == "Raw" ~ "raw",
    method == "scDistill" ~ "scdistill_pearson",
    method == "scVI" ~ "scvi",
    method == "scANVI" ~ "scanvi",
    method == "scDisInFact" ~ "scdisinfact",
    TRUE ~ tolower(method)
  ))

# Combine
combined <- recall_avg %>%
  left_join(fp_data %>% select(method_id, pct_fp),
            by = c("method" = "method_id")) %>%
  mutate(method_label = factor(method_label, levels = method_order))

message("Combined data:")
print(combined)

# ------------------------------------------------------------------------------
# Plot: Recall vs FP scatter (5 methods)
# ------------------------------------------------------------------------------
message("Creating Recall vs FP scatter...")

p_tradeoff <- combined %>%
  ggplot(aes(x = pct_fp, y = recall * 100, color = method_label)) +
  geom_point(size = 5) +
  geom_text(aes(label = method_label),
            vjust = -1.2, size = 4, fontface = "bold", show.legend = FALSE) +
  geom_hline(yintercept = 50, linetype = "dotted", color = "grey60") +
  geom_vline(xintercept = 50, linetype = "dotted", color = "grey60") +
  scale_color_manual(values = METHOD_COLORS) +
  scale_x_continuous(limits = c(-5, 100)) +
  scale_y_continuous(limits = c(0, 105)) +
  labs(
    title = "COVID Gene Recall vs False Positive Rate",
    subtitle = "Average across cell types | Ideal: top-left (high recall, low FP)",
    x = "False Positive Rate (%, null DEG)",
    y = "COVID Gene Recall (%)",
    color = NULL
  ) +
  theme_covid(base_size = 12) +
  theme(
    legend.position = "none",
    panel.grid.minor = element_blank()
  )

ggsave(file.path(OUTPUT_DIR, "figS_recall_vs_fp.pdf"),
       p_tradeoff, width = 8, height = 6)
ggsave(file.path(OUTPUT_DIR, "figS_recall_vs_fp.png"),
       p_tradeoff, width = 8, height = 6, dpi = 300)
message("Saved: figS_recall_vs_fp.pdf/png")

# ------------------------------------------------------------------------------
# Per-celltype version
# ------------------------------------------------------------------------------
message("Creating per-celltype Recall vs FP...")

balanced_cts <- c("B", "CD4_T", "CD8_T")

recall_ct <- detection %>%
  filter(celltype != "Average", celltype %in% balanced_cts) %>%
  select(method, method_label, celltype, recall)

fp_ct <- read_csv(file.path(RESULTS_DIR, "null_deg_5methods", "null_deg_by_celltype.csv"),
                  show_col_types = FALSE) %>%
  mutate(method_id = case_when(
    method == "Raw" ~ "raw",
    method == "scDistill" ~ "scdistill_pearson",
    method == "scVI" ~ "scvi",
    method == "scANVI" ~ "scanvi",
    method == "scDisInFact" ~ "scdisinfact",
    TRUE ~ tolower(method)
  ))

combined_ct <- recall_ct %>%
  left_join(fp_ct %>% select(method_id, celltype, pct_fp),
            by = c("method" = "method_id", "celltype")) %>%
  filter(!is.na(pct_fp)) %>%
  mutate(
    method_label = factor(method_label, levels = method_order),
    celltype_display = CELLTYPE_LABELS[as.character(celltype)],
    celltype_display = factor(celltype_display, levels = CELLTYPE_LABELS)
  )

if (nrow(combined_ct) > 0) {
  p_tradeoff_ct <- combined_ct %>%
    ggplot(aes(x = pct_fp, y = recall * 100, color = method_label)) +
    geom_point(size = 4) +
    geom_text(aes(label = method_label),
              vjust = -1.0, size = 2.8, fontface = "bold", show.legend = FALSE) +
    scale_color_manual(values = METHOD_COLORS) +
    facet_wrap(~celltype_display, nrow = 1) +
    scale_x_continuous(limits = c(-5, 100)) +
    scale_y_continuous(limits = c(0, 115)) +
    labs(
      title = "Per-Celltype: Recall vs False Positive Rate",
      subtitle = "Each method's native DE for null comparison",
      x = "False Positive Rate (%)",
      y = "COVID Gene Recall (%)",
      color = NULL
    ) +
    theme_covid(base_size = 11) +
    theme(
      legend.position = "bottom",
      strip.text = element_text(size = 10)
    )

  ggsave(file.path(OUTPUT_DIR, "figS_recall_vs_fp_celltype.pdf"),
         p_tradeoff_ct, width = 12, height = 5)
  ggsave(file.path(OUTPUT_DIR, "figS_recall_vs_fp_celltype.png"),
         p_tradeoff_ct, width = 12, height = 5, dpi = 300)
  message("Saved: figS_recall_vs_fp_celltype.pdf/png")
}

message("\nRecall vs FP figures complete!")
