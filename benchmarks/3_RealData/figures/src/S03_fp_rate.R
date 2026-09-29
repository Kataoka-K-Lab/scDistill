# ==============================================================================
# S03_fp_rate.R - Null DEG False Positive Rate by celltype (Supplementary Fig 4)
# Healthy (Wilk) vs Healthy (Stephenson) null comparison across 5 methods.
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

# Use the SAME canonical null-DEG source as main Fig 4a (null_deg_unified.csv),
# so per-cell-type FP rates here and the balanced-cell-type averages in the main text agree.
fp_path <- file.path(RESULTS_DIR, "null_deg_unified", "null_deg_unified.csv")
if (!file.exists(fp_path)) stop("Not found: ", fp_path)

fp_ct <- read_csv(fp_path, show_col_types = FALSE)

FP_METHOD_ORDER <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")
balanced_cts <- c("B", "CD4_T", "CD8_T")

fp_ct <- fp_ct %>%
  filter(celltype %in% balanced_cts, method %in% FP_METHOD_ORDER)

fp_avg <- fp_ct %>%
  group_by(method) %>%
  summarise(pct_fp = mean(pct_fp), .groups = "drop") %>%
  mutate(celltype = "Average")

fp_plot <- bind_rows(
  fp_ct %>% select(method, celltype, pct_fp),
  fp_avg
) %>%
  mutate(
    method = factor(method, levels = FP_METHOD_ORDER),
    celltype_label = recode(celltype,
                            "B" = "B cell", "CD4_T" = "CD4+ T",
                            "CD8_T" = "CD8+ T", "Average" = "Average"),
    celltype_label = factor(celltype_label,
                            levels = c("B cell", "CD4+ T", "CD8+ T", "Average"))
  )

p_fp <- fp_plot %>%
  ggplot(aes(x = celltype_label, y = pct_fp, fill = method)) +
  geom_vline(xintercept = length(balanced_cts) + 0.5,
             linetype = "dashed", color = "grey60", linewidth = 0.6) +
  geom_col(position = position_dodge(width = 0.85), width = 0.78, alpha = 0.92) +
  geom_text(aes(label = sprintf("%.1f%%", pct_fp)),
            position = position_dodge(width = 0.85),
            vjust = -0.4, size = 4.0, fontface = "bold") +
  scale_fill_manual(values = METHOD_COLORS) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.18)), limits = c(0, NA)) +
  labs(
    title = "Null DEG false positive rate",
    subtitle = "Healthy (Wilk) vs Healthy (Stephenson); scDistill: Wilcoxon on sample means; others: retained pseudobulk DESeq2 (FDR<0.05, |LFC|>=0.5)",
    x = NULL,
    y = "False positive rate (%)",
    fill = NULL
  ) +
  theme_covid(base_size = BASE_SIZE) +
  theme(
    legend.position = "top",
    legend.text = element_text(size = BASE_SIZE - 2),
    panel.grid.major.x = element_blank(),
    axis.text.x = element_text(face = "bold", size = BASE_SIZE - 1),
    axis.text.y = element_text(size = BASE_SIZE - 2),
    axis.title.y = element_text(size = BASE_SIZE - 1),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    plot.subtitle = element_text(size = BASE_SIZE - 2, hjust = 0.5, color = "grey30")
  )

ggsave(file.path(OUTPUT_DIR, "figS4_fp_rate.pdf"),
       p_fp, width = fig_dim("figS6c")$w, height = fig_dim("figS6c")$h)
ggsave(file.path(OUTPUT_DIR, "figS4_fp_rate.png"),
       p_fp, width = fig_dim("figS6c")$w, height = fig_dim("figS6c")$h, dpi = fig_dim("figS6c")$dpi)
message("Saved: figS4_fp_rate.pdf/png")

for (stem in c("figS_fp_rate")) {
  for (ext in c("pdf", "png")) {
    fp <- file.path(OUTPUT_DIR, paste0(stem, ".", ext))
    if (file.exists(fp)) { file.remove(fp); message("Removed: ", basename(fp)) }
  }
}

message("\nFP rate figure (figS4) complete!")
