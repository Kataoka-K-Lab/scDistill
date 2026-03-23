# ==============================================================================
# S03_fp_rate.R - Null DEG False Positive Rate, 5 methods (Supplementary)
#
# Healthy (Wilk) vs Healthy (Stephenson) null comparison.
# Each method uses its own native DE framework:
#   Raw/scDistill: pseudobulk Wilcoxon/DESeq2
#   scVI/scANVI: model.differential_expression(mode='change')
#   scDisInFact: LFC from corrected expression
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

# Load 5-method null DEG data
fp_path <- file.path(RESULTS_DIR, "null_deg_5methods", "null_deg_by_celltype.csv")
if (!file.exists(fp_path)) stop("Not found: ", fp_path)

fp_ct <- read_csv(fp_path, show_col_types = FALSE)

FP_METHOD_ORDER <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")
balanced_cts <- c("B", "CD4_T", "CD8_T")

fp_ct <- fp_ct %>%
  filter(celltype %in% balanced_cts, method %in% FP_METHOD_ORDER)

# Add average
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
    celltype = factor(celltype, levels = c(balanced_cts, "Average")),
    is_avg = celltype == "Average"
  )

message("FP data:")
print(fp_plot %>% arrange(celltype, method))

p_fp <- fp_plot %>%
  ggplot(aes(x = celltype, y = pct_fp, fill = method)) +
  geom_vline(xintercept = length(balanced_cts) + 0.5,
             linetype = "dashed", color = "gray60", linewidth = 0.4) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7, alpha = 0.9) +
  geom_text(aes(label = sprintf("%.1f%%", pct_fp)),
            position = position_dodge(width = 0.8),
            vjust = -0.5, size = 2.5, fontface = "bold") +
  scale_fill_manual(values = METHOD_COLORS) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15)), limits = c(0, NA)) +
  labs(
    title = "Null DEG False Positive Rate",
    subtitle = "Healthy (Wilk) vs Healthy (Stephenson) | Each method's native DE, |LFC|>=0.5",
    x = NULL,
    y = "False Positive Rate (%)",
    fill = NULL
  ) +
  theme_covid(base_size = 12) +
  theme(
    legend.position = "top",
    panel.grid.major.x = element_blank(),
    axis.text.x = element_text(face = "bold")
  )

ggsave(file.path(OUTPUT_DIR, "figS_fp_rate.pdf"),
       p_fp, width = 10, height = 5)
ggsave(file.path(OUTPUT_DIR, "figS_fp_rate.png"),
       p_fp, width = 10, height = 5, dpi = 300)
message("Saved: figS_fp_rate.pdf/png")

message("\nFP rate figure complete!")
