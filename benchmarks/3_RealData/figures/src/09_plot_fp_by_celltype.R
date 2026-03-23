# ==============================================================================
# 09_plot_fp_by_celltype.R
# Per-celltype Null DEG False Positive Rate (Pseudobulk DESeq2)
# ==============================================================================

library(tidyverse)
library(ggsci)

# Paths
DATA_DIR <- "/mnt/work3/yuyasato/libs/scDistill/benchmarks/3_RealData/results/covid/test"
FIGURES_DIR <- "/mnt/work3/yuyasato/libs/scDistill/benchmarks/3_RealData/figures"

# Colors
npg_colors <- pal_npg()(10)
METHOD_COLORS <- c(
  "Raw" = "#808080",
  "scDistill" = npg_colors[1]  # #E64B35FF
)

# Load data
df <- read_csv(file.path(DATA_DIR, "null_deg_pseudobulk_by_celltype.csv"), show_col_types = FALSE)

# Filter to cell types with >= 500 cells in both studies
# B (1691/3755), CD4_T (2625/8510), CD8_T (2242/9017)
balanced_cts <- c("B", "CD4_T", "CD8_T")
df_balanced <- df %>% filter(celltype %in% balanced_cts)

# Compute per-celltype + average
df_avg <- df_balanced %>%
  group_by(method) %>%
  summarise(pct_fp = mean(pct_fp), .groups = "drop") %>%
  mutate(celltype = "Average")

df_plot <- bind_rows(df_balanced %>% select(method, celltype, pct_fp), df_avg)

# Order: individual celltypes alphabetically, then Average at the end
ct_levels <- c(sort(balanced_cts), "Average")
df_plot <- df_plot %>%
  mutate(
    method = factor(method, levels = c("Raw", "scDistill")),
    celltype = factor(celltype, levels = ct_levels),
    is_avg = celltype == "Average"
  )

message("Data:")
print(df_plot)

# --- Grouped bar chart with average ---
p <- ggplot(df_plot, aes(x = celltype, y = pct_fp, fill = method)) +
  # Separator line before Average
  geom_vline(xintercept = length(balanced_cts) + 0.5,
             linetype = "dashed", color = "gray60", linewidth = 0.4) +
  geom_col(
    aes(alpha = is_avg),
    position = position_dodge(width = 0.7), width = 0.6
  ) +
  geom_text(aes(label = sprintf("%.1f%%", pct_fp)),
            position = position_dodge(width = 0.7),
            vjust = -0.5, size = 3.8, fontface = "bold") +
  scale_fill_manual(values = METHOD_COLORS) +
  scale_alpha_manual(values = c("FALSE" = 0.85, "TRUE" = 1.0), guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15)), limits = c(0, NA)) +
  labs(
    title = "Null DEG False Positive Rate",
    subtitle = "Healthy (Wilk) vs Healthy (Stephenson), pseudobulk DESeq2\nCell types with \u2265500 cells per study",
    x = NULL,
    y = "False Positive Rate (%)",
    fill = NULL
  ) +
  theme_bw(base_size = 14) +
  theme(
    legend.position = "top",
    plot.title = element_text(face = "bold", size = 16),
    plot.subtitle = element_text(size = 11, color = "gray40"),
    axis.title.y = element_text(size = 13),
    axis.text = element_text(size = 12),
    axis.text.x = element_text(face = "bold"),
    panel.grid.major.x = element_blank(),
    panel.grid.minor = element_blank()
  )

ggsave(file.path(FIGURES_DIR, "fig09_fp_by_celltype.pdf"), p,
       width = 7, height = 4.5)
ggsave(file.path(FIGURES_DIR, "fig09_fp_by_celltype.png"), p,
       width = 7, height = 4.5, dpi = 600)
message("Saved: fig09_fp_by_celltype.pdf/png")

message("\nDone!")
