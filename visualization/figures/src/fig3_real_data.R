#!/usr/bin/env Rscript
# ==============================================================================
# Figure 3: Real data (COVID) - individual panels
# ==============================================================================

library(tidyverse)
library(patchwork)
library(ggsci)

OUTPUT_DIR <- here::here("visualization/figures/main")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

save_fig <- function(p, name, w, h) {
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".pdf")), p, width = w, height = h)
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".png")), p, width = w, height = h, dpi = 600)
  message("Saved: ", name)
}

# ==============================================================================
# Fig 3a: UMAP by cell subtype
# ==============================================================================
message("Fig 3a: UMAP...")

DATA_DIR <- here::here("benchmarks/3_RealData/figures/data")
umap_data <- read_csv(file.path(DATA_DIR, "umap_coordinates.csv"), show_col_types = FALSE)

METHOD_ORDER <- c("Raw", "scVI", "scDistill")
umap_data <- umap_data %>% mutate(method = factor(method, levels = METHOD_ORDER))

set.seed(42)
n_cells <- nrow(umap_data) / 3
if (n_cells > 50000) {
  umap_data <- umap_data %>% group_by(method) %>% slice_sample(n = 50000) %>% ungroup()
}

subtype_colors <- c(
  "CD8_Effector" = "#00A087FF", "CD8_Memory" = "#3C5488FF", "CD8_Naive" = "#91D1C2FF",
  "CD4_Naive" = "#4DBBD5FF", "CD4_Memory" = "#00A5CFFF", "CD4_Th17" = "#7AA6DCFF",
  "B_Naive" = "#E64B35FF", "B_Memory" = "#F39B7FFF",
  "Mono_CD14" = "#8491B4FF", "Mono_CD16" = "#B09C85FF",
  "NK" = "#EFC000FF", "gdT" = "#DC0000FF", "MAIT" = "#7E6148FF",
  "Platelet" = "#868686FF", "pDC" = "#3C5488FF", "NKT" = "#F39B7FFF",
  "RBC" = "#999999", "DC" = "#91D1C2FF", "Plasma" = "#00A087FF"
)
subtype_order <- c("B_Memory", "B_Naive", "CD4_Memory", "CD4_Naive", "CD4_Th17",
                   "CD8_Effector", "CD8_Memory", "CD8_Naive", "Mono_CD14", "Mono_CD16",
                   "NK", "gdT", "MAIT", "NKT", "DC", "pDC", "Plasma", "Platelet", "RBC")
subtype_to_main <- c(
  "B_Memory" = "B", "B_Naive" = "B",
  "CD4_Memory" = "CD4 T", "CD4_Naive" = "CD4 T", "CD4_Th17" = "CD4 T",
  "CD8_Effector" = "CD8 T", "CD8_Memory" = "CD8 T", "CD8_Naive" = "CD8 T",
  "Mono_CD14" = "Mono", "Mono_CD16" = "Mono",
  "NK" = "Other", "gdT" = "Other", "MAIT" = "Other", "NKT" = "Other",
  "DC" = "Other", "pDC" = "Other", "Plasma" = "Other", "Platelet" = "Other", "RBC" = "Other"
)
subtype_labels <- setNames(
  paste0(subtype_order, " (", subtype_to_main[subtype_order], ")"), subtype_order
)

if ("celltype_subtype" %in% colnames(umap_data)) {
  umap_data <- umap_data %>%
    mutate(celltype_subtype = factor(celltype_subtype, levels = subtype_order))

  p_umap <- ggplot(umap_data, aes(x = UMAP1, y = UMAP2, color = celltype_subtype)) +
    geom_point(size = 0.05, alpha = 0.3) +
    facet_wrap(~method, ncol = 3, scales = "free") +
    scale_color_manual(values = subtype_colors, labels = subtype_labels,
                       name = "Subtype", drop = FALSE) +
    guides(color = guide_legend(override.aes = list(size = 2.5, alpha = 1), ncol = 2)) +
    labs(x = "UMAP1", y = "UMAP2") +
    theme_bw(base_size = 14) +
    theme(
      legend.position = "right",
      legend.text = element_text(size = 9),
      legend.title = element_text(size = 11),
      legend.key.height = unit(0.7, "lines"),
      strip.background = element_rect(fill = "gray95"),
      strip.text = element_text(face = "bold", size = 14),
      panel.grid = element_blank(),
      axis.text = element_blank(), axis.ticks = element_blank()
    )
} else {
  celltype_colors <- c("B" = "#E64B35FF", "CD4_T" = "#4DBBD5FF", "CD8_T" = "#00A087FF",
                        "DC" = "#3C5488FF", "Monocyte" = "#F39B7FFF", "NK" = "#8491B4FF",
                        "Plasma" = "#91D1C2FF", "Platelet" = "#7E6148FF", "RBC" = "#B09C85FF",
                        "gdT" = "#DC0000FF", "MAIT" = "#7AA6DCFF", "NKT" = "#868686FF",
                        "pDC" = "#EFC000FF", "Other" = "#999999")
  p_umap <- ggplot(umap_data, aes(x = UMAP1, y = UMAP2, color = celltype)) +
    geom_point(size = 0.05, alpha = 0.3) +
    facet_wrap(~method, ncol = 3, scales = "free") +
    scale_color_manual(values = celltype_colors, name = "Cell Type") +
    guides(color = guide_legend(override.aes = list(size = 2.5, alpha = 1))) +
    labs(x = "UMAP1", y = "UMAP2") +
    theme_bw(base_size = 14) +
    theme(legend.position = "right",
          strip.background = element_rect(fill = "gray95"),
          strip.text = element_text(face = "bold", size = 14),
          panel.grid = element_blank(),
          axis.text = element_blank(), axis.ticks = element_blank())
}

save_fig(p_umap, "fig3a_umap_subtype", 10, 4)

# ==============================================================================
# Fig 3b: COVID recall heatmap
# ==============================================================================
message("Fig 3b: COVID recall heatmap...")

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))
DETECTION_DIR <- file.path(RESULTS_DIR, "covid_gene_detection")
detection <- read_csv(file.path(DETECTION_DIR, "detection_summary.csv"), show_col_types = FALSE)

method_order_covid <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact", "scGen")
ct_order <- c(CELLTYPES, "Average")

heatmap_data <- detection %>%
  mutate(
    method_label = factor(method_label, levels = method_order_covid),
    celltype = factor(celltype, levels = ct_order),
    celltype_display = ifelse(celltype %in% names(CELLTYPE_LABELS),
                              CELLTYPE_LABELS[as.character(celltype)], as.character(celltype)),
    celltype_display = factor(celltype_display, levels = c(CELLTYPE_LABELS, "Average")),
    pct_label = sprintf("%.0f%%", recall * 100),
    count_label = sprintf("%d/%d", n_detected, n_covid_genes),
    text_color = ifelse(recall * 100 > 70, "white", "grey20")
  )

p_recall <- ggplot(heatmap_data, aes(x = method_label, y = celltype_display, fill = recall * 100)) +
  geom_tile(color = "white", linewidth = 2) +
  geom_text(aes(label = pct_label, color = text_color), size = 5, fontface = "bold", vjust = -0.1) +
  geom_text(aes(label = count_label, color = text_color), size = 3, vjust = 1.5) +
  scale_color_identity() +
  scale_fill_gradient2(low = "#FFF5F0", mid = "#FC9272", high = "#A50F15",
                       midpoint = 50, limits = c(0, 100), name = "Recall (%)",
                       guide = guide_colorbar(barwidth = 1, barheight = 8)) +
  geom_hline(yintercept = 1.5, color = "grey40", linewidth = 0.8) +
  scale_y_discrete(limits = rev) +
  labs(title = "COVID Gene Detection Recall",
       subtitle = "FDR < 0.05 & |LFC| >= 0.5", x = NULL, y = NULL) +
  theme_bw(base_size = 14) +
  theme(
    panel.grid = element_blank(), panel.border = element_blank(),
    axis.ticks = element_blank(),
    axis.text.x = element_text(face = "bold", size = 12),
    axis.text.y = element_text(size = 12),
    plot.title = element_text(face = "bold", size = 14, hjust = 0.5),
    plot.subtitle = element_text(size = 10, color = "grey40", hjust = 0.5),
    legend.position = "left", legend.justification = "bottom"
  )

save_fig(p_recall, "fig3b_covid_recall", 9, 5)

# ==============================================================================
# Fig 3c: False positive rate
# ==============================================================================
message("Fig 3c: FP rate...")

FP_DATA_DIR <- here::here("benchmarks/3_RealData/figures/data")
df_fp <- read_csv(file.path(FP_DATA_DIR, "pvalue_summary_all.csv"), show_col_types = FALSE)

npg_colors <- pal_npg()(10)
FP_COLORS <- c("Raw" = "#808080", "scDistill" = npg_colors[1])
df_fp <- df_fp %>% mutate(method = factor(method, levels = c("Raw", "scDistill")))

p_fp <- ggplot(df_fp, aes(x = method, y = pct_fp, fill = method)) +
  geom_col(alpha = 0.9, width = 0.6) +
  geom_text(aes(label = sprintf("%.1f%%", pct_fp)), vjust = -0.5, size = 6, fontface = "bold") +
  scale_fill_manual(values = FP_COLORS) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15)), limits = c(0, 100)) +
  labs(title = "Null DEG False Positive Rate",
       subtitle = "Healthy vs Healthy | pseudobulk DESeq2",
       x = NULL, y = "FP Rate (%)") +
  theme_bw(base_size = 16) +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
    plot.subtitle = element_text(size = 11, color = "gray40", hjust = 0.5),
    axis.title = element_text(size = 14),
    axis.text = element_text(size = 14),
    axis.text.x = element_text(face = "bold"),
    panel.grid.major.x = element_blank(),
    panel.grid.minor = element_blank()
  )

save_fig(p_fp, "fig3c_fp_rate", 5, 5)

message("Done: Fig 3")
