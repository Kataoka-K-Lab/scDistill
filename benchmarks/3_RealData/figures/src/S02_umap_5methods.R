# ==============================================================================
# S02_umap_5methods.R - UMAP comparison for 5 methods (Supplementary)
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))
library(patchwork)

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------------------
# Load UMAP coordinates for all 5 methods
# ------------------------------------------------------------------------------
message("Loading UMAP coordinates...")

umap_files <- list(
  raw = file.path(RESULTS_DIR, "raw", "figures", "raw_pca_latent.csv"),
  scdistill_pearson = file.path(RESULTS_DIR, "scdistill_pearson", "figures", "scdistill_pearson_latent.csv"),
  scvi = file.path(RESULTS_DIR, "scvi", "figures", "scvi_latent.csv"),
  scanvi = file.path(RESULTS_DIR, "scanvi", "figures", "scanvi_latent.csv"),
  scdisinfact = file.path(RESULTS_DIR, "scdisinfact", "figures", "scdisinfact_latent.csv")
)

method_order <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")

umap_list <- list()
for (method_id in names(umap_files)) {
  fpath <- umap_files[[method_id]]
  if (!file.exists(fpath)) {
    message("  [SKIP] Not found: ", fpath)
    next
  }
  df <- read_csv(fpath, show_col_types = FALSE)

  # Standardize celltype column
  if ("celltype_major" %in% names(df) && !"celltype" %in% names(df)) {
    df <- df %>% rename(celltype = celltype_major)
  }

  df$method <- method_id
  df$method_label <- METHOD_LABELS[method_id]
  umap_list[[method_id]] <- df
}

umap_all <- bind_rows(umap_list) %>%
  mutate(
    method_label = factor(method_label, levels = method_order),
    celltype_display = ifelse(
      celltype %in% names(CELLTYPE_LABELS),
      CELLTYPE_LABELS[as.character(celltype)],
      as.character(celltype)
    )
  )

# Subsample for faster plotting (keep up to 10000 per method)
set.seed(42)
umap_plot <- umap_all %>%
  group_by(method_label) %>%
  slice_sample(n = 10000L) %>%
  ungroup()

# ------------------------------------------------------------------------------
# Color palettes
# ------------------------------------------------------------------------------
study_colors <- c("wilk" = "#1B9E77", "stephenson" = "#D95F02")

celltype_colors <- c(
  "Monocyte" = "#E64B35", "CD8+ T" = "#4DBBD5", "CD4+ T" = "#00A087",
  "B cell" = "#3C5488", "NK cell" = "#F39B7F",
  # Fallback for other celltypes
  "Other" = "#B09C85", "RBC" = "#999999", "pDC" = "#8491B4",
  "Platelet" = "#91D1C2", "PB" = "#7E6148"
)

# ------------------------------------------------------------------------------
# 1. UMAP colored by study (batch)
# ------------------------------------------------------------------------------
message("Creating UMAP by study...")

p_study <- umap_plot %>%
  ggplot(aes(x = UMAP1, y = UMAP2, color = study)) +
  geom_point(size = 0.1, alpha = 0.3) +
  scale_color_manual(values = study_colors) +
  facet_wrap(~method_label, nrow = 1, scales = "free") +
  labs(
    title = "UMAP by Study (Batch Effect)",
    color = "Study"
  ) +
  guides(color = guide_legend(override.aes = list(size = 3, alpha = 1))) +
  theme_covid(base_size = 10) +
  theme(
    axis.text = element_blank(),
    axis.ticks = element_blank(),
    axis.title = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    legend.position = "bottom"
  )

ggsave(file.path(OUTPUT_DIR, "figS_umap_by_study.pdf"),
       p_study, width = 16, height = 4)
ggsave(file.path(OUTPUT_DIR, "figS_umap_by_study.png"),
       p_study, width = 16, height = 4, dpi = 300)
message("Saved: figS_umap_by_study.pdf/png")

# ------------------------------------------------------------------------------
# 2. UMAP colored by celltype
# ------------------------------------------------------------------------------
message("Creating UMAP by celltype...")

p_celltype <- umap_plot %>%
  ggplot(aes(x = UMAP1, y = UMAP2, color = celltype_display)) +
  geom_point(size = 0.1, alpha = 0.3) +
  scale_color_manual(values = celltype_colors, na.value = "grey80") +
  facet_wrap(~method_label, nrow = 1, scales = "free") +
  labs(
    title = "UMAP by Cell Type",
    color = "Cell Type"
  ) +
  guides(color = guide_legend(override.aes = list(size = 3, alpha = 1))) +
  theme_covid(base_size = 10) +
  theme(
    axis.text = element_blank(),
    axis.ticks = element_blank(),
    axis.title = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    legend.position = "bottom"
  )

ggsave(file.path(OUTPUT_DIR, "figS_umap_by_celltype.pdf"),
       p_celltype, width = 16, height = 4)
ggsave(file.path(OUTPUT_DIR, "figS_umap_by_celltype.png"),
       p_celltype, width = 16, height = 4, dpi = 300)
message("Saved: figS_umap_by_celltype.pdf/png")

# ------------------------------------------------------------------------------
# 3. UMAP colored by condition (covid vs healthy)
# ------------------------------------------------------------------------------
message("Creating UMAP by condition...")

condition_colors <- c("covid" = "#D73027", "healthy" = "#4575B4")

p_condition <- umap_plot %>%
  ggplot(aes(x = UMAP1, y = UMAP2, color = condition)) +
  geom_point(size = 0.1, alpha = 0.3) +
  scale_color_manual(values = condition_colors) +
  facet_wrap(~method_label, nrow = 1, scales = "free") +
  labs(
    title = "UMAP by Condition (COVID vs Healthy)",
    color = "Condition"
  ) +
  guides(color = guide_legend(override.aes = list(size = 3, alpha = 1))) +
  theme_covid(base_size = 10) +
  theme(
    axis.text = element_blank(),
    axis.ticks = element_blank(),
    axis.title = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    legend.position = "bottom"
  )

ggsave(file.path(OUTPUT_DIR, "figS_umap_by_condition.pdf"),
       p_condition, width = 16, height = 4)
ggsave(file.path(OUTPUT_DIR, "figS_umap_by_condition.png"),
       p_condition, width = 16, height = 4, dpi = 300)
message("Saved: figS_umap_by_condition.pdf/png")

# ------------------------------------------------------------------------------
# 4. Combined panel (study + celltype stacked)
# ------------------------------------------------------------------------------
message("Creating combined UMAP panel...")

p_combined <- p_study / p_celltype +
  plot_annotation(tag_levels = "A") &
  theme(plot.tag = element_text(face = "bold", size = 14))

ggsave(file.path(OUTPUT_DIR, "figS_umap_combined.pdf"),
       p_combined, width = 16, height = 8)
ggsave(file.path(OUTPUT_DIR, "figS_umap_combined.png"),
       p_combined, width = 16, height = 8, dpi = 300)
message("Saved: figS_umap_combined.pdf/png")

message("\nUMAP figures complete!")
