# ==============================================================================
# S02_umap_5methods.R - UMAP comparison for 5 methods (Supplementary Fig 4)
# Produces three independent panels (by celltype / study / condition).
# The previously combined panel duplicated information and is no longer output.
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))
library(patchwork)

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

# ------------------------------------------------------------------------------
# Load UMAP coordinates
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
    message("  [SKIP] Not found: ", fpath); next
  }
  df <- read_csv(fpath, show_col_types = FALSE)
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
  "Other" = "#B09C85", "RBC" = "#999999", "pDC" = "#8491B4",
  "Platelet" = "#91D1C2", "PB" = "#7E6148"
)

condition_colors <- c("covid" = "#D73027", "healthy" = "#4575B4")

umap_theme <- theme_covid(base_size = BASE_SIZE) +
  theme(
    axis.text = element_blank(),
    axis.ticks = element_blank(),
    axis.title = element_blank(),
    strip.background = element_rect(fill = "grey92", color = NA),
    strip.text = element_text(face = "bold", size = BASE_SIZE),
    legend.position = "bottom",
    plot.title = element_text(face = "bold", size = BASE_SIZE + 2, hjust = 0.5),
    legend.title = element_text(face = "bold", size = BASE_SIZE - 1),
    legend.text = element_text(size = BASE_SIZE - 2),
    legend.key.size = unit(0.8, "cm")
  )

# ==============================================================================
# Panel 1: UMAP by cell type
# ==============================================================================
message("Creating UMAP by celltype...")

p_celltype <- umap_plot %>%
  ggplot(aes(x = UMAP1, y = UMAP2, color = celltype_display)) +
  ggrastr::rasterise(geom_point(size = 0.18, alpha = 0.45), dpi = 300) +
  scale_color_manual(values = celltype_colors, na.value = "grey80") +
  facet_wrap(~method_label, nrow = 1, scales = "free") +
  labs(title = "UMAP by cell type", color = "Cell type") +
  guides(color = guide_legend(override.aes = list(size = 4, alpha = 1))) +
  umap_theme

ggsave(file.path(OUTPUT_DIR, "figS4_umap_by_celltype.pdf"),
       p_celltype, width = fig_dim("figS6a")$w, height = fig_dim("figS6a")$h)
ggsave(file.path(OUTPUT_DIR, "figS4_umap_by_celltype.png"),
       p_celltype, width = fig_dim("figS6a")$w, height = fig_dim("figS6a")$h, dpi = fig_dim("figS6a")$dpi)
message("Saved: figS4_umap_by_celltype.pdf/png")

# ==============================================================================
# Panel 2: UMAP by study (batch)
# ==============================================================================
message("Creating UMAP by study...")

p_study <- umap_plot %>%
  ggplot(aes(x = UMAP1, y = UMAP2, color = study)) +
  ggrastr::rasterise(geom_point(size = 0.18, alpha = 0.45), dpi = 300) +
  scale_color_manual(values = study_colors) +
  facet_wrap(~method_label, nrow = 1, scales = "free") +
  labs(title = "UMAP by study (batch effect)", color = "Study") +
  guides(color = guide_legend(override.aes = list(size = 4, alpha = 1))) +
  umap_theme

ggsave(file.path(OUTPUT_DIR, "figS4_umap_by_study.pdf"),
       p_study, width = fig_dim("figS6a")$w, height = fig_dim("figS6a")$h)
ggsave(file.path(OUTPUT_DIR, "figS4_umap_by_study.png"),
       p_study, width = fig_dim("figS6a")$w, height = fig_dim("figS6a")$h, dpi = fig_dim("figS6a")$dpi)
message("Saved: figS4_umap_by_study.pdf/png")

# ==============================================================================
# Panel 3: UMAP by condition (COVID vs healthy)
# ==============================================================================
message("Creating UMAP by condition...")

p_condition <- umap_plot %>%
  ggplot(aes(x = UMAP1, y = UMAP2, color = condition)) +
  ggrastr::rasterise(geom_point(size = 0.18, alpha = 0.45), dpi = 300) +
  scale_color_manual(values = condition_colors) +
  facet_wrap(~method_label, nrow = 1, scales = "free") +
  labs(title = "UMAP by condition (COVID vs healthy)", color = "Condition") +
  guides(color = guide_legend(override.aes = list(size = 4, alpha = 1))) +
  umap_theme

ggsave(file.path(OUTPUT_DIR, "figS4_umap_by_condition.pdf"),
       p_condition, width = fig_dim("figS6a")$w, height = fig_dim("figS6a")$h)
ggsave(file.path(OUTPUT_DIR, "figS4_umap_by_condition.png"),
       p_condition, width = fig_dim("figS6a")$w, height = fig_dim("figS6a")$h, dpi = fig_dim("figS6a")$dpi)
message("Saved: figS4_umap_by_condition.pdf/png")

# ==============================================================================
# Cleanup deprecated outputs
# ==============================================================================
for (stem in c("figS_umap_by_celltype", "figS_umap_by_study",
               "figS_umap_by_condition", "figS_umap_combined",
               "figS_umap_all_by_subtype")) {
  for (ext in c("pdf", "png")) {
    fp <- file.path(OUTPUT_DIR, paste0(stem, ".", ext))
    if (file.exists(fp)) { file.remove(fp); message("Removed: ", basename(fp)) }
  }
}

message("\nUMAP figures (figS4 panels) complete!")
