# ==============================================================================
# 04_plot_umap.R
# Plot UMAPs for all 5 methods (Raw, scDistill, scVI, scANVI, scDisInFact)
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))
library(patchwork)

OUT_DIR <- file.path(FIGURES_DIR, "main")
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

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

  # Always use celltype_major for consistent major cell type labels
  if ("celltype_major" %in% names(df)) {
    df$celltype <- df$celltype_major
  }

  df$method <- METHOD_LABELS[method_id]
  umap_list[[method_id]] <- df
  message(sprintf("  %s: %d cells", METHOD_LABELS[method_id], nrow(df)))
}

celltype_order <- c("B", "CD4_T", "CD8_T", "DC", "gdT", "MAIT",
                     "Monocyte", "NK", "NKT", "pDC", "Plasma",
                     "Platelet", "RBC", "Other")

umap_all <- bind_rows(umap_list) %>%
  mutate(
    method = factor(method, levels = method_order),
    celltype = factor(celltype, levels = celltype_order)
  )

# Subsample for faster plotting
set.seed(42)
umap_plot <- umap_all %>%
  group_by(method) %>%
  slice_sample(n = 20000) %>%
  ungroup()

message(sprintf("  Total: %d cells (subsampled)", nrow(umap_plot)))

# ------------------------------------------------------------------------------
# Color palettes
# ------------------------------------------------------------------------------
celltype_colors <- c(
  "B" = "#E64B35FF",
  "CD4_T" = "#4DBBD5FF",
  "CD8_T" = "#00A087FF",
  "DC" = "#3C5488FF",
  "Monocyte" = "#F39B7FFF",
  "NK" = "#8491B4FF",
  "Plasma" = "#91D1C2FF",
  "Platelet" = "#7E6148FF",
  "RBC" = "#B09C85FF",
  "gdT" = "#DC0000FF",
  "MAIT" = "#7AA6DCFF",
  "NKT" = "#868686FF",
  "pDC" = "#EFC000FF",
  "Other" = "#999999"
)

study_colors <- c(
  "wilk" = "#E64B35FF",
  "stephenson" = "#4DBBD5FF"
)

# Display labels: match the notation used in panel d and the main text
celltype_labels <- c(
  "B" = "B cell", "CD4_T" = "CD4+ T", "CD8_T" = "CD8+ T", "DC" = "DC",
  "Monocyte" = "Monocyte", "NK" = "NK", "Plasma" = "Plasma",
  "Platelet" = "Platelet", "RBC" = "RBC", "gdT" = "gdT", "MAIT" = "MAIT",
  "NKT" = "NKT", "pDC" = "pDC", "Other" = "Other"
)
study_labels <- c("wilk" = "Wilk", "stephenson" = "Stephenson")

# ==============================================================================
# Figure 5a: UMAP colored by cell type
# ==============================================================================
message("Creating UMAP by cell type...")

p_celltype <- ggplot(umap_plot, aes(x = UMAP1, y = UMAP2, color = celltype)) +
  ggrastr::rasterise(geom_point(size = 0.05, alpha = 0.3), dpi = 300) +
  facet_wrap(~method, ncol = 5, scales = "free") +
  scale_color_manual(values = celltype_colors, labels = celltype_labels, name = "Cell type") +
  guides(color = guide_legend(override.aes = list(size = 2.4, alpha = 1),
                              ncol = 2, byrow = TRUE)) +
  labs(x = "UMAP1", y = "UMAP2") +
  theme_bw(base_size = 12) +
  theme(
    legend.position = "right",
    legend.text = element_text(size = 8),
    legend.title = element_text(size = 9, face = "bold"),
    legend.key.size = unit(0.3, "cm"),
    legend.spacing.y = unit(0.02, "cm"),
    legend.margin = margin(0, 2, 0, 2),
    strip.background = element_rect(fill = "gray95"),
    strip.text = element_text(face = "bold", size = 13),
    axis.title = element_text(size = 11),
    panel.grid = element_blank(),
    axis.text = element_blank(),
    axis.ticks = element_blank()
  )

# ==============================================================================
# Figure 5b: UMAP colored by study (batch)
# ==============================================================================
message("Creating UMAP by study...")

p_study <- ggplot(umap_plot, aes(x = UMAP1, y = UMAP2, color = study)) +
  ggrastr::rasterise(geom_point(size = 0.05, alpha = 0.3), dpi = 300) +
  facet_wrap(~method, ncol = 5, scales = "free") +
  scale_color_manual(values = study_colors, labels = study_labels, name = "Study") +
  guides(color = guide_legend(override.aes = list(size = 3, alpha = 1))) +
  labs(x = "UMAP1", y = "UMAP2") +
  theme_bw(base_size = 12) +
  theme(
    legend.position = "right",
    legend.text = element_text(size = 9),
    legend.title = element_text(size = 10, face = "bold"),
    legend.key.size = unit(0.4, "cm"),
    legend.margin = margin(0, 2, 0, 2),
    strip.background = element_rect(fill = "gray95"),
    strip.text = element_text(face = "bold", size = 13),
    axis.title = element_text(size = 11),
    panel.grid = element_blank(),
    axis.text = element_blank(),
    axis.ticks = element_blank()
  )

# ==============================================================================
# Combined panel (celltype + study)
# ==============================================================================
message("Creating combined UMAP panel...")

p_combined <- p_celltype / p_study

ggsave(file.path(OUT_DIR, "fig05_umap_combined.pdf"), p_combined,
       width = fig_dim("fig4c")$w, height = fig_dim("fig4c")$h)
ggsave(file.path(OUT_DIR, "fig05_umap_combined.png"), p_combined,
       width = fig_dim("fig4c")$w, height = fig_dim("fig4c")$h, dpi = fig_dim("fig4c")$dpi)
message("Saved: fig05_umap_combined.pdf/png")

message("\nDone!")
