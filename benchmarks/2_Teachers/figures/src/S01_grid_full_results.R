#!/usr/bin/env Rscript
# ==============================================================================
# S01_grid_full_results.R - Supplementary Figure 2
# 3x3 Batch-Biology Grid: full results for all teachers.
# Outputs only the consolidated 4-panel figure; redundant per-metric
# files are not produced.
# ==============================================================================

source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

# ------------------------------------------------------------------------------
# Load grid metrics (scenarios 8-16)
# ------------------------------------------------------------------------------
message("Loading grid scenario metrics...")
grid_metrics <- load_grid_metrics()
message(sprintf("Loaded %d records for grid scenarios", nrow(grid_metrics)))

grid_theme <- theme_bw(base_size = BASE_SIZE) +
  theme(
    panel.grid = element_blank(),
    strip.background = element_rect(fill = "grey92", color = NA),
    strip.text = element_text(face = "bold", size = 10),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    legend.position = "right",
    legend.title = element_text(face = "bold", size = BASE_SIZE - 1),
    legend.text = element_text(size = BASE_SIZE - 2),
    axis.title = element_text(size = BASE_SIZE - 1),
    axis.text = element_text(size = BASE_SIZE - 2),
    axis.text.x = element_text(angle = 45, hjust = 1)
  )

# ==============================================================================
# Helper: 3x3 heatmap per teacher facet
# ==============================================================================
create_grid_heatmap <- function(data, metric_col, metric_label,
                                low_color = "white", high_color = "#E64B35") {
  ggplot(data, aes(x = bio_effect, y = batch_effect,
                    fill = .data[[metric_col]])) +
    geom_tile(color = "white", linewidth = 1.2) +
    geom_text(aes(label = sprintf("%.2f", .data[[metric_col]]),
                  color = .data[[metric_col]] > 0.6),
              size = 3.3, fontface = "bold", show.legend = FALSE) +
    scale_color_manual(values = c(`TRUE` = "white", `FALSE` = "grey15"), guide = "none") +
    facet_wrap(~ teacher_label, ncol = 3) +
    scale_fill_gradient(low = low_color, high = high_color,
                        limits = c(0, 1), name = metric_label) +
    scale_x_discrete(labels = c("weak" = "Weak", "medium" = "Med", "strong" = "Strong")) +
    scale_y_discrete(labels = c("weak" = "Weak", "medium" = "Med", "strong" = "Strong")) +
    labs(x = "Biological effect", y = "Batch effect") +
    grid_theme +
    coord_fixed()
}

# ==============================================================================
# Combined 4-panel figure
# ==============================================================================
message("Creating consolidated 4-panel grid figure...")

p_de <- create_grid_heatmap(grid_metrics, "de_f1", "DE F1",
                             low_color = "#F7FCF5", high_color = "#00A087") +
  ggtitle("Covariate DE (F1)")
p_batch <- create_grid_heatmap(grid_metrics, "batch_correction", "Batch Corr.",
                                low_color = "#FFF5F0", high_color = "#E64B35") +
  ggtitle("Batch Correction")
p_bio <- create_grid_heatmap(grid_metrics, "bio_conservation", "Bio Cons.",
                              low_color = "#F7FBFF", high_color = "#4DBBD5") +
  ggtitle("Bio Conservation")
p_total <- create_grid_heatmap(grid_metrics, "total", "Total",
                                low_color = "#FCFBFD", high_color = "#3C5488") +
  ggtitle("Total Score")

p_combined <- (p_de + p_batch) / (p_bio + p_total) +
  plot_annotation(
    title = "3x3 batch-biology grid: full teacher results",
    subtitle = "All six teachers across nine combinations of batch and biological effect strength",
    theme = theme(
      plot.title = element_text(face = "bold", size = BASE_SIZE + 3, hjust = 0.5),
      plot.subtitle = element_text(size = BASE_SIZE - 1, hjust = 0.5, color = "grey30")
    )
  )

ggsave(file.path(OUTPUT_DIR, "figS2_grid_full_results.pdf"),
       p_combined, width = fig_dim("figS4")$w, height = fig_dim("figS4")$h)
ggsave(file.path(OUTPUT_DIR, "figS2_grid_full_results.png"),
       p_combined, width = fig_dim("figS4")$w, height = fig_dim("figS4")$h, dpi = fig_dim("figS4")$dpi)
message("Saved: figS2_grid_full_results.pdf/png")

# ------------------------------------------------------------------------------
# Separate per-metric figures (each large enough to read the in-cell values).
# Panels a-d map to DE F1 / Batch Correction / Bio Conservation / Total Score.
# ------------------------------------------------------------------------------
sep_w <- 5.6; sep_h <- 4.2
ggsave(file.path(OUTPUT_DIR, "figS4a_grid_de_f1.pdf"), p_de,    width = sep_w, height = sep_h)
ggsave(file.path(OUTPUT_DIR, "figS4b_grid_batch.pdf"), p_batch, width = sep_w, height = sep_h)
ggsave(file.path(OUTPUT_DIR, "figS4c_grid_bio.pdf"),   p_bio,   width = sep_w, height = sep_h)
ggsave(file.path(OUTPUT_DIR, "figS4d_grid_total.pdf"), p_total, width = sep_w, height = sep_h)
message("Saved: figS4a-d separate per-metric grids")

# ==============================================================================
# Cleanup: remove redundant per-metric files if they exist
# ==============================================================================
redundant <- c("figS2_de_f1_grid", "figS2_batch_correction_grid",
               "figS2_bio_conservation_grid", "figS2_total_grid")
for (stem in redundant) {
  for (ext in c("pdf", "png")) {
    fp <- file.path(OUTPUT_DIR, paste0(stem, ".", ext))
    if (file.exists(fp)) { file.remove(fp); message("Removed: ", basename(fp)) }
  }
}

message("\nSupplementary Figure 2 complete!")
