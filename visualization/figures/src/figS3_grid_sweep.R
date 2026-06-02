#!/usr/bin/env Rscript
# ==============================================================================
# Figure S3: Grid sweep - individual panels
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

OUTPUT_DIR <- here::here("visualization/figures/supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

save_fig <- function(p, name, w, h) {
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".pdf")), p, width = w, height = h)
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".png")), p, width = w, height = h, dpi = 600)
  message("Saved: ", name)
}

# Load grid metrics
records <- list()
for (scenario in c(8, GRID_SCENARIOS)) {
  for (method in METHODS) {
    mp <- file.path(RESULTS_DIR, paste0("scenario", scenario), method, "metrics", "metrics.json")
    if (file.exists(mp)) {
      data <- fromJSON(mp)
      metrics <- lapply(data$metrics, function(x) if (is.null(x)) NA else x)
      metrics$scenario <- scenario; metrics$method <- method
      metrics$method_label <- METHOD_LABELS[method]
      records[[length(records) + 1]] <- as_tibble(metrics)
    }
  }
}
grid_metrics <- bind_rows(records) %>%
  left_join(GRID_SCENARIO_INFO, by = "scenario") %>%
  mutate(batch_strength = factor(batch_strength, levels = c("weak", "medium", "strong")),
         bio_strength = factor(bio_strength, levels = c("weak", "medium", "strong")))

sweep_colors <- setNames(METHOD_COLORS, METHOD_LABELS[names(METHOD_COLORS)])

make_sweep <- function(df, metric_col, metric_label, sweep_var, fixed_var, fixed_level) {
  sd <- df %>% filter(.data[[fixed_var]] == fixed_level, !is.na(.data[[metric_col]]))
  xlab <- if (sweep_var == "batch_strength") "Batch Effect" else "Bio Signal"
  sub <- if (sweep_var == "batch_strength") paste0("Bio=", tools::toTitleCase(fixed_level)) else paste0("Batch=", tools::toTitleCase(fixed_level))
  ggplot(sd, aes(x = .data[[sweep_var]], y = .data[[metric_col]],
                  color = method_label, group = method_label)) +
    geom_line(linewidth = 1.2) + geom_point(size = 3.5) +
    scale_color_manual(values = setNames(METHOD_COLORS, METHOD_LABELS), name = "Method") +
    scale_y_continuous(limits = c(0, 1)) +
    labs(x = xlab, y = metric_label, title = paste0(metric_label, " vs ", xlab), subtitle = sub) +
    theme_bw(base_size = 14) +
    theme(plot.title = element_text(face = "bold", hjust = 0.5),
          plot.subtitle = element_text(hjust = 0.5, size = 11),
          panel.grid.minor = element_blank(), legend.position = "right")
}

# S3a: Batch Correction
p_bc <- (make_sweep(grid_metrics, "batch_correction", "Batch Correction", "batch_strength", "bio_strength", "medium") |
         make_sweep(grid_metrics, "batch_correction", "Batch Correction", "bio_strength", "batch_strength", "medium")) +
  plot_layout(guides = "collect") & theme(legend.position = "bottom")
save_fig(p_bc, "figS3a_batch_correction_sweep", 10, 5)

# S3b: Bio Conservation
p_bio <- (make_sweep(grid_metrics, "bio_conservation", "Bio Conservation", "batch_strength", "bio_strength", "medium") |
          make_sweep(grid_metrics, "bio_conservation", "Bio Conservation", "bio_strength", "batch_strength", "medium")) +
  plot_layout(guides = "collect") & theme(legend.position = "bottom")
save_fig(p_bio, "figS3b_bio_conservation_sweep", 10, 5)

message("Done: Fig S3")
