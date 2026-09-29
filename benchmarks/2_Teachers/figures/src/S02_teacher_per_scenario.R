#!/usr/bin/env Rscript
# ==============================================================================
# S02_teacher_per_scenario.R - Supplementary Figure 3
# Teacher ablation: heatmap (teacher x scenario) + trend lines across scenarios.
# The per-scenario bar plot is no longer produced (it duplicated the heatmap).
# ==============================================================================

source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

message("Loading teacher ablation results...")
df <- load_all_metrics()
message(sprintf("Loaded %d records", nrow(df)))

df_long <- df %>%
  select(teacher, teacher_label, scenario, de_f1, batch_correction, bio_conservation) %>%
  pivot_longer(
    cols = c(de_f1, batch_correction, bio_conservation),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = case_when(
      metric == "de_f1" ~ "Covariate DE (F1)",
      metric == "batch_correction" ~ "Batch Correction",
      metric == "bio_conservation" ~ "Bio Conservation"
    ),
    metric_label = factor(metric_label, levels = c(
      "Covariate DE (F1)", "Batch Correction", "Bio Conservation"
    )),
    scenario_label = SCENARIO_NAMES_SHORT[as.character(scenario)],
    scenario_label = factor(scenario_label, levels = SCENARIO_NAMES_SHORT)
  )

heatmap_theme <- theme_bw(base_size = BASE_SIZE) +
  theme(
    panel.grid = element_blank(),
    axis.text.x = element_text(angle = 30, hjust = 1, size = BASE_SIZE - 1),
    axis.text.y = element_text(size = BASE_SIZE - 1),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    legend.title = element_text(face = "bold", size = BASE_SIZE - 1),
    legend.text = element_text(size = BASE_SIZE - 2)
  )

# ==============================================================================
# Panel A: heatmaps (teacher x scenario) for the three metrics
# ==============================================================================
message("Creating teacher x scenario heatmaps...")

create_teacher_scenario_heatmap <- function(data, metric_col, metric_label) {
  hm_data <- data %>%
    select(teacher_label, scenario, !!sym(metric_col)) %>%
    mutate(scenario_label = SCENARIO_NAMES_SHORT[as.character(scenario)])

  ggplot(hm_data, aes(x = scenario_label, y = teacher_label,
                       fill = .data[[metric_col]])) +
    geom_tile(color = "white", linewidth = 1) +
    geom_text(aes(label = sprintf("%.2f", .data[[metric_col]])),
              size = 5, color = "black", fontface = "bold") +
    scale_fill_gradient2(low = "#D73027", mid = "#FFFFBF", high = "#1A9850",
                         midpoint = 0.5, limits = c(0, 1),
                         name = metric_label) +
    scale_y_discrete(limits = rev) +
    labs(title = metric_label, x = NULL, y = NULL) +
    heatmap_theme
}

p_hm_de <- create_teacher_scenario_heatmap(df, "de_f1", "Covariate DE (F1)")
p_hm_batch <- create_teacher_scenario_heatmap(df, "batch_correction", "Batch Correction")
p_hm_bio <- create_teacher_scenario_heatmap(df, "bio_conservation", "Bio Conservation")

p_hm_combined <- p_hm_de / p_hm_batch / p_hm_bio +
  plot_annotation(
    title = "Teacher performance across simulation scenarios",
    theme = theme(plot.title = element_text(face = "bold",
                                            size = BASE_SIZE + 3, hjust = 0.5))
  )

ggsave(file.path(OUTPUT_DIR, "figS3_teacher_scenario_heatmap.pdf"),
       p_hm_combined, width = fig_dim("figS5")$w, height = fig_dim("figS5")$h)
ggsave(file.path(OUTPUT_DIR, "figS3_teacher_scenario_heatmap.png"),
       p_hm_combined, width = fig_dim("figS5")$w, height = fig_dim("figS5")$h, dpi = fig_dim("figS5")$dpi)
message("Saved: figS3_teacher_scenario_heatmap.pdf/png")

# ==============================================================================
# Panel B: trend line plots across scenarios
# ==============================================================================
message("Creating teacher trend line plots...")

trend_theme <- theme_bw(base_size = BASE_SIZE) +
  theme(
    panel.grid.minor = element_blank(),
    axis.text.x = element_text(angle = 30, hjust = 1, size = BASE_SIZE - 1),
    axis.text.y = element_text(size = BASE_SIZE - 1),
    strip.background = element_rect(fill = "grey92", color = NA),
    strip.text = element_text(face = "bold", size = BASE_SIZE - 1),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    legend.position = "bottom",
    legend.title = element_text(face = "bold", size = BASE_SIZE - 1),
    legend.text = element_text(size = BASE_SIZE - 2)
  )

p_trend <- ggplot(df_long,
       aes(x = scenario_label, y = value,
           color = teacher, group = teacher)) +
  geom_line(linewidth = 1.5) +
  geom_point(size = 4) +
  facet_wrap(~ metric_label, nrow = 1, scales = "free_y") +
  scale_color_manual(values = TEACHER_COLORS, labels = TEACHER_LABELS) +
  labs(
    title = "Teacher trends across simulation scenarios",
    x = NULL, y = "Score", color = "Teacher"
  ) +
  trend_theme +
  guides(color = guide_legend(nrow = 1))

ggsave(file.path(OUTPUT_DIR, "figS3_teacher_trend.pdf"),
       p_trend, width = 16, height = 6.5)
ggsave(file.path(OUTPUT_DIR, "figS3_teacher_trend.png"),
       p_trend, width = 16, height = 6.5, dpi = 300)
message("Saved: figS3_teacher_trend.pdf/png")

# ==============================================================================
# Cleanup: remove redundant per-scenario bar plot if it exists
# ==============================================================================
for (stem in c("figS3_teacher_per_scenario")) {
  for (ext in c("pdf", "png")) {
    fp <- file.path(OUTPUT_DIR, paste0(stem, ".", ext))
    if (file.exists(fp)) { file.remove(fp); message("Removed: ", basename(fp)) }
  }
}

message("\nSupplementary Figure 3 complete!")
