# ==============================================================================
# 05_metrics_comparison.R - Metrics comparison for Teacher Ablation
# ==============================================================================

source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))

message("Creating metrics comparison plots...")

# Load metrics
metrics_df <- load_all_metrics()

# Key metrics to compare
key_metrics <- c("batch_correction", "bio_conservation", "de_f1", "total")
key_metric_labels <- c(
  "batch_correction" = "Batch Correction",
  "bio_conservation" = "Bio Conservation",
  "de_f1" = "DE F1 Score",
  "total" = "Total Score"
)

# Reshape for plotting
metrics_long <- metrics_df %>%
  select(teacher, teacher_label, scenario, all_of(key_metrics)) %>%
  pivot_longer(
    cols = all_of(key_metrics),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = key_metric_labels[metric],
    metric_label = factor(metric_label, levels = key_metric_labels)
  )

# Line plot: metrics across scenarios
p <- ggplot(metrics_long, aes(x = factor(scenario), y = value,
                               color = teacher, group = teacher)) +
  geom_line(linewidth = 1) +
  geom_point(size = 2.5) +
  facet_wrap(~metric_label, scales = "free_y", nrow = 2) +
  scale_color_manual(values = TEACHER_COLORS, labels = TEACHER_LABELS) +
  labs(
    title = "Teacher Ablation: Metrics Comparison Across Scenarios",
    x = "Scenario",
    y = "Score",
    color = "Teacher"
  ) +
  theme_benchmark() +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 1))

save_plot(p, "fig05_metrics_comparison", width = 12, height = 10)

# Bar plot: average metrics per teacher
avg_metrics <- metrics_long %>%
  group_by(teacher, teacher_label, metric, metric_label) %>%
  summarise(
    mean_value = mean(value, na.rm = TRUE),
    sd_value = sd(value, na.rm = TRUE),
    .groups = "drop"
  )

p_bar <- ggplot(avg_metrics, aes(x = teacher_label, y = mean_value, fill = teacher)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_errorbar(
    aes(ymin = pmax(0, mean_value - sd_value), ymax = pmin(1, mean_value + sd_value)),
    width = 0.2, color = "gray30"
  ) +
  facet_wrap(~metric_label, scales = "free_y", nrow = 1) +
  scale_fill_manual(values = TEACHER_COLORS, guide = "none") +
  labs(
    title = "Average Performance by Teacher Method",
    subtitle = "Mean +/- SD across all scenarios",
    x = "Teacher Method",
    y = "Score"
  ) +
  theme_benchmark() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

save_plot(p_bar, "fig05b_metrics_barplot", width = 14, height = 6)

# Radar/spider chart alternative: faceted bar chart
# Average total score ranking
avg_total <- metrics_df %>%
  group_by(teacher, teacher_label) %>%
  summarise(mean_total = mean(total, na.rm = TRUE), .groups = "drop") %>%
  arrange(desc(mean_total))

p_rank <- ggplot(avg_total, aes(x = reorder(teacher_label, mean_total),
                                 y = mean_total, fill = teacher)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", mean_total)), hjust = -0.1, size = 4) +
  scale_fill_manual(values = TEACHER_COLORS, guide = "none") +
  labs(
    title = "Teacher Ranking by Total Score",
    subtitle = "Average across all scenarios",
    x = "Teacher Method",
    y = "Mean Total Score"
  ) +
  theme_benchmark() +
  coord_flip(ylim = c(0, 1.05))

save_plot(p_rank, "fig05c_teacher_ranking", width = 8, height = 6)

message("Done!")
