# ==============================================================================
# 06_metrics_comparison.R - Batch Correction, Bio Conservation, DE F1 comparison
# X: scenario, Y: score, colored by method, faceted by metric
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

message("Creating metrics comparison plots...")

# Load metrics
metrics <- load_all_metrics()

# Define metrics to show
METRIC_LABELS <- c(
  "batch_correction" = "Batch Correction",
  "bio_conservation" = "Bio Conservation",
  "de_f1" = "DE F1"
)

# Prepare data
plot_data <- metrics %>%
  select(scenario, method, method_label, batch_correction, bio_conservation, de_f1) %>%
  pivot_longer(
    cols = c(batch_correction, bio_conservation, de_f1),
    names_to = "metric",
    values_to = "score"
  ) %>%
  filter(!is.na(score)) %>%
  mutate(
    metric_label = factor(METRIC_LABELS[metric], levels = METRIC_LABELS),
    method_label = factor(method_label, levels = METHOD_LABELS),
    scenario_label = factor(paste0("S", scenario), levels = paste0("S", 1:6))
  )

# Line plot with points
p1 <- ggplot(plot_data, aes(x = scenario_label, y = score, color = method, group = method)) +
  geom_line(linewidth = 1, alpha = 0.8) +
  geom_point(size = 3) +
  facet_wrap(~ metric_label, ncol = 3) +
  scale_color_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  labs(
    title = "Performance Metrics Across Scenarios",
    x = "Scenario",
    y = "Score",
    color = "Method"
  ) +
  theme_benchmark() +
  theme(
    legend.position = "bottom",
    legend.box = "horizontal"
  ) +
  guides(color = guide_legend(nrow = 2))

save_plot(p1, "fig06_metrics_comparison", width = 14, height = 6)

# Bar plot version
p2 <- ggplot(plot_data, aes(x = scenario_label, y = score, fill = method)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.8), width = 0.7) +
  facet_wrap(~ metric_label, ncol = 3) +
  scale_fill_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  labs(
    title = "Performance Metrics Across Scenarios",
    x = "Scenario",
    y = "Score",
    fill = "Method"
  ) +
  theme_benchmark() +
  theme(
    legend.position = "bottom",
    legend.box = "horizontal"
  ) +
  guides(fill = guide_legend(nrow = 2))

save_plot(p2, "fig06b_metrics_barplot", width = 14, height = 6)

# Radar/spider chart style - average across scenarios
avg_metrics <- metrics %>%
  group_by(method, method_label) %>%
  summarize(
    across(c(batch_correction, bio_conservation, de_f1), ~ mean(.x, na.rm = TRUE)),
    .groups = "drop"
  ) %>%
  pivot_longer(
    cols = c(batch_correction, bio_conservation, de_f1),
    names_to = "metric",
    values_to = "score"
  ) %>%
  mutate(
    metric_label = factor(METRIC_LABELS[metric], levels = METRIC_LABELS),
    method_label = factor(method_label, levels = METHOD_LABELS)
  )

p3 <- ggplot(avg_metrics, aes(x = metric_label, y = score, fill = method)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.8), width = 0.7) +
  geom_text(
    aes(label = sprintf("%.2f", score)),
    position = position_dodge(width = 0.8),
    vjust = -0.5, size = 2.5
  ) +
  scale_fill_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  labs(
    title = "Average Performance Across All Scenarios",
    x = NULL,
    y = "Average Score",
    fill = "Method"
  ) +
  theme_benchmark() +
  theme(legend.position = "bottom") +
  guides(fill = guide_legend(nrow = 2)) +
  ylim(0, 1.1)

save_plot(p3, "fig06c_metrics_average", width = 10, height = 6)

message("Done!")
