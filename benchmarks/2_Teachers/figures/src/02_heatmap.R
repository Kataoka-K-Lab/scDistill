# ==============================================================================
# 02_heatmap.R - Benchmark metrics heatmap for Teacher Ablation
# ==============================================================================

source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))

message("Creating benchmark heatmaps...")

# Load metrics
metrics_df <- load_all_metrics()

# Define metrics for heatmap
METRIC_GROUPS <- list(
  "Batch Correction" = c("ilisi", "kbet", "graph_connectivity", "pcr_comparison"),
  "Bio Conservation" = c("isolated_labels", "clisi", "silhouette_label"),
  "DE Detection" = c("de_precision", "de_recall", "de_f1", "de_direction"),
  "Summary" = c("batch_correction", "bio_conservation", "total")
)

METRIC_LABELS <- c(
  "ilisi" = "iLISI",
  "kbet" = "kBET",
  "graph_connectivity" = "Graph Conn.",
  "pcr_comparison" = "PCR Comp.",
  "isolated_labels" = "Isolated Labels",
  "clisi" = "cLISI",
  "silhouette_label" = "Silhouette",
  "de_precision" = "DE Precision",
  "de_recall" = "DE Recall",
  "de_f1" = "DE F1",
  "de_direction" = "DE Direction",
  "batch_correction" = "Batch Corr.",
  "bio_conservation" = "Bio Cons.",
  "total" = "Total Score"
)

# Prepare data for heatmap
all_metrics <- unlist(METRIC_GROUPS, use.names = FALSE)
heatmap_data <- metrics_df %>%
  select(teacher, teacher_label, scenario, all_of(all_metrics)) %>%
  pivot_longer(
    cols = -c(teacher, teacher_label, scenario),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = METRIC_LABELS[metric],
    metric_label = factor(metric_label, levels = METRIC_LABELS[all_metrics])
  )

# Main heatmap: all metrics
p <- ggplot(heatmap_data, aes(x = teacher_label, y = metric_label, fill = value)) +
  geom_tile(color = "white", linewidth = 0.3) +
  geom_text(aes(
    label = ifelse(is.na(value), "N/A", sprintf("%.2f", value)),
    color = ifelse(is.na(value) | value > 0.5, "black", "white")
  ), size = 2.2) +
  scale_color_identity() +
  facet_wrap(~scenario, nrow = 2, labeller = labeller(scenario = SCENARIO_NAMES_SHORT)) +
  scale_fill_viridis_c(
    option = "inferno",
    na.value = "grey80",
    limits = c(0, 1),
    name = "Score"
  ) +
  labs(
    title = "Teacher Ablation: Benchmark Metrics Comparison",
    subtitle = "scDistill performance with different teacher methods",
    x = "Teacher Method",
    y = "Metric"
  ) +
  theme_benchmark() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
    axis.text.y = element_text(size = 8),
    strip.text = element_text(size = 9),
    legend.position = "right"
  )

save_plot(p, "fig02_benchmark_heatmap", width = 16, height = 12)

# Summary heatmap: only summary metrics
summary_metrics <- c("batch_correction", "bio_conservation", "de_f1", "total")
summary_data <- metrics_df %>%
  select(teacher, teacher_label, scenario, all_of(summary_metrics)) %>%
  pivot_longer(
    cols = -c(teacher, teacher_label, scenario),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = METRIC_LABELS[metric],
    metric_label = factor(metric_label, levels = METRIC_LABELS[summary_metrics])
  )

p_summary <- ggplot(summary_data, aes(x = teacher_label, y = metric_label, fill = value)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(
    label = ifelse(is.na(value), "N/A", sprintf("%.3f", value)),
    color = ifelse(is.na(value) | value > 0.5, "black", "white")
  ), size = 3) +
  scale_color_identity() +
  facet_wrap(~scenario, nrow = 2, labeller = labeller(scenario = SCENARIO_NAMES_SHORT)) +
  scale_fill_viridis_c(
    option = "inferno",
    na.value = "grey80",
    limits = c(0, 1),
    name = "Score"
  ) +
  labs(
    title = "Teacher Ablation: Summary Metrics",
    x = "Teacher Method",
    y = "Metric"
  ) +
  theme_benchmark() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "right"
  )

save_plot(p_summary, "fig02b_summary_heatmap", width = 14, height = 8)

# Average across scenarios
avg_metrics <- metrics_df %>%
  group_by(teacher, teacher_label) %>%
  summarise(
    across(all_of(summary_metrics), \(x) mean(x, na.rm = TRUE)),
    .groups = "drop"
  ) %>%
  pivot_longer(
    cols = -c(teacher, teacher_label),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = METRIC_LABELS[metric],
    metric_label = factor(metric_label, levels = METRIC_LABELS[summary_metrics])
  )

p_avg <- ggplot(avg_metrics, aes(x = teacher_label, y = metric_label, fill = value)) +
  geom_tile(color = "white", linewidth = 0.8) +
  geom_text(aes(
    label = ifelse(is.na(value), "N/A", sprintf("%.3f", value)),
    color = ifelse(is.na(value) | value > 0.5, "black", "white")
  ), size = 4) +
  scale_color_identity() +
  scale_fill_viridis_c(
    option = "inferno",
    na.value = "grey80",
    limits = c(0, 1),
    name = "Score"
  ) +
  labs(
    title = "Teacher Ablation: Average Performance",
    subtitle = "Averaged across all scenarios",
    x = "Teacher Method",
    y = "Metric"
  ) +
  theme_benchmark() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 11),
    axis.text.y = element_text(size = 11),
    legend.position = "right"
  )

save_plot(p_avg, "fig02c_average_heatmap", width = 10, height = 6)

message("Done!")
