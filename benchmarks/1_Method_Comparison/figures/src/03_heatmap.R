# ==============================================================================
# 03_heatmap.R - Multi-method benchmark heatmap across scenarios
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

message("Creating benchmark heatmap...")

# Load metrics
metrics <- load_all_metrics()

# Define metrics to show
METRIC_LABELS <- c(
  "batch_correction" = "Batch Correction",
  "bio_conservation" = "Bio Conservation",
  "de_f1" = "DE Detection (F1)",
  "total" = "Overall Score"
)

# Prepare data for heatmap
heatmap_data <- metrics %>%
  select(scenario, scenario_name, method, method_label,
         batch_correction, bio_conservation, de_f1, total) %>%
  pivot_longer(
    cols = c(batch_correction, bio_conservation, de_f1, total),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = METRIC_LABELS[metric],
    metric_label = factor(metric_label, levels = METRIC_LABELS),
    method_label = factor(method_label, levels = rev(METHOD_LABELS))
  )

# Create faceted heatmap using ggplot2
p <- ggplot(heatmap_data, aes(x = method_label, y = metric_label, fill = value)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(
    label = ifelse(is.na(value), "N/A", sprintf("%.2f", value)),
    color = ifelse(is.na(value) | value > 0.5, "black", "white")
  ), size = 2.5) +
  scale_color_identity() +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_fill_viridis_c(
    option = "inferno",
    na.value = "grey80",
    limits = c(0, 1),
    name = "Score"
  ) +
  labs(
    title = "Multi-Method Benchmark Across Simulation Scenarios",
    x = NULL,
    y = NULL,
    caption = DE_THRESHOLD_CAPTION
  ) +
  theme_benchmark() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1),
    panel.grid = element_blank(),
    strip.text = element_text(size = 9),
    legend.position = "right",
    plot.caption = element_text(hjust = 0, size = 8, color = "grey40")
  )

save_plot(p, "fig03_benchmark_heatmap", width = 14, height = 10)

# Also create a summary heatmap (average across scenarios)
summary_data <- metrics %>%
  group_by(method, method_label) %>%
  summarize(
    across(c(batch_correction, bio_conservation, de_f1, total),
           ~ mean(.x, na.rm = TRUE)),
    .groups = "drop"
  ) %>%
  pivot_longer(
    cols = c(batch_correction, bio_conservation, de_f1, total),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = METRIC_LABELS[metric],
    metric_label = factor(metric_label, levels = METRIC_LABELS),
    method_label = factor(method_label, levels = METHOD_LABELS)
  )

p2 <- ggplot(summary_data, aes(x = method_label, y = metric_label, fill = value)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(
    label = ifelse(is.na(value), "N/A", sprintf("%.2f", value)),
    color = ifelse(is.na(value) | value > 0.5, "black", "white")
  ), size = 3.5) +
  scale_color_identity() +
  scale_fill_viridis_c(
    option = "inferno",
    na.value = "grey80",
    limits = c(0, 1),
    name = "Score"
  ) +
  labs(
    title = "Average Performance Across All Scenarios",
    x = NULL,
    y = NULL,
    caption = DE_THRESHOLD_CAPTION
  ) +
  theme_benchmark() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1),
    panel.grid = element_blank(),
    plot.caption = element_text(hjust = 0, size = 8, color = "grey40")
  )

save_plot(p2, "fig03b_summary_heatmap", width = 10, height = 5)

message("Done!")
