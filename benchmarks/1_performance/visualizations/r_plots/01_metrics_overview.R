# Figure 1: Metrics Overview (scib-metrics style heatmap)
# Compares Teacher vs Student across integration and conservation metrics

source("00_setup.R")

# ============================================================
# Load and Prepare Data
# ============================================================

metrics <- load_metrics_long()

# Select key metrics for the overview
key_metrics <- c(
  # Batch Integration
  "iLISI (Teacher)", "iLISI (Student)",
  "Silhouette Batch (Teacher)", "Silhouette Batch (Student)",
  "Graph Conn (Teacher)", "Graph Conn (Student)",
  # Bio Conservation
  "NMI (Teacher)", "NMI (Student)",
  "ARI (Teacher)", "ARI (Student)",
  "Silhouette Label (Teacher)", "Silhouette Label (Student)",
  # Condition Preservation
  "ASW (Teacher)", "ASW (Student)"
)

# Filter to key metrics
overview_data <- metrics %>%
  filter(metric %in% key_metrics) %>%
  mutate(
    # Clean up metric names for display
    metric_short = gsub(" \\(Teacher\\)| \\(Student\\)", "", metric),
    model = ifelse(grepl("Teacher", metric), "Teacher", "Student"),
    # Normalize silhouette_batch (lower is better -> invert)
    value_display = case_when(
      grepl("Silhouette Batch", metric) ~ 1 - value,  # Invert so higher = better
      TRUE ~ value
    )
  )

# ============================================================
# Figure 1A: Heatmap of all metrics
# ============================================================

# Pivot to wide format for heatmap
heatmap_data <- overview_data %>%
  select(scenario, metric, value) %>%
  pivot_wider(names_from = metric, values_from = value) %>%
  column_to_rownames("scenario")

# Create matrix for heatmap
create_heatmap_plot <- function() {
  # Prepare data in long format for ggplot heatmap
  plot_data <- overview_data %>%
    mutate(
      metric_label = factor(metric, levels = rev(key_metrics)),
      scenario = factor(scenario, levels = paste0("scenario", 1:6))
    )

  ggplot(plot_data, aes(x = scenario, y = metric_label, fill = value)) +
    geom_tile(color = "white", size = 0.5) +
    geom_text(aes(label = sprintf("%.2f", value)), size = 3, color = "black") +
    scale_fill_gradientn(
      colors = c("#d73027", "#fc8d59", "#fee090", "#e0f3f8", "#91bfdb", "#4575b4"),
      values = rescale(c(0, 0.3, 0.5, 0.7, 0.85, 1)),
      limits = c(0, 1),
      name = "Score",
      na.value = "gray80"
    ) +
    labs(
      title = "scDistill Benchmark: Integration & Conservation Metrics",
      subtitle = "Higher values indicate better performance",
      x = "Scenario",
      y = NULL
    ) +
    theme_benchmark() +
    theme(
      axis.text.y = element_text(size = 10),
      legend.position = "right",
      panel.grid = element_blank()
    )
}

fig1a <- create_heatmap_plot()

# ============================================================
# Figure 1B: Teacher vs Student Comparison (scatter)
# ============================================================

comparison_data <- overview_data %>%
  select(scenario, metric_short, model, value) %>%
  pivot_wider(names_from = model, values_from = value) %>%
  filter(!is.na(Teacher) & !is.na(Student))

fig1b <- ggplot(comparison_data, aes(x = Teacher, y = Student, color = scenario)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray50") +
  geom_point(size = 3, alpha = 0.8) +
  geom_text(aes(label = metric_short), size = 2.5, vjust = -0.8, show.legend = FALSE) +
  scale_color_manual(values = scenario_colors) +
  coord_fixed(xlim = c(0, 1.05), ylim = c(0, 1.05)) +
  labs(
    title = "Teacher vs Student Metrics",
    subtitle = "Points above diagonal: Student > Teacher",
    x = "Teacher Score",
    y = "Student Score",
    color = "Scenario"
  ) +
  theme_benchmark()

# ============================================================
# Figure 1C: Category Summary Bars
# ============================================================

category_summary <- overview_data %>%
  group_by(scenario, category, model) %>%
  summarise(mean_score = mean(value, na.rm = TRUE), .groups = "drop")

fig1c <- ggplot(category_summary, aes(x = scenario, y = mean_score, fill = model)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.8), width = 0.7) +
  facet_wrap(~category, scales = "free_y", nrow = 1) +
  scale_fill_manual(values = model_colors) +
  scale_y_continuous(limits = c(0, 1.05), expand = c(0, 0)) +
  labs(
    title = "Metric Category Summary",
    subtitle = "Mean score by category (Teacher vs Student)",
    x = "Scenario",
    y = "Mean Score",
    fill = "Model"
  ) +
  theme_benchmark() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# ============================================================
# Combine into final figure
# ============================================================

fig1_combined <- fig1a / (fig1b | fig1c) +
  plot_layout(heights = c(2, 1)) +
  plot_annotation(
    title = "Figure 1: scDistill Benchmark - Metrics Overview",
    theme = theme(plot.title = element_text(size = 16, face = "bold"))
  )

# Save
save_figure(fig1_combined, "fig1_metrics_overview", width = 14, height = 12)

message("Figure 1 complete!")
