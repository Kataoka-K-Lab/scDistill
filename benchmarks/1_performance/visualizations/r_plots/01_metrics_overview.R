# Figure 1: Metrics Overview (scib-metrics style heatmap)
# Compares Teacher vs Student across integration and conservation metrics

source("00_setup.R")

# ============================================================
# Load and Prepare Data
# ============================================================

metrics <- load_metrics_long()

# Select key metrics for the overview (Teacher/Student metrics with category)
key_categories <- c("Batch Integration", "Bio Conservation", "Condition Preservation")

# Filter to key metrics (already have category in data)
overview_data <- metrics %>%
  filter(category %in% key_categories) %>%
  filter(model_type %in% c("Teacher", "Student")) %>%
  mutate(
    # Clean up metric names for display
    metric_short = gsub(" \\(Teacher\\)| \\(Student\\)", "", metric),
    model = model_type,
    # Normalize silhouette_batch (lower is better -> invert)
    value_display = case_when(
      grepl("Silhouette Batch", metric) ~ 1 - value,  # Invert so higher = better
      TRUE ~ value
    )
  )

# ============================================================
# Figure 1A: Heatmap per scenario, wrapped by metric category
# ============================================================

create_category_heatmap <- function() {
  # Order categories
  category_order <- c("Batch Integration", "Bio Conservation", "Condition Preservation")

  # Order metrics within each category
  metric_order <- c("iLISI", "Silhouette Batch", "Graph Conn",  # Batch Integration
                    "NMI", "ARI", "Silhouette Label",           # Bio Conservation
                    "ASW")                                       # Condition Preservation

  plot_data <- overview_data %>%
    filter(!is.na(category)) %>%  # Remove rows without category
    mutate(
      metric_short = factor(metric_short, levels = metric_order),
      scenario = factor(scenario, levels = paste0("scenario", 1:6)),
      category = factor(category, levels = category_order),
      model = factor(model, levels = c("Teacher", "Student"))
    )

  ggplot(plot_data, aes(x = scenario, y = model, fill = value)) +
    geom_tile(color = "white", linewidth = 0.5) +
    geom_text(aes(label = sprintf("%.2f", value),
                  color = ifelse(value < 0.5, "white", "black")),
              size = 2.8, show.legend = FALSE) +
    scale_color_identity() +
    scale_fill_viridis_c(option = "D", limits = c(0, 1), name = "Score") +
    facet_grid(metric_short ~ category, scales = "free_y", space = "free_y") +
    labs(
      title = "scDistill Benchmark: Integration & Conservation Metrics",
      subtitle = "Heatmap by scenario (columns) and metric (rows), grouped by category",
      x = "Scenario",
      y = NULL
    ) +
    theme_benchmark() +
    theme(
      axis.text.y = element_text(size = 9),
      axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
      legend.position = "right",
      panel.grid = element_blank(),
      strip.text.y = element_text(angle = 0, hjust = 0, size = 9),
      strip.text.x = element_text(size = 10, face = "bold"),
      panel.spacing = unit(0.2, "lines")
    )
}

fig1a <- create_category_heatmap()

# ============================================================
# Figure 1B: Teacher vs Student Comparison (scatter)
# Uses different shapes for metrics, moves labels to legend
# ============================================================

comparison_data <- overview_data %>%
  select(scenario, metric_short, model, value, category) %>%
  pivot_wider(names_from = model, values_from = value) %>%
  filter(!is.na(Teacher) & !is.na(Student))

# Define shapes for each metric
metric_shapes <- c(
  "iLISI" = 16, "Silhouette Batch" = 17, "Graph Conn" = 15,
  "NMI" = 1, "ARI" = 2, "Silhouette Label" = 0,
  "ASW" = 8
)

fig1b <- ggplot(comparison_data, aes(x = Teacher, y = Student,
                                      color = scenario, shape = metric_short)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray50") +
  geom_point(size = 3.5, alpha = 0.8, stroke = 1.2) +
  scale_color_manual(values = scenario_colors, name = "Scenario") +
  scale_shape_manual(values = metric_shapes, name = "Metric") +
  coord_fixed(xlim = c(0, 1.05), ylim = c(0, 1.05)) +
  labs(
    title = "Teacher vs Student Metrics",
    subtitle = "Points above diagonal: Student > Teacher",
    x = "Teacher Score",
    y = "Student Score"
  ) +
  theme_benchmark() +
  theme(
    legend.position = "right",
    legend.box = "vertical"
  ) +
  guides(
    color = guide_legend(order = 1, override.aes = list(size = 4)),
    shape = guide_legend(order = 2, override.aes = list(size = 4))
  )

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
