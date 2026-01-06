# Figure 2: DE Detection Performance
# Precision, Recall, F1, Accuracy, and Direction Agreement

source("00_setup.R")

# ============================================================
# Load Data
# ============================================================

metrics <- load_metrics_long()

# Filter DE metrics
de_data <- metrics %>%
  filter(category == "DE Detection") %>%
  mutate(
    scenario = factor(scenario, levels = paste0("scenario", 1:6)),
    # Shorter metric names
    metric_short = case_when(
      metric == "Precision" ~ "Precision",
      metric == "Recall" ~ "Recall",
      metric == "F1" ~ "F1",
      metric == "Accuracy" ~ "Accuracy",
      metric == "Direction" ~ "Direction",
      TRUE ~ metric
    )
  )

# ============================================================
# Figure 2A: Main DE Metrics (Precision, Recall, F1, Accuracy)
# ============================================================

main_metrics <- c("Precision", "Recall", "F1", "Accuracy")

fig2a <- de_data %>%
  filter(metric_short %in% main_metrics) %>%
  mutate(metric_short = factor(metric_short, levels = main_metrics)) %>%
  ggplot(aes(x = scenario, y = value, fill = metric_short)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.8), width = 0.7) +
  geom_text(
    aes(label = sprintf("%.2f", value)),
    position = position_dodge(width = 0.8),
    vjust = -0.3, size = 2.5
  ) +
  scale_fill_viridis_d(option = "D", end = 0.85) +
  scale_y_continuous(limits = c(0, 1.1), expand = c(0, 0)) +
  labs(
    title = "DE Detection Performance",
    subtitle = "Classification metrics across scenarios",
    x = "Scenario",
    y = "Score",
    fill = "Metric"
  ) +
  theme_benchmark() +
  theme(legend.position = "right")

# ============================================================
# Figure 2B: Direction Agreement
# ============================================================

# Get Direction data - handle case where Direction metric might be 1.0 for all scenarios
direction_data <- de_data %>%
  filter(metric_short == "Direction")

# Calculate y-axis limits dynamically
# Note: geom_bar draws from y=0, so y_lower must be 0 for bars to display
dir_max <- max(direction_data$value, na.rm = TRUE)
y_upper <- min(1.1, dir_max + 0.05)

fig2b <- direction_data %>%
  ggplot(aes(x = scenario, y = value, fill = scenario)) +
  geom_bar(stat = "identity", width = 0.6) +
  geom_text(aes(label = sprintf("%.1f%%", value * 100)), vjust = -0.3, size = 3) +
  scale_fill_manual(values = scenario_colors) +
  scale_y_continuous(limits = c(0, y_upper), expand = c(0, 0), labels = percent_format()) +
  labs(
    title = "Direction Agreement",
    subtitle = "Proportion of detected DE genes with correct up/down direction",
    x = "Scenario",
    y = "Agreement Rate"
  ) +
  theme_benchmark() +
  theme(legend.position = "none")

# ============================================================
# Figure 2C: Precision-Recall Trade-off
# Uses shapes instead of text labels for clarity
# ============================================================

pr_data <- de_data %>%
  filter(metric_short %in% c("Precision", "Recall")) %>%
  select(scenario, metric_short, value) %>%
  pivot_wider(names_from = metric_short, values_from = value)

# Define shapes for scenarios
scenario_shapes <- c(
  "scenario1" = 16, "scenario2" = 17, "scenario3" = 15,
  "scenario4" = 18, "scenario5" = 8, "scenario6" = 4
)

fig2c <- ggplot(pr_data, aes(x = Recall, y = Precision,
                              color = scenario, shape = scenario)) +
  # Add isometric F1 curves (adjusted for high-performance range)
  stat_function(
    fun = function(r) 2 * 0.7 * r / (0.7 + r),
    linetype = "dotted", color = "gray70", n = 100
  ) +
  stat_function(
    fun = function(r) 2 * 0.8 * r / (0.8 + r),
    linetype = "dotted", color = "gray60", n = 100
  ) +
  stat_function(
    fun = function(r) 2 * 0.9 * r / (0.9 + r),
    linetype = "dotted", color = "gray50", n = 100
  ) +
  stat_function(
    fun = function(r) 2 * 0.95 * r / (0.95 + r),
    linetype = "dotted", color = "gray40", n = 100
  ) +
  geom_point(size = 5, stroke = 1.5) +
  scale_color_manual(values = scenario_colors, name = "Scenario") +
  scale_shape_manual(values = scenario_shapes, name = "Scenario") +
  scale_x_continuous(limits = c(0, 1.05), expand = c(0.02, 0.02)) +
  scale_y_continuous(limits = c(0, 1.05), expand = c(0.02, 0.02)) +
  labs(
    title = "Precision-Recall Trade-off",
    subtitle = "Dotted lines: iso-F1 curves (0.7, 0.8, 0.9, 0.95)",
    x = "Recall",
    y = "Precision"
  ) +
  theme_benchmark() +
  theme(legend.position = "right") +
  guides(
    color = guide_legend(override.aes = list(size = 5)),
    shape = guide_legend(override.aes = list(size = 5))
  ) +
  coord_fixed()

# ============================================================
# Figure 2D: Scenario Summary Table (as plot)
# ============================================================

summary_table <- de_data %>%
  filter(metric_short %in% c("Precision", "Recall", "F1", "Direction")) %>%
  select(scenario, metric_short, value) %>%
  pivot_wider(names_from = metric_short, values_from = value) %>%
  mutate(across(where(is.numeric), ~ sprintf("%.3f", .)))

# Create table grob
fig2d <- ggplot() +
  annotate(
    "text", x = 0.5, y = 0.5,
    label = "See table below for detailed values",
    size = 4, color = "gray50"
  ) +
  theme_void()

# ============================================================
# Combine
# ============================================================

fig2_combined <- (fig2a | fig2b) / (fig2c | plot_spacer()) +
  plot_layout(heights = c(1, 1)) +
  plot_annotation(
    title = "Figure 2: Differential Expression Detection Performance",
    theme = theme(plot.title = element_text(size = 16, face = "bold"))
  )

# Save
save_figure(fig2_combined, "fig2_de_performance", width = 14, height = 10)

# Also save summary table as CSV for reference
summary_export <- de_data %>%
  select(scenario, metric_short, value) %>%
  pivot_wider(names_from = metric_short, values_from = value)

write_csv(summary_export, file.path(output_dir, "de_performance_summary.csv"))

message("Figure 2 complete!")
