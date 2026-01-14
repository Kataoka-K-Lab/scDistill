# ==============================================================================
# 05_execution_time.R - Execution time comparison across methods
# Style: Horizontal bars, sorted fastest to slowest, faceted by scenario
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

message("Creating execution time plots...")

# Load metrics
metrics <- load_all_metrics()

# Prepare data - sort by time within each scenario
time_data <- metrics %>%
  select(scenario, scenario_name, method, method_label, training_time) %>%
  filter(!is.na(training_time)) %>%
  group_by(scenario) %>%
  arrange(training_time) %>%
  mutate(
    rank = row_number(),
    time_label = sprintf("%.1fs", training_time)
  ) %>%
  ungroup()

# Horizontal bar plot faceted by scenario
p1 <- ggplot(time_data, aes(x = training_time, y = reorder(method_label, -training_time), fill = method)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_text(aes(label = time_label), hjust = -0.1, size = 2.5) +
  facet_wrap(~ scenario_name, ncol = 3, scales = "free_x") +
  scale_fill_manual(values = METHOD_COLORS) +
  labs(
    title = "Method Execution Time Comparison",
    subtitle = "Training + Correction + Evaluation (seconds)",
    x = "Execution Time (seconds)",
    y = NULL
  ) +
  theme_bw(base_size = 10) +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 14),
    plot.subtitle = element_text(hjust = 0.5, size = 11, color = "grey40"),
    strip.background = element_rect(fill = "grey95"),
    strip.text = element_text(face = "bold", size = 9),
    axis.text.y = element_text(size = 8),
    legend.position = "none",
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank()
  ) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.15)))

save_plot(p1, "fig05_execution_time", width = 14, height = 10)

# Summary boxplot across all scenarios
time_summary <- time_data %>%
  group_by(method, method_label) %>%
  summarize(
    mean_time = mean(training_time),
    sd_time = sd(training_time),
    .groups = "drop"
  ) %>%
  arrange(mean_time)

p2 <- ggplot(time_summary, aes(x = mean_time, y = reorder(method_label, -mean_time), fill = method)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_errorbarh(aes(xmin = mean_time - sd_time, xmax = mean_time + sd_time),
                 height = 0.3, color = "grey30") +
  geom_text(aes(label = sprintf("%.1fs", mean_time)), hjust = -0.1, size = 3) +
  scale_fill_manual(values = METHOD_COLORS) +
  labs(
    title = "Average Execution Time Across All Scenarios",
    subtitle = "Mean ± SD (seconds)",
    x = "Execution Time (seconds)",
    y = NULL
  ) +
  theme_bw(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 14),
    plot.subtitle = element_text(hjust = 0.5, size = 11, color = "grey40"),
    legend.position = "none",
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank()
  ) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.15)))

save_plot(p2, "fig05b_execution_time_summary", width = 10, height = 6)

message("Done!")
