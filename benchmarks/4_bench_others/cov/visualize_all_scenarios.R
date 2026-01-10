#!/usr/bin/env Rscript
# Comprehensive visualization of all scenarios (1-6)
# Creates a heatmap panel with methods on X-axis and metrics on Y-axis

library(tidyverse)

# Configuration
base_dir <- "/mnt/work3/yuyasato/libs/scDistill/benchmarks/4_bench_others/cov"
output_dir <- file.path(base_dir, "results_all")
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# Scenario descriptions
scenario_info <- tibble(
  scenario = 1:6,
  description = c(
    "Balanced design",
    "Multiple covariates",
    "Imbalanced batches",
    "Weak confounding",
    "Strong confounding",
    "Zero-inflated (ZINB)"
  ),
  label = paste0("Scenario ", scenario, ": ", description)
)

# Method display names and order
method_order <- c("scdistill", "scdisinfact", "fastmnn", "liger", "harmonypy", "scvi", "scanvi", "bbknn")
method_labels <- c(
  "scdistill" = "scDistill",
  "scdisinfact" = "scDisInFact",
  "fastmnn" = "fastMNN",
  "liger" = "LIGER",
  "harmonypy" = "Harmony",
  "scvi" = "scVI",
  "scanvi" = "scANVI",
  "bbknn" = "BBKNN"
)
label_order <- method_labels[method_order]

# Metrics to display (order matters)
metrics_to_show <- c(
  "batch_correction" = "Batch Correction",
  "bio_conservation" = "Bio Conservation",
  "condition_asw" = "Condition Preservation",
  "de_f1" = "DE Detection (F1)",
  "execution_time" = "Performance"
)

# Load data from all scenarios
all_data <- map_dfr(1:6, function(i) {
  metrics_file <- file.path(base_dir, paste0(i, "_scenario", i), "results", "visualization", "metrics_data.csv")

  if (file.exists(metrics_file)) {
    df <- read_csv(metrics_file, show_col_types = FALSE)

    # Reshape to long format
    df_long <- df %>%
      pivot_longer(
        cols = -metric,
        names_to = "method",
        values_to = "value"
      ) %>%
      filter(method %in% method_order) %>%
      mutate(scenario = i)

    return(df_long)
  } else {
    return(NULL)
  }
})

# Filter to metrics we want and normalize
plot_data <- all_data %>%
  filter(metric %in% names(metrics_to_show)) %>%
  # Set scDisInFact's bio_conservation to NA (not comparable)
  mutate(value = if_else(method == "scdisinfact" & metric == "bio_conservation", NA_real_, value)) %>%
  left_join(scenario_info, by = "scenario") %>%
  group_by(metric, scenario) %>%
  mutate(
    # Normalize to 0-1 within each metric and scenario
    # For execution_time, invert so higher = better (faster)
    value_norm = if_else(
      metric == "execution_time",
      1 - (value - min(value, na.rm = TRUE)) / (max(value, na.rm = TRUE) - min(value, na.rm = TRUE) + 1e-10),
      (value - min(value, na.rm = TRUE)) / (max(value, na.rm = TRUE) - min(value, na.rm = TRUE) + 1e-10)
    )
  ) %>%
  ungroup() %>%
  mutate(
    method_label = factor(method_labels[method], levels = label_order),
    metric_label = factor(metrics_to_show[metric], levels = rev(metrics_to_show)),  # Reverse for top-to-bottom
    scenario_label = factor(label, levels = scenario_info$label)
  ) %>%
  filter(!is.na(value))

# Check data
cat("Data summary:\n")
cat("Scenarios:", unique(plot_data$scenario), "\n")
cat("Methods:", unique(plot_data$method), "\n")
cat("Metrics:", unique(plot_data$metric), "\n")

# Create complete grid for all method-metric combinations (to show NA as grey)
complete_grid <- expand_grid(
  method_label = factor(label_order, levels = label_order),
  metric_label = factor(rev(metrics_to_show), levels = rev(metrics_to_show)),
  scenario_label = factor(scenario_info$label, levels = scenario_info$label)
)

plot_data_complete <- complete_grid %>%
  left_join(
    plot_data %>% select(method_label, metric_label, scenario_label, value_norm),
    by = c("method_label", "metric_label", "scenario_label")
  )

# Create heatmap
p <- ggplot(plot_data_complete, aes(x = method_label, y = metric_label, fill = value_norm)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(
    aes(
      label = ifelse(is.na(value_norm), "N/A", sprintf("%.2f", value_norm)),
      color = ifelse(is.na(value_norm) | value_norm > 0.5, "dark", "light")
    ),
    size = 2.5
  ) +
  facet_wrap(~ scenario_label, nrow = 2) +
  scale_fill_viridis_c(
    option = "magma",
    limits = c(0, 1),
    na.value = "grey80",
    name = "Score\n(normalized)"
  ) +
  scale_color_manual(
    values = c("dark" = "black", "light" = "white"),
    guide = "none"
  ) +
  labs(
    x = NULL,
    y = NULL,
    title = "Multi-Method Benchmark Across Simulation Scenarios",
    caption = "*N/A indicates the metric could not be evaluated due to method-specific limitations."
  ) +
  theme_bw(base_size = 11) +
  theme(
    plot.title = element_text(hjust = 0.5, size = 14),
    plot.caption = element_text(hjust = 0, size = 10, color = "grey30", margin = margin(t = -15)),
    axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1, size = 9),
    axis.text.y = element_text(size = 9),
    strip.text = element_text(size = 10),
    strip.background = element_rect(fill = "grey90"),
    panel.grid = element_blank(),
    legend.position = "bottom",
    legend.justification = "right",
    legend.direction = "horizontal",
    legend.key.width = unit(1.5, "cm"),
    legend.key.height = unit(0.3, "cm"),
    legend.margin = margin(t = 0, r = 0, b = 0, l = 0),
    legend.title = element_text(size = 9, margin = margin(r = 20)),
    plot.margin = margin(10, 10, 10, 10)
  ) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.8))

# Save plot
ggsave(
  file.path(output_dir, "all_scenarios_heatmap.pdf"),
  p,
  width = 14,
  height = 8
)

ggsave(
  file.path(output_dir, "all_scenarios_heatmap.png"),
  p,
  width = 14,
  height = 8,
  dpi = 300
)

cat("\nSaved to:", file.path(output_dir, "all_scenarios_heatmap.pdf"), "\n")

# Also create a summary table
summary_table <- plot_data %>%
  select(scenario, metric, method, value) %>%
  pivot_wider(names_from = method, values_from = value) %>%
  arrange(scenario, metric)

write_csv(summary_table, file.path(output_dir, "summary_table.csv"))
cat("Summary table saved to:", file.path(output_dir, "summary_table.csv"), "\n")

# Create ranking summary
cat("\n=== Method Rankings (average rank across scenarios) ===\n")
rankings <- plot_data %>%
  filter(metric != "execution_time") %>%  # Higher is better for these
  group_by(metric, scenario) %>%
  mutate(rank = rank(-value, ties.method = "min")) %>%  # Higher value = better rank
  ungroup() %>%
  bind_rows(
    plot_data %>%
      filter(metric == "execution_time") %>%
      group_by(metric, scenario) %>%
      mutate(rank = rank(value, ties.method = "min")) %>%  # Lower value = better rank
      ungroup()
  ) %>%
  group_by(method, metric) %>%
  summarise(avg_rank = mean(rank, na.rm = TRUE), .groups = "drop") %>%
  pivot_wider(names_from = metric, values_from = avg_rank)

print(rankings)
write_csv(rankings, file.path(output_dir, "method_rankings.csv"))

cat("\nDone!\n")
