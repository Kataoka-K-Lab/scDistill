# ==============================================================================
# 06_de_summary.R - DE detection summary for Teacher Ablation
# ==============================================================================

source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))

message("Creating DE summary plots...")

# Load metrics
metrics_df <- load_all_metrics()

# DE metrics
de_metrics <- c("de_precision", "de_recall", "de_f1", "de_direction")
de_metric_labels <- c(
  "de_precision" = "Precision",
  "de_recall" = "Recall",
  "de_f1" = "F1 Score",
  "de_direction" = "Direction Acc."
)

# Reshape for plotting
de_long <- metrics_df %>%
  select(teacher, teacher_label, scenario, all_of(de_metrics)) %>%
  pivot_longer(
    cols = all_of(de_metrics),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = de_metric_labels[metric],
    metric_label = factor(metric_label, levels = de_metric_labels)
  )

# Stacked bar: DE classification summary
# Calculate TP, FP, FN per teacher and scenario
classification_data <- metrics_df %>%
  mutate(
    n_genes = 2000,  # Assuming 2000 genes total
    tp = de_n_tp,
    fp = de_n_pred - de_n_tp,
    fn = de_n_true - de_n_tp,
    tn = n_genes - tp - fp - fn
  ) %>%
  select(teacher, teacher_label, scenario, tp, fp, fn) %>%
  pivot_longer(
    cols = c(tp, fp, fn),
    names_to = "classification",
    values_to = "count"
  ) %>%
  mutate(
    classification = factor(
      classification,
      levels = c("tp", "fp", "fn"),
      labels = c("True Positive", "False Positive", "False Negative")
    )
  )

# Classification summary plot
classification_colors <- c(
  "True Positive" = "#4DAF4A",
  "False Positive" = "#E41A1C",
  "False Negative" = "#377EB8"
)

p_class <- ggplot(classification_data, aes(x = teacher_label, y = count, fill = classification)) +
  geom_bar(stat = "identity", position = "stack", width = 0.7) +
  facet_wrap(~scenario, nrow = 2, labeller = labeller(scenario = SCENARIO_NAMES_SHORT)) +
  scale_fill_manual(values = classification_colors) +
  labs(
    title = "DE Gene Classification by Teacher Method",
    subtitle = "True Positives, False Positives, and False Negatives",
    x = "Teacher Method",
    y = "Number of Genes",
    fill = "Classification"
  ) +
  theme_benchmark() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "bottom"
  )

save_plot(p_class, "fig06_de_classification", width = 14, height = 10)

# F1 Score heatmap
f1_data <- metrics_df %>%
  select(teacher, teacher_label, scenario, de_f1)

p_f1 <- ggplot(f1_data, aes(x = teacher_label, y = factor(scenario), fill = de_f1)) +
  geom_tile(color = "white", linewidth = 0.8) +
  geom_text(aes(
    label = ifelse(is.na(de_f1), "N/A", sprintf("%.3f", de_f1)),
    color = ifelse(is.na(de_f1) | de_f1 > 0.5, "black", "white")
  ), size = 4) +
  scale_color_identity() +
  scale_fill_viridis_c(
    option = "inferno",
    na.value = "grey80",
    limits = c(0, 1),
    name = "F1 Score"
  ) +
  scale_y_discrete(labels = SCENARIO_NAMES_SHORT) +
  labs(
    title = "DE Detection F1 Score by Teacher Method",
    x = "Teacher Method",
    y = "Scenario"
  ) +
  theme_benchmark() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "right"
  )

save_plot(p_f1, "fig06b_de_f1_heatmap", width = 10, height = 6)

# Average DE metrics bar plot
avg_de <- de_long %>%
  group_by(teacher, teacher_label, metric, metric_label) %>%
  summarise(
    mean_value = mean(value, na.rm = TRUE),
    sd_value = sd(value, na.rm = TRUE),
    .groups = "drop"
  )

p_de_avg <- ggplot(avg_de, aes(x = teacher_label, y = mean_value, fill = teacher)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_errorbar(
    aes(ymin = pmax(0, mean_value - sd_value), ymax = pmin(1, mean_value + sd_value)),
    width = 0.2, color = "gray30"
  ) +
  facet_wrap(~metric_label, nrow = 1) +
  scale_fill_manual(values = TEACHER_COLORS, guide = "none") +
  labs(
    title = "Average DE Detection Performance by Teacher",
    subtitle = "Mean +/- SD across all scenarios",
    x = "Teacher Method",
    y = "Score"
  ) +
  theme_benchmark() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  coord_cartesian(ylim = c(0.5, 1.05))

save_plot(p_de_avg, "fig06c_de_metrics_average", width = 14, height = 6)

message("Done!")
