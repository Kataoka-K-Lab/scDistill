# ==============================================================================
# 09_additional_figures.R - Additional benchmark visualizations
# 1. DE Direction Accuracy
# 2. Confusion Matrix Heatmap
# 3. Batch Correction vs Bio Conservation Tradeoff
# 4. Method Ranking Summary
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

# Load data
de_data <- load_all_de_with_gt()
metrics_data <- load_all_metrics()

# ==============================================================================
# 1. DE Direction Accuracy
# ==============================================================================
message("Creating DE Direction Accuracy plot...")

# Calculate direction accuracy for DE genes only
direction_accuracy <- de_data %>%
  filter(gt_is_de == TRUE) %>%
  filter(!is.na(lfc_mean), !is.na(gt_lfc)) %>%
  mutate(
    pred_direction = sign(lfc_mean),
    true_direction = sign(gt_lfc),
    direction_correct = pred_direction == true_direction
  ) %>%
  group_by(scenario, scenario_name, method, method_label) %>%
  summarize(
    n_de = n(),
    n_correct = sum(direction_correct),
    direction_accuracy = mean(direction_correct),
    .groups = "drop"
  )

p1 <- ggplot(direction_accuracy,
             aes(x = reorder(method_label, direction_accuracy),
                 y = direction_accuracy,
                 fill = method)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_text(aes(label = sprintf("%.1f%%", direction_accuracy * 100)),
            hjust = -0.1, size = 2.5) +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_fill_manual(values = METHOD_COLORS) +
  scale_y_continuous(limits = c(0, 1.15), labels = scales::percent) +
  coord_flip() +
  labs(
    title = "DE Direction Accuracy (Up/Down)",
    subtitle = "Percentage of DE genes with correctly predicted LFC sign",
    x = NULL,
    y = "Direction Accuracy"
  ) +
  theme_benchmark() +
  theme(
    legend.position = "none",
    strip.text = element_text(face = "plain")
  )

save_plot(p1, "fig09a_direction_accuracy", width = 12, height = 8)

# ==============================================================================
# 2. Confusion Matrix Heatmap
# ==============================================================================
message("Creating Confusion Matrix Heatmap...")

# Compute confusion matrix at standard thresholds
confusion_data <- de_data %>%
  filter(!is.na(gt_is_de)) %>%
  mutate(
    # Predicted DE based on method-specific threshold
    pred_de = case_when(
      method == "scdistill" ~ !is.na(proba_de) & proba_de > 0.5,
      method %in% c("scvi", "scanvi") ~ !is.na(bayes_factor) & abs(bayes_factor) > 3,
      method == "scdisinfact" ~ !is.na(is_de) & is_de == TRUE,
      TRUE ~ FALSE
    )
  ) %>%
  mutate(
    category = case_when(
      gt_is_de & pred_de ~ "TP",
      !gt_is_de & pred_de ~ "FP",
      gt_is_de & !pred_de ~ "FN",
      !gt_is_de & !pred_de ~ "TN"
    )
  ) %>%
  group_by(scenario, scenario_name, method, method_label, category) %>%
  summarize(count = n(), .groups = "drop") %>%
  # Calculate percentages
  group_by(scenario, method) %>%
  mutate(
    total = sum(count),
    pct = count / total * 100
  ) %>%
  ungroup()

# Create factor for proper ordering
confusion_data$category <- factor(confusion_data$category,
                                   levels = c("TP", "FP", "FN", "TN"))

p2 <- ggplot(confusion_data,
             aes(x = category, y = method_label, fill = pct)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", count, pct)),
            size = 2.5, color = "black") +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_fill_gradient2(
    low = "white", mid = "lightyellow", high = "darkgreen",
    midpoint = 25, limits = c(0, 100)
  ) +
  labs(
    title = "DE Detection Confusion Matrix",
    subtitle = "Count and percentage for each category",
    x = "Prediction Category",
    y = NULL,
    fill = "% of genes"
  ) +
  theme_benchmark() +
  theme(
    strip.text = element_text(face = "plain"),
    legend.position = "right",
    axis.text.x = element_text(face = "bold")
  )

save_plot(p2, "fig09b_confusion_matrix", width = 14, height = 8)

# ==============================================================================
# 3. Batch Correction vs Bio Conservation Tradeoff
# ==============================================================================
message("Creating Batch vs Bio Conservation tradeoff plot...")

tradeoff_data <- metrics_data %>%
  filter(!is.na(batch_correction), !is.na(bio_conservation)) %>%
  select(scenario, scenario_name, method, method_label,
         batch_correction, bio_conservation, total)

# Calculate mean across scenarios for summary
tradeoff_summary <- tradeoff_data %>%
  group_by(method, method_label) %>%
  summarize(
    batch_correction = mean(batch_correction, na.rm = TRUE),
    bio_conservation = mean(bio_conservation, na.rm = TRUE),
    total = mean(total, na.rm = TRUE),
    .groups = "drop"
  )

# Per-scenario plot
p3a <- ggplot(tradeoff_data,
              aes(x = batch_correction, y = bio_conservation,
                  color = method, shape = method)) +
  geom_point(size = 3) +
  geom_text_repel(aes(label = method_label), size = 2.5, show.legend = FALSE) +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_color_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  scale_shape_manual(values = 1:9, labels = METHOD_LABELS) +
  scale_x_continuous(limits = c(0, 1)) +
  scale_y_continuous(limits = c(0, 1)) +
  labs(
    title = "Batch Correction vs Bio Conservation Tradeoff",
    x = "Batch Correction Score",
    y = "Bio Conservation Score",
    color = "Method",
    shape = "Method"
  ) +
  theme_benchmark() +
  theme(
    legend.position = "none",
    strip.text = element_text(face = "plain"),
    aspect.ratio = 1
  )

save_plot(p3a, "fig09c_batch_bio_tradeoff", width = 9, height = 7)

# Summary plot (average across scenarios)
p3b <- ggplot(tradeoff_summary,
              aes(x = batch_correction, y = bio_conservation,
                  color = method)) +
  geom_point(size = 5) +
  geom_text_repel(aes(label = method_label), size = 4, show.legend = FALSE,
                  box.padding = 0.5, max.overlaps = 20) +
  scale_color_manual(values = METHOD_COLORS) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = "grey50", alpha = 0.5) +
  geom_hline(yintercept = 0.5, linetype = "dashed", color = "grey50", alpha = 0.5) +
  labs(
    title = "Batch Correction vs Bio Conservation (Average)",
    subtitle = "Averaged across all scenarios",
    x = "Batch Correction Score",
    y = "Bio Conservation Score"
  ) +
  theme_benchmark() +
  theme(
    legend.position = "none",
    aspect.ratio = 1
  )

save_plot(p3b, "fig09c2_batch_bio_tradeoff_summary", width = 8, height = 8)

# ==============================================================================
# 4. Method Ranking Summary
# ==============================================================================
message("Creating Method Ranking Summary...")

# Define metrics to rank
rank_metrics <- c(
  "batch_correction", "bio_conservation", "total",
  "de_f1", "de_precision", "de_recall"
)

# Compute ranks for each metric (higher is better, so rank descending)
ranking_data <- metrics_data %>%
  select(scenario, scenario_name, method, method_label, all_of(rank_metrics)) %>%
  pivot_longer(cols = all_of(rank_metrics), names_to = "metric", values_to = "value") %>%
  filter(!is.na(value)) %>%
  group_by(scenario, metric) %>%
  mutate(rank = rank(-value, ties.method = "average")) %>%
  ungroup()

# Average rank per method across all scenarios and metrics
avg_ranks <- ranking_data %>%
  group_by(method, method_label, metric) %>%
  summarize(avg_rank = mean(rank), .groups = "drop") %>%
  mutate(
    metric_label = case_when(
      metric == "batch_correction" ~ "Batch Correction",
      metric == "bio_conservation" ~ "Bio Conservation",
      metric == "total" ~ "Overall Score",
      metric == "de_f1" ~ "DE F1",
      metric == "de_precision" ~ "DE Precision",
      metric == "de_recall" ~ "DE Recall",
      TRUE ~ metric
    )
  )

# Overall average rank
overall_ranks <- avg_ranks %>%
  group_by(method, method_label) %>%
  summarize(overall_avg_rank = mean(avg_rank), .groups = "drop") %>%
  arrange(overall_avg_rank)

# Heatmap of ranks
p4a <- ggplot(avg_ranks,
              aes(x = metric_label, y = reorder(method_label, -avg_rank),
                  fill = avg_rank)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.1f", avg_rank)), size = 3, color = "black") +
  scale_fill_gradient2(
    low = "#2166AC", mid = "white", high = "#B2182B",
    midpoint = (max(avg_ranks$avg_rank) + 1) / 2,
    limits = c(1, max(avg_ranks$avg_rank))
  ) +
  labs(
    title = "Method Ranking by Metric",
    subtitle = "Average rank across scenarios (1 = best)",
    x = NULL,
    y = NULL,
    fill = "Avg Rank"
  ) +
  theme_benchmark() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "right"
  )

save_plot(p4a, "fig09d_ranking_heatmap", width = 10, height = 6)

# Bar plot of overall ranking
p4b <- ggplot(overall_ranks,
              aes(x = reorder(method_label, overall_avg_rank),
                  y = overall_avg_rank,
                  fill = method)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_text(aes(label = sprintf("%.2f", overall_avg_rank)),
            hjust = -0.1, size = 3.5) +
  scale_fill_manual(values = METHOD_COLORS) +
  scale_y_continuous(limits = c(0, max(overall_ranks$overall_avg_rank) * 1.15)) +
  coord_flip() +
  labs(
    title = "Overall Method Ranking",
    subtitle = "Average rank across all metrics and scenarios (lower = better)",
    x = NULL,
    y = "Average Rank"
  ) +
  theme_benchmark() +
  theme(legend.position = "none")

save_plot(p4b, "fig09d2_overall_ranking", width = 8, height = 6)

# Print summary table
message("\nOverall Method Rankings:")
print(overall_ranks)

message("\nDone!")
