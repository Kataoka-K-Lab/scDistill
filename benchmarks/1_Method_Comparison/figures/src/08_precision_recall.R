# ==============================================================================
# 08_precision_recall.R - Precision-Recall curves for DE detection
# Compare methods across scenarios
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

message("Creating Precision-Recall plots...")

# Load DE data with ground truth
de_data <- load_all_de_with_gt()

# Function to compute PR curve for a single method/scenario
compute_pr_curve <- function(data, method_name, n_thresholds = 100) {
  # Normalize confidence to 0-1 range for fair comparison
  if (method_name == "scdistill") {
    # proba_de is already 0-1
    scores <- data$proba_de
  } else if (method_name %in% c("scvi", "scanvi")) {
    # bayes_factor: use absolute value, transform to 0-1 using sigmoid-like
    # |BF| > 3 is strong evidence, so map 0->0, 3->0.5, 10->~0.9
    bf <- abs(data$bayes_factor)
    scores <- bf / (bf + 3)  # Maps: 0->0, 3->0.5, 6->0.67, inf->1
  } else if (method_name == "scdisinfact") {
    # gene_score: normalize to max
    gs <- data$gene_score
    scores <- gs / max(gs, na.rm = TRUE)
  } else {
    return(NULL)
  }

  # Ground truth
  gt <- data$gt_is_de

  # Handle NAs
  valid <- !is.na(scores) & !is.na(gt)
  scores <- scores[valid]
  gt <- gt[valid]

  if (length(scores) == 0) return(NULL)

  # Compute PR at various thresholds
  thresholds <- seq(0, 1, length.out = n_thresholds)

  pr_data <- map_dfr(thresholds, function(thresh) {
    pred <- scores >= thresh
    tp <- sum(pred & gt)
    fp <- sum(pred & !gt)
    fn <- sum(!pred & gt)

    precision <- ifelse(tp + fp > 0, tp / (tp + fp), 1)
    recall <- ifelse(tp + fn > 0, tp / (tp + fn), 0)

    tibble(
      threshold = thresh,
      precision = precision,
      recall = recall,
      tp = tp,
      fp = fp,
      fn = fn
    )
  })

  pr_data
}

# Compute PR curves for all method/scenario combinations
pr_curves <- de_data %>%
  group_by(scenario, scenario_name, method, method_label) %>%
  group_split() %>%
  map_dfr(function(grp) {
    pr <- compute_pr_curve(grp, grp$method[1])
    if (is.null(pr)) return(NULL)
    pr %>%
      mutate(
        scenario = grp$scenario[1],
        scenario_name = grp$scenario_name[1],
        method = grp$method[1],
        method_label = grp$method_label[1]
      )
  })

message("  PR curve points: ", nrow(pr_curves))

# Compute AUC-PR for each method/scenario
auc_pr <- pr_curves %>%
  group_by(scenario, scenario_name, method, method_label) %>%
  arrange(recall) %>%
  summarize(
    auc_pr = sum(diff(recall) * (precision[-1] + precision[-n()]) / 2, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(auc_pr = abs(auc_pr))  # Ensure positive

# ============================================================================
# Plot 1: PR curves faceted by scenario
# ============================================================================
# Find the single closest point to threshold = 0.5 for each method/scenario
threshold_05_points <- pr_curves %>%
  group_by(scenario, method) %>%
  slice_min(abs(threshold - 0.5), n = 1) %>%
  ungroup()

p1 <- ggplot(pr_curves, aes(x = recall, y = precision, color = method)) +
  geom_line(linewidth = 1) +
  geom_point(data = threshold_05_points,
             size = 2.5, shape = 21, fill = "white", stroke = 1.2) +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_color_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.5)) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.5)) +
  labs(
    title = "Precision-Recall Curves for DE Detection",
    subtitle = "Circle marks threshold = 0.5",
    x = "Recall",
    y = "Precision",
    color = "Method"
  ) +
  theme_benchmark(base_size = 12) +
  theme(
    legend.position = "bottom",
    aspect.ratio = 1,
    strip.text = element_text(size = 11, face = "plain"),
    axis.title = element_text(size = 11),
    legend.text = element_text(size = 10)
  ) +
  guides(color = guide_legend(nrow = 1))

save_plot(p1, "fig08_precision_recall", width = 9, height = 8)

# ============================================================================
# Plot 2: AUC-PR bar plot
# ============================================================================
p2 <- ggplot(auc_pr, aes(x = reorder(method_label, auc_pr), y = auc_pr, fill = method)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", auc_pr)), hjust = -0.1, size = 3) +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_fill_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  scale_y_continuous(limits = c(0, 1.1), breaks = seq(0, 1, 0.25)) +
  coord_flip() +
  labs(
    title = "Area Under Precision-Recall Curve (AUC-PR)",
    x = NULL,
    y = "AUC-PR",
    fill = "Method"
  ) +
  theme_benchmark() +
  theme(
    legend.position = "none",
    strip.text = element_text(size = 9)
  )

save_plot(p2, "fig08b_auc_pr_barplot", width = 12, height = 8)

# ============================================================================
# Plot 3: F1 score vs threshold
# ============================================================================
pr_curves_f1 <- pr_curves %>%
  mutate(f1 = 2 * precision * recall / (precision + recall + 1e-10))

p3 <- ggplot(pr_curves_f1, aes(x = threshold, y = f1, color = method)) +
  geom_line(linewidth = 1) +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_color_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  labs(
    title = "F1 Score vs Classification Threshold",
    x = "Threshold",
    y = "F1 Score",
    color = "Method"
  ) +
  theme_benchmark() +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 1))

save_plot(p3, "fig08c_f1_vs_threshold", width = 12, height = 8)

# ============================================================================
# Plot 4: Summary - Best F1 per method/scenario
# ============================================================================
best_f1 <- pr_curves_f1 %>%
  group_by(scenario, scenario_name, method, method_label) %>%
  summarize(
    best_f1 = max(f1, na.rm = TRUE),
    best_threshold = threshold[which.max(f1)],
    precision_at_best = precision[which.max(f1)],
    recall_at_best = recall[which.max(f1)],
    .groups = "drop"
  )

p4 <- ggplot(best_f1, aes(x = recall_at_best, y = precision_at_best,
                           color = method, shape = method)) +
  geom_point(size = 4) +
  geom_text_repel(aes(label = sprintf("F1=%.2f", best_f1)),
                  size = 3, show.legend = FALSE) +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_color_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  scale_shape_manual(values = c(16, 17, 15, 18), labels = METHOD_LABELS) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  labs(
    title = "Best F1 Score Operating Points",
    subtitle = "Each point shows precision/recall at optimal threshold",
    x = "Recall",
    y = "Precision",
    color = "Method",
    shape = "Method"
  ) +
  theme_benchmark() +
  theme(
    legend.position = "bottom",
    aspect.ratio = 1
  ) +
  guides(color = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

save_plot(p4, "fig08d_best_f1_points", width = 12, height = 10)

# Print summary
message("\nBest F1 scores:")
best_f1 %>%
  select(scenario_name, method_label, best_f1, best_threshold) %>%
  arrange(scenario_name, desc(best_f1)) %>%
  print(n = 30)

message("\nDone!")
