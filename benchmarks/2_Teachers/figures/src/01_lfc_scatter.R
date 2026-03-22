# ==============================================================================
# 01_lfc_scatter.R - LFC correlation scatter plots for Teacher Ablation
# ==============================================================================

source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))

message("Creating LFC scatter plots...")

# Load DE data with ground truth
de_data <- load_all_de_with_gt()

# Filter to DE genes only (gt_is_de == TRUE)
# Non-DE genes have gt_lfc = 0, which is not informative for LFC correlation
de_data_filtered <- de_data %>%
  filter(!is.na(lfc_mean), !is.na(gt_lfc), gt_is_de == TRUE)

message(sprintf("Using %d DE genes for LFC correlation", nrow(de_data_filtered)))

# Calculate correlation per teacher and scenario
correlations <- de_data_filtered %>%
  group_by(teacher, teacher_label, scenario, scenario_name) %>%
  summarise(
    r = cor(gt_lfc, lfc_mean, use = "complete.obs"),
    rmse = sqrt(mean((lfc_mean - gt_lfc)^2)),
    n_genes = n(),
    .groups = "drop"
  )

# Determine common axis limits (symmetric around 0)
axis_max <- max(abs(c(de_data_filtered$gt_lfc, de_data_filtered$lfc_mean)), na.rm = TRUE)
axis_lim <- c(-axis_max, axis_max)

# Main scatter plot: Teachers x Scenarios grid
p <- ggplot(de_data_filtered, aes(x = gt_lfc, y = lfc_mean, color = teacher)) +
  geom_point(alpha = 0.3, size = 0.5) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
  geom_smooth(method = "lm", se = FALSE, linewidth = 0.8) +
  geom_text(
    data = correlations,
    aes(x = -Inf, y = Inf, label = sprintf("r=%.3f", r)),
    hjust = -0.1, vjust = 1.5, size = 3, color = "black"
  ) +
  facet_grid(scenario_name ~ teacher_label) +
  scale_color_manual(values = TEACHER_COLORS, guide = "none") +
  scale_x_continuous(limits = axis_lim) +
  scale_y_continuous(limits = axis_lim) +
  labs(
    title = "scDistill LFC Accuracy by Teacher Method",
    subtitle = "Predicted vs Ground Truth LFC (DE genes only)",
    x = "Ground Truth log2 Fold Change",
    y = "Predicted log2 Fold Change"
  ) +
  theme_benchmark() +
  theme(
    strip.text.y = element_text(angle = 0, hjust = 0),
    axis.text = element_text(size = 8)
  ) +
  coord_fixed(ratio = 1)

save_plot(p, "fig01_lfc_scatter", width = 16, height = 14)

# Summary correlation heatmap
p_corr <- ggplot(correlations, aes(x = teacher_label, y = factor(scenario), fill = r)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(
    label = ifelse(is.na(r), "N/A", sprintf("%.3f", r)),
    color = ifelse(is.na(r) | r > 0.5, "black", "white")
  ), size = 3.5) +
  scale_color_identity() +
  scale_fill_viridis_c(
    option = "inferno",
    na.value = "grey80",
    limits = c(0, 1),
    name = "Correlation"
  ) +
  scale_y_discrete(labels = SCENARIO_NAMES_SHORT) +
  labs(
    title = "LFC Correlation Summary",
    subtitle = "Pearson correlation between predicted and true LFC",
    x = "Teacher Method",
    y = "Scenario"
  ) +
  theme_benchmark() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "right"
  )

save_plot(p_corr, "fig01b_lfc_correlation_heatmap", width = 8, height = 6)

message("Done!")
