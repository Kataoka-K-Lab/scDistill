# ==============================================================================
# 02_residual_plot.R - Residual curves (Predicted - GT) vs GT
# Y: Residual, X: GT LFC, faceted by scenario, smooth lines by method
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

message("Creating residual plots...")

# Load DE data with ground truth
de_data <- load_all_de_with_gt()

# Calculate residuals - ONLY for DE genes (gt_lfc != 0)
# Non-DE genes (80% of data) cause loess fitting to fail due to identical x-values
de_data_filtered <- de_data %>%
  filter(!is.na(lfc_mean), !is.na(gt_lfc)) %>%
  filter(gt_is_de == TRUE) %>%  # Only DE genes
  mutate(residual = lfc_mean - gt_lfc)

message("  DE genes for residual analysis: ", nrow(de_data_filtered))

# Create residual plot with smooth lines
p <- ggplot(de_data_filtered, aes(x = gt_lfc, y = residual, color = method)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
  geom_point(alpha = 0.1, size = 0.5) +  # Show individual points
  geom_smooth(method = "loess", se = TRUE, alpha = 0.2, linewidth = 1, span = 0.5) +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_color_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  labs(
    title = "LFC Prediction Residuals for DE Genes",
    x = "Ground Truth log2FC",
    y = "Residual (Predicted - Ground Truth)",
    color = "Method"
  ) +
  theme_benchmark() +
  theme(
    legend.position = "bottom",
    legend.box = "horizontal"
  ) +
  guides(color = guide_legend(nrow = 1))

save_plot(p, "fig02_residual_curves", width = 12, height = 8)

# Also create a version showing RMSE per bin
de_data_binned <- de_data_filtered %>%
  mutate(gt_bin = cut(gt_lfc, breaks = seq(-4, 4, by = 0.5))) %>%
  group_by(scenario_name, method, method_label, gt_bin) %>%
  summarize(
    rmse = sqrt(mean(residual^2)),
    mae = mean(abs(residual)),
    n = n(),
    gt_mid = mean(gt_lfc),
    .groups = "drop"
  ) %>%
  filter(n >= 5)  # Filter bins with too few points

p2 <- ggplot(de_data_binned, aes(x = gt_mid, y = rmse, color = method)) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_color_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  labs(
    title = "RMSE by Ground Truth LFC Bin",
    x = "Ground Truth log2FC (bin midpoint)",
    y = "RMSE",
    color = "Method"
  ) +
  theme_benchmark() +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 1))

save_plot(p2, "fig02b_rmse_by_lfc", width = 12, height = 8)

message("Done!")
