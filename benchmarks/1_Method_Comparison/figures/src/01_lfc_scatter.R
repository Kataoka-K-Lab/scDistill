# ==============================================================================
# 01_lfc_scatter.R - LFC correlation scatter plots
# X: Ground Truth LFC, Y: Predicted LFC, faceted by scenario, show R value
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

message("Creating LFC scatter plots...")

# Load DE data with ground truth
de_data <- load_all_de_with_gt()

# Filter to genes with predictions
de_data_filtered <- de_data %>%
  filter(!is.na(lfc_mean), !is.na(gt_lfc))

# Calculate R values per method/scenario
r_values <- de_data_filtered %>%
  group_by(scenario, scenario_name, method, method_label) %>%
  summarize(
    r = cor(gt_lfc, lfc_mean, use = "complete.obs"),
    n = n(),
    .groups = "drop"
  ) %>%
  mutate(label = sprintf("R = %.3f", r))

# Create scatter plot
p <- ggplot(de_data_filtered, aes(x = gt_lfc, y = lfc_mean, color = method)) +
  geom_point(alpha = 0.3, size = 0.5) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey50") +
  geom_smooth(method = "lm", se = FALSE, linewidth = 0.8) +
  geom_text(
    data = r_values,
    aes(label = label, color = method),
    x = -Inf, y = Inf,
    hjust = -0.1, vjust = 1.5,
    size = 3, fontface = "bold",
    show.legend = FALSE
  ) +
  facet_grid(method_label ~ scenario_name) +
  scale_color_manual(values = METHOD_COLORS, labels = METHOD_LABELS) +
  labs(
    title = "LFC Correlation: Ground Truth vs Predicted",
    x = "Ground Truth log2FC",
    y = "Predicted log2FC",
    color = "Method"
  ) +
  theme_benchmark() +
  theme(
    legend.position = "none",
    strip.text.y = element_text(angle = 0)
  ) +
  coord_fixed()

save_plot(p, "fig01_lfc_scatter", width = 14, height = 10)

# ==============================================================================
# scDistill-only LFC scatter plot
# ==============================================================================
message("Creating scDistill-only LFC scatter plot...")

de_scdistill <- de_data_filtered %>%
  filter(method == "scdistill") %>%
  mutate(gene_type = ifelse(gt_is_de, "DE", "Non-DE"))

r_values_scdistill <- r_values %>%
  filter(method == "scdistill")

# Colors for DE vs Non-DE
de_colors <- c("DE" = "#E64B35", "Non-DE" = "grey70")

p_scdistill <- ggplot(de_scdistill, aes(x = gt_lfc, y = lfc_mean, color = gene_type)) +
  geom_point(alpha = 0.5, size = 1) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey30", linewidth = 0.8) +
  geom_text(
    data = r_values_scdistill,
    aes(label = label),
    x = -Inf, y = Inf,
    hjust = -0.1, vjust = 1.5,
    size = 4, fontface = "bold",
    color = "black",
    inherit.aes = FALSE
  ) +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_color_manual(values = de_colors) +
  labs(
    title = "scDistill: LFC Correlation (Ground Truth vs Predicted)",
    x = "Ground Truth log2FC",
    y = "Predicted log2FC",
    color = "Gene Type"
  ) +
  theme_benchmark() +
  theme(
    strip.text = element_text(size = 10, face = "plain"),
    aspect.ratio = 1,
    legend.position = "bottom"
  )

save_plot(p_scdistill, "fig01b_lfc_scatter_scdistill", width = 10, height = 8)

message("Done!")
