# Figure 3: Effect Size Scatter Plots
# Ground Truth vs Predicted LFC with DE/Non-DE separation

source("00_setup.R")

# ============================================================
# Load Data
# ============================================================

scenarios <- get_available_scenarios()

# Load all LFC data
all_lfc <- map_dfr(scenarios, function(s) {
  load_lfc(s) %>% mutate(scenario = s)
})

# ============================================================
# Helper function for correlation annotation
# ============================================================

calc_correlations <- function(data) {
  data %>%
    group_by(scenario) %>%
    summarise(
      r_all = cor(gt_lfc, pred_lfc, use = "complete.obs"),
      r_de = cor(gt_lfc[gt_is_de], pred_lfc[gt_is_de], use = "complete.obs"),
      n_total = n(),
      n_de = sum(gt_is_de),
      .groups = "drop"
    )
}

correlations <- calc_correlations(all_lfc)

# ============================================================
# Figure 3A: Faceted Scatter Plot (all scenarios)
# ============================================================

# Add correlation labels
correlation_labels <- correlations %>%
  mutate(
    label = sprintf("r = %.3f (all)\nr = %.3f (DE)", r_all, r_de)
  )

fig3a <- all_lfc %>%
  mutate(
    de_status = ifelse(gt_is_de, "DE", "Non-DE"),
    scenario = factor(scenario, levels = paste0("scenario", 1:6))
  ) %>%
  ggplot(aes(x = gt_lfc, y = pred_lfc)) +
  # Non-DE genes first (background)
  geom_point(
    data = . %>% filter(!gt_is_de),
    aes(color = de_status),
    alpha = 0.2, size = 0.5
  ) +
  # DE genes on top
  geom_point(
    data = . %>% filter(gt_is_de),
    aes(color = de_status),
    alpha = 0.6, size = 0.8
  ) +
  # Perfect correlation line
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray40") +
  # Zero lines
  geom_hline(yintercept = 0, color = "gray70", size = 0.3) +
  geom_vline(xintercept = 0, color = "gray70", size = 0.3) +
  # Correlation annotation
  geom_text(
    data = correlation_labels %>% mutate(scenario = factor(scenario, levels = paste0("scenario", 1:6))),
    aes(x = -Inf, y = Inf, label = label),
    hjust = -0.1, vjust = 1.2, size = 3,
    inherit.aes = FALSE
  ) +
  facet_wrap(~scenario, nrow = 2, scales = "fixed") +
  scale_color_manual(values = de_colors) +
  coord_fixed(xlim = c(-3, 3), ylim = c(-3, 3)) +
  labs(
    title = "Effect Size Estimation: Ground Truth vs Predicted LFC",
    subtitle = "Red = true DE genes, Gray = non-DE genes",
    x = "Ground Truth log2(Fold Change)",
    y = "Predicted log2(Fold Change)",
    color = "Gene Type"
  ) +
  theme_benchmark() +
  theme(
    legend.position = "bottom",
    strip.text = element_text(size = 11)
  )

# ============================================================
# Figure 3B: Correlation Comparison Bar
# ============================================================

cor_long <- correlations %>%
  select(scenario, r_all, r_de) %>%
  pivot_longer(cols = c(r_all, r_de), names_to = "type", values_to = "correlation") %>%
  mutate(
    type = case_when(
      type == "r_all" ~ "All Genes",
      type == "r_de" ~ "DE Genes Only"
    ),
    scenario = factor(scenario, levels = paste0("scenario", 1:6))
  )

fig3b <- ggplot(cor_long, aes(x = scenario, y = correlation, fill = type)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.7), width = 0.6) +
  geom_text(
    aes(label = sprintf("%.2f", correlation)),
    position = position_dodge(width = 0.7),
    vjust = -0.3, size = 3
  ) +
  scale_fill_manual(values = c("All Genes" = "#3498db", "DE Genes Only" = "#e74c3c")) +
  scale_y_continuous(limits = c(0, 1.1), expand = c(0, 0)) +
  geom_hline(yintercept = 0.8, linetype = "dashed", color = "gray50", alpha = 0.5) +
  labs(
    title = "Effect Size Correlation by Scenario",
    subtitle = "Dashed line: r = 0.8 threshold",
    x = "Scenario",
    y = "Pearson Correlation (r)",
    fill = "Gene Set"
  ) +
  theme_benchmark()

# ============================================================
# Figure 3C: Residual Analysis
# ============================================================

# Calculate residuals
residual_data <- all_lfc %>%
  mutate(
    residual = pred_lfc - gt_lfc,
    abs_residual = abs(residual),
    de_status = ifelse(gt_is_de, "DE", "Non-DE"),
    scenario = factor(scenario, levels = paste0("scenario", 1:6))
  )

fig3c <- ggplot(residual_data, aes(x = gt_lfc, y = residual, color = de_status)) +
  geom_point(alpha = 0.3, size = 0.5) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "black") +
  geom_smooth(method = "loess", se = FALSE, size = 0.8) +
  facet_wrap(~scenario, nrow = 2) +
  scale_color_manual(values = de_colors) +
  coord_cartesian(ylim = c(-2, 2)) +
  labs(
    title = "Prediction Residuals",
    subtitle = "Residual = Predicted - Ground Truth",
    x = "Ground Truth LFC",
    y = "Residual (Pred - GT)",
    color = "Gene Type"
  ) +
  theme_benchmark()

# ============================================================
# Combine
# ============================================================

fig3_combined <- fig3a / (fig3b | fig3c) +
  plot_layout(heights = c(2, 1)) +
  plot_annotation(
    title = "Figure 3: Effect Size Estimation Accuracy",
    theme = theme(plot.title = element_text(size = 16, face = "bold"))
  )

# Save
save_figure(fig3_combined, "fig3_effect_scatter", width = 14, height = 14)

# Also save correlation summary
write_csv(correlations, file.path(output_dir, "effect_size_correlations.csv"))

message("Figure 3 complete!")
