# ==============================================================================
# 07_grid_scenarios.R - Grid scenario visualizations (batch × bio effect)
# ==============================================================================

source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))

message("Creating grid scenario visualizations...")

# Load grid metrics
grid_metrics <- load_grid_metrics()
message(sprintf("Loaded %d records for grid scenarios", nrow(grid_metrics)))

# ==============================================================================
# Figure 1: 3x3 Heatmap per Teacher (Batch Effect × Bio Effect)
# ==============================================================================

create_teacher_grid_heatmap <- function(data, metric_col, metric_label, 
                                         low_color = "white", high_color = "#E64B35") {
  p <- ggplot(data, aes(x = bio_effect, y = batch_effect, fill = .data[[metric_col]])) +
    geom_tile(color = "white", linewidth = 1) +
    geom_text(aes(label = sprintf("%.2f", .data[[metric_col]])), 
              size = 3, color = "black") +
    facet_wrap(~ teacher_label, ncol = 3) +
    scale_fill_gradient(low = low_color, high = high_color, 
                        limits = c(0, 1), name = metric_label) +
    scale_x_discrete(labels = c("weak" = "Weak", "medium" = "Medium", "strong" = "Strong")) +
    scale_y_discrete(labels = c("weak" = "Weak", "medium" = "Medium", "strong" = "Strong")) +
    labs(
      title = sprintf("%s: Batch Effect × Biological Effect Grid", metric_label),
      x = "Biological Signal Strength",
      y = "Batch Effect Strength"
    ) +
    theme_benchmark() +
    theme(
      axis.text.x = element_text(angle = 0),
      panel.grid = element_blank(),
      legend.position = "right"
    ) +
    coord_fixed()
  
  return(p)
}

# Batch Correction heatmap
p1 <- create_teacher_grid_heatmap(grid_metrics, "batch_correction", "Batch Correction",
                                   low_color = "#FFF5F0", high_color = "#E64B35")
save_plot(p1, "fig07a_grid_batch_correction", width = 12, height = 10)

# Bio Conservation heatmap
p2 <- create_teacher_grid_heatmap(grid_metrics, "bio_conservation", "Bio Conservation",
                                   low_color = "#F7FBFF", high_color = "#4DBBD5")
save_plot(p2, "fig07b_grid_bio_conservation", width = 12, height = 10)

# DE F1 heatmap
p3 <- create_teacher_grid_heatmap(grid_metrics, "de_f1", "DE F1 Score",
                                   low_color = "#F7FCF5", high_color = "#00A087")
save_plot(p3, "fig07c_grid_de_f1", width = 12, height = 10)

# Total Score heatmap
p4 <- create_teacher_grid_heatmap(grid_metrics, "total", "Total Score",
                                   low_color = "#FCFBFD", high_color = "#3C5488")
save_plot(p4, "fig07d_grid_total_score", width = 12, height = 10)

# ==============================================================================
# Figure 2: Teacher Comparison within Grid Cells
# ==============================================================================

# Average metrics across grid positions for each teacher
teacher_summary <- grid_metrics %>%
  group_by(teacher, teacher_label) %>%
  summarize(
    batch_correction = mean(batch_correction, na.rm = TRUE),
    bio_conservation = mean(bio_conservation, na.rm = TRUE),
    de_f1 = mean(de_f1, na.rm = TRUE),
    total = mean(total, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  pivot_longer(
    cols = c(batch_correction, bio_conservation, de_f1, total),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = case_when(
      metric == "batch_correction" ~ "Batch Correction",
      metric == "bio_conservation" ~ "Bio Conservation",
      metric == "de_f1" ~ "DE F1",
      metric == "total" ~ "Total Score"
    ),
    metric_label = factor(metric_label, levels = c("Batch Correction", "Bio Conservation", 
                                                    "DE F1", "Total Score"))
  )

p5 <- ggplot(teacher_summary, aes(x = reorder(teacher_label, -value), y = value, fill = teacher)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_text(aes(label = sprintf("%.2f", value)), vjust = -0.3, size = 3) +
  facet_wrap(~ metric_label, scales = "free_y", ncol = 2) +
  scale_fill_manual(values = TEACHER_COLORS, guide = "none") +
  labs(
    title = "Average Performance Across Grid Scenarios",
    subtitle = "Scenarios 8-16: All combinations of batch and biological effect strength",
    x = NULL,
    y = "Score"
  ) +
  theme_benchmark() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  ylim(0, 1.1)

save_plot(p5, "fig07e_grid_teacher_summary", width = 10, height = 8)

# ==============================================================================
# Figure 3: Performance by Batch Effect Strength (Line Plot)
# ==============================================================================

# Filter to medium bio effect (consistent with 1_Method_Comparison)
batch_effect_summary <- grid_metrics %>%
  filter(bio_effect == "medium") %>%
  pivot_longer(
    cols = c(batch_correction, bio_conservation, de_f1),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = case_when(
      metric == "batch_correction" ~ "Batch Correction",
      metric == "bio_conservation" ~ "Bio Conservation",
      metric == "de_f1" ~ "DE F1"
    ),
    metric_label = factor(metric_label, levels = c("Batch Correction", "Bio Conservation", "DE F1"))
  )

p6 <- ggplot(batch_effect_summary,
             aes(x = batch_effect, y = value, color = teacher, group = teacher)) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 3) +
  facet_wrap(~ metric_label, ncol = 3) +
  scale_color_manual(values = TEACHER_COLORS, labels = TEACHER_LABELS) +
  scale_x_discrete(labels = c("weak" = "Weak", "medium" = "Medium", "strong" = "Strong")) +
  labs(
    title = "Performance vs Batch Effect Strength",
    subtitle = "Biological signal fixed at Medium",
    x = "Batch Effect Strength",
    y = "Score",
    color = "Teacher"
  ) +
  theme_benchmark(base_size = 14) +
  theme(
    legend.position = "bottom",
    plot.title = element_text(size = 16, face = "bold"),
    plot.subtitle = element_text(size = 13),
    axis.title = element_text(size = 14),
    axis.text = element_text(size = 12),
    strip.text = element_text(size = 13, face = "bold"),
    legend.text = element_text(size = 12),
    legend.title = element_text(size = 13)
  ) +
  guides(color = guide_legend(nrow = 1))

MAIN_DIR <- file.path(FIGURES_DIR, "main")
dir.create(MAIN_DIR, showWarnings = FALSE, recursive = TRUE)
ggsave(file.path(MAIN_DIR, "fig07f_grid_by_batch_effect.pdf"),
       p6, width = 9, height = 4.5)
ggsave(file.path(MAIN_DIR, "fig07f_grid_by_batch_effect.png"),
       p6, width = 9, height = 4.5, dpi = 600)
message("Saved: main/fig07f_grid_by_batch_effect.pdf/png")

# ==============================================================================
# Figure 4: Performance by Biological Signal Strength (Line Plot)
# ==============================================================================

# Filter to medium batch effect (consistent with 1_Method_Comparison)
bio_effect_summary <- grid_metrics %>%
  filter(batch_effect == "medium") %>%
  pivot_longer(
    cols = c(batch_correction, bio_conservation, de_f1),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = case_when(
      metric == "batch_correction" ~ "Batch Correction",
      metric == "bio_conservation" ~ "Bio Conservation",
      metric == "de_f1" ~ "DE F1"
    ),
    metric_label = factor(metric_label, levels = c("Batch Correction", "Bio Conservation", "DE F1"))
  )

p7 <- ggplot(bio_effect_summary,
             aes(x = bio_effect, y = value, color = teacher, group = teacher)) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 3) +
  facet_wrap(~ metric_label, ncol = 3) +
  scale_color_manual(values = TEACHER_COLORS, labels = TEACHER_LABELS) +
  scale_x_discrete(labels = c("weak" = "Weak", "medium" = "Medium", "strong" = "Strong")) +
  labs(
    title = "Performance vs Biological Signal Strength",
    subtitle = "Batch effect fixed at Medium",
    x = "Biological Signal Strength",
    y = "Score",
    color = "Teacher"
  ) +
  theme_benchmark(base_size = 14) +
  theme(
    legend.position = "bottom",
    plot.title = element_text(size = 16, face = "bold"),
    plot.subtitle = element_text(size = 13),
    axis.title = element_text(size = 14),
    axis.text = element_text(size = 12),
    strip.text = element_text(size = 13, face = "bold"),
    legend.text = element_text(size = 12),
    legend.title = element_text(size = 13)
  ) +
  guides(color = guide_legend(nrow = 1))

ggsave(file.path(MAIN_DIR, "fig07g_grid_by_bio_effect.pdf"),
       p7, width = 9, height = 4.5)
ggsave(file.path(MAIN_DIR, "fig07g_grid_by_bio_effect.png"),
       p7, width = 9, height = 4.5, dpi = 600)
message("Saved: main/fig07g_grid_by_bio_effect.pdf/png")

# ==============================================================================
# Figure 5: Failure Pattern Detection (Batch Correction < 0.5)
# ==============================================================================

failure_data <- grid_metrics %>%
  mutate(
    batch_failed = batch_correction < 0.5,
    bio_failed = bio_conservation < 0.7,
    de_failed = de_f1 < 0.5
  ) %>%
  select(teacher_label, batch_effect, bio_effect, label,
         batch_correction, bio_conservation, de_f1,
         batch_failed, bio_failed, de_failed)

# Create a heatmap showing failure patterns
p8 <- ggplot(failure_data, aes(x = bio_effect, y = batch_effect)) +

  geom_tile(aes(fill = batch_correction), color = "white", linewidth = 0.5) +
  geom_point(data = filter(failure_data, batch_failed), 
             aes(x = bio_effect, y = batch_effect),
             shape = 4, size = 4, color = "red", stroke = 2) +
  facet_wrap(~ teacher_label, ncol = 3) +
  scale_fill_gradient2(low = "#D73027", mid = "#FFFFBF", high = "#1A9850",
                       midpoint = 0.5, limits = c(0, 1),
                       name = "Batch\nCorrection") +
  scale_x_discrete(labels = c("weak" = "W", "medium" = "M", "strong" = "S")) +
  scale_y_discrete(labels = c("weak" = "W", "medium" = "M", "strong" = "S")) +
  labs(
    title = "Batch Correction Performance with Failure Markers",
    subtitle = "X marks indicate batch_correction < 0.5 (failure)",
    x = "Biological Effect",
    y = "Batch Effect"
  ) +
  theme_benchmark() +
  theme(panel.grid = element_blank()) +
  coord_fixed()

save_plot(p8, "fig07h_grid_failure_pattern", width = 12, height = 10)

# ==============================================================================
# Figure 6: Combined Summary - Radar-style comparison
# ==============================================================================

# Create a combined visualization showing all metrics in a bar format
combined_summary <- grid_metrics %>%
  group_by(teacher_label) %>%
  summarize(
    `Batch Correction` = mean(batch_correction, na.rm = TRUE),
    `Bio Conservation` = mean(bio_conservation, na.rm = TRUE),
    `DE F1` = mean(de_f1, na.rm = TRUE),
    `Robustness` = 1 - sd(batch_correction, na.rm = TRUE),  # Lower SD = more robust
    .groups = "drop"
  ) %>%
  pivot_longer(cols = -teacher_label, names_to = "Metric", values_to = "Score") %>%
  mutate(
    Metric = factor(Metric, levels = c("Batch Correction", "Bio Conservation", 
                                        "DE F1", "Robustness"))
  )

p9 <- ggplot(combined_summary, aes(x = Metric, y = Score, fill = teacher_label)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.8), width = 0.7) +
  geom_hline(yintercept = 0.8, linetype = "dashed", color = "gray50", alpha = 0.7) +
  scale_fill_manual(values = setNames(teacher_colors, TEACHER_LABELS)) +
  labs(
    title = "Teacher Performance Summary (Grid Scenarios 8-16)",
    subtitle = "Robustness = 1 - SD(batch_correction); dashed line = 0.8 threshold",
    x = NULL,
    y = "Score",
    fill = "Teacher"
  ) +
  theme_benchmark() +
  theme(
    axis.text.x = element_text(angle = 0, hjust = 0.5),
    legend.position = "bottom"
  ) +
  guides(fill = guide_legend(nrow = 1)) +
  ylim(0, 1.1)

save_plot(p9, "fig07i_grid_combined_summary", width = 12, height = 6)

message("Done!")
