#!/usr/bin/env Rscript
# Multi-teacher benchmark visualization
# Publication-quality figures with n=3 repetitions support
#
# Figures:
# 1. Main heatmap: X=Metrics, Y=Scenarios (with descriptions), boxplot with n=3 points
# 2. All metrics heatmap
# 3. Performance ranking plot
# 4. Detailed comparison line plot with error bands

library(tidyverse)
library(ggplot2)
library(patchwork)
library(viridis)
library(RColorBrewer)
library(scales)

# Set theme
theme_publication <- function(base_size = 12) {
  theme_bw(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      panel.border = element_rect(color = "black", linewidth = 0.5),
      strip.background = element_rect(fill = "grey95", color = "black"),
      strip.text = element_text(face = "bold"),
      legend.position = "right",
      legend.background = element_rect(fill = "white", color = NA),
      plot.title = element_text(face = "bold", hjust = 0.5),
      axis.text = element_text(color = "black"),
      axis.title = element_text(face = "bold")
    )
}

theme_set(theme_publication())

# Paths
results_dir <- "/mnt/work3/yuyasato/libs/scDistill/benchmarks/5_multi_teachers/results"
figures_dir <- file.path(results_dir, "figures_r")
dir.create(figures_dir, showWarnings = FALSE, recursive = TRUE)

# Color palettes
teacher_colors <- c(
  "ComBat" = "#E41A1C",
  "Harmony" = "#377EB8",
  "Scanorama" = "#4DAF4A",
  "Symphony" = "#984EA3",
  "fastMNN" = "#FF7F00",
  "LIGER" = "#A65628"
)

# Scenario descriptions (same as 4_bench_others)
scenario_info <- tibble(
  scenario_id = 1:6,
  name = c(
    "Balanced design",
    "Multiple covariates",
    "Imbalanced batches",
    "Weak confounding",
    "Strong confounding",
    "Zero-inflated (ZINB)"
  ),
  label = paste0("S", 1:6, ": ", c(
    "Balanced design",
    "Multiple covariates",
    "Imbalanced batches",
    "Weak confounding",
    "Strong confounding",
    "Zero-inflated (ZINB)"
  ))
)

# Load all results (with n=3 runs)
load_results <- function() {
  all_data <- list()

  for (i in 1:6) {
    scenario_dir <- file.path(results_dir, paste0("scenario", i))
    metrics_file <- file.path(scenario_dir, "metrics.csv")

    if (file.exists(metrics_file)) {
      df <- read_csv(metrics_file, show_col_types = FALSE)
      df$scenario_id <- i
      all_data[[i]] <- df
    }
  }

  bind_rows(all_data)
}

# Load data
cat("Loading results...\n")
df <- load_results()

if (nrow(df) == 0) {
  stop("No results found!")
}

# Add scenario info
df <- df %>%
  left_join(scenario_info, by = "scenario_id")

cat(sprintf("Loaded %d rows from %d scenarios\n", nrow(df), n_distinct(df$scenario_id)))
cat(sprintf("Teachers: %s\n", paste(unique(df$teacher), collapse = ", ")))
cat(sprintf("Runs per teacher: %d\n", max(df$run_id, na.rm = TRUE) + 1))

# =============================================================================
# Figure 1: Main comparison (X=Metrics, Y=Scenarios, Boxplot with n=3)
# =============================================================================
cat("\nCreating Figure 1: Main comparison boxplot...\n")

# Prepare data for main metrics
main_metrics <- c("batch_correction", "bio_conservation", "condition_asw", "de_f1", "total_time")
main_metric_labels <- c(
  "batch_correction" = "Batch Correction",
  "bio_conservation" = "Bio Conservation",
  "condition_asw" = "Condition Preservation",
  "de_f1" = "DE Detection (F1)",
  "total_time" = "Performance"
)

student_df <- df %>%
  filter(role == "student") %>%
  select(teacher, scenario_id, label, run_id, all_of(intersect(main_metrics, names(df))))

# Reshape for plotting
plot_data_main <- student_df %>%
  pivot_longer(
    cols = intersect(main_metrics, names(student_df)),
    names_to = "metric",
    values_to = "value"
  ) %>%
  filter(!is.na(value)) %>%
  mutate(
    metric_label = main_metric_labels[metric],
    metric_label = factor(metric_label, levels = main_metric_labels),
    scenario_label = factor(label, levels = scenario_info$label)
  )

# For execution time, invert so higher = better (faster)
if ("total_time" %in% plot_data_main$metric) {
  max_time <- max(plot_data_main$value[plot_data_main$metric == "total_time"], na.rm = TRUE)
  plot_data_main <- plot_data_main %>%
    mutate(value = if_else(metric == "total_time", 1 - value / max_time, value))
}

# Create faceted boxplot
p1 <- plot_data_main %>%
  ggplot(aes(x = teacher, y = value, fill = teacher)) +
  geom_boxplot(outlier.shape = NA, alpha = 0.7) +
  geom_jitter(width = 0.2, size = 1.5, alpha = 0.8) +
  facet_grid(scenario_label ~ metric_label, scales = "free_x") +
  scale_fill_manual(values = teacher_colors) +
  coord_flip() +
  labs(
    title = "Multi-Teacher Benchmark Across Scenarios",
    subtitle = "Student model performance (n=3 runs per teacher)",
    x = NULL,
    y = "Score (normalized)",
    fill = "Teacher"
  ) +
  theme(
    legend.position = "bottom",
    axis.text.y = element_text(size = 9),
    strip.text.y = element_text(size = 8, angle = 0),
    strip.text.x = element_text(size = 9)
  ) +
  guides(fill = guide_legend(nrow = 1))

ggsave(file.path(figures_dir, "fig1_main_comparison.pdf"),
       p1, width = 16, height = 14)
ggsave(file.path(figures_dir, "fig1_main_comparison.png"),
       p1, width = 16, height = 14, dpi = 300)
cat("  Saved fig1_main_comparison.pdf\n")

# =============================================================================
# Figure 2: Heatmap version (similar to 4_bench_others)
# =============================================================================
cat("Creating Figure 2: Heatmap version...\n")

# Calculate mean per teacher per scenario
heatmap_data <- student_df %>%
  group_by(teacher, scenario_id, label) %>%
  summarise(
    across(where(is.numeric) & !run_id, list(mean = ~mean(., na.rm = TRUE))),
    .groups = "drop"
  )

# Normalize within each metric and scenario for better visualization
heatmap_long <- heatmap_data %>%
  pivot_longer(
    cols = ends_with("_mean"),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(metric = str_remove(metric, "_mean")) %>%
  filter(metric %in% c("batch_correction", "bio_conservation", "condition_asw", "de_f1")) %>%
  group_by(metric, scenario_id) %>%
  mutate(
    value_norm = (value - min(value, na.rm = TRUE)) /
      (max(value, na.rm = TRUE) - min(value, na.rm = TRUE) + 1e-10)
  ) %>%
  ungroup() %>%
  mutate(
    metric_label = main_metric_labels[metric],
    metric_label = factor(metric_label, levels = main_metric_labels[1:4]),
    scenario_label = factor(label, levels = scenario_info$label),
    teacher = factor(teacher, levels = names(teacher_colors))
  )

p2 <- heatmap_long %>%
  ggplot(aes(x = teacher, y = metric_label, fill = value_norm)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.2f", value)), color = "black", size = 2.5) +
  facet_wrap(~scenario_label, nrow = 2) +
  scale_fill_viridis_c(option = "magma", limits = c(0, 1), na.value = "grey80") +
  labs(
    title = "Multi-Teacher Benchmark Heatmap",
    subtitle = "Mean values across n=3 runs (normalized within scenario)",
    x = NULL,
    y = NULL,
    fill = "Score\n(normalized)"
  ) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 9),
    legend.position = "bottom",
    legend.key.width = unit(1.5, "cm")
  )

ggsave(file.path(figures_dir, "fig2_heatmap.pdf"),
       p2, width = 14, height = 10)
ggsave(file.path(figures_dir, "fig2_heatmap.png"),
       p2, width = 14, height = 10, dpi = 300)
cat("  Saved fig2_heatmap.pdf\n")

# =============================================================================
# Figure 3: All metrics heatmap
# =============================================================================
cat("Creating Figure 3: All metrics heatmap...\n")

# Get all numeric metrics
all_metrics <- student_df %>%
  select(where(is.numeric)) %>%
  select(-scenario_id, -run_id) %>%
  names()

# Calculate mean across all scenarios and runs
all_metrics_summary <- student_df %>%
  group_by(teacher) %>%
  summarise(
    across(all_of(all_metrics), ~mean(., na.rm = TRUE)),
    .groups = "drop"
  ) %>%
  pivot_longer(-teacher, names_to = "metric", values_to = "value") %>%
  mutate(teacher = factor(teacher, levels = names(teacher_colors)))

# Clean metric names for display
all_metrics_summary <- all_metrics_summary %>%
  mutate(
    metric_display = case_when(
      metric == "batch_correction" ~ "Batch Correction",
      metric == "bio_conservation" ~ "Bio Conservation",
      metric == "condition_asw" ~ "Condition ASW",
      metric == "de_f1" ~ "DE F1",
      metric == "total_time" ~ "Execution Time",
      metric == "teacher_time" ~ "Teacher Time",
      metric == "silhouette_batch" ~ "Silhouette (Batch)",
      metric == "silhouette_label" ~ "Silhouette (Label)",
      metric == "ilisi" ~ "iLISI",
      metric == "kbet" ~ "kBET",
      metric == "graph_connectivity" ~ "Graph Connectivity",
      metric == "pcr" ~ "PCR",
      metric == "nmi" ~ "NMI",
      metric == "ari" ~ "ARI",
      metric == "clisi" ~ "cLISI",
      metric == "isolated_labels" ~ "Isolated Labels",
      metric == "variance_preservation" ~ "Variance Preservation",
      metric == "deg_precision" ~ "DE Precision",
      metric == "deg_recall" ~ "DE Recall",
      metric == "effect_correlation" ~ "Effect Correlation",
      metric == "total" ~ "Total Score",
      TRUE ~ metric
    )
  )

# Filter to meaningful metrics
display_metrics <- c(
  "Batch Correction", "Bio Conservation", "Total Score",
  "Silhouette (Batch)", "iLISI", "kBET", "Graph Connectivity", "PCR",
  "NMI", "ARI", "Silhouette (Label)", "cLISI", "Isolated Labels",
  "Condition ASW", "DE F1", "Variance Preservation", "Effect Correlation",
  "Execution Time"
)

p3 <- all_metrics_summary %>%
  filter(metric_display %in% display_metrics) %>%
  mutate(metric_display = factor(metric_display, levels = rev(display_metrics))) %>%
  ggplot(aes(x = teacher, y = metric_display, fill = value)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.2f", value)), size = 2.5, color = "black") +
  scale_fill_viridis_c(option = "plasma", na.value = "grey80") +
  labs(
    title = "All Metrics Summary",
    subtitle = "Mean across all scenarios and runs",
    x = NULL,
    y = NULL,
    fill = "Value"
  ) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "right"
  )

ggsave(file.path(figures_dir, "fig3_all_metrics.pdf"),
       p3, width = 10, height = 12)
ggsave(file.path(figures_dir, "fig3_all_metrics.png"),
       p3, width = 10, height = 12, dpi = 300)
cat("  Saved fig3_all_metrics.pdf\n")

# =============================================================================
# Figure 4: Performance ranking (execution time)
# =============================================================================
cat("Creating Figure 4: Performance ranking...\n")

if ("total_time" %in% names(student_df)) {
  time_summary <- student_df %>%
    group_by(teacher) %>%
    summarise(
      time_mean = mean(total_time, na.rm = TRUE),
      time_sd = sd(total_time, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(time_mean) %>%
    mutate(
      teacher = factor(teacher, levels = teacher),
      rank = row_number()
    )

  p4 <- time_summary %>%
    ggplot(aes(x = time_mean, y = reorder(teacher, -time_mean), fill = teacher)) +
    geom_col(width = 0.7) +
    geom_errorbar(aes(xmin = time_mean - time_sd, xmax = time_mean + time_sd),
                  width = 0.2) +
    geom_text(aes(label = sprintf("%.1fs", time_mean), x = time_mean + time_sd + 5),
              hjust = 0, size = 3.5) +
    scale_fill_manual(values = teacher_colors) +
    labs(
      title = "Execution Time Ranking",
      subtitle = "Total training time (Teacher + Student), mean ± SD across scenarios",
      x = "Execution Time (seconds)",
      y = NULL,
      fill = "Teacher"
    ) +
    theme(legend.position = "none") +
    scale_x_continuous(expand = expansion(mult = c(0, 0.15)))

  ggsave(file.path(figures_dir, "fig4_performance_ranking.pdf"),
         p4, width = 10, height = 6)
  ggsave(file.path(figures_dir, "fig4_performance_ranking.png"),
         p4, width = 10, height = 6, dpi = 300)
  cat("  Saved fig4_performance_ranking.pdf\n")
}

# =============================================================================
# Figure 5: Teacher vs Student comparison
# =============================================================================
cat("Creating Figure 5: Teacher vs Student comparison...\n")

comparison_metrics <- c("batch_correction", "bio_conservation", "condition_asw")

teacher_student_data <- df %>%
  filter(!is.na(batch_correction)) %>%
  select(teacher, role, scenario_id, run_id, all_of(intersect(comparison_metrics, names(df)))) %>%
  pivot_longer(
    cols = intersect(comparison_metrics, names(df)),
    names_to = "metric",
    values_to = "value"
  ) %>%
  group_by(teacher, scenario_id, run_id, metric) %>%
  summarise(value_teacher = value[role == "teacher"],
            value_student = value[role == "student"],
            .groups = "drop") %>%
  rename(teacher_val = value_teacher, student_val = value_student)

if (nrow(teacher_student_data) > 0) {
  p5 <- teacher_student_data %>%
    mutate(metric_label = main_metric_labels[metric]) %>%
    ggplot(aes(x = teacher_val, y = student_val, color = teacher)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +
    geom_point(size = 2, alpha = 0.7) +
    facet_wrap(~metric_label, scales = "free") +
    scale_color_manual(values = teacher_colors) +
    labs(
      title = "Knowledge Distillation Quality",
      subtitle = "Teacher vs Student performance (dashed line = perfect transfer)",
      x = "Teacher Score",
      y = "Student Score",
      color = "Teacher"
    ) +
    theme(legend.position = "bottom") +
    guides(color = guide_legend(nrow = 1))

  ggsave(file.path(figures_dir, "fig5_teacher_student.pdf"),
         p5, width = 12, height = 5)
  ggsave(file.path(figures_dir, "fig5_teacher_student.png"),
         p5, width = 12, height = 5, dpi = 300)
  cat("  Saved fig5_teacher_student.pdf\n")
}

# =============================================================================
# Figure 6: Detailed line plot with error bands (n=3)
# =============================================================================
cat("Creating Figure 6: Detailed line plot with error bands...\n")

line_metrics <- c("de_f1", "condition_asw", "batch_correction", "bio_conservation")
line_metric_labels <- c(
  "de_f1" = "DE F1",
  "condition_asw" = "Condition ASW",
  "batch_correction" = "Batch Correction",
  "bio_conservation" = "Bio Conservation"
)

line_data <- student_df %>%
  select(teacher, scenario_id, run_id, all_of(intersect(line_metrics, names(student_df)))) %>%
  pivot_longer(
    cols = intersect(line_metrics, names(student_df)),
    names_to = "metric",
    values_to = "value"
  ) %>%
  filter(!is.na(value)) %>%
  group_by(teacher, scenario_id, metric) %>%
  summarise(
    mean = mean(value, na.rm = TRUE),
    sd = sd(value, na.rm = TRUE),
    n = n(),
    .groups = "drop"
  ) %>%
  mutate(
    se = sd / sqrt(n),
    metric_label = line_metric_labels[metric],
    teacher = factor(teacher, levels = names(teacher_colors))
  )

p6 <- line_data %>%
  ggplot(aes(x = scenario_id, y = mean, color = teacher, fill = teacher)) +
  geom_ribbon(aes(ymin = mean - sd, ymax = mean + sd), alpha = 0.2, color = NA) +
  geom_line(linewidth = 1) +
  geom_point(size = 2.5) +
  facet_wrap(~metric_label, nrow = 1) +
  scale_color_manual(values = teacher_colors) +
  scale_fill_manual(values = teacher_colors) +
  scale_x_continuous(breaks = 1:6, labels = paste0("S", 1:6)) +
  scale_y_continuous(limits = c(0, 1)) +
  labs(
    title = "Performance Trends Across Scenarios",
    subtitle = "Mean ± SD across n=3 runs",
    x = "Scenario",
    y = "Score",
    color = "Teacher",
    fill = "Teacher"
  ) +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 1), fill = guide_legend(nrow = 1))

ggsave(file.path(figures_dir, "fig6_detailed_trends.pdf"),
       p6, width = 14, height = 5)
ggsave(file.path(figures_dir, "fig6_detailed_trends.png"),
       p6, width = 14, height = 5, dpi = 300)
cat("  Saved fig6_detailed_trends.pdf\n")

# =============================================================================
# Figure 7: Summary ranking table
# =============================================================================
cat("Creating summary ranking table...\n")

ranking_data <- student_df %>%
  group_by(teacher) %>%
  summarise(
    batch_correction = mean(batch_correction, na.rm = TRUE),
    bio_conservation = mean(bio_conservation, na.rm = TRUE),
    condition_asw = mean(condition_asw, na.rm = TRUE),
    de_f1 = mean(de_f1, na.rm = TRUE),
    total_time = mean(total_time, na.rm = TRUE),
    .groups = "drop"
  )

# Calculate ranks (higher is better for most, lower is better for time)
ranking_data <- ranking_data %>%
  mutate(
    rank_batch = rank(-batch_correction),
    rank_bio = rank(-bio_conservation),
    rank_condition = rank(-condition_asw),
    rank_de = rank(-de_f1),
    rank_time = rank(total_time),  # Lower time is better
    avg_rank = (rank_batch + rank_bio + rank_condition + rank_de + rank_time) / 5
  ) %>%
  arrange(avg_rank)

write_csv(ranking_data, file.path(figures_dir, "summary_ranking.csv"))
cat("  Saved summary_ranking.csv\n")

# =============================================================================
# Summary
# =============================================================================
cat("\n========================================\n")
cat("All figures saved to:", figures_dir, "\n")
cat("========================================\n")
cat("\nGenerated figures:\n")
cat("  fig1_main_comparison.pdf - Main boxplot comparison (X=Metrics, Y=Scenarios)\n")
cat("  fig2_heatmap.pdf - Heatmap version\n")
cat("  fig3_all_metrics.pdf - All metrics heatmap\n")
cat("  fig4_performance_ranking.pdf - Execution time ranking\n")
cat("  fig5_teacher_student.pdf - Teacher vs Student comparison\n")
cat("  fig6_detailed_trends.pdf - Line plot with error bands\n")
cat("  summary_ranking.csv - Summary ranking table\n")
