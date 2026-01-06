#!/usr/bin/env Rscript
# Visualization of scVI vs scDistill comparison results
# Usage: Rscript visualize_comparison.R

library(tidyverse)
library(patchwork)
library(scales)

# Set theme
theme_set(theme_bw(base_size = 12) +
  theme(
    panel.grid.minor = element_blank(),
    strip.background = element_rect(fill = "gray95"),
    legend.position = "bottom"
  ))

# Color palette
model_colors <- c("scVI" = "#E64B35", "scDistill" = "#4DBBD5")

# Output directory
out_dir <- "benchmarks/2_bench_other/results/figures_r"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Load data
df_raw <- read_csv("benchmarks/2_bench_other/results/comparison_summary.csv", show_col_types = FALSE)

# Scenario labels
scenario_labels <- c(
  "scenario1" = "S1: Basic\n(balanced)",
  "scenario2" = "S2: Medium\n(3-batch)",
  "scenario3" = "S3: Imbalanced\nbatches",
  "scenario4" = "S4: Weak\nconfounding",
  "scenario5" = "S5: Strong\nconfounding",
  "scenario6" = "S6: ZINB\n(dropout)"
)

# ==============================================================================
# Figure 1: DE Detection Performance (with Accuracy)
# ==============================================================================

# Check if accuracy columns exist, if not calculate from available data
has_accuracy <- all(c("scvi_de_accuracy", "scdistill_de_accuracy") %in% names(df_raw))

if (has_accuracy) {
  df_de <- df_raw %>%
    select(scenario,
           scvi_de_precision, scvi_de_recall, scvi_de_f1, scvi_de_accuracy,
           scdistill_de_precision, scdistill_de_recall, scdistill_de_f1, scdistill_de_accuracy) %>%
    pivot_longer(-scenario, names_to = "metric_model", values_to = "value") %>%
    separate(metric_model, into = c("model", "de", "metric"), sep = "_") %>%
    select(-de) %>%
    mutate(
      model = case_when(
        model == "scvi" ~ "scVI",
        model == "scdistill" ~ "scDistill"
      ),
      metric = case_when(
        metric == "precision" ~ "Precision",
        metric == "recall" ~ "Recall",
        metric == "f1" ~ "F1 Score",
        metric == "accuracy" ~ "Accuracy"
      ),
      metric = factor(metric, levels = c("Accuracy", "Precision", "Recall", "F1 Score")),
      scenario_label = scenario_labels[scenario],
      scenario_label = factor(scenario_label, levels = scenario_labels)
    )
} else {
  df_de <- df_raw %>%
    select(scenario,
           scvi_de_precision, scvi_de_recall, scvi_de_f1,
           scdistill_de_precision, scdistill_de_recall, scdistill_de_f1) %>%
    pivot_longer(-scenario, names_to = "metric_model", values_to = "value") %>%
    separate(metric_model, into = c("model", "de", "metric"), sep = "_") %>%
    select(-de) %>%
    mutate(
      model = case_when(
        model == "scvi" ~ "scVI",
        model == "scdistill" ~ "scDistill"
      ),
      metric = case_when(
        metric == "precision" ~ "Precision",
        metric == "recall" ~ "Recall",
        metric == "f1" ~ "F1 Score"
      ),
      metric = factor(metric, levels = c("Precision", "Recall", "F1 Score")),
      scenario_label = scenario_labels[scenario],
      scenario_label = factor(scenario_label, levels = scenario_labels)
    )
}

p1 <- ggplot(df_de, aes(x = scenario_label, y = value, fill = model)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  facet_wrap(~metric, ncol = 4) +
  scale_fill_manual(values = model_colors) +
  scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, 0.25)) +
  labs(
    title = "DE Gene Detection Performance",
    subtitle = "scDistill achieves much higher recall while maintaining precision",
    x = NULL,
    y = "Score",
    fill = "Model"
  ) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 9),
    legend.position = "top"
  )

ggsave(file.path(out_dir, "fig1_de_detection.pdf"), p1, width = 14, height = 5)
ggsave(file.path(out_dir, "fig1_de_detection.png"), p1, width = 14, height = 5, dpi = 300)
cat("Saved fig1_de_detection\n")

# ==============================================================================
# Figure 2: Biological Conservation (NMI, ARI, Condition ASW)
# ==============================================================================

df_bio <- df_raw %>%
  select(scenario,
         scvi_nmi, scvi_ari, scvi_condition_asw,
         scdistill_nmi, scdistill_ari, scdistill_condition_asw) %>%
  pivot_longer(-scenario, names_to = "metric_model", values_to = "value") %>%
  separate(metric_model, into = c("model", "metric"), sep = "_", extra = "merge") %>%
  mutate(
    model = case_when(
      model == "scvi" ~ "scVI",
      model == "scdistill" ~ "scDistill"
    ),
    metric = case_when(
      metric == "nmi" ~ "NMI",
      metric == "ari" ~ "ARI",
      metric == "condition_asw" ~ "Condition ASW"
    ),
    metric = factor(metric, levels = c("NMI", "ARI", "Condition ASW")),
    scenario_label = scenario_labels[scenario],
    scenario_label = factor(scenario_label, levels = scenario_labels)
  )

p2 <- ggplot(df_bio, aes(x = scenario_label, y = value, fill = model)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  facet_wrap(~metric, ncol = 3) +
  scale_fill_manual(values = model_colors) +
  scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, 0.25)) +
  labs(
    title = "Biological Signal Preservation",
    subtitle = "scDistill perfectly preserves condition structure (NMI/ARI = 1.0)",
    x = NULL,
    y = "Score",
    fill = "Model"
  ) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 9),
    legend.position = "top"
  )

ggsave(file.path(out_dir, "fig2_bio_conservation.pdf"), p2, width = 12, height = 5)
ggsave(file.path(out_dir, "fig2_bio_conservation.png"), p2, width = 12, height = 5, dpi = 300)
cat("Saved fig2_bio_conservation\n")

# ==============================================================================
# Figure 3: Batch Integration (iLISI, Silhouette Batch)
# ==============================================================================

df_batch <- df_raw %>%
  select(scenario,
         scvi_ilisi, scvi_silhouette_batch,
         scdistill_ilisi, scdistill_silhouette_batch) %>%
  pivot_longer(-scenario, names_to = "metric_model", values_to = "value") %>%
  separate(metric_model, into = c("model", "metric"), sep = "_", extra = "merge") %>%
  mutate(
    model = case_when(
      model == "scvi" ~ "scVI",
      model == "scdistill" ~ "scDistill"
    ),
    metric = case_when(
      metric == "ilisi" ~ "iLISI",
      metric == "silhouette_batch" ~ "Silhouette (Batch)"
    ),
    metric = factor(metric, levels = c("iLISI", "Silhouette (Batch)")),
    scenario_label = scenario_labels[scenario],
    scenario_label = factor(scenario_label, levels = scenario_labels)
  )

p3 <- ggplot(df_batch, aes(x = scenario_label, y = value, fill = model)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  facet_wrap(~metric, ncol = 2) +
  scale_fill_manual(values = model_colors) +
  scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, 0.25)) +
  labs(
    title = "Batch Integration Metrics",
    subtitle = "scVI shows stronger batch mixing (but may over-correct)",
    x = NULL,
    y = "Score",
    fill = "Model"
  ) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 9),
    legend.position = "top"
  )

ggsave(file.path(out_dir, "fig3_batch_integration.pdf"), p3, width = 10, height = 5)
ggsave(file.path(out_dir, "fig3_batch_integration.png"), p3, width = 10, height = 5, dpi = 300)
cat("Saved fig3_batch_integration\n")

# ==============================================================================
# Figure 4: Summary Heatmap
# ==============================================================================

df_summary <- df_raw %>%
  select(scenario,
         scvi_de_f1, scvi_nmi, scvi_condition_asw, scvi_ilisi,
         scdistill_de_f1, scdistill_nmi, scdistill_condition_asw, scdistill_ilisi) %>%
  pivot_longer(-scenario, names_to = "metric_model", values_to = "value") %>%
  separate(metric_model, into = c("model", "metric"), sep = "_", extra = "merge") %>%
  mutate(
    model = case_when(
      model == "scvi" ~ "scVI",
      model == "scdistill" ~ "scDistill"
    ),
    metric = case_when(
      metric == "de_f1" ~ "DE F1",
      metric == "nmi" ~ "NMI",
      metric == "condition_asw" ~ "Cond. ASW",
      metric == "ilisi" ~ "iLISI"
    ),
    metric = factor(metric, levels = c("DE F1", "NMI", "Cond. ASW", "iLISI")),
    scenario_label = scenario_labels[scenario],
    scenario_label = factor(scenario_label, levels = scenario_labels)
  )

p4 <- ggplot(df_summary, aes(x = metric, y = scenario_label, fill = value)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.2f", value)), size = 3.5) +
  facet_wrap(~model, ncol = 2) +
  scale_fill_gradient2(
    low = "#E64B35", mid = "white", high = "#4DBBD5",
    midpoint = 0.5, limits = c(0, 1)
  ) +
  labs(
    title = "Performance Summary Heatmap",
    subtitle = "scDistill excels in DE detection and biological conservation",
    x = NULL,
    y = NULL,
    fill = "Score"
  ) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    panel.grid = element_blank()
  )

ggsave(file.path(out_dir, "fig4_summary_heatmap.pdf"), p4, width = 10, height = 6)
ggsave(file.path(out_dir, "fig4_summary_heatmap.png"), p4, width = 10, height = 6, dpi = 300)
cat("Saved fig4_summary_heatmap\n")

# ==============================================================================
# Figure 5: Radar/Spider Chart Alternative - Paired Comparison
# ==============================================================================

df_paired <- df_raw %>%
  select(scenario,
         scvi_de_f1, scvi_nmi, scvi_condition_asw, scvi_ilisi,
         scdistill_de_f1, scdistill_nmi, scdistill_condition_asw, scdistill_ilisi) %>%
  mutate(
    de_f1_diff = scdistill_de_f1 - scvi_de_f1,
    nmi_diff = scdistill_nmi - scvi_nmi,
    condition_asw_diff = scdistill_condition_asw - scvi_condition_asw,
    ilisi_diff = scdistill_ilisi - scvi_ilisi
  ) %>%
  select(scenario, ends_with("_diff")) %>%
  pivot_longer(-scenario, names_to = "metric", values_to = "diff") %>%
  mutate(
    metric = str_replace(metric, "_diff", ""),
    metric = case_when(
      metric == "de_f1" ~ "DE F1",
      metric == "nmi" ~ "NMI",
      metric == "condition_asw" ~ "Cond. ASW",
      metric == "ilisi" ~ "iLISI"
    ),
    metric = factor(metric, levels = c("DE F1", "NMI", "Cond. ASW", "iLISI")),
    scenario_label = scenario_labels[scenario],
    scenario_label = factor(scenario_label, levels = scenario_labels),
    winner = ifelse(diff > 0, "scDistill", "scVI")
  )

p5 <- ggplot(df_paired, aes(x = metric, y = diff, fill = winner)) +
  geom_col(width = 0.7) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray40") +
  facet_wrap(~scenario_label, ncol = 3) +
  scale_fill_manual(values = c("scDistill" = "#4DBBD5", "scVI" = "#E64B35")) +
  scale_y_continuous(limits = c(-1, 1), breaks = seq(-1, 1, 0.5)) +
  labs(
    title = "Performance Difference (scDistill - scVI)",
    subtitle = "Positive = scDistill better, Negative = scVI better",
    x = NULL,
    y = "Difference",
    fill = "Winner"
  ) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "top"
  )

ggsave(file.path(out_dir, "fig5_performance_diff.pdf"), p5, width = 12, height = 8)
ggsave(file.path(out_dir, "fig5_performance_diff.png"), p5, width = 12, height = 8, dpi = 300)
cat("Saved fig5_performance_diff\n")

# ==============================================================================
# Figure 6: UMAP Comparison (if available)
# Now includes celltype coloring and all scenarios (1-6)
# ==============================================================================

plot_umap_scenario <- function(scenario_name) {
  umap_file <- sprintf("benchmarks/2_bench_other/results/%s/visualization/combined_umap.csv", scenario_name)

  if (!file.exists(umap_file)) {
    return(NULL)
  }

  df_umap_raw <- read_csv(umap_file, show_col_types = FALSE)

  # Check if celltype column exists
  has_celltype <- "celltype" %in% names(df_umap_raw)

  # Reshape data: separate scvi and scdistill UMAP coordinates
  base_cols <- c("index", "batch", "condition")
  if (has_celltype) base_cols <- c(base_cols, "celltype")

  df_scvi <- df_umap_raw %>%
    select(all_of(base_cols), scvi_UMAP1, scvi_UMAP2) %>%
    rename(UMAP1 = scvi_UMAP1, UMAP2 = scvi_UMAP2) %>%
    mutate(model = "scVI")

  df_scdistill <- df_umap_raw %>%
    select(all_of(base_cols), scdistill_UMAP1, scdistill_UMAP2) %>%
    rename(UMAP1 = scdistill_UMAP1, UMAP2 = scdistill_UMAP2) %>%
    mutate(model = "scDistill")

  df_umap <- bind_rows(df_scvi, df_scdistill) %>%
    mutate(model = factor(model, levels = c("scVI", "scDistill")))

  # Plot by condition
  p_condition <- df_umap %>%
    ggplot(aes(x = UMAP1, y = UMAP2, color = condition)) +
    geom_point(size = 0.3, alpha = 0.5) +
    facet_wrap(~model, ncol = 2, scales = "free") +
    scale_color_brewer(palette = "Set1") +
    labs(
      title = sprintf("%s - Colored by Condition", scenario_labels[scenario_name]),
      color = "Condition"
    ) +
    theme(legend.position = "bottom") +
    guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))

  # Plot by batch
  p_batch <- df_umap %>%
    ggplot(aes(x = UMAP1, y = UMAP2, color = factor(batch))) +
    geom_point(size = 0.3, alpha = 0.5) +
    facet_wrap(~model, ncol = 2, scales = "free") +
    scale_color_brewer(palette = "Set2") +
    labs(
      title = sprintf("%s - Colored by Batch", scenario_labels[scenario_name]),
      color = "Batch"
    ) +
    theme(legend.position = "bottom") +
    guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))

  # Plot by celltype (if available)
  p_celltype <- NULL
  if (has_celltype) {
    p_celltype <- df_umap %>%
      ggplot(aes(x = UMAP1, y = UMAP2, color = celltype)) +
      geom_point(size = 0.3, alpha = 0.5) +
      facet_wrap(~model, ncol = 2, scales = "free") +
      scale_color_brewer(palette = "Dark2") +
      labs(
        title = sprintf("%s - Colored by Cell Type", scenario_labels[scenario_name]),
        color = "Cell Type"
      ) +
      theme(legend.position = "bottom") +
      guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))
  }

  list(condition = p_condition, batch = p_batch, celltype = p_celltype)
}

# Generate UMAP plots for all scenarios (1-6)
for (s in paste0("scenario", 1:6)) {
  plots <- plot_umap_scenario(s)
  if (!is.null(plots)) {
    # Combine plots - include celltype if available
    if (!is.null(plots$celltype)) {
      p_combined <- plots$condition / plots$batch / plots$celltype
      plot_height <- 15
    } else {
      p_combined <- plots$condition / plots$batch
      plot_height <- 10
    }

    ggsave(
      file.path(out_dir, sprintf("fig6_umap_%s.pdf", s)),
      p_combined, width = 10, height = plot_height
    )
    ggsave(
      file.path(out_dir, sprintf("fig6_umap_%s.png", s)),
      p_combined, width = 10, height = plot_height, dpi = 300
    )
    cat(sprintf("Saved fig6_umap_%s\n", s))
  }
}

# ==============================================================================
# Figure 7: Combined Summary Figure
# ==============================================================================

p_combined <- (p1 + ggtitle("A) DE Detection")) /
              (p2 + ggtitle("B) Biological Conservation")) +
  plot_annotation(
    title = "scVI vs scDistill Comparison Summary",
    subtitle = "Across 6 simulation scenarios with varying batch-condition confounding",
    theme = theme(plot.title = element_text(size = 16, face = "bold"))
  )

ggsave(file.path(out_dir, "fig7_combined_summary.pdf"), p_combined, width = 12, height = 10)
ggsave(file.path(out_dir, "fig7_combined_summary.png"), p_combined, width = 12, height = 10, dpi = 300)
cat("Saved fig7_combined_summary\n")

cat("\n========================================\n")
cat("All figures saved to:", out_dir, "\n")
cat("========================================\n")
