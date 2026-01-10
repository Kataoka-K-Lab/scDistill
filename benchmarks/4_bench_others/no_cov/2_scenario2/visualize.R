#!/usr/bin/env Rscript
# Multi-Method Benchmark Visualization (Scenario 1)
# Comparison of batch correction methods

# ============================================================
# Setup
# ============================================================
if (!require("pak", quietly = TRUE)) {
  install.packages("pak")
}

packages <- c(
  "tidyverse", "ggplot2", "patchwork", "viridis",
  "scales", "ggsci"
)

for (pkg in packages) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
    pak::pkg_install(pkg)
    library(pkg, character.only = TRUE)
  }
}

# Define method colors using ggsci NPG palette
npg_colors <- pal_npg("nrc")(10)
method_colors <- c(
  "scDistill" = npg_colors[1],
  "scVI" = npg_colors[2],
  "Harmonypy" = npg_colors[3],
  "BBKNN" = npg_colors[4],
  "scvi" = npg_colors[2],
  "harmonypy" = npg_colors[3],
  "scdistill" = npg_colors[1],
  "bbknn" = npg_colors[4]
)

# Condition colors (for "control"/"treated" labels)
condition_colors <- c(
  "control" = npg_colors[5],
  "treated" = npg_colors[6]
)

# Batch colors (for "1"/"2" labels)
batch_colors <- c(
  "1" = npg_colors[7],
  "2" = npg_colors[8]
)

# Paths - detect script location
script_dir <- tryCatch({
  args <- commandArgs(trailingOnly = FALSE)
  script_path <- sub("--file=", "", args[grep("--file=", args)])
  if (length(script_path) > 0) {
    dirname(normalizePath(script_path))
  } else {
    getwd()
  }
}, error = function(e) getwd())

results_dir <- file.path(script_dir, "results")
viz_dir <- file.path(results_dir, "visualization")
fig_dir <- file.path(results_dir, "figures")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

# Theme
theme_set(theme_bw(base_size = 12))

cat("=== Multi-Method Benchmark Visualization ===\n\n")

# ============================================================
# 1. scIB Metrics Heatmap
# ============================================================
cat("[1/4] Creating metrics heatmap...\n")

metrics <- read_csv(file.path(viz_dir, "metrics_data.csv"), show_col_types = FALSE)

# Define method order and display names
method_order <- c("scdistill", "fastmnn", "liger", "harmonypy", "scvi", "scanvi", "scdisinfact")
method_labels <- c(
  "scdistill" = "scDistill",
  "fastmnn" = "fastMNN",
  "harmonypy" = "Harmony",
  "liger" = "LIGER",
  "scvi" = "scVI",
  "scanvi" = "scANVI",
  "scdisinfact" = "scDisInFact"
)

# Define metric categories
metric_info <- tribble(
  ~metric, ~category,
  # Bio conservation metrics
  "isolated_labels", "Bio Conservation",
  "kmeans_nmi", "Bio Conservation",
  "kmeans_ari", "Bio Conservation",
  "silhouette_label", "Bio Conservation",
  "clisi", "Bio Conservation",
  "nmi", "Bio Conservation",
  "ari", "Bio Conservation",
  # Batch correction metrics
  "silhouette_batch", "Batch Correction",
  "ilisi", "Batch Correction",
  "kbet", "Batch Correction",
  "graph_connectivity", "Batch Correction",
  "pcr_comparison", "Batch Correction",
  "bras", "Batch Correction",
  # Aggregate scores
  "batch_correction", "Aggregate",
  "bio_conservation", "Aggregate",
  "total", "Aggregate",
  # Custom metrics
  "condition_asw", "Condition Preservation",
  # DE Detection metrics
  "de_precision", "DE Detection",
  "de_recall", "DE Detection",
  "de_f1", "DE Detection",
  "de_accuracy", "DE Detection",
  "de_direction", "DE Detection",
  # Performance
  "execution_time", "Performance"
)

# Metrics to exclude
exclude_metrics <- c("de_n_pred", "de_n_tp", "de_n_true")

# Filter and process metrics
metrics <- metrics %>%
  filter(!metric %in% exclude_metrics) %>%
  left_join(metric_info, by = "metric") %>%
  mutate(
    category = ifelse(is.na(category), "Other", category)
  )

# Normalize execution_time to 0-1 scale (save original for fig5)
exec_time_original <- NULL
if ("execution_time" %in% metrics$metric) {
  exec_row <- metrics %>% filter(metric == "execution_time")
  method_cols_temp <- setdiff(colnames(exec_row), c("metric", "category"))
  exec_values <- as.numeric(exec_row[1, method_cols_temp])
  exec_max <- max(exec_values, na.rm = TRUE)

  # Save original values for fig5 (only methods in method_order)
  valid_methods <- intersect(method_cols_temp, method_order)
  exec_time_original <- exec_row %>%
    pivot_longer(cols = all_of(valid_methods), names_to = "method", values_to = "value") %>%
    filter(!is.na(value)) %>%
    mutate(
      method_label = method_labels[as.character(method)],
      method = factor(method, levels = method_order)
    )

  if (exec_max > 0) {
    for (col in method_cols_temp) {
      if (!is.na(exec_row[[col]])) {
        metrics[metrics$metric == "execution_time", col] <- 1 - (exec_row[[col]] / exec_max)
      }
    }
  }
}

# Order metrics by category
category_order <- c("Batch Correction", "Bio Conservation", "Condition Preservation",
                    "DE Detection", "Performance", "Aggregate", "Other")
metrics <- metrics %>%
  mutate(category = factor(category, levels = category_order)) %>%
  arrange(category, metric)

# Get method columns (exclude metric and category)
method_cols <- setdiff(colnames(metrics), c("metric", "category"))
method_cols <- intersect(method_order, method_cols)  # Keep only defined methods in order

# Reshape to long format
label_order <- method_labels[method_order]  # Get display labels in correct order
metrics_long <- metrics %>%
  pivot_longer(cols = all_of(method_cols), names_to = "method", values_to = "value") %>%
  mutate(
    value_label = ifelse(is.na(value), "", sprintf("%.3f", value)),
    metric = factor(metric, levels = unique(metrics$metric)),
    method = factor(method, levels = method_order),
    method_label = factor(method_labels[as.character(method)], levels = label_order),
    # Determine text color based on fill value (magma: low=dark, high=light)
    text_color = case_when(
      is.na(value) ~ "gray50",
      value < 0.4 ~ "white",
      TRUE ~ "black"
    )
  )

# Calculate plot height based on number of metrics
n_metrics <- length(unique(metrics_long$metric))
plot_height <- max(8, n_metrics * 0.45 + 2)

# Heatmap with magma (volcano-like) color scheme
p1 <- ggplot(metrics_long, aes(x = method_label, y = metric, fill = value)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = value_label, color = text_color), size = 3.2) +
  scale_fill_viridis(option = "magma", name = "Score", limits = c(0, 1),
                     na.value = "gray90") +
  scale_color_identity() +
  scale_x_discrete(position = "bottom") +
  facet_grid(category ~ ., scales = "free_y", space = "free_y") +
  labs(
    title = "Benchmark Metrics Comparison",
    subtitle = "Simulation Scenario 1 (Balanced 2×2 Design)\nNote: scDisInFact bio conservation metrics are NA by design (disentangled latent space)",
    x = "", y = ""
  ) +
  theme(
    axis.text.y = element_text(size = 9),
    axis.text.x = element_text(size = 11, angle = 45, hjust = 1),
    strip.text.y = element_text(angle = 0, hjust = 0, size = 10),
    panel.grid = element_blank(),
    panel.spacing = unit(0.3, "lines"),
    plot.subtitle = element_text(size = 9, color = "gray40")
  )

ggsave(file.path(fig_dir, "fig1_metrics_heatmap.pdf"), p1, width = 8, height = plot_height)
ggsave(file.path(fig_dir, "fig1_metrics_heatmap.png"), p1, width = 8, height = plot_height, dpi = 300)

# ============================================================
# 2. Aggregate Scores Bar Plot
# ============================================================
cat("[2/4] Creating aggregate scores bar plot...\n")

aggregate_metrics <- metrics_long %>%
  filter(category == "Aggregate" | metric %in% c("condition_asw"))

if (nrow(aggregate_metrics) > 0) {
  p2 <- ggplot(aggregate_metrics, aes(x = metric, y = value, fill = method)) +
    geom_col(position = position_dodge(width = 0.8), width = 0.7) +
    geom_text(aes(label = sprintf("%.3f", value)),
              position = position_dodge(width = 0.8),
              vjust = -0.5, size = 3) +
    scale_fill_manual(values = method_colors, name = "Method") +
    scale_y_continuous(limits = c(0, 1), expand = expansion(mult = c(0, 0.15))) +
    labs(
      title = "Aggregate Scores Comparison",
      subtitle = "Higher is better for all metrics",
      x = "", y = "Score"
    ) +
    theme(
      axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
      legend.position = "top"
    )

  ggsave(file.path(fig_dir, "fig2_aggregate_scores.pdf"), p2, width = 10, height = 6)
  ggsave(file.path(fig_dir, "fig2_aggregate_scores.png"), p2, width = 10, height = 6, dpi = 300)
}

# ============================================================
# 3. UMAP Comparison (if available)
# ============================================================
cat("[3/4] Creating UMAP comparison...\n")

umap_file <- file.path(viz_dir, "combined_umap.csv")

if (file.exists(umap_file)) {
  umap <- read_csv(umap_file, show_col_types = FALSE)

  # Convert batch and condition to factors
  umap <- umap %>%
    mutate(
      batch = factor(batch),
      condition = factor(condition),
      celltype = factor(celltype)
    )

  # Subsample for faster plotting
  set.seed(42)
  umap_sub <- umap %>% sample_n(min(5000, nrow(umap)))

  # Get methods with UMAP coordinates
  umap_cols <- colnames(umap_sub)
  methods <- unique(gsub("_UMAP[12]", "", umap_cols[grepl("_UMAP", umap_cols)]))

  # Create UMAP plots for each method
  umap_plots <- list()

  for (method in methods) {
    umap1_col <- paste0(method, "_UMAP1")
    umap2_col <- paste0(method, "_UMAP2")

    if (umap1_col %in% umap_cols && umap2_col %in% umap_cols) {
      # Color by batch
      p_batch <- ggplot(umap_sub, aes(x = .data[[umap1_col]], y = .data[[umap2_col]], color = batch)) +
        geom_point(size = 0.5, alpha = 0.5) +
        scale_color_brewer(palette = "Set2", name = "Batch") +
        labs(title = method, subtitle = "Colored by Batch", x = "UMAP1", y = "UMAP2") +
        theme(legend.position = "bottom") +
        guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))

      # Color by condition
      p_cond <- ggplot(umap_sub, aes(x = .data[[umap1_col]], y = .data[[umap2_col]], color = condition)) +
        geom_point(size = 0.5, alpha = 0.5) +
        scale_color_brewer(palette = "Set1", name = "Condition") +
        labs(title = method, subtitle = "Colored by Condition", x = "UMAP1", y = "UMAP2") +
        theme(legend.position = "bottom") +
        guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))

      # Color by celltype
      p_celltype <- ggplot(umap_sub, aes(x = .data[[umap1_col]], y = .data[[umap2_col]], color = celltype)) +
        geom_point(size = 0.5, alpha = 0.5) +
        scale_color_brewer(palette = "Dark2", name = "Cell Type") +
        labs(title = method, subtitle = "Colored by Cell Type", x = "UMAP1", y = "UMAP2") +
        theme(legend.position = "bottom") +
        guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))

      umap_plots[[paste0(method, "_batch")]] <- p_batch
      umap_plots[[paste0(method, "_cond")]] <- p_cond
      umap_plots[[paste0(method, "_celltype")]] <- p_celltype
    }
  }

  # Combine plots
  if (length(umap_plots) > 0) {
    n_methods <- length(methods)

    # Create combined plot (batch row, condition row, celltype row)
    batch_plots <- umap_plots[grepl("_batch$", names(umap_plots))]
    cond_plots <- umap_plots[grepl("_cond$", names(umap_plots))]
    celltype_plots <- umap_plots[grepl("_celltype$", names(umap_plots))]

    p3 <- wrap_plots(c(batch_plots, cond_plots, celltype_plots), ncol = n_methods) +
      plot_annotation(
        title = "UMAP Comparison Across Methods",
        subtitle = paste0("Simulation Scenario 1 (", nrow(umap), " cells)")
      )

    ggsave(file.path(fig_dir, "fig3_umap_comparison.pdf"), p3, width = 4 * n_methods, height = 12)
    ggsave(file.path(fig_dir, "fig3_umap_comparison.png"), p3, width = 4 * n_methods, height = 12, dpi = 300)
  }
} else {
  cat("  UMAP file not found, skipping...\n")
}

# ============================================================
# 4. DE Detection Performance (if available)
# ============================================================
cat("[4/4] Creating DE detection performance plot...\n")

de_metrics <- metrics_long %>%
  filter(grepl("^de_", metric) & metric %in% c("de_precision", "de_recall", "de_f1"))

if (nrow(de_metrics) > 0) {
  # Rename metrics for display
  de_metrics <- de_metrics %>%
    mutate(
      metric_display = case_when(
        metric == "de_precision" ~ "Precision",
        metric == "de_recall" ~ "Recall",
        metric == "de_f1" ~ "F1 Score",
        TRUE ~ metric
      ),
      metric_display = factor(metric_display, levels = c("Precision", "Recall", "F1 Score"))
    )

  p4 <- ggplot(de_metrics, aes(x = metric_display, y = value, fill = method)) +
    geom_col(position = position_dodge(width = 0.8), width = 0.7) +
    geom_text(aes(label = sprintf("%.3f", value)),
              position = position_dodge(width = 0.8),
              vjust = -0.5, size = 3.5) +
    scale_fill_manual(values = method_colors, name = "Method") +
    scale_y_continuous(limits = c(0, 1.1), breaks = seq(0, 1, 0.2)) +
    labs(
      title = "DE Detection Performance",
      subtitle = "Compared to Ground Truth (400 DE genes, |LFC| > 0.5)",
      x = "", y = "Score"
    ) +
    theme(
      axis.text.x = element_text(size = 11),
      legend.position = "top"
    )

  ggsave(file.path(fig_dir, "fig4_de_performance.pdf"), p4, width = 8, height = 6)
  ggsave(file.path(fig_dir, "fig4_de_performance.png"), p4, width = 8, height = 6, dpi = 300)
} else {
  cat("  No DE metrics found, skipping...\n")
}

# ============================================================
# 5. Execution Time Comparison (using original, non-normalized values)
# ============================================================
cat("[5/5] Creating execution time plot...\n")

if (!is.null(exec_time_original) && nrow(exec_time_original) > 0) {
  # Order by execution time (fastest at top with coord_flip)
  p5 <- ggplot(exec_time_original, aes(x = reorder(method_label, -value), y = value, fill = method)) +
    geom_col(width = 0.7) +
    geom_text(aes(label = sprintf("%.1fs", value)), hjust = -0.1, size = 3.5) +
    coord_flip() +
    scale_fill_npg() +
    scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
    labs(
      title = "Method Execution Time Comparison",
      subtitle = "Training + Correction + Evaluation (seconds)",
      x = "", y = "Execution Time (seconds)"
    ) +
    theme(legend.position = "none")

  ggsave(file.path(fig_dir, "fig5_execution_time.pdf"), p5, width = 8, height = 5)
  ggsave(file.path(fig_dir, "fig5_execution_time.png"), p5, width = 8, height = 5, dpi = 300)
}

# ============================================================
# Summary
# ============================================================
cat("\n=== All figures generated ===\n")
cat("Output directory:", fig_dir, "\n")
cat("Files:\n")
system(paste("ls -la", fig_dir))
