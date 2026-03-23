# ==============================================================================
# 02_plot_batch_metrics.R - Batch correction evaluation plots
# ==============================================================================

library(tidyverse)
library(patchwork)
library(ggsci)

# Setup paths
FIGURES_DIR <- here::here("benchmarks/3_RealData/figures")
DATA_DIR <- file.path(FIGURES_DIR, "data")

message("Loading data from: ", DATA_DIR)

# ==============================================================================
# Load data
# ==============================================================================

# Null DEG results
null_deg_raw <- read_csv(file.path(DATA_DIR, "null_deg_raw_B.csv"), show_col_types = FALSE)
null_deg_scvi <- read_csv(file.path(DATA_DIR, "null_deg_scvi_B.csv"), show_col_types = FALSE)
null_deg_scdistill <- read_csv(file.path(DATA_DIR, "null_deg_scdistill_B.csv"), show_col_types = FALSE)

# scib-metrics (all higher = better)
scib_metrics <- read_csv(file.path(DATA_DIR, "scib_metrics.csv"), show_col_types = FALSE)

# P-value summary
pval_summary <- read_csv(file.path(DATA_DIR, "pvalue_summary.csv"), show_col_types = FALSE)

# ==============================================================================
# Color scheme (consistent with benchmarks/1_Method_Comparison)
# ==============================================================================
npg_colors <- pal_npg("nrc")(10)

METHOD_COLORS <- c(
  "Raw" = "#808080",           # Gray (baseline)
  "scVI" = npg_colors[2],      # Blue
  "scDistill" = npg_colors[1]  # Red (ours)
)

# Method order: Raw, scVI, scDistill
METHOD_ORDER <- c("Raw", "scVI", "scDistill")

# ==============================================================================
# Figure 1: P-value Distribution (Null DEG)
# ==============================================================================
message("Creating P-value distribution plot...")

# Combine data
pval_data <- bind_rows(
  null_deg_raw %>% mutate(method = "Raw"),
  null_deg_scdistill %>% mutate(method = "scDistill"),
  null_deg_scvi %>% mutate(method = "scVI")
) %>%
  mutate(method = factor(method, levels = METHOD_ORDER))

# Calculate summary stats for annotation
pval_stats <- pval_data %>%
  group_by(method) %>%
  summarise(
    n_genes = n(),
    n_sig = sum(pvals < 0.05),
    pct_sig = 100 * n_sig / n_genes,
    .groups = "drop"
  )

# P-value histogram
p_pval <- ggplot(pval_data, aes(x = pvals, fill = method)) +
  geom_histogram(bins = 50, alpha = 0.8, color = "white", linewidth = 0.2) +
  geom_hline(aes(yintercept = n_genes / 50),
             data = pval_stats,
             linetype = "dashed", color = "gray40") +
  geom_text(aes(x = 0.75, y = Inf,
                label = sprintf("P<0.05: %d (%.1f%%)", n_sig, pct_sig)),
            data = pval_stats,
            vjust = 1.5, hjust = 0.5, size = 3.5) +
  facet_wrap(~method, scales = "free_y", ncol = 3) +
  scale_fill_manual(values = METHOD_COLORS) +
  labs(
    title = "Null DEG Analysis: P-value Distribution",
    subtitle = "Healthy (Wilk) vs Healthy (Stephenson) — should be uniform under null hypothesis",
    x = "P-value",
    y = "Number of genes"
  ) +
  theme_bw(base_size = 12) +
  theme(
    legend.position = "none",
    strip.background = element_rect(fill = "gray95"),
    strip.text = element_text(face = "bold"),
    plot.title = element_text(face = "bold"),
    panel.grid.minor = element_blank()
  )

ggsave(file.path(FIGURES_DIR, "fig01_pvalue_distribution.pdf"), p_pval,
       width = 12, height = 4)
ggsave(file.path(FIGURES_DIR, "fig01_pvalue_distribution.png"), p_pval,
       width = 12, height = 4, dpi = 150)
message("Saved: fig01_pvalue_distribution.pdf/png")

# ==============================================================================
# Figure 2: False Positive Comparison (Bar plot) — all 5 methods
# ==============================================================================
message("Creating false positive bar plot (5 methods)...")

# Load 5-method null DEG results
null_deg_5m <- read_csv(
  here::here("benchmarks/3_RealData/results/covid/null_deg_5methods/null_deg_by_celltype.csv"),
  show_col_types = FALSE
)

METHOD_ORDER_5 <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")
METHOD_COLORS_5 <- c(
  "Raw" = "#808080",
  "scDistill" = "#E64B35",
  "scVI" = "#4DBBD5",
  "scANVI" = "#00A087",
  "scDisInFact" = "#8491B4"
)

# Compute mean and SE across cell types
fp_summary_5 <- null_deg_5m %>%
  group_by(method) %>%
  summarise(
    mean_fp = mean(pct_fp),
    sd_fp = sd(pct_fp),
    se_fp = sd(pct_fp) / sqrt(n()),
    n = n(),
    .groups = "drop"
  ) %>%
  mutate(method = factor(method, levels = METHOD_ORDER_5))

p_fp <- ggplot(fp_summary_5, aes(x = method, y = mean_fp, fill = method)) +
  geom_col(alpha = 0.9, width = 0.7) +
  geom_errorbar(aes(ymin = pmax(mean_fp - se_fp, 0), ymax = mean_fp + se_fp), width = 0.2) +
  geom_text(aes(label = sprintf("%.1f%%", mean_fp)),
            vjust = -1.5, size = 4) +
  scale_fill_manual(values = METHOD_COLORS_5) +
  scale_y_continuous(limits = c(0, 100), expand = expansion(mult = c(0, 0.1))) +
  labs(
    subtitle = "Healthy (Wilk) vs Healthy (Stephenson)\nMean ± SE across cell types",
    x = NULL,
    y = "False Positive Rate (%)"
  ) +
  theme_bw(base_size = 14) +
  theme(
    legend.position = "none",
    panel.grid.major.x = element_blank(),
    axis.text.x = element_text(size = 12, face = "bold")
  )

dir.create(file.path(FIGURES_DIR, "main"), showWarnings = FALSE, recursive = TRUE)
ggsave(file.path(FIGURES_DIR, "main/fig02_false_positive_rate.pdf"), p_fp,
       width = 5, height = 4)
ggsave(file.path(FIGURES_DIR, "main/fig02_false_positive_rate.png"), p_fp,
       width = 5, height = 4, dpi = 300)
message("Saved: main/fig02_false_positive_rate.pdf/png")

# ==============================================================================
# Figure 3: scib-metrics (ALL cells - main metric)
# ==============================================================================
message("Creating scib-metrics plot (ALL cells)...")

# Filter to ALL cells only (main metric)
scib_all <- scib_metrics %>%
  filter(celltype == "ALL") %>%
  pivot_longer(cols = c(silhouette_batch, silhouette_label),
               names_to = "metric", values_to = "score") %>%
  mutate(
    method = factor(method, levels = METHOD_ORDER),
    metric = case_when(
      metric == "silhouette_batch" ~ "Batch Correction",
      metric == "silhouette_label" ~ "Bio Conservation"
    ),
    metric = factor(metric, levels = c("Batch Correction", "Bio Conservation"))
  )

p_scib <- ggplot(scib_all, aes(x = method, y = score, fill = method)) +
  geom_col(alpha = 0.9, width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", score)), vjust = -0.5, size = 3.5) +
  facet_wrap(~metric, scales = "free_y") +
  scale_fill_manual(values = METHOD_COLORS) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(
    title = "scib-metrics: Batch Correction vs Bio Conservation",
    subtitle = "All 93,748 cells (higher = better)",
    x = NULL,
    y = "Score"
  ) +
  theme_bw(base_size = 12) +
  theme(
    legend.position = "none",
    strip.background = element_rect(fill = "gray95"),
    strip.text = element_text(face = "bold"),
    plot.title = element_text(face = "bold"),
    panel.grid.major.x = element_blank()
  )

ggsave(file.path(FIGURES_DIR, "fig03_scib_metrics.pdf"), p_scib,
       width = 8, height = 5)
ggsave(file.path(FIGURES_DIR, "fig03_scib_metrics.png"), p_scib,
       width = 8, height = 5, dpi = 150)
message("Saved: fig03_scib_metrics.pdf/png")

# ==============================================================================
# Figure 3b: scib-metrics by cell type (supplementary)
# ==============================================================================
message("Creating scib-metrics by cell type plot...")

scib_by_ct <- scib_metrics %>%
  filter(celltype != "ALL") %>%
  pivot_longer(cols = c(silhouette_batch, silhouette_label),
               names_to = "metric", values_to = "score") %>%
  mutate(
    method = factor(method, levels = METHOD_ORDER),
    metric = case_when(
      metric == "silhouette_batch" ~ "Batch Correction",
      metric == "silhouette_label" ~ "Bio Conservation"
    ),
    metric = factor(metric, levels = c("Batch Correction", "Bio Conservation"))
  )

p_scib_ct <- ggplot(scib_by_ct, aes(x = method, y = score, fill = method)) +
  geom_col(alpha = 0.9, width = 0.7, position = position_dodge()) +
  facet_grid(celltype ~ metric, scales = "free_y") +
  scale_fill_manual(values = METHOD_COLORS) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(
    title = "scib-metrics by Cell Type",
    subtitle = "Higher = better",
    x = NULL,
    y = "Score"
  ) +
  theme_bw(base_size = 12) +
  theme(
    legend.position = "none",
    strip.background = element_rect(fill = "gray95"),
    strip.text = element_text(face = "bold"),
    plot.title = element_text(face = "bold"),
    panel.grid.major.x = element_blank()
  )

ggsave(file.path(FIGURES_DIR, "fig03b_scib_by_celltype.pdf"), p_scib_ct,
       width = 8, height = 8)
ggsave(file.path(FIGURES_DIR, "fig03b_scib_by_celltype.png"), p_scib_ct,
       width = 8, height = 8, dpi = 150)
message("Saved: fig03b_scib_by_celltype.pdf/png")

# ==============================================================================
# Figure 4: Combined Summary Panel
# ==============================================================================
message("Creating combined summary panel...")

p_combined <- (p_fp | p_scib) +
  plot_annotation(
    title = "Batch Correction Evaluation (COVID-19 Dataset)",
    subtitle = "Null DEG: Healthy(Wilk) vs Healthy(Stephenson) — any significant genes are false positives",
    theme = theme(
      plot.title = element_text(face = "bold", size = 14),
      plot.subtitle = element_text(size = 11, color = "gray30")
    )
  ) +
  plot_layout(widths = c(1, 1.5))

ggsave(file.path(FIGURES_DIR, "fig04_batch_evaluation_summary.pdf"), p_combined,
       width = 14, height = 5)
ggsave(file.path(FIGURES_DIR, "fig04_batch_evaluation_summary.png"), p_combined,
       width = 14, height = 5, dpi = 150)
message("Saved: fig04_batch_evaluation_summary.pdf/png")

# ==============================================================================
# Summary output
# ==============================================================================
message("\n", paste(rep("=", 60), collapse = ""))
message("SUMMARY")
message(paste(rep("=", 60), collapse = ""))

message("\nFalse Positive Rate (Null DEG) - Mean across cell types:")
print(fp_summary_5)

message("\nscib-metrics (ALL cells, higher = better):")
print(scib_all)

message("\nDone!")
