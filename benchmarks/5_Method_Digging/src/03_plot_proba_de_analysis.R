#!/usr/bin/env Rscript
# 03_plot_proba_de_analysis.R
# Visualize proba_de vs effect size relationship

library(tidyverse)
library(patchwork)

# Paths
data_dir <- "benchmarks/5_Method_Digging/data"
output_dir <- "benchmarks/5_Method_Digging/figures"
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# Load data
de_scvi <- read_csv("benchmarks/1_Method_Comparison/results/scenario1/scvi/de_results.csv")
gene_info <- read_csv(file.path(data_dir, "gene_info.csv"))

# Merge
de_scvi <- de_scvi %>%
  left_join(gene_info %>% select(gene, is_de_true = is_de, true_lfc), by = "gene") %>%
  mutate(
    true_de = is_de_true,
    abs_lfc = abs(lfc_mean),
    true_abs_lfc = abs(true_lfc),
    gene_type = ifelse(true_de, "True DE", "Non-DE")
  )

# Theme
theme_set(theme_bw(base_size = 12) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    legend.position = "bottom"
  ))

# Plot 1: proba_de vs |LFC| scatter
p1 <- ggplot(de_scvi, aes(x = abs_lfc, y = proba_de, color = gene_type)) +
  geom_point(alpha = 0.5, size = 1.5) +
  geom_hline(yintercept = 0.9, linetype = "dashed", color = "red") +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = "gray50") +
  scale_color_manual(values = c("True DE" = "#E41A1C", "Non-DE" = "#377EB8")) +
  labs(
    x = "|Estimated LFC|",
    y = "proba_de",
    title = "scVI: proba_de vs Effect Size",
    color = "Gene Type"
  ) +
  annotate("text", x = 1.5, y = 0.92, label = "proba_de = 0.9", color = "red", size = 3)

# Plot 2: proba_de distribution by gene type
p2 <- ggplot(de_scvi, aes(x = proba_de, fill = gene_type)) +
  geom_histogram(bins = 50, alpha = 0.7, position = "identity") +
  geom_vline(xintercept = 0.5, linetype = "dashed") +
  geom_vline(xintercept = 0.9, linetype = "dashed", color = "red") +
  scale_fill_manual(values = c("True DE" = "#E41A1C", "Non-DE" = "#377EB8")) +
  labs(
    x = "proba_de",
    y = "Count",
    title = "proba_de Distribution",
    fill = "Gene Type"
  )

# Plot 3: Recall at different thresholds (for True DE only)
threshold_df <- read_csv(file.path(data_dir, "proba_de_threshold_analysis.csv")) %>%
  filter(lfc_thresh == 0) %>%
  mutate(
    proba_label = as.factor(proba_thresh)
  )

p3 <- ggplot(threshold_df, aes(x = 1 - Precision, y = Recall)) +
  geom_path(color = "#377EB8", linewidth = 1) +
  geom_point(aes(size = F1), color = "#E41A1C") +
  geom_text(aes(label = proba_thresh), vjust = -1, size = 3) +
  scale_x_continuous(limits = c(0, 0.02)) +
  labs(
    x = "False Positive Rate (1 - Precision)",
    y = "True Positive Rate (Recall)",
    title = "ROC-like Curve (proba_de threshold)",
    size = "F1 Score"
  )

# Plot 4: Recall by effect size bin
true_de <- de_scvi %>% filter(true_de)
true_de$lfc_bin <- cut(
  true_de$true_abs_lfc,
  breaks = c(0, 0.5, 1, 1.5, 2, Inf),
  labels = c("0-0.5", "0.5-1", "1-1.5", "1.5-2", "2+")
)

recall_by_bin <- true_de %>%
  group_by(lfc_bin) %>%
  summarise(
    n = n(),
    mean_proba_de = mean(proba_de),
    recall_0.5 = mean(proba_de >= 0.5),
    recall_0.9 = mean(proba_de >= 0.9),
    .groups = "drop"
  ) %>%
  pivot_longer(
    cols = c(recall_0.5, recall_0.9),
    names_to = "threshold",
    values_to = "recall"
  ) %>%
  mutate(
    threshold = recode(threshold,
      "recall_0.5" = "proba_de ≥ 0.5",
      "recall_0.9" = "proba_de ≥ 0.9"
    )
  )

p4 <- ggplot(recall_by_bin, aes(x = lfc_bin, y = recall, fill = threshold)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  scale_fill_manual(values = c("proba_de ≥ 0.5" = "#377EB8", "proba_de ≥ 0.9" = "#E41A1C")) +
  scale_y_continuous(labels = scales::percent) +
  labs(
    x = "True |LFC| Range",
    y = "Recall",
    title = "Recall by Effect Size",
    fill = "Threshold"
  )

# Combine
combined <- (p1 | p2) / (p4 | p3) +
  plot_annotation(
    title = "Why scVI's differential_expression() Has Low F1 Score",
    subtitle = "proba_de is strongly correlated with effect size (r = 0.84)",
    theme = theme(
      plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
      plot.subtitle = element_text(hjust = 0.5, size = 11)
    )
  )

# Save
ggsave(
  file.path(output_dir, "fig01_proba_de_analysis.png"),
  combined,
  width = 12, height = 10, dpi = 150
)

ggsave(
  file.path(output_dir, "fig01_proba_de_analysis.pdf"),
  combined,
  width = 12, height = 10
)

cat("Saved: fig01_proba_de_analysis.png/pdf\n")
