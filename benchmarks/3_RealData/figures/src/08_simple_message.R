# ==============================================================================
# 08_simple_message.R - Simple, clear message figure
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Creating simple message figure...")

# ------------------------------------------------------------------------------
# Data preparation
# ------------------------------------------------------------------------------
all_de <- load_all_de()

# COVID signature genes
COVID_GENES_ISG <- c(
  "IFI27", "IFI44L", "IFI44", "IFIT1", "IFIT2", "IFIT3",
  "ISG15", "ISG20", "MX1", "MX2", "OAS1", "OAS2", "OAS3",
  "RSAD2", "EPSTI1", "LY6E", "USP18"
)

COVID_GENES_MONOCYTE <- c(
  "S100A8", "S100A9", "S100A12",
  "CD14", "FCGR1A", "FCGR1B", "SIGLEC1"
)

COVID_GENES_CYTOKINE <- c("IL1B", "CXCL10", "CCL2", "CCL7")

ALL_COVID <- c(COVID_GENES_ISG, COVID_GENES_MONOCYTE, COVID_GENES_CYTOKINE)

# ------------------------------------------------------------------------------
# Calculate key metrics
# ------------------------------------------------------------------------------

# 1. Total DE genes per method (Monocyte only - most relevant)
de_summary <- all_de %>%
  filter(celltype == "Monocyte", is_de == TRUE) %>%
  group_by(method, method_label) %>%
  summarize(
    n_total_de = n_distinct(gene),
    n_covid = sum(gene %in% ALL_COVID),
    .groups = "drop"
  ) %>%
  mutate(
    n_non_covid = n_total_de - n_covid,
    covid_pct = 100 * n_covid / n_total_de
  )

# 2. Inappropriate detections (monocyte markers in non-monocyte cells)
inappropriate <- all_de %>%
  filter(gene %in% COVID_GENES_MONOCYTE, is_de == TRUE, celltype != "Monocyte") %>%
  group_by(method, method_label) %>%
  summarize(
    n_inappropriate = n(),
    .groups = "drop"
  )

# 3. COVID gene coverage (how many of 28 genes detected across all celltypes)
coverage <- all_de %>%
  filter(gene %in% ALL_COVID, is_de == TRUE) %>%
  group_by(method, method_label) %>%
  summarize(
    n_covid_detected = n_distinct(gene),
    .groups = "drop"
  ) %>%
  mutate(
    coverage_pct = 100 * n_covid_detected / length(ALL_COVID)
  )

# Merge all
summary_data <- de_summary %>%
  left_join(inappropriate, by = c("method", "method_label")) %>%
  left_join(coverage, by = c("method", "method_label")) %>%
  mutate(
    n_inappropriate = replace_na(n_inappropriate, 0),
    method_label = factor(method_label, levels = METHOD_LABELS)
  )

print(summary_data)

# ------------------------------------------------------------------------------
# Figure 1: Simple 3-bar comparison
# ------------------------------------------------------------------------------
# Key metrics to show:
# - COVID gene coverage (sensitivity)
# - Total DE genes (specificity proxy - fewer = more specific)
# - False positive rate (inappropriate detections)

# Create a simple dot plot
metric_data <- summary_data %>%
  select(method, method_label, n_total_de, n_covid_detected, n_inappropriate) %>%
  pivot_longer(
    cols = c(n_total_de, n_covid_detected, n_inappropriate),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric = factor(metric,
                    levels = c("n_covid_detected", "n_total_de", "n_inappropriate"),
                    labels = c("COVID Genes Detected\n(out of 28)",
                               "Total DE Genes\n(Monocyte)",
                               "False Positives\n(Mono markers in T/B/NK)"))
  )

p_metrics <- ggplot(metric_data, aes(x = method_label, y = value, fill = method)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = value), vjust = -0.3, fontface = "bold", size = 4) +
  facet_wrap(~metric, scales = "free_y", nrow = 1) +
  scale_fill_manual(values = METHOD_COLORS, guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(
    title = "Method Comparison: COVID Real Data",
    x = NULL,
    y = NULL
  ) +
  theme_covid() +
  theme(
    strip.text = element_text(size = 10, face = "bold"),
    axis.text.x = element_text(size = 11, face = "bold", angle = 0),
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5)
  )

save_plot(p_metrics, "fig07a_simple_comparison", width = 10, height = 5)

# ------------------------------------------------------------------------------
# Figure 2: Precision vs Sensitivity scatter
# ------------------------------------------------------------------------------
scatter_data <- summary_data %>%
  mutate(
    sensitivity = 100 * n_covid_detected / length(ALL_COVID),
    precision_proxy = 100 - (100 * n_inappropriate / 30),  # 30 = rough estimate of total possible FP
    size_inv = 1 / log10(n_total_de + 1)  # Smaller DE count = larger point
  )

p_scatter <- ggplot(scatter_data, aes(x = n_inappropriate, y = n_covid_detected)) +
  geom_point(aes(color = method, size = n_total_de), alpha = 0.8) +
  geom_text_repel(aes(label = method_label, color = method),
                  fontface = "bold", size = 5, nudge_y = 1) +
  scale_color_manual(values = METHOD_COLORS, guide = "none") +
  scale_size_continuous(range = c(8, 20), name = "Total DE Genes") +
  scale_x_continuous(limits = c(-1, max(scatter_data$n_inappropriate) + 3)) +
  scale_y_continuous(limits = c(0, 30)) +
  labs(
    title = "Trade-off: COVID Detection vs False Positives",
    x = "False Positives (Monocyte markers in wrong cells)",
    y = "COVID Genes Detected (out of 28)"
  ) +
  theme_covid() +
  theme(
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    legend.position = "right"
  ) +
  # Add annotation for ideal corner
 annotate("text", x = 0, y = 28, label = "Ideal", color = "#00A087", fontface = "bold", size = 4)

save_plot(p_scatter, "fig07b_tradeoff_scatter", width = 8, height = 6)

# ------------------------------------------------------------------------------
# Figure 3: Simple stacked bar - what's in each method's DE?
# ------------------------------------------------------------------------------
composition_data <- all_de %>%
  filter(celltype == "Monocyte", is_de == TRUE) %>%
  mutate(
    gene_type = case_when(
      gene %in% ALL_COVID ~ "COVID Gene",
      TRUE ~ "Other Gene"
    )
  ) %>%
  group_by(method, method_label, gene_type) %>%
  summarize(n = n_distinct(gene), .groups = "drop") %>%
  mutate(
    gene_type = factor(gene_type, levels = c("Other Gene", "COVID Gene")),
    method_label = factor(method_label, levels = METHOD_LABELS)
  )

p_composition <- ggplot(composition_data, aes(x = method_label, y = n, fill = gene_type)) +
  geom_col(width = 0.6) +
  geom_text(data = composition_data %>% filter(gene_type == "COVID Gene"),
            aes(label = n),
            position = position_stack(vjust = 0.5),
            color = "white", fontface = "bold", size = 5) +
  scale_fill_manual(
    values = c("Other Gene" = "#CCCCCC", "COVID Gene" = "#E64B35"),
    name = NULL
  ) +
  labs(
    title = "DE Gene Composition (Monocyte)",
    subtitle = "COVID genes highlighted in red",
    x = NULL,
    y = "Number of DE Genes"
  ) +
  theme_covid() +
  theme(
    plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
    legend.position = "bottom"
  )

save_plot(p_composition, "fig07c_de_composition", width = 6, height = 5)

# ------------------------------------------------------------------------------
# Figure 4: Key message - one simple bar
# ------------------------------------------------------------------------------
key_message <- data.frame(
  method_label = factor(c("Raw", "scDistill", "scVI"), levels = c("Raw", "scDistill", "scVI")),
  covid_detected = c(26, 26, 18),
  false_positives = c(22, 5, 1),
  total_de_monocyte = c(2152, 1315, 105)
) %>%
  mutate(
    score = covid_detected - false_positives,  # Simple score
    method_color = c("#808080", "#E64B35", "#4DBBD5")
  )

p_key <- ggplot(key_message, aes(x = method_label, y = score, fill = method_label)) +
  geom_col(width = 0.6) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "black") +
  geom_text(aes(label = sprintf("%d - %d = %d", covid_detected, false_positives, score)),
            vjust = -0.3, fontface = "bold", size = 4) +
  scale_fill_manual(values = c("Raw" = "#808080", "scDistill" = "#E64B35", "scVI" = "#4DBBD5"),
                    guide = "none") +
  scale_y_continuous(limits = c(0, 30), expand = c(0, 0)) +
  labs(
    title = "COVID Gene Score",
    subtitle = "COVID Detected - False Positives",
    x = NULL,
    y = "Score"
  ) +
  theme_covid() +
  theme(
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    axis.text.x = element_text(size = 12, face = "bold")
  )

save_plot(p_key, "fig07d_covid_score", width = 5, height = 5)

# ------------------------------------------------------------------------------
# Combined summary figure
# ------------------------------------------------------------------------------
combined <- (p_metrics) /
            (p_composition | p_scatter) +
  plot_layout(heights = c(1, 1.2)) +
  plot_annotation(
    title = "scDistill: High COVID Detection + Low False Positives",
    theme = theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 16))
  )

save_plot(combined, "fig07_simple_message", width = 12, height = 10)

message("Done!")
