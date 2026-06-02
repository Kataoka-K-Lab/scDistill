# ==============================================================================
# 07_celltype_covid.R - Cell type specific COVID gene analysis
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Creating cell type specific COVID gene analysis...")

# ------------------------------------------------------------------------------
# Data preparation
# ------------------------------------------------------------------------------
all_de <- load_all_de()

# COVID signature genes with categories
COVID_GENES_ISG <- c(
  "IFI27", "IFI44L", "IFI44", "IFIT1", "IFIT2", "IFIT3",
  "ISG15", "ISG20", "MX1", "MX2", "OAS1", "OAS2", "OAS3",
  "RSAD2", "EPSTI1", "LY6E", "USP18"
)

COVID_GENES_MONOCYTE <- c(
  "S100A8", "S100A9", "S100A12",
  "CD14", "FCGR1A", "FCGR1B", "SIGLEC1"
)

COVID_GENES_CYTOKINE <- c(
  "IL1B", "CXCL10", "CCL2", "CCL7"
)

ALL_COVID <- c(COVID_GENES_ISG, COVID_GENES_MONOCYTE, COVID_GENES_CYTOKINE)

# ------------------------------------------------------------------------------
# Calculate COVID gene detection per celltype and method
# ------------------------------------------------------------------------------
covid_detection <- all_de %>%
  filter(gene %in% ALL_COVID) %>%
  mutate(
    gene_category = case_when(
      gene %in% COVID_GENES_ISG ~ "IFN Response",
      gene %in% COVID_GENES_MONOCYTE ~ "Monocyte Marker",
      gene %in% COVID_GENES_CYTOKINE ~ "Cytokine",
      TRUE ~ "Other"
    )
  ) %>%
  group_by(method, method_label, celltype, celltype_label, gene, gene_category) %>%
  summarize(
    is_detected = any(is_de, na.rm = TRUE),
    .groups = "drop"
  )

# Summarize by celltype and method
detection_summary <- covid_detection %>%
  group_by(method, method_label, celltype, celltype_label, gene_category) %>%
  summarize(
    n_detected = sum(is_detected),
    n_total = n(),
    pct = 100 * n_detected / n_total,
    .groups = "drop"
  )

# ------------------------------------------------------------------------------
# Fig 1: Heatmap of COVID gene detection by celltype
# ------------------------------------------------------------------------------
heatmap_data <- covid_detection %>%
  mutate(
    detected = ifelse(is_detected, 1, 0),
    gene = factor(gene, levels = c(COVID_GENES_ISG, COVID_GENES_MONOCYTE, COVID_GENES_CYTOKINE))
  )

# Create separate heatmaps for each method
p_heatmap <- ggplot(heatmap_data, aes(x = celltype_label, y = gene, fill = factor(detected))) +
  geom_tile(color = "white", linewidth = 0.3) +
  facet_wrap(~method_label, nrow = 1) +
  scale_fill_manual(
    values = c("0" = "#F0F0F0", "1" = "#E64B35"),
    labels = c("Not detected", "Detected"),
    name = NULL
  ) +
  labs(
    title = "COVID Gene Detection by Cell Type",
    x = NULL,
    y = NULL
  ) +
  theme_covid() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    axis.text.y = element_text(size = 8),
    strip.text = element_text(face = "bold", size = 11),
    legend.position = "bottom"
  )

save_plot(p_heatmap, "fig06a_covid_heatmap_celltype", width = 12, height = 10)

# ------------------------------------------------------------------------------
# Fig 2: Focus on problematic detections - Monocyte markers in non-monocytes
# ------------------------------------------------------------------------------
# This is the key insight: Raw detects monocyte markers in T/B cells (false positive)
# scDistill does not

mono_marker_detection <- covid_detection %>%
  filter(gene_category == "Monocyte Marker") %>%
  filter(celltype != "Monocyte") %>%  # Focus on non-monocyte cells
  group_by(method, method_label, celltype_label) %>%
  summarize(
    n_detected = sum(is_detected),
    n_total = n(),
    pct = 100 * n_detected / n_total,
    genes = paste(gene[is_detected], collapse = ", "),
    .groups = "drop"
  )

p_mono_markers <- ggplot(mono_marker_detection, aes(x = celltype_label, y = n_detected, fill = method)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  geom_text(aes(label = n_detected),
            position = position_dodge(width = 0.8),
            vjust = -0.3, size = 3.5, fontface = "bold") +
  scale_fill_manual(values = METHOD_COLORS, labels = METHOD_LABELS, name = NULL) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(
    title = "False Positives: Monocyte Markers in Non-Monocyte Cells",
    subtitle = "CD14, FCGR1A/B, S100A8/A9/A12, SIGLEC1 should NOT be DE in T/B/NK cells",
    x = NULL,
    y = "Number of Monocyte Markers Detected"
  ) +
  theme_covid() +
  theme(
    plot.title = element_text(size = 12, face = "bold"),
    axis.text.x = element_text(size = 11, face = "bold")
  )

save_plot(p_mono_markers, "fig06b_monocyte_markers_false_positive", width = 8, height = 5)

# ------------------------------------------------------------------------------
# Fig 3: IFN response genes - should be detected in all cell types
# ------------------------------------------------------------------------------
ifn_detection <- covid_detection %>%
  filter(gene_category == "IFN Response") %>%
  group_by(method, method_label, celltype_label) %>%
  summarize(
    n_detected = sum(is_detected),
    n_total = n(),
    pct = 100 * n_detected / n_total,
    .groups = "drop"
  )

p_ifn <- ggplot(ifn_detection, aes(x = celltype_label, y = pct, fill = method)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  geom_text(aes(label = paste0(n_detected, "/", n_total)),
            position = position_dodge(width = 0.8),
            vjust = -0.3, size = 3, fontface = "bold") +
  scale_fill_manual(values = METHOD_COLORS, labels = METHOD_LABELS, name = NULL) +
  scale_y_continuous(limits = c(0, 105), expand = c(0, 0)) +
  labs(
    title = "IFN Response Gene Detection",
    subtitle = "ISGs (17 genes) - Expected in all COVID-infected cells",
    x = NULL,
    y = "Detection Rate (%)"
  ) +
  theme_covid() +
  theme(
    plot.title = element_text(size = 12, face = "bold"),
    axis.text.x = element_text(size = 11, face = "bold")
  )

save_plot(p_ifn, "fig06c_ifn_response_detection", width = 8, height = 5)

# ------------------------------------------------------------------------------
# Fig 4: Summary comparison - True vs False positives
# ------------------------------------------------------------------------------
# True positive: IFN genes in any cell type + Monocyte markers in Monocyte only
# False positive: Monocyte markers in non-monocyte cells

summary_fp <- all_de %>%
  filter(gene %in% ALL_COVID, is_de == TRUE) %>%
  mutate(
    gene_category = case_when(
      gene %in% COVID_GENES_ISG ~ "IFN Response",
      gene %in% COVID_GENES_MONOCYTE ~ "Monocyte Marker",
      gene %in% COVID_GENES_CYTOKINE ~ "Cytokine",
      TRUE ~ "Other"
    ),
    is_appropriate = case_when(
      gene_category == "IFN Response" ~ TRUE,  # IFN genes appropriate in all cells
      gene_category == "Cytokine" ~ TRUE,  # Cytokines appropriate in all cells
      gene_category == "Monocyte Marker" & celltype == "Monocyte" ~ TRUE,  # Mono markers only in Monocyte
      TRUE ~ FALSE  # Monocyte markers in other cells = false positive
    )
  ) %>%
  group_by(method, method_label) %>%
  summarize(
    n_appropriate = sum(is_appropriate),
    n_inappropriate = sum(!is_appropriate),
    n_total = n(),
    .groups = "drop"
  ) %>%
  pivot_longer(
    cols = c(n_appropriate, n_inappropriate),
    names_to = "type",
    values_to = "count"
  ) %>%
  mutate(
    type = factor(type,
                  levels = c("n_inappropriate", "n_appropriate"),
                  labels = c("Inappropriate (FP)", "Appropriate (TP)"))
  )

p_summary <- ggplot(summary_fp, aes(x = method_label, y = count, fill = type)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = count),
            position = position_stack(vjust = 0.5),
            color = "white", fontface = "bold", size = 4) +
  scale_fill_manual(
    values = c("Inappropriate (FP)" = "#AAAAAA", "Appropriate (TP)" = "#E64B35"),
    name = NULL
  ) +
  labs(
    title = "COVID Gene Detection Quality",
    subtitle = "Appropriate = IFN/Cytokine in all cells + Monocyte markers in Monocyte only",
    x = NULL,
    y = "Number of Detections"
  ) +
  theme_covid() +
  theme(
    plot.title = element_text(size = 12, face = "bold"),
    axis.text.x = element_text(size = 11, face = "bold"),
    legend.position = "bottom"
  )

save_plot(p_summary, "fig06d_detection_quality", width = 6, height = 5)

# ------------------------------------------------------------------------------
# Combined figure
# ------------------------------------------------------------------------------
combined <- (p_heatmap) /
            (p_mono_markers | p_ifn) /
            p_summary +
  plot_layout(heights = c(2, 1, 1)) +
  plot_annotation(
    title = "scDistill Avoids Cell Type-Inappropriate COVID Gene Detection",
    theme = theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 14))
  )

save_plot(combined, "fig06_celltype_covid_analysis", width = 14, height = 16)

# ------------------------------------------------------------------------------
# Print summary statistics
# ------------------------------------------------------------------------------
message("\n=== Summary Statistics ===")

# Detail of inappropriate detections
inappropriate <- all_de %>%
  filter(gene %in% COVID_GENES_MONOCYTE, is_de == TRUE, celltype != "Monocyte") %>%
  group_by(method, celltype, gene) %>%
  summarize(n = n(), .groups = "drop")

message("\nMonocyte markers detected in non-monocyte cells (should be 0):")
for (m in METHODS) {
  inapp <- inappropriate %>% filter(method == m)
  message(sprintf("  %s: %d detections in %d cell-gene combinations",
                  METHOD_LABELS[m], nrow(inapp), sum(inapp$n)))
  if (nrow(inapp) > 0) {
    for (i in 1:nrow(inapp)) {
      message(sprintf("    - %s: %s", inapp$celltype[i], inapp$gene[i]))
    }
  }
}

message("\nDone!")
