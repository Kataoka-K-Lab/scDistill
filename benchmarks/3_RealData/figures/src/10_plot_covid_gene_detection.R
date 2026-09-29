# ==============================================================================
# 10_plot_covid_gene_detection.R - COVID gene detection benchmark figures
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))
library(gt)

OUTPUT_DIR <- file.path(FIGURES_DIR, "main")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

DETECTION_DIR <- file.path(RESULTS_DIR, "covid_gene_detection")

# ------------------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------------------
message("Loading COVID gene detection results...")

detection <- read_csv(file.path(DETECTION_DIR, "detection_summary.csv"),
                      show_col_types = FALSE)
gene_ranks <- read_csv(file.path(DETECTION_DIR, "gene_ranks.csv"),
                       show_col_types = FALSE)

# Ensure factor ordering
method_order <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")
ct_order <- c(CELLTYPES, "Average")

detection <- detection %>%
  mutate(
    method_label = factor(method_label, levels = method_order),
    celltype = factor(celltype, levels = ct_order)
  )

gene_ranks <- gene_ranks %>%
  mutate(
    method_label = factor(method_label, levels = method_order),
    celltype = factor(celltype, levels = CELLTYPES)
  )

# ==============================================================================
# 1. Recall Heatmap
# ==============================================================================
message("Creating recall heatmap...")

heatmap_data <- detection %>%
  mutate(
    celltype_display = ifelse(
      celltype %in% names(CELLTYPE_LABELS),
      CELLTYPE_LABELS[as.character(celltype)],
      as.character(celltype)
    ),
    celltype_display = factor(celltype_display, levels = c(CELLTYPE_LABELS, "Average")),
    is_avg = celltype == "Average",
    pct_label = sprintf("%.0f%%", recall * 100),
    # Per-cell-type rows show detected/total; the Average row is the macro-mean of
    # the per-cell-type recalls (not a pooled fraction), so label it as such to avoid
    # a percentage-vs-fraction mismatch.
    count_label = ifelse(celltype == "Average", "",
                         sprintf("%d/%d", n_detected, n_covid_genes)),
    # Adaptive text color: white on dark tiles, dark on light tiles
    text_color = ifelse(recall * 100 > 70, "white", "grey20")
  )

p_recall <- heatmap_data %>%
  ggplot(aes(x = method_label, y = celltype_display, fill = recall * 100)) +
  geom_tile(color = "white", linewidth = 2) +
  # Percentage (large, bold)
  geom_text(data = function(df) df[!df$is_avg, ],
            aes(label = pct_label, color = text_color),
            size = 5, fontface = "bold", vjust = -0.1) +
  # Average row has no fraction below, so vertically center its percentage
  geom_text(data = function(df) df[df$is_avg, ],
            aes(label = pct_label, color = text_color),
            size = 5, fontface = "bold", vjust = 0.5) +
  # Count (smaller, below)
  geom_text(aes(label = count_label, color = text_color),
            size = 3, vjust = 1.5) +
  scale_color_identity() +
  scale_fill_gradient2(
    low = "#FFF5F0", mid = "#FC9272", high = "#A50F15",
    midpoint = 50, limits = c(0, 100),
    name = "Recall (%)",
    guide = guide_colorbar(barwidth = 1, barheight = 8)
  ) +
  # Separator line above Average row
  geom_hline(yintercept = 1.5, color = "grey40", linewidth = 0.8) +
  scale_y_discrete(limits = rev) +
  labs(
    title = NULL,
    subtitle = NULL,
    x = NULL, y = NULL
  ) +
  theme_covid(base_size = 12) +
  theme(
    panel.grid = element_blank(),
    panel.border = element_blank(),
    axis.ticks = element_blank(),
    axis.text.x = element_text(face = "bold", size = 12),
    axis.text.y = element_text(size = 11),
    plot.title = element_text(size = 14),
    plot.subtitle = element_text(size = 9, color = "grey40"),
    legend.position = "left",
    legend.justification = "bottom"
  )

ggsave(file.path(OUTPUT_DIR, "fig_covid_recall.pdf"),
       p_recall, width = fig_dim("fig4d")$w, height = fig_dim("fig4d")$h)
ggsave(file.path(OUTPUT_DIR, "fig_covid_recall.png"),
       p_recall, width = fig_dim("fig4d")$w, height = fig_dim("fig4d")$h, dpi = fig_dim("fig4d")$dpi)
message("Saved: fig_covid_recall.pdf/png")

# ==============================================================================
# 2. Gene Signal Strength: -log10(FDR)
# ==============================================================================
message("Creating gene signal strength plot...")

rank_sig <- gene_ranks %>%
  filter(!is.na(fdr)) %>%
  mutate(
    neg_log10_fdr = -log10(pmax(fdr, 1e-300)),
    celltype_display = CELLTYPE_LABELS[as.character(celltype)],
    celltype_display = factor(celltype_display, levels = CELLTYPE_LABELS)
  )

p_ranks <- rank_sig %>%
  ggplot(aes(x = method_label, y = neg_log10_fdr, color = method_label)) +
  geom_jitter(width = 0.15, height = 0, alpha = 0.6, size = 2) +
  stat_summary(fun = median, geom = "crossbar",
               width = 0.5, linewidth = 0.6, color = "black") +
  scale_color_manual(values = METHOD_COLORS, guide = "none") +
  facet_wrap(~celltype_display, nrow = 1, scales = "free_y") +
  labs(
    title = "COVID Gene Signal Strength",
    subtitle = "Higher = more significant (median shown as crossbar)",
    x = NULL,
    y = expression(-log[10](FDR))
  ) +
  theme_covid() +
  theme(
    axis.text.x = element_text(angle = 30, hjust = 1),
    strip.text = element_text(size = 9)
  )

ggsave(file.path(OUTPUT_DIR, "fig_covid_gene_ranks.pdf"),
       p_ranks, width = 14, height = 5)
ggsave(file.path(OUTPUT_DIR, "fig_covid_gene_ranks.png"),
       p_ranks, width = 14, height = 5, dpi = 300)
message("Saved: fig_covid_gene_ranks.pdf/png")

# ==============================================================================
# 3. GT Table: Supplementary gene-level detection detail
# ==============================================================================
message("Creating supplementary gene-level GT table...")

# Load COVID gene list for annotations
covid_genes_tsv <- read_tsv(
  file.path(here::here("benchmarks/3_RealData/meta/covid_genes.tsv")),
  show_col_types = FALSE
)

# Build per-gene detection matrix (wide format: one row per celltype x gene)
gene_detail <- gene_ranks %>%
  mutate(
    display = case_when(
      is.na(rank) ~ "\u2014",
      is_detected ~ sprintf("%.2f", lfc),
      TRUE ~ sprintf("(%.2f)", lfc)
    )
  ) %>%
  select(celltype, gene, method_label, display) %>%
  pivot_wider(names_from = method_label, values_from = display, values_fill = "\u2014")

# Add detection count
gene_detail <- gene_detail %>%
  left_join(
    gene_ranks %>%
      group_by(celltype, gene) %>%
      summarise(n_detected = sum(is_detected, na.rm = TRUE), .groups = "drop"),
    by = c("celltype", "gene")
  ) %>%
  mutate(
    celltype_display = CELLTYPE_LABELS[as.character(celltype)],
    celltype_display = factor(celltype_display, levels = CELLTYPE_LABELS)
  ) %>%
  arrange(celltype_display, desc(n_detected), gene)

# Select columns dynamically based on available methods
method_cols <- intersect(method_order, names(gene_detail))
tbl_supp <- gene_detail %>%
  select(celltype_display, gene, all_of(method_cols), n_detected) %>%
  gt(groupname_col = "celltype_display") %>%
  tab_header(
    title = md("**Supplementary: COVID Gene Detection Detail**"),
    subtitle = md("LFC shown for detected genes. Parentheses = present but below threshold. \u2014 = not in DE output.")
  ) %>%
  cols_label(
    gene = "Gene",
    n_detected = "# Methods"
  ) %>%
  # Color by detection count
  tab_style(
    style = cell_fill(color = "#E8F5E9"),
    locations = cells_body(rows = n_detected >= 4)
  ) %>%
  tab_style(
    style = cell_fill(color = "#C8E6C9"),
    locations = cells_body(rows = n_detected == 3)
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFF3E0"),
    locations = cells_body(rows = n_detected == 2)
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFEBEE"),
    locations = cells_body(rows = n_detected == 1)
  ) %>%
  tab_style(
    style = cell_fill(color = "#F5F5F5"),
    locations = cells_body(rows = n_detected == 0)
  ) %>%
  tab_style(
    style = cell_text(weight = "bold"),
    locations = cells_body(columns = gene)
  ) %>%
  tab_options(
    table.font.size = px(11),
    heading.title.font.size = px(14),
    row_group.font.weight = "bold"
  ) %>%
  tab_footnote(
    footnote = "Dark green = 4+ methods; Green = 3; Orange = 2; Pink = 1; Gray = 0",
    locations = cells_column_labels(columns = n_detected)
  )

gtsave(tbl_supp, file.path(OUTPUT_DIR, "fig_gt_covid_detection.pdf"))
gtsave(tbl_supp, file.path(OUTPUT_DIR, "fig_gt_covid_detection.html"))
message("Saved: fig_gt_covid_detection.pdf/html")

message("\nAll COVID gene detection figures complete!")
