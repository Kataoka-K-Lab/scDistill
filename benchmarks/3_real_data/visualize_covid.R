#!/usr/bin/env Rscript
# COVID-19 PBMC Benchmark Visualization
# scDistill vs scVI comparison

# ============================================================
# Setup
# ============================================================
if (!require("pak", quietly = TRUE)) {
  install.packages("pak")
}

packages <- c(
  "tidyverse", "ggplot2", "pheatmap", "ggrepel",
  "ggvenn", "patchwork", "RColorBrewer", "viridis",
  "scales", "gridExtra", "grid", "gt", "ggsci"
)

for (pkg in packages) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
    pak::pkg_install(pkg)
    library(pkg, character.only = TRUE)
  }
}

# Define method colors using ggsci NPG palette
# NPG (Nature Publishing Group) palette provides distinguishable colors
npg_colors <- pal_npg("nrc")(10)
method_colors <- c(
 "scDistill" = npg_colors[1],  # Red-ish
 "scVI" = npg_colors[2]        # Blue-ish
)

# Condition colors (for UMAP: covid vs healthy)
condition_colors <- c(
  "covid" = npg_colors[4],     # Green-ish
  "healthy" = npg_colors[3]    # Orange-ish
)

# Paths
results_dir <- "benchmarks/3_real_data/results/comparison_covid"
viz_dir <- file.path(results_dir, "visualization")
fig_dir <- file.path(results_dir, "figures_r")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

# Theme
theme_set(theme_bw(base_size = 12))

cat("=== COVID-19 Benchmark Visualization ===\n\n")

# ============================================================
# 1. Heatmap: Top DE Genes - Separate plots for scDistill and scVI
# ============================================================
cat("[1/8] Creating DE heatmaps (separate for each method)...\n")

# Load separate heatmap data
heatmap_scdistill <- read_csv(file.path(viz_dir, "heatmap_scdistill.csv"), show_col_types = FALSE)
heatmap_scvi <- read_csv(file.path(viz_dir, "heatmap_scvi.csv"), show_col_types = FALSE)

# scDistill heatmap
heatmap_scdistill <- heatmap_scdistill %>%
  arrange(desc(scDistill_lfc)) %>%
  mutate(gene = factor(gene, levels = rev(gene)))

p1a <- ggplot(heatmap_scdistill, aes(x = "LFC", y = gene, fill = scDistill_lfc)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.2f", scDistill_lfc)), size = 2.5) +
  scale_fill_gradient2(
    low = "#2166AC", mid = "white", high = "#B2182B",
    midpoint = 0, name = "Log2 FC",
    limits = c(-2, 3), oob = scales::squish
  ) +
  labs(
    title = "scDistill",
    subtitle = "Top 20 Up + Top 20 Down",
    x = "", y = ""
  ) +
  theme(
    axis.text.y = element_text(size = 7),
    axis.text.x = element_blank(),
    axis.ticks.x = element_blank(),
    legend.position = "right"
  )

# scVI heatmap
heatmap_scvi <- heatmap_scvi %>%
  arrange(desc(scVI_lfc)) %>%
  mutate(gene = factor(gene, levels = rev(gene)))

p1b <- ggplot(heatmap_scvi, aes(x = "LFC", y = gene, fill = scVI_lfc)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.2f", scVI_lfc)), size = 2.5) +
  scale_fill_gradient2(
    low = "#2166AC", mid = "white", high = "#B2182B",
    midpoint = 0, name = "Log2 FC",
    limits = c(-2, 15), oob = scales::squish
  ) +
  labs(
    title = "scVI",
    subtitle = "Top 20 Up (no Down detected)",
    x = "", y = ""
  ) +
  theme(
    axis.text.y = element_text(size = 7),
    axis.text.x = element_blank(),
    axis.ticks.x = element_blank(),
    legend.position = "right"
  )

# Combine side-by-side
p1 <- p1a | p1b
p1 <- p1 + plot_annotation(
  title = "Top Differentially Expressed Genes",
  subtitle = "COVID vs Healthy (each method's own top DE genes)"
)

ggsave(file.path(fig_dir, "fig1_de_heatmap.pdf"), p1, width = 10, height = 12)
ggsave(file.path(fig_dir, "fig1_de_heatmap.png"), p1, width = 10, height = 12, dpi = 300)

# ============================================================
# 2. Volcano Plot - Side-by-side comparison
# ============================================================
cat("[2/8] Creating volcano plot (comparison)...\n")

volcano_combined <- read_csv(file.path(viz_dir, "volcano_combined.csv"), show_col_types = FALSE)

volcano_combined <- volcano_combined %>%
  mutate(
    significance = case_when(
      is_de & lfc > 0 ~ "Up in COVID",
      is_de & lfc < 0 ~ "Down in COVID",
      TRUE ~ "Not significant"
    ),
    # Label top genes per method
    label = ifelse(
      (abs(lfc) > 2 | `-log10_fdr` > 4) & is_de,
      gene, ""
    ),
    method = factor(method, levels = c("scDistill", "scVI"))
  )

p2 <- ggplot(volcano_combined, aes(x = lfc, y = `-log10_fdr`, color = significance)) +
  geom_point(alpha = 0.5, size = 1) +
  geom_hline(yintercept = -log10(0.05), linetype = "dashed", color = "gray50") +
  geom_vline(xintercept = c(-0.25, 0.25), linetype = "dashed", color = "gray50") +
  geom_text_repel(
    aes(label = label),
    size = 2.5, max.overlaps = 15,
    segment.color = "gray70"
  ) +
  scale_color_manual(
    values = c("Up in COVID" = "#B2182B", "Down in COVID" = "#2166AC", "Not significant" = "gray70"),
    name = ""
  ) +
  facet_wrap(~method, scales = "free_x") +
  labs(
    title = "Volcano Plot Comparison: scDistill vs scVI",
    subtitle = "COVID vs Healthy (Wilk + Stephenson cohorts)",
    x = "Log2 Fold Change (COVID / Healthy)",
    y = "-log10(FDR)"
  ) +
  theme(
    legend.position = "top",
    strip.text = element_text(size = 12, face = "bold")
  )

ggsave(file.path(fig_dir, "fig2_volcano.pdf"), p2, width = 14, height = 6)
ggsave(file.path(fig_dir, "fig2_volcano.png"), p2, width = 14, height = 6, dpi = 300)

# ============================================================
# 3. Artifact Genes Heatmap - Side-by-side comparison
# ============================================================
cat("[3/8] Creating artifact genes heatmap (comparison)...\n")

artifact_compare <- read_csv(file.path(viz_dir, "artifact_comparison.csv"), show_col_types = FALSE)

# Sort by category and scVI LFC (to show extreme values)
artifact_compare <- artifact_compare %>%
  arrange(category, desc(scVI_lfc)) %>%
  mutate(gene = factor(gene, levels = unique(gene)))

# Reshape to long format for side-by-side comparison
artifact_long <- artifact_compare %>%
  pivot_longer(cols = c(scDistill_lfc, scVI_lfc),
               names_to = "method", values_to = "lfc") %>%
  mutate(
    method = gsub("_lfc", "", method),
    method = factor(method, levels = c("scDistill", "scVI"))
  )

p3 <- ggplot(artifact_long, aes(x = method, y = gene, fill = lfc)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.2f", lfc)), size = 2.5) +
  scale_fill_gradient2(
    low = "#2166AC", mid = "white", high = "#B2182B",
    midpoint = 0, name = "LFC",
    limits = c(-1, 6), oob = scales::squish
  ) +
  facet_wrap(~category, scales = "free_y", ncol = 1) +
  labs(
    title = "Potential Artifact Genes: scDistill vs scVI",
    subtitle = "scDistill shows dampened LFC for artifact genes (Hemoglobin, Cell Cycle, Immunoglobulin)",
    x = "", y = ""
  ) +
  theme(
    axis.text.x = element_text(size = 10, face = "bold"),
    axis.text.y = element_text(size = 8),
    strip.text = element_text(size = 10, face = "bold")
  )

ggsave(file.path(fig_dir, "fig3_artifact_genes.pdf"), p3, width = 8, height = 14)
ggsave(file.path(fig_dir, "fig3_artifact_genes.png"), p3, width = 8, height = 14, dpi = 300)

# ============================================================
# 4. Venn Diagram (Up and Down)
# ============================================================
cat("[4/8] Creating Venn diagrams...\n")

venn <- read_csv(file.path(viz_dir, "venn_data.csv"), show_col_types = FALSE)

# Overall DE genes Venn
venn_overall <- list(
  scDistill = venn$gene[venn$scDistill],
  scVI = venn$gene[venn$scVI]
)

p4a <- ggvenn(
  venn_overall,
  fill_color = unname(method_colors),
  stroke_size = 0.5,
  set_name_size = 5,
  text_size = 4
) +
  labs(title = "DE Genes: scDistill vs scVI")

# Up genes Venn
venn_up <- list(
  `scDistill (Up)` = venn$gene[venn$scDistill_up],
  `scVI (Up)` = venn$gene[venn$scVI_up]
)

p4b <- ggvenn(
  venn_up,
  fill_color = unname(method_colors),
  stroke_size = 0.5,
  set_name_size = 4,
  text_size = 4
) +
  labs(title = "Up-regulated Genes")

# Down genes (scVI has no down genes, so just show scDistill)
n_down_scdistill <- sum(venn$scDistill_down)

p4c <- ggplot() +
  annotate("text", x = 0.5, y = 0.6,
           label = paste0("scDistill Down: ", n_down_scdistill, " genes"),
           size = 6, fontface = "bold") +
  annotate("text", x = 0.5, y = 0.4,
           label = "scVI Down: 0 genes",
           size = 5, color = "gray50") +
  annotate("text", x = 0.5, y = 0.2,
           label = "(scVI detected only up-regulated genes)",
           size = 4, color = "gray50") +
  theme_void() +
  labs(title = "Down-regulated Genes")

p4 <- (p4a | p4b) / p4c +
  plot_annotation(
    title = "Venn Diagram: DE Gene Overlap",
    subtitle = "scDistill detects both up and down genes; scVI only up"
  )

ggsave(file.path(fig_dir, "fig4_venn.pdf"), p4, width = 12, height = 10)
ggsave(file.path(fig_dir, "fig4_venn.png"), p4, width = 12, height = 10, dpi = 300)

# ============================================================
# 5. Gene Tables (using gt) with COVID-19 annotations
# ============================================================
cat("[5/8] Creating gene tables with gt and COVID-19 annotations...\n")

overlap_genes <- read_csv(file.path(viz_dir, "overlap_genes.csv"), show_col_types = FALSE)
scdistill_unique <- read_csv(file.path(viz_dir, "scdistill_unique_table.csv"), show_col_types = FALSE)
scvi_unique <- read_csv(file.path(viz_dir, "scvi_unique_table.csv"), show_col_types = FALSE)

# Load COVID-19 gene annotations
covid_annot <- read_csv(file.path(viz_dir, "covid_gene_annotations.csv"), show_col_types = FALSE)

# Overlap table (top 20)
overlap_top <- overlap_genes %>%
  arrange(desc(abs(lfc))) %>%
  head(20) %>%
  left_join(covid_annot, by = "gene") %>%
  mutate(
    lfc = round(lfc, 2),
    scvi_lfc = round(scvi_lfc, 2),
    fdr = sprintf("%.1e", fdr),
    scvi_bf = round(scvi_bf, 2),
    category = replace_na(category, ""),
    covid_role = replace_na(covid_role, ""),
    reference = replace_na(reference, "")
  ) %>%
  select(Gene = gene,
         `scDistill LFC` = lfc, `scDistill FDR` = fdr,
         `scVI LFC` = scvi_lfc, `scVI BF` = scvi_bf,
         Category = category, `COVID-19 Role` = covid_role, Reference = reference)

# Identify non-COVID-19 related genes
non_covid_keywords <- c("Not a COVID-19 marker", "Potential artifact", "Not directly COVID-19 related", "^$")
overlap_top <- overlap_top %>%
  mutate(is_non_covid = grepl(paste(non_covid_keywords, collapse = "|"), Reference))

gt_overlap <- overlap_top %>%
  gt() %>%
  tab_header(
    title = "Overlapping DE Genes",
    subtitle = "Top 20 genes detected by both methods with COVID-19 literature"
  ) %>%
  tab_spanner(
    label = "scDistill",
    columns = c(`scDistill LFC`, `scDistill FDR`)
  ) %>%
  tab_spanner(
    label = "scVI",
    columns = c(`scVI LFC`, `scVI BF`)
  ) %>%
  tab_spanner(
    label = "COVID-19 Annotation",
    columns = c(Category, `COVID-19 Role`, Reference)
  ) %>%
  # First apply gray background to non-COVID rows (excluding LFC columns)
  tab_style(
    style = cell_fill(color = "#E8E8E8"),
    locations = cells_body(
      columns = c(Gene, `scDistill FDR`, `scVI BF`, Category, `COVID-19 Role`, Reference),
      rows = is_non_covid == TRUE
    )
  ) %>%
  # Then apply LFC coloring (this should override any gray on LFC columns)
  data_color(
    columns = `scDistill LFC`,
    fn = scales::col_numeric(
      palette = c("#2166AC", "white", "#B2182B"),
      domain = c(-3, 0, 3)
    )
  ) %>%
  data_color(
    columns = `scVI LFC`,
    fn = scales::col_numeric(
      palette = c("#2166AC", "white", "#B2182B"),
      domain = c(-10, 0, 10)
    )
  ) %>%
  cols_hide(columns = is_non_covid) %>%
  cols_width(
    Gene ~ px(80),
    `COVID-19 Role` ~ px(200),
    Reference ~ px(180)
  ) %>%
  tab_footnote(
    footnote = "BF = Bayes Factor (log scale, >1 = significant)",
    locations = cells_column_labels(columns = `scVI BF`)
  ) %>%
  tab_footnote(
    footnote = "LFC color: Red = Up in COVID, Blue = Down in COVID. Gray background = Not COVID-19 related",
    locations = cells_column_labels(columns = `scDistill LFC`)
  ) %>%
  tab_options(table.font.size = 9)

# scDistill unique (top 30) with COVID-19 annotations
scdistill_top <- scdistill_unique %>%
  arrange(desc(abs(lfc))) %>%
  head(30) %>%
  left_join(covid_annot, by = "gene") %>%
  mutate(
    lfc = round(lfc, 2),
    fdr = sprintf("%.1e", fdr),
    category = replace_na(category, ""),
    covid_role = replace_na(covid_role, ""),
    reference = replace_na(reference, ""),
    is_non_covid = grepl(paste(non_covid_keywords, collapse = "|"), reference)
  ) %>%
  select(Gene = gene, LFC = lfc, FDR = fdr, Direction = direction,
         Category = category, `COVID-19 Role` = covid_role, Reference = reference, is_non_covid)

gt_scdistill <- scdistill_top %>%
  gt() %>%
  tab_header(
    title = "scDistill-Unique DE Genes",
    subtitle = "Top 30 genes detected only by scDistill (missed by scVI)"
  ) %>%
  tab_spanner(
    label = "COVID-19 Annotation",
    columns = c(Category, `COVID-19 Role`, Reference)
  ) %>%
  # First apply gray background to non-COVID rows (excluding LFC column)
  tab_style(
    style = cell_fill(color = "#E8E8E8"),
    locations = cells_body(
      columns = c(Gene, FDR, Direction, Category, `COVID-19 Role`, Reference),
      rows = is_non_covid == TRUE
    )
  ) %>%
  # Then apply LFC coloring
  data_color(
    columns = LFC,
    fn = scales::col_numeric(
      palette = c("#2166AC", "white", "#B2182B"),
      domain = c(-2, 0, 2)
    )
  ) %>%
  cols_hide(columns = is_non_covid) %>%
  cols_width(
    Gene ~ px(80),
    `COVID-19 Role` ~ px(200),
    Reference ~ px(180)
  ) %>%
  tab_footnote(
    footnote = "LFC color: Red = Up in COVID, Blue = Down in COVID. Gray background = Not COVID-19 related",
    locations = cells_column_labels(columns = LFC)
  ) %>%
  tab_options(table.font.size = 9)

# scVI unique (all) with COVID-19 annotations
scvi_top <- scvi_unique %>%
  arrange(desc(abs(lfc))) %>%
  left_join(covid_annot, by = "gene") %>%
  mutate(
    lfc = round(lfc, 2),
    bayes_factor = round(bayes_factor, 2),
    category = replace_na(category, ""),
    covid_role = replace_na(covid_role, ""),
    reference = replace_na(reference, ""),
    is_non_covid = grepl(paste(non_covid_keywords, collapse = "|"), reference)
  ) %>%
  select(Gene = gene, LFC = lfc, `Bayes Factor` = bayes_factor,
         Category = category, `COVID-19 Role` = covid_role, Reference = reference, is_non_covid)

gt_scvi <- scvi_top %>%
  gt() %>%
  tab_header(
    title = "scVI-Unique DE Genes",
    subtitle = paste0("All ", nrow(scvi_top), " genes detected only by scVI (missed by scDistill)")
  ) %>%
  tab_spanner(
    label = "COVID-19 Annotation",
    columns = c(Category, `COVID-19 Role`, Reference)
  ) %>%
  # First apply gray background to non-COVID rows (excluding LFC column)
  tab_style(
    style = cell_fill(color = "#E8E8E8"),
    locations = cells_body(
      columns = c(Gene, `Bayes Factor`, Category, `COVID-19 Role`, Reference),
      rows = is_non_covid == TRUE
    )
  ) %>%
  # Then apply LFC coloring
  data_color(
    columns = LFC,
    fn = scales::col_numeric(
      palette = c("#2166AC", "white", "#B2182B"),
      domain = c(-15, 0, 15)
    )
  ) %>%
  cols_hide(columns = is_non_covid) %>%
  cols_width(
    Gene ~ px(80),
    `COVID-19 Role` ~ px(200),
    Reference ~ px(180)
  ) %>%
  tab_footnote(
    footnote = "LFC color: Red = Up in COVID, Blue = Down in COVID. Gray background = Not COVID-19 related/Potential artifact",
    locations = cells_column_labels(columns = LFC)
  ) %>%
  tab_options(table.font.size = 9)

# Save as HTML
gtsave(gt_overlap, file.path(fig_dir, "fig5a_overlap_genes.html"))
gtsave(gt_scdistill, file.path(fig_dir, "fig5b_scdistill_unique.html"))
gtsave(gt_scvi, file.path(fig_dir, "fig5c_scvi_unique.html"))

# Try to install and use webshot2 for PDF export
if (!require("webshot2", quietly = TRUE)) {
  tryCatch({
    pak::pkg_install("webshot2")
    library(webshot2)
  }, error = function(e) {
    cat("Note: webshot2 installation failed.\n")
  })
}

# Export to PDF using webshot2
tryCatch({
  gtsave(gt_overlap, file.path(fig_dir, "fig5a_overlap_genes.pdf"))
  gtsave(gt_scdistill, file.path(fig_dir, "fig5b_scdistill_unique.pdf"))
  gtsave(gt_scvi, file.path(fig_dir, "fig5c_scvi_unique.pdf"))
  cat("PDF files saved successfully.\n")
}, error = function(e) {
  cat("Note: PDF export failed. Trying PNG...\n")
  tryCatch({
    gtsave(gt_overlap, file.path(fig_dir, "fig5a_overlap_genes.png"))
    gtsave(gt_scdistill, file.path(fig_dir, "fig5b_scdistill_unique.png"))
    gtsave(gt_scvi, file.path(fig_dir, "fig5c_scvi_unique.png"))
    cat("PNG files saved as fallback.\n")
  }, error = function(e2) {
    cat("Note: Image export requires webshot2/chromote. Only HTML files saved.\n")
  })
})

# ============================================================
# 6. COVID-19 Reference Genes Detection (using gt)
# ============================================================
cat("[6/8] Creating COVID-19 reference genes plot with gt...\n")

covid_ref <- read_csv(file.path(viz_dir, "covid_genes_reference.csv"), show_col_types = FALSE)

# Detection summary by category with percentage
covid_summary <- covid_ref %>%
  group_by(category) %>%
  summarise(
    n_genes = n(),
    scDistill_detected = sum(detected_scDistill),
    scVI_detected = sum(detected_scVI),
    .groups = "drop"
  ) %>%
  mutate(
    scDistill_pct = scDistill_detected / n_genes * 100,
    scVI_pct = scVI_detected / n_genes * 100,
    scDistill_label = paste0(scDistill_detected, "/", n_genes),
    scVI_label = paste0(scVI_detected, "/", n_genes)
  )

# Create heatmap data for categories
heatmap_data <- covid_summary %>%
  select(category, n_genes, scDistill_pct, scVI_pct, scDistill_label, scVI_label) %>%
  pivot_longer(
    cols = c(scDistill_pct, scVI_pct),
    names_to = "method",
    values_to = "pct"
  ) %>%
  mutate(
    method = gsub("_pct", "", method),
    label = ifelse(method == "scDistill",
                   covid_summary$scDistill_label[match(category, covid_summary$category)],
                   covid_summary$scVI_label[match(category, covid_summary$category)])
  )

# Reorder categories by total genes
category_order <- covid_summary %>% arrange(desc(n_genes)) %>% pull(category)
heatmap_data$category <- factor(heatmap_data$category, levels = rev(category_order))

# Heatmap plot with sequential color scale (light gray to dark green)
p6a <- ggplot(heatmap_data, aes(x = method, y = category, fill = pct)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = label), color = "black", size = 4) +
  scale_fill_gradient(
    low = "#F0F0F0", high = "#1A9850",
    limits = c(0, 100),
    name = "Detection\nRate (%)"
  ) +
  labs(
    title = "Detection of Known COVID-19 Genes by Category",
    subtitle = paste0("Based on ", nrow(covid_ref), " literature-validated COVID-19 genes"),
    x = "Method", y = ""
  ) +
  theme(
    axis.text.x = element_text(size = 12),
    axis.text.y = element_text(size = 10),
    panel.grid = element_blank()
  )

# Overall summary bar chart with percentage
overall <- covid_ref %>%
  summarise(
    n_total = n(),
    scDistill_n = sum(detected_scDistill),
    scVI_n = sum(detected_scVI)
  ) %>%
  mutate(
    scDistill_pct = scDistill_n / n_total * 100,
    scVI_pct = scVI_n / n_total * 100
  )

overall_long <- data.frame(
  method = c("scDistill", "scVI"),
  pct = c(overall$scDistill_pct, overall$scVI_pct),
  label = c(paste0(overall$scDistill_n, "/", overall$n_total),
            paste0(overall$scVI_n, "/", overall$n_total))
)

p6b <- ggplot(overall_long, aes(x = method, y = pct, fill = method)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = paste0(sprintf("%.1f%%\n(", pct), label, ")")),
            vjust = -0.3, size = 4) +
  scale_fill_manual(values = method_colors) +
  scale_y_continuous(limits = c(0, 80), expand = expansion(mult = c(0, 0.15))) +
  labs(
    title = "Overall Detection Rate",
    subtitle = paste0("Out of ", overall$n_total, " known COVID-19 genes"),
    x = "", y = "Detection Rate (%)"
  ) +
  theme(legend.position = "none")

# Combine plots
p6_plots <- (p6a | p6b) +
  plot_layout(widths = c(2, 1)) +
  plot_annotation(title = "COVID-19 Gene Detection Comparison")

ggsave(file.path(fig_dir, "fig6a_covid_detection.pdf"), p6_plots, width = 14, height = 6)
ggsave(file.path(fig_dir, "fig6a_covid_detection.png"), p6_plots, width = 14, height = 6, dpi = 300)

# Reference table with gt (verified literature references)
ref_table <- covid_ref %>%
  mutate(
    scDistill = ifelse(detected_scDistill, "✓", ""),
    scVI = ifelse(detected_scVI, "✓", "")
  ) %>%
  select(Gene = gene, Category = category, Reference = reference, scDistill, scVI) %>%
  arrange(Category, Gene)

gt_covid_ref <- ref_table %>%
  gt() %>%
  tab_header(
    title = "COVID-19 Reference Genes",
    subtitle = "Literature-validated genes and detection by each method"
  ) %>%
  tab_spanner(
    label = "Detected",
    columns = c(scDistill, scVI)
  ) %>%
  cols_align(
    align = "center",
    columns = c(scDistill, scVI)
  ) %>%
  tab_style(
    style = cell_text(color = method_colors["scDistill"], weight = "bold"),
    locations = cells_body(columns = scDistill, rows = scDistill == "✓")
  ) %>%
  tab_style(
    style = cell_text(color = method_colors["scVI"], weight = "bold"),
    locations = cells_body(columns = scVI, rows = scVI == "✓")
  ) %>%
  tab_footnote(
    footnote = "All references verified from PubMed/DOI",
    locations = cells_column_labels(columns = Reference)
  ) %>%
  tab_options(table.font.size = 10)

# Save gt table as HTML and PDF
gtsave(gt_covid_ref, file.path(fig_dir, "fig6b_covid_reference_table.html"))
tryCatch({
  gtsave(gt_covid_ref, file.path(fig_dir, "fig6b_covid_reference_table.pdf"))
  cat("fig6b PDF saved successfully.\n")
}, error = function(e) {
  cat("Note: fig6b PDF export failed. HTML file saved.\n")
})

# ============================================================
# 7. scIB Metrics Comparison (Full scIB metrics)
# ============================================================
cat("[7/8] Creating metrics comparison...\n")

metrics <- read_csv(file.path(viz_dir, "metrics_data.csv"), show_col_types = FALSE)

# Define full scIB metric categories and descriptions
metric_info <- tribble(
  ~metric, ~category, ~higher_better,
  # Bio conservation metrics
  "isolated_labels", "Bio Conservation", TRUE,
  "kmeans_nmi", "Bio Conservation", TRUE,
  "kmeans_ari", "Bio Conservation", TRUE,
  "silhouette_label", "Bio Conservation", TRUE,
  "clisi", "Bio Conservation", TRUE,
  "nmi", "Bio Conservation", TRUE,
  "ari", "Bio Conservation", TRUE,
  # Batch correction metrics
  "silhouette_batch", "Batch Correction", TRUE,
  "ilisi", "Batch Correction", TRUE,
  "kbet", "Batch Correction", TRUE,
  "graph_connectivity", "Batch Correction", TRUE,
  "pcr_comparison", "Batch Correction", TRUE,
  # Aggregate scores
  "batch_correction", "Aggregate", TRUE,
  "bio_conservation", "Aggregate", TRUE,
  "total", "Aggregate", TRUE,
  # Custom metrics
  "condition_asw", "Custom", TRUE
)

# Join with metric info
metrics <- metrics %>%
  left_join(metric_info, by = "metric") %>%
  mutate(
    category = ifelse(is.na(category), "Other", category),
    higher_better = ifelse(is.na(higher_better), TRUE, higher_better)
  )

# Order metrics by category: Batch -> Bio -> Custom (Condition) -> Aggregate
category_order <- c("Batch Correction", "Bio Conservation", "Custom", "Aggregate", "Other")
metrics <- metrics %>%
  mutate(category = factor(category, levels = category_order)) %>%
  arrange(category, metric)

metrics_long <- metrics %>%
  pivot_longer(cols = c(scVI, scDistill), names_to = "method", values_to = "value") %>%
  filter(!is.na(value)) %>%
  mutate(
    method = factor(method, levels = c("scDistill", "scVI")),
    value_label = sprintf("%.3f", value),
    metric = factor(metric, levels = unique(metrics$metric)),
    # Determine text color based on fill value (viridis: low=dark purple, high=yellow)
    text_color = ifelse(value < 0.5, "white", "black")
  )

# Calculate number of metrics for plot sizing
n_metrics <- length(unique(metrics_long$metric))
plot_height <- max(8, n_metrics * 0.5 + 2)

# Heatmap (primary visualization for many metrics)
p7_heatmap <- ggplot(metrics_long, aes(x = method, y = metric, fill = value)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = value_label, color = text_color), size = 3.5) +
  scale_fill_viridis(option = "D", name = "Score", limits = c(0, 1)) +
  scale_color_identity() +
  facet_grid(category ~ ., scales = "free_y", space = "free_y") +
  labs(
    title = "Full scIB Metrics Comparison",
    subtitle = "COVID-19 PBMC Data (Wilk + Stephenson)",
    x = "Method", y = ""
  ) +
  theme(
    axis.text.y = element_text(size = 9),
    axis.text.x = element_text(size = 11),
    strip.text.y = element_text(angle = 0, hjust = 0, size = 10),
    panel.grid = element_blank(),
    panel.spacing = unit(0.3, "lines")
  )

ggsave(file.path(fig_dir, "fig7_metrics.pdf"), p7_heatmap, width = 8, height = plot_height)
ggsave(file.path(fig_dir, "fig7_metrics.png"), p7_heatmap, width = 8, height = plot_height, dpi = 300)

# Also create a comparison bar plot for aggregate scores
aggregate_metrics <- metrics_long %>%
  filter(category == "Aggregate" | metric %in% c("condition_asw"))

if (nrow(aggregate_metrics) > 0) {
  p7_bar <- ggplot(aggregate_metrics, aes(x = metric, y = value, fill = method)) +
    geom_col(position = position_dodge(width = 0.8), width = 0.7) +
    geom_text(aes(label = value_label),
              position = position_dodge(width = 0.8),
              vjust = -0.5, size = 3.5) +
    scale_fill_manual(values = method_colors) +
    scale_y_continuous(limits = c(0, 1), expand = expansion(mult = c(0, 0.15))) +
    labs(
      title = "Aggregate Scores",
      subtitle = "Higher is better for all metrics",
      x = "", y = "Score",
      fill = "Method"
    ) +
    theme(
      axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
      legend.position = "top"
    )

  ggsave(file.path(fig_dir, "fig7b_aggregate_scores.pdf"), p7_bar, width = 8, height = 5)
  ggsave(file.path(fig_dir, "fig7b_aggregate_scores.png"), p7_bar, width = 8, height = 5, dpi = 300)
}

# ============================================================
# 8. UMAP Comparison
# ============================================================
cat("[8/8] Creating UMAP comparison...\n")

umap <- read_csv(file.path(viz_dir, "combined_umap.csv"), show_col_types = FALSE)

# Subsample for faster plotting
set.seed(42)
umap_sub <- umap %>% sample_n(min(20000, nrow(umap)))

# scVI UMAP
p8a_study <- ggplot(umap_sub, aes(x = scvi_UMAP1, y = scvi_UMAP2, color = study)) +
  geom_point(size = 0.3, alpha = 0.5) +
  scale_color_brewer(palette = "Set1") +
  labs(title = "scVI", subtitle = "Colored by Study", x = "UMAP1", y = "UMAP2") +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))

p8a_cond <- ggplot(umap_sub, aes(x = scvi_UMAP1, y = scvi_UMAP2, color = condition)) +
  geom_point(size = 0.3, alpha = 0.5) +
  scale_color_manual(values = condition_colors) +
  labs(title = "scVI", subtitle = "Colored by Condition", x = "UMAP1", y = "UMAP2") +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))

# scDistill UMAP
p8b_study <- ggplot(umap_sub, aes(x = scdistill_UMAP1, y = scdistill_UMAP2, color = study)) +
  geom_point(size = 0.3, alpha = 0.5) +
  scale_color_brewer(palette = "Set1") +
  labs(title = "scDistill", subtitle = "Colored by Study", x = "UMAP1", y = "UMAP2") +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))

p8b_cond <- ggplot(umap_sub, aes(x = scdistill_UMAP1, y = scdistill_UMAP2, color = condition)) +
  geom_point(size = 0.3, alpha = 0.5) +
  scale_color_manual(values = condition_colors) +
  labs(title = "scDistill", subtitle = "Colored by Condition", x = "UMAP1", y = "UMAP2") +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))

p8 <- (p8a_study | p8b_study) / (p8a_cond | p8b_cond) +
  plot_annotation(
    title = "UMAP Comparison: scVI vs scDistill",
    subtitle = "COVID-19 PBMC (139,193 cells)"
  )

ggsave(file.path(fig_dir, "fig8_umap_comparison.pdf"), p8, width = 12, height = 10)
ggsave(file.path(fig_dir, "fig8_umap_comparison.png"), p8, width = 12, height = 10, dpi = 300)

# ============================================================
# Summary
# ============================================================
cat("\n=== All figures generated ===\n")
cat("Output directory:", fig_dir, "\n")
cat("Files:\n")
system(paste("ls -la", fig_dir))
