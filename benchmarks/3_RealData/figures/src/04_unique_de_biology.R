# ==============================================================================
# 04_unique_de_biology.R - Fig 3: Method-Specific DE Genes and Biology
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Creating unique DE biology figure...")

# ------------------------------------------------------------------------------
# Load all DE results
# ------------------------------------------------------------------------------
all_de <- load_all_de()

# ------------------------------------------------------------------------------
# Helper function: Get DE genes per method
# ------------------------------------------------------------------------------
get_de_genes <- function(de_df, celltype_filter) {
  de_df %>%
    filter(celltype == celltype_filter, is_de == TRUE) %>%
    pull(gene) %>%
    unique()
}

# ------------------------------------------------------------------------------
# Panel A: UpSet plot for Monocytes (most DE genes)
# ------------------------------------------------------------------------------
library(UpSetR)

# Create list of DE genes per method for Monocytes
de_lists_mono <- list(
  "Raw (Pseudobulk)" = get_de_genes(all_de, "Monocyte") %>%
    .[all_de %>% filter(celltype == "Monocyte", method == "raw", is_de == TRUE) %>% pull(gene) %>% unique() %>% {. %in% .}] %>%
    {all_de %>% filter(celltype == "Monocyte", method == "raw", is_de == TRUE) %>% pull(gene) %>% unique()},
  "scDistill" = all_de %>% filter(celltype == "Monocyte", method == "scdistill_pearson", is_de == TRUE) %>% pull(gene) %>% unique(),
  "scVI" = all_de %>% filter(celltype == "Monocyte", method == "scvi", is_de == TRUE) %>% pull(gene) %>% unique()
)

# Save UpSet plot as PNG
png(file.path(FIGURES_DIR, "fig03a_upset_monocyte.png"), width = 10, height = 6, units = "in", res = 300)
upset(
  fromList(de_lists_mono),
  order.by = "freq",
  sets.bar.color = c("#4DBBD5", "#E64B35", "#808080"),
  main.bar.color = "#3C5488",
  matrix.color = "#3C5488",
  text.scale = 1.5,
  sets.x.label = "DE Genes per Method",
  mainbar.y.label = "Intersection Size"
)
dev.off()

pdf(file.path(FIGURES_DIR, "fig03a_upset_monocyte.pdf"), width = 10, height = 6)
upset(
  fromList(de_lists_mono),
  order.by = "freq",
  sets.bar.color = c("#4DBBD5", "#E64B35", "#808080"),
  main.bar.color = "#3C5488",
  matrix.color = "#3C5488",
  text.scale = 1.5,
  sets.x.label = "DE Genes per Method",
  mainbar.y.label = "Intersection Size"
)
dev.off()

message("Saved: fig03a_upset_monocyte.pdf/png")

# ------------------------------------------------------------------------------
# Panel B: Method-specific DE genes - Top genes by LFC
# ------------------------------------------------------------------------------
# Find method-specific DE genes
raw_de <- de_lists_mono[["Raw (Pseudobulk)"]]
scdistill_de <- de_lists_mono[["scDistill"]]
scvi_de <- de_lists_mono[["scVI"]]

# Common to all
common_all <- Reduce(intersect, de_lists_mono)

# Unique to each
unique_raw <- setdiff(raw_de, c(scdistill_de, scvi_de))
unique_scdistill <- setdiff(scdistill_de, c(raw_de, scvi_de))
unique_scvi <- setdiff(scvi_de, c(raw_de, scdistill_de))

# Shared by raw and scdistill (not scvi)
shared_raw_scdistill <- setdiff(intersect(raw_de, scdistill_de), scvi_de)

message(sprintf("Monocyte DE gene overlap:"))
message(sprintf("  Raw unique: %d", length(unique_raw)))
message(sprintf("  scDistill unique: %d", length(unique_scdistill)))
message(sprintf("  scVI unique: %d", length(unique_scvi)))
message(sprintf("  Common (all 3): %d", length(common_all)))
message(sprintf("  Raw + scDistill (not scVI): %d", length(shared_raw_scdistill)))

# Get top genes by |LFC| for each category
get_top_genes <- function(genes, de_df, method, n = 10) {
  de_df %>%
    filter(celltype == "Monocyte", method == !!method, gene %in% genes) %>%
    arrange(desc(abs(lfc))) %>%
    head(n) %>%
    select(gene, lfc)
}

# Create summary table
top_common <- all_de %>%
  filter(celltype == "Monocyte", method == "scdistill_pearson", gene %in% common_all) %>%
  arrange(desc(abs(lfc))) %>%
  head(15) %>%
  mutate(category = "Common (all methods)")

top_shared_rs <- all_de %>%
  filter(celltype == "Monocyte", method == "scdistill_pearson", gene %in% shared_raw_scdistill) %>%
  arrange(desc(abs(lfc))) %>%
  head(15) %>%
  mutate(category = "Raw + scDistill")

top_unique_raw <- all_de %>%
  filter(celltype == "Monocyte", method == "raw", gene %in% unique_raw) %>%
  arrange(desc(abs(lfc))) %>%
  head(15) %>%
  mutate(category = "Raw unique")

top_unique_scdistill <- all_de %>%
  filter(celltype == "Monocyte", method == "scdistill_pearson", gene %in% unique_scdistill) %>%
  arrange(desc(abs(lfc))) %>%
  head(15) %>%
  mutate(category = "scDistill unique")

# Combine for plotting
top_genes_df <- bind_rows(
  top_common %>% select(gene, lfc, category),
  top_shared_rs %>% select(gene, lfc, category),
  top_unique_raw %>% select(gene, lfc, category),
  top_unique_scdistill %>% select(gene, lfc, category)
) %>%
  mutate(
    category = factor(category, levels = c("Common (all methods)", "Raw + scDistill",
                                            "Raw unique", "scDistill unique")),
    direction = ifelse(lfc > 0, "Up in COVID", "Down in COVID")
  )

# Plot top genes
p_genes <- ggplot(top_genes_df, aes(x = reorder(gene, lfc), y = lfc, fill = direction)) +
  geom_col() +
  coord_flip() +
  facet_wrap(~ category, scales = "free_y", ncol = 2) +
  scale_fill_manual(values = c("Up in COVID" = "#E64B35", "Down in COVID" = "#4DBBD5")) +
  labs(
    title = "Top DE Genes by Category (Monocytes)",
    x = NULL, y = "Log2 Fold Change (COVID vs Healthy)",
    fill = NULL
  ) +
  theme_covid() +
  theme(
    strip.text = element_text(size = 10, face = "bold"),
    axis.text.y = element_text(size = 8),
    legend.position = "bottom"
  )

save_plot(p_genes, "fig03b_top_de_genes", width = 12, height = 10)

# ------------------------------------------------------------------------------
# Panel C: Known COVID genes detection
# ------------------------------------------------------------------------------
# Known COVID-19 signature genes (from literature)
COVID_SIGNATURE_GENES <- c(
  # Interferon-stimulated genes
  "IFI27", "IFI44L", "IFI44", "IFIT1", "IFIT2", "IFIT3",
  "ISG15", "ISG20", "MX1", "MX2", "OAS1", "OAS2", "OAS3",
  "RSAD2", "SIGLEC1", "EPSTI1",
  # Inflammatory markers
  "S100A8", "S100A9", "S100A12",
  "IL1B", "IL6", "TNF", "CXCL10", "CCL2",
  # Monocyte markers upregulated in COVID
  "CD14", "FCGR1A", "FCGR1B"
)

# Check detection across methods
covid_detection <- all_de %>%
  filter(celltype == "Monocyte", gene %in% COVID_SIGNATURE_GENES) %>%
  select(gene, method, lfc, is_de) %>%
  mutate(
    detected = ifelse(is_de, "Yes", "No"),
    method_label = METHOD_LABELS[method],
    method_label = factor(method_label, levels = METHOD_LABELS)
  )

# Create detection matrix
detection_matrix <- covid_detection %>%
  select(gene, method_label, detected) %>%
  pivot_wider(names_from = method_label, values_from = detected, values_fill = "N/A")

# Plot heatmap
p_detection <- covid_detection %>%
  mutate(gene = factor(gene, levels = COVID_SIGNATURE_GENES)) %>%
  ggplot(aes(x = method_label, y = gene, fill = lfc)) +
  geom_tile(color = "white", linewidth = 0.3) +
  geom_text(aes(label = ifelse(is_de, "*", "")), size = 4) +
  scale_fill_gradient2(
    low = "#3C5488", mid = "white", high = "#E64B35",
    midpoint = 0,
    limits = c(-5, 5),
    oob = scales::squish,
    name = "LFC"
  ) +
  labs(
    title = "Known COVID-19 Signature Genes (Monocytes)",
    subtitle = "* = Detected as DE",
    x = NULL, y = NULL
  ) +
  theme_covid() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    panel.grid = element_blank()
  )

save_plot(p_detection, "fig03c_covid_signature_detection", width = 8, height = 10)

# ------------------------------------------------------------------------------
# Summary statistics
# ------------------------------------------------------------------------------
# Count detected COVID genes per method
detection_summary <- covid_detection %>%
  group_by(method_label) %>%
  summarize(
    n_total = n(),
    n_detected = sum(is_de),
    pct_detected = round(100 * n_detected / n_total, 1),
    .groups = "drop"
  )

message("\nCOVID signature gene detection:")
print(detection_summary)

message("\nDone!")
