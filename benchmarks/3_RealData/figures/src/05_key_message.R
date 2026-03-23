# ==============================================================================
# 05_key_message.R - Key message figure: scDistill captures COVID biology
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Creating key message figures...")

# ------------------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------------------
all_de <- load_all_de()

# Known COVID-19 signature genes (literature-validated)
COVID_GENES <- c(
  # Interferon-stimulated genes (ISGs) - core COVID response
  "IFI27", "IFI44L", "IFI44", "IFIT1", "IFIT2", "IFIT3",
  "ISG15", "ISG20", "MX1", "MX2", "OAS1", "OAS2", "OAS3",
  "RSAD2", "SIGLEC1", "EPSTI1", "LY6E", "USP18",
  # Inflammatory markers
  "S100A8", "S100A9", "S100A12",
  "IL1B", "CXCL10", "CCL2", "CCL7",
  # Monocyte activation markers
  "CD14", "FCGR1A", "FCGR1B"
)

# ------------------------------------------------------------------------------
# Panel A: COVID gene detection rate - simple bar chart
# ------------------------------------------------------------------------------
# Focus on Monocyte (most relevant for COVID)
mono_de <- all_de %>% filter(celltype == "Monocyte")

# Calculate detection rate for COVID genes
covid_detection <- mono_de %>%
  filter(gene %in% COVID_GENES) %>%
  group_by(method, method_label) %>%
  summarize(
    n_detected = sum(is_de, na.rm = TRUE),
    n_total = n(),
    pct = 100 * n_detected / n_total,
    .groups = "drop"
  ) %>%
  mutate(
    method_label = factor(method_label, levels = METHOD_LABELS)
  )

p_detection <- ggplot(covid_detection, aes(x = method_label, y = pct, fill = method)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = paste0(n_detected, "/", n_total)),
            vjust = -0.5, size = 4, fontface = "bold") +
  scale_fill_manual(values = METHOD_COLORS, guide = "none") +
  scale_y_continuous(limits = c(0, 105), expand = c(0, 0)) +
  labs(
    title = "COVID Signature Gene Detection",
    subtitle = "Monocytes (n=27 known COVID genes)",
    x = NULL,
    y = "Detection Rate (%)"
  ) +
  theme_covid() +
  theme(
    plot.title = element_text(size = 14, face = "bold"),
    axis.text.x = element_text(size = 11, face = "bold")
  )

save_plot(p_detection, "fig04a_covid_detection_bar", width = 6, height = 5)

# ------------------------------------------------------------------------------
# Panel B: Venn diagram with COVID gene proportions
# ------------------------------------------------------------------------------
library(ggVennDiagram)

# Get DE gene sets for Monocyte
get_de_set <- function(method_name) {
  mono_de %>%
    filter(method == method_name, is_de == TRUE) %>%
    pull(gene) %>%
    unique()
}

raw_genes <- get_de_set("raw")
scdistill_genes <- get_de_set("scdistill_pearson")
scvi_genes <- get_de_set("scvi")

# Create gene list for Venn
gene_lists <- list(
  "Raw" = raw_genes,
  "scDistill" = scdistill_genes,
  "scVI" = scvi_genes
)

# Basic Venn diagram
p_venn <- ggVennDiagram(gene_lists,
                        label = "count",
                        label_alpha = 0,
                        set_size = 4) +
  scale_fill_gradient(low = "white", high = "#E64B35", guide = "none") +
  scale_color_manual(values = c("Raw" = "#808080",
                                "scDistill" = "#E64B35",
                                "scVI" = "#4DBBD5")) +
  labs(title = "DE Gene Overlap (Monocytes)") +
  theme_void() +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 12),
    legend.position = "none"
  )

save_plot(p_venn, "fig04b_venn_basic", width = 6, height = 5)

# ------------------------------------------------------------------------------
# Panel C: COVID gene proportion in each Venn region
# ------------------------------------------------------------------------------
# Calculate region-specific COVID gene proportions
calculate_region_covid <- function() {
  # Define regions
  only_raw <- setdiff(raw_genes, c(scdistill_genes, scvi_genes))
  only_scdistill <- setdiff(scdistill_genes, c(raw_genes, scvi_genes))
  only_scvi <- setdiff(scvi_genes, c(raw_genes, scdistill_genes))

  raw_scdistill <- setdiff(intersect(raw_genes, scdistill_genes), scvi_genes)
  raw_scvi <- setdiff(intersect(raw_genes, scvi_genes), scdistill_genes)
  scdistill_scvi <- setdiff(intersect(scdistill_genes, scvi_genes), raw_genes)

  all_three <- Reduce(intersect, list(raw_genes, scdistill_genes, scvi_genes))

  regions <- list(
    "Raw only" = only_raw,
    "scDistill only" = only_scdistill,
    "scVI only" = only_scvi,
    "Raw ∩ scDistill" = raw_scdistill,
    "All three" = all_three
  )

  # Calculate COVID gene proportion
  results <- lapply(names(regions), function(name) {
    genes <- regions[[name]]
    n_total <- length(genes)
    n_covid <- sum(genes %in% COVID_GENES)
    data.frame(
      region = name,
      n_total = n_total,
      n_covid = n_covid,
      pct_covid = ifelse(n_total > 0, 100 * n_covid / n_total, 0)
    )
  })

  bind_rows(results)
}

region_covid <- calculate_region_covid()

# Plot: COVID gene enrichment by region
region_covid_plot <- region_covid %>%
  filter(n_total >= 5) %>%  # Only show regions with enough genes
  mutate(
    region = factor(region, levels = c("All three", "Raw ∩ scDistill",
                                        "scDistill only", "Raw only", "scVI only")),
    label = paste0(n_covid, "/", n_total)
  )

p_region <- ggplot(region_covid_plot, aes(x = region, y = pct_covid)) +
  geom_col(aes(fill = pct_covid), width = 0.7) +
  geom_text(aes(label = label), vjust = -0.3, size = 3.5) +
  scale_fill_gradient(low = "#FEE0D2", high = "#E64B35", guide = "none") +
  scale_y_continuous(limits = c(0, max(region_covid_plot$pct_covid) * 1.15),
                     expand = c(0, 0)) +
  labs(
    title = "COVID Gene Enrichment by Region",
    x = NULL,
    y = "% COVID Genes"
  ) +
  theme_covid() +
  theme(
    axis.text.x = element_text(angle = 30, hjust = 1, size = 9)
  )

save_plot(p_region, "fig04c_covid_enrichment_region", width = 7, height = 5)

# ------------------------------------------------------------------------------
# Panel D: Visual summary - small infographic style
# ------------------------------------------------------------------------------
# Create a simple summary showing:
# - scDistill: High COVID detection, low false positives
# - Raw: Moderate COVID detection, high false positives
# - scVI: Low COVID detection

summary_data <- data.frame(
  method = c("Raw", "scDistill", "scVI"),
  covid_detected = c(
    sum(raw_genes %in% COVID_GENES),
    sum(scdistill_genes %in% COVID_GENES),
    sum(scvi_genes %in% COVID_GENES)
  ),
  total_de = c(length(raw_genes), length(scdistill_genes), length(scvi_genes)),
  unique_genes = c(
    length(setdiff(raw_genes, c(scdistill_genes, scvi_genes))),
    length(setdiff(scdistill_genes, c(raw_genes, scvi_genes))),
    length(setdiff(scvi_genes, c(raw_genes, scdistill_genes)))
  )
) %>%
  mutate(
    covid_pct = 100 * covid_detected / 27,  # out of 27 COVID genes
    precision = 100 * covid_detected / total_de,  # COVID genes / total DE
    method = factor(method, levels = c("Raw", "scDistill", "scVI"))
  )

# Two-metric plot: Detection rate vs Precision
p_summary <- ggplot(summary_data, aes(x = precision, y = covid_pct)) +
  geom_point(aes(color = method, size = total_de), alpha = 0.8) +
  geom_text(aes(label = method, color = method),
            vjust = -1.5, fontface = "bold", size = 4) +
  scale_color_manual(values = c("Raw" = "#808080", "scDistill" = "#E64B35", "scVI" = "#4DBBD5"),
                     guide = "none") +
  scale_size_continuous(range = c(8, 20), guide = "none") +
  scale_x_continuous(limits = c(0, 3)) +
  scale_y_continuous(limits = c(0, 100)) +
  labs(
    title = "COVID Gene Detection Performance",
    x = "Precision (% COVID in DE genes)",
    y = "Sensitivity (% COVID genes detected)"
  ) +
  theme_covid() +
  theme(
    plot.title = element_text(size = 12, face = "bold")
  ) +
  # Add quadrant annotation

  annotate("text", x = 2.5, y = 95, label = "Best", color = "#00A087", fontface = "bold") +
  annotate("text", x = 0.3, y = 30, label = "Low sensitivity", color = "#808080", size = 3)

save_plot(p_summary, "fig04d_detection_precision", width = 6, height = 5)

# ------------------------------------------------------------------------------
# Combined figure
# ------------------------------------------------------------------------------
combined <- (p_detection | p_venn) / (p_region | p_summary) +
  plot_annotation(
    title = "scDistill Captures COVID-19 Biology",
    theme = theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 16))
  )

save_plot(combined, "fig04_key_message", width = 12, height = 10)

message("Done!")
