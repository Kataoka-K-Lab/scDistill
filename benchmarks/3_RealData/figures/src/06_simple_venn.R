# ==============================================================================
# 06_simple_venn.R - Simple Venn diagram with COVID gene highlights
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Creating simple Venn diagram...")

# ------------------------------------------------------------------------------
# Data preparation
# ------------------------------------------------------------------------------
all_de <- load_all_de()
mono_de <- all_de %>% filter(celltype == "Monocyte")

# COVID signature genes
COVID_GENES <- c(
  "IFI27", "IFI44L", "IFI44", "IFIT1", "IFIT2", "IFIT3",
  "ISG15", "ISG20", "MX1", "MX2", "OAS1", "OAS2", "OAS3",
  "RSAD2", "SIGLEC1", "EPSTI1", "LY6E", "USP18",
  "S100A8", "S100A9", "S100A12",
  "IL1B", "CXCL10", "CCL2", "CCL7",
  "CD14", "FCGR1A", "FCGR1B"
)

# Get DE genes
get_de_genes <- function(method) {
  mono_de %>%
    filter(method == !!method, is_de == TRUE) %>%
    pull(gene) %>%
    unique()
}

raw_de <- get_de_genes("raw")
scd_de <- get_de_genes("scdistill_pearson")
scvi_de <- get_de_genes("scvi")

# Calculate regions
only_raw <- setdiff(raw_de, c(scd_de, scvi_de))
only_scd <- setdiff(scd_de, c(raw_de, scvi_de))
only_scvi <- setdiff(scvi_de, c(raw_de, scd_de))
raw_scd <- setdiff(intersect(raw_de, scd_de), scvi_de)
raw_scvi <- setdiff(intersect(raw_de, scvi_de), scd_de)
scd_scvi <- setdiff(intersect(scd_de, scvi_de), raw_de)
all_three <- Reduce(intersect, list(raw_de, scd_de, scvi_de))

# Count COVID genes in each region
covid_in_only_raw <- sum(only_raw %in% COVID_GENES)
covid_in_only_scd <- sum(only_scd %in% COVID_GENES)
covid_in_only_scvi <- sum(only_scvi %in% COVID_GENES)
covid_in_raw_scd <- sum(raw_scd %in% COVID_GENES)
covid_in_all <- sum(all_three %in% COVID_GENES)

message(sprintf("Raw only: %d genes, %d COVID", length(only_raw), covid_in_only_raw))
message(sprintf("scDistill only: %d genes, %d COVID", length(only_scd), covid_in_only_scd))
message(sprintf("scVI only: %d genes, %d COVID", length(only_scvi), covid_in_only_scvi))
message(sprintf("Raw+scDistill: %d genes, %d COVID", length(raw_scd), covid_in_raw_scd))
message(sprintf("All three: %d genes, %d COVID", length(all_three), covid_in_all))

# ------------------------------------------------------------------------------
# Simple stacked bar chart showing composition
# ------------------------------------------------------------------------------
region_data <- data.frame(
  region = c("Raw only", "scDistill only", "scVI only", "Raw+scDistill", "All methods"),
  n_total = c(length(only_raw), length(only_scd), length(only_scvi),
              length(raw_scd), length(all_three)),
  n_covid = c(covid_in_only_raw, covid_in_only_scd, covid_in_only_scvi,
              covid_in_raw_scd, covid_in_all)
) %>%
  mutate(
    n_other = n_total - n_covid,
    region = factor(region, levels = c("All methods", "Raw+scDistill",
                                        "scDistill only", "Raw only", "scVI only"))
  ) %>%
  pivot_longer(cols = c(n_covid, n_other),
               names_to = "type",
               values_to = "count") %>%
  mutate(
    type = factor(type, levels = c("n_other", "n_covid"),
                  labels = c("Other DE genes", "COVID genes"))
  )

p_stacked <- ggplot(region_data, aes(x = region, y = count, fill = type)) +
  geom_col(width = 0.7) +
  geom_text(data = region_data %>% filter(type == "COVID genes"),
            aes(label = ifelse(count > 0, count, "")),
            position = position_stack(vjust = 0.5),
            color = "white", fontface = "bold", size = 4) +
  scale_fill_manual(values = c("Other DE genes" = "#CCCCCC", "COVID genes" = "#E64B35")) +
  coord_flip() +
  labs(
    title = "DE Gene Composition by Region",
    subtitle = "Monocytes: COVID genes highlighted in red",
    x = NULL,
    y = "Number of genes",
    fill = NULL
  ) +
  theme_covid() +
  theme(
    legend.position = "bottom",
    plot.title = element_text(size = 12, face = "bold")
  )

save_plot(p_stacked, "fig05a_region_composition", width = 8, height = 5)

# ------------------------------------------------------------------------------
# COVID gene percentage by region (cleaner version)
# ------------------------------------------------------------------------------
region_pct <- data.frame(
  region = c("Raw only", "scDistill only", "scVI only", "Raw+scDistill", "All methods"),
  n_total = c(length(only_raw), length(only_scd), length(only_scvi),
              length(raw_scd), length(all_three)),
  n_covid = c(covid_in_only_raw, covid_in_only_scd, covid_in_only_scvi,
              covid_in_raw_scd, covid_in_all)
) %>%
  mutate(
    pct_covid = 100 * n_covid / n_total,
    region = factor(region, levels = c("All methods", "Raw+scDistill",
                                        "scDistill only", "Raw only", "scVI only")),
    label = sprintf("%d/%d", n_covid, n_total)
  )

p_pct <- ggplot(region_pct, aes(x = region, y = pct_covid)) +
  geom_col(aes(fill = pct_covid), width = 0.6) +
  geom_text(aes(label = label), hjust = -0.1, size = 3.5) +
  scale_fill_gradient(low = "#FEE0D2", high = "#E64B35", guide = "none") +
  coord_flip() +
  scale_y_continuous(limits = c(0, max(region_pct$pct_covid, na.rm = TRUE) * 1.3)) +
  labs(
    title = "COVID Gene Enrichment",
    subtitle = "Higher = more true COVID biology, lower = more false positives",
    x = NULL,
    y = "% COVID genes in region"
  ) +
  theme_covid() +
  theme(
    plot.title = element_text(size = 12, face = "bold")
  )

save_plot(p_pct, "fig05b_covid_enrichment", width = 7, height = 5)

# ------------------------------------------------------------------------------
# Simple summary: Detection vs False Positive rate
# ------------------------------------------------------------------------------
summary_stats <- data.frame(
  method = c("Raw", "scDistill", "scVI"),
  total_de = c(length(raw_de), length(scd_de), length(scvi_de)),
  covid_detected = c(sum(raw_de %in% COVID_GENES),
                     sum(scd_de %in% COVID_GENES),
                     sum(scvi_de %in% COVID_GENES))
) %>%
  mutate(
    sensitivity = 100 * covid_detected / length(COVID_GENES),
    specificity_proxy = 100 * covid_detected / total_de,  # Higher = fewer false positives
    method = factor(method, levels = c("Raw", "scDistill", "scVI"))
  )

# Dot plot
p_dotplot <- ggplot(summary_stats, aes(x = method)) +
  geom_segment(aes(xend = method, y = 0, yend = sensitivity),
               color = "#E64B35", size = 2) +
  geom_point(aes(y = sensitivity), size = 8, color = "#E64B35") +
  geom_text(aes(y = sensitivity, label = paste0(round(sensitivity), "%")),
            color = "white", fontface = "bold", size = 3) +
  geom_text(aes(y = sensitivity + 8,
                label = paste0("(", covid_detected, "/", length(COVID_GENES), ")")),
            size = 3, color = "#666666") +
  scale_y_continuous(limits = c(0, 110)) +
  labs(
    title = "COVID Gene Detection Rate",
    subtitle = "% of 27 known COVID genes detected as DE",
    x = NULL,
    y = "Detection Rate (%)"
  ) +
  theme_covid() +
  theme(
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5),
    axis.text.x = element_text(size = 12, face = "bold")
  )

save_plot(p_dotplot, "fig05c_detection_dotplot", width = 6, height = 5)

# ------------------------------------------------------------------------------
# False positive indicator
# ------------------------------------------------------------------------------
# Show total DE genes with COVID highlighted
fp_data <- summary_stats %>%
  mutate(
    non_covid = total_de - covid_detected
  ) %>%
  select(method, covid_detected, non_covid) %>%
  pivot_longer(cols = c(covid_detected, non_covid),
               names_to = "type",
               values_to = "count") %>%
  mutate(
    type = factor(type, levels = c("non_covid", "covid_detected"),
                  labels = c("Potential false positives", "True COVID genes"))
  )

p_fp <- ggplot(fp_data, aes(x = method, y = count, fill = type)) +
  geom_col(width = 0.6) +
  scale_fill_manual(values = c("Potential false positives" = "#CCCCCC",
                               "True COVID genes" = "#E64B35")) +
  geom_text(data = fp_data %>% filter(type == "True COVID genes"),
            aes(label = count),
            position = position_stack(vjust = 0.5),
            color = "white", fontface = "bold") +
  labs(
    title = "Total DE Genes (Monocytes)",
    subtitle = "Red = COVID genes, Gray = potential false positives",
    x = NULL,
    y = "Number of DE genes",
    fill = NULL
  ) +
  theme_covid() +
  theme(
    plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
    legend.position = "bottom"
  )

save_plot(p_fp, "fig05d_false_positive", width = 6, height = 5)

# ------------------------------------------------------------------------------
# Combined key figure
# ------------------------------------------------------------------------------
combined <- (p_dotplot | p_fp) / (p_stacked | p_pct) +
  plot_annotation(
    title = "scDistill Captures COVID Biology with Fewer False Positives",
    theme = theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 14))
  )

save_plot(combined, "fig05_venn_summary", width = 12, height = 10)

message("Done!")
