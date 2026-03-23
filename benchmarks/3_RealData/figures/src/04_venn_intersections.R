# ==============================================================================
# 04_venn_intersections.R - Gene and GSEA analysis for Venn intersections
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Analyzing Venn intersections...")

# ------------------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------------------
all_de <- load_all_de()
mono_de <- all_de %>% filter(celltype == "Monocyte")
gsea_results <- load_gsea_results()

# Get DE gene sets
get_de_genes <- function(method_name) {
  mono_de %>%
    filter(method == method_name, is_de == TRUE) %>%
    pull(gene) %>%
    unique()
}

raw_genes <- get_de_genes("raw")
scd_genes <- get_de_genes("scdistill_pearson")
scvi_genes <- get_de_genes("scvi")

# Define regions
regions <- list(
  "All three" = Reduce(intersect, list(raw_genes, scd_genes, scvi_genes)),
  "Raw ∩ scDistill" = setdiff(intersect(raw_genes, scd_genes), scvi_genes),
  "Raw ∩ scVI" = setdiff(intersect(raw_genes, scvi_genes), scd_genes),
  "scDistill ∩ scVI" = setdiff(intersect(scd_genes, scvi_genes), raw_genes),
  "Raw only" = setdiff(raw_genes, c(scd_genes, scvi_genes)),
  "scDistill only" = setdiff(scd_genes, c(raw_genes, scvi_genes)),
  "scVI only" = setdiff(scvi_genes, c(raw_genes, scd_genes))
)

# ------------------------------------------------------------------------------
# Table: Top genes in each region
# ------------------------------------------------------------------------------
get_region_genes <- function(region_name, gene_list, n_top = 20) {
  if (length(gene_list) == 0) return(NULL)

  # Get LFC from any method that has these genes
  lfc_data <- mono_de %>%
    filter(gene %in% gene_list, is_de == TRUE) %>%
    group_by(gene) %>%
    summarize(
      lfc = mean(lfc, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(desc(abs(lfc))) %>%
    head(n_top) %>%
    mutate(
      is_covid = gene %in% ALL_COVID_GENES,
      region = region_name
    )

  lfc_data
}

all_region_genes <- map2_dfr(
  names(regions), regions,
  ~ get_region_genes(.x, .y, n_top = 15)
)

# Create table for key regions
key_regions <- c("All three", "Raw ∩ scDistill", "scDistill only", "scVI only")

for (region_name in key_regions) {
  region_data <- all_region_genes %>%
    filter(region == region_name)

  if (nrow(region_data) == 0) next

  tbl <- region_data %>%
    select(gene, lfc, is_covid) %>%
    mutate(lfc = round(lfc, 2)) %>%
    gt() %>%
    tab_header(
      title = md(sprintf("**Top Genes: %s**", region_name)),
      subtitle = sprintf("%d total genes in this region", length(regions[[region_name]]))
    ) %>%
    cols_label(
      gene = "Gene",
      lfc = "Mean LFC",
      is_covid = "COVID Gene"
    ) %>%
    tab_style(
      style = cell_fill(color = "#FFECEC"),
      locations = cells_body(rows = is_covid == TRUE)
    ) %>%
    tab_style(
      style = cell_text(weight = "bold"),
      locations = cells_body(columns = gene, rows = is_covid == TRUE)
    )

  filename <- sprintf("table04a_%s.html", tolower(gsub(" |∩", "_", region_name)))
  gtsave(tbl, file.path(FIGURES_DIR, filename))
  message(sprintf("Saved: %s", filename))
}

# ------------------------------------------------------------------------------
# GSEA comparison for each method
# ------------------------------------------------------------------------------
if (!is.null(gsea_results)) {
  mono_gsea <- gsea_results %>%
    filter(celltype == "Monocyte") %>%
    mutate(
      term_clean = Term %>%
        str_replace_all("_", " ") %>%
        str_to_title()
    )

  # Top pathways per method
  gsea_comparison <- mono_gsea %>%
    group_by(method_label) %>%
    arrange(`FDR q-val`) %>%
    slice_head(n = 10) %>%
    ungroup() %>%
    select(method_label, term_clean, NES, `FDR q-val`) %>%
    mutate(
      NES = round(NES, 2),
      FDR = signif(`FDR q-val`, 2)
    ) %>%
    select(-`FDR q-val`)

  # Create comparison table
  gsea_tbl <- gsea_comparison %>%
    gt(groupname_col = "method_label") %>%
    tab_header(
      title = md("**Top GSEA Pathways by Method**"),
      subtitle = "Monocyte, sorted by FDR"
    ) %>%
    cols_label(
      term_clean = "Pathway",
      NES = "NES",
      FDR = "FDR"
    ) %>%
    tab_style(
      style = cell_text(color = "#E64B35"),
      locations = cells_body(columns = NES, rows = NES > 0)
    ) %>%
    tab_style(
      style = cell_text(color = "#4DBBD5"),
      locations = cells_body(columns = NES, rows = NES < 0)
    ) %>%
    tab_options(
      row_group.font.weight = "bold"
    )

  gtsave(gsea_tbl, file.path(FIGURES_DIR, "table04b_gsea_comparison.html"))
  message("Saved: table04b_gsea_comparison.html")

  # COVID-relevant pathways
  COVID_KEYWORDS <- c("INTERFERON", "INFLAMMATORY", "TNF", "IL6", "COMPLEMENT", "CYTOKINE")

  covid_gsea <- mono_gsea %>%
    filter(str_detect(toupper(Term), paste(COVID_KEYWORDS, collapse = "|"))) %>%
    select(method_label, term_clean, NES, `FDR q-val`) %>%
    mutate(
      NES = round(NES, 2),
      sig = case_when(
        `FDR q-val` < 0.001 ~ "***",
        `FDR q-val` < 0.01 ~ "**",
        `FDR q-val` < 0.05 ~ "*",
        `FDR q-val` < 0.25 ~ ".",
        TRUE ~ ""
      )
    ) %>%
    select(-`FDR q-val`) %>%
    pivot_wider(names_from = method_label, values_from = c(NES, sig)) %>%
    arrange(term_clean)

  covid_gsea_tbl <- covid_gsea %>%
    gt() %>%
    tab_header(
      title = md("**COVID-Relevant Pathways: Method Comparison**"),
      subtitle = "NES values for pathways related to COVID response"
    ) %>%
    cols_label(
      term_clean = "Pathway",
      NES_Raw = "Raw",
      NES_scDistill = "scDistill",
      NES_scVI = "scVI",
      sig_Raw = "",
      sig_scDistill = "",
      sig_scVI = ""
    ) %>%
    cols_merge(columns = c(NES_Raw, sig_Raw), pattern = "{1} {2}") %>%
    cols_merge(columns = c(NES_scDistill, sig_scDistill), pattern = "{1} {2}") %>%
    cols_merge(columns = c(NES_scVI, sig_scVI), pattern = "{1} {2}") %>%
    tab_footnote(
      footnote = "*** p<0.001, ** p<0.01, * p<0.05, . p<0.25",
      locations = cells_column_labels(columns = NES_Raw)
    )

  gtsave(covid_gsea_tbl, file.path(FIGURES_DIR, "table04c_covid_pathways.html"))
  message("Saved: table04c_covid_pathways.html")
}

# ------------------------------------------------------------------------------
# Summary statistics
# ------------------------------------------------------------------------------
message("\n=== Venn Region Gene Counts ===")
for (name in names(regions)) {
  n_genes <- length(regions[[name]])
  n_covid <- sum(regions[[name]] %in% ALL_COVID_GENES)
  message(sprintf("  %s: %d genes (%d COVID)", name, n_genes, n_covid))
}

message("\nDone!")
