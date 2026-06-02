# ==============================================================================
# 10_top_gsea_table.R - Top GSEA pathways table with COVID relevance
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))
library(gt)

message("Creating top GSEA tables...")

# ------------------------------------------------------------------------------
# COVID-relevant pathway annotations
# ------------------------------------------------------------------------------
COVID_PATHWAYS <- list(
  "Interferon Alpha Response" = list(
    desc = "Type I interferon signaling - key antiviral response",
    ref = "Hadjadj et al. 2020 Science"
  ),
  "Interferon Gamma Response" = list(
    desc = "Type II interferon signaling - T cell mediated immunity",
    ref = "Lucas et al. 2020 Nature"
  ),
  "Inflammatory Response" = list(
    desc = "Acute inflammatory signaling",
    ref = "Del Valle et al. 2020 Nat Med"
  ),
  "TNF-alpha Signaling via NF-kB" = list(
    desc = "TNF-alpha/NF-kB inflammatory pathway",
    ref = "Huang et al. 2020 Lancet"
  ),
  "IL-6/JAK/STAT3 Signaling" = list(
    desc = "IL-6 signaling - cytokine storm marker",
    ref = "Del Valle et al. 2020 Nat Med"
  ),
  "Complement" = list(
    desc = "Complement activation - severe COVID marker",
    ref = "Holter et al. 2020 J Infect Dis"
  ),
  "Coagulation" = list(
    desc = "Coagulation cascade - thrombosis risk",
    ref = "Middleton et al. 2020 Blood"
  ),
  "Hypoxia" = list(
    desc = "Hypoxia response - respiratory failure",
    ref = "Codo et al. 2020 Cell Metab"
  ),
  "Apoptosis" = list(
    desc = "Programmed cell death",
    ref = "Karki et al. 2021 Cell"
  ),
  "Oxidative Phosphorylation" = list(
    desc = "Mitochondrial metabolism - immune cell function",
    ref = "Codo et al. 2020 Cell Metab"
  ),
  "IL-2/STAT5 Signaling" = list(
    desc = "IL-2 signaling - T cell activation",
    ref = "Lucas et al. 2020 Nature"
  ),
  "Allograft Rejection" = list(
    desc = "Immune activation signature",
    ref = "Schulte-Schrepping et al. 2020 Cell"
  )
)

# Keywords to identify COVID-relevant pathways
COVID_KEYWORDS <- c(
  "INTERFERON", "INFLAMMATORY", "TNF", "IL6", "IL2",
  "COMPLEMENT", "COAGULATION", "HYPOXIA", "APOPTOSIS",
  "OXIDATIVE", "ALLOGRAFT", "CYTOKINE", "IMMUNE"
)

# ------------------------------------------------------------------------------
# Load GSEA results
# ------------------------------------------------------------------------------
gsea_results <- load_gsea_results()

if (is.null(gsea_results)) {
  stop("GSEA results not found. Run 01_run_gsea.py first.")
}

# Focus on Monocyte
mono_gsea <- gsea_results %>%
  filter(celltype == "Monocyte") %>%
  mutate(
    # Clean up term names
    term_clean = Term %>%
      str_replace_all("_", " ") %>%
      str_to_title(),
    abs_nes = abs(NES),
    # Check if COVID-relevant
    is_covid = str_detect(toupper(Term), paste(COVID_KEYWORDS, collapse = "|")),
    direction = ifelse(NES > 0, "↑ Upregulated", "↓ Downregulated")
  )

# ------------------------------------------------------------------------------
# Create top GSEA table for each method
# ------------------------------------------------------------------------------
create_top_gsea_table <- function(data, method_name, n_top = 10) {

  top_pathways <- data %>%
    filter(method == method_name) %>%
    arrange(`FDR q-val`) %>%  # Sort by significance
    head(n_top) %>%
    mutate(
      rank = row_number(),
      fdr_display = ifelse(`FDR q-val` < 0.001, "<0.001", sprintf("%.3f", `FDR q-val`)),
      sig_stars = case_when(
        `FDR q-val` < 0.001 ~ "***",
        `FDR q-val` < 0.01 ~ "**",
        `FDR q-val` < 0.05 ~ "*",
        `FDR q-val` < 0.25 ~ ".",
        TRUE ~ ""
      )
    ) %>%
    select(rank, term_clean, NES, fdr_display, sig_stars, is_covid, direction)

  tbl <- top_pathways %>%
    gt() %>%
    tab_header(
      title = md(sprintf("**Top %d GSEA Pathways - %s**", n_top, METHOD_LABELS[method_name])),
      subtitle = "Monocyte: COVID vs Healthy (Hallmark Gene Sets)"
    ) %>%
    cols_label(
      rank = "Rank",
      term_clean = "Pathway",
      NES = "NES",
      fdr_display = "FDR",
      sig_stars = "",
      is_covid = "COVID",
      direction = "Direction"
    ) %>%
    fmt_number(columns = NES, decimals = 2) %>%
    # Color COVID-relevant pathways
    tab_style(
      style = cell_fill(color = "#FFECEC"),
      locations = cells_body(rows = is_covid == TRUE)
    ) %>%
    # Gray for non-COVID pathways
    tab_style(
      style = cell_fill(color = "#F5F5F5"),
      locations = cells_body(rows = is_covid == FALSE)
    ) %>%
    # Bold pathway names
    tab_style(
      style = cell_text(weight = "bold"),
      locations = cells_body(columns = term_clean)
    ) %>%
    # Color NES
    tab_style(
      style = cell_text(color = "#E64B35"),
      locations = cells_body(columns = NES, rows = NES > 0)
    ) %>%
    tab_style(
      style = cell_text(color = "#4DBBD5"),
      locations = cells_body(columns = NES, rows = NES < 0)
    ) %>%
    cols_hide(columns = is_covid) %>%
    tab_footnote(
      footnote = "Pink = COVID-relevant pathway; NES = Normalized Enrichment Score; *** p<0.001, ** p<0.01, * p<0.05",
      locations = cells_column_labels(columns = term_clean)
    ) %>%
    tab_options(
      table.font.size = px(11),
      heading.title.font.size = px(16)
    )

  return(tbl)
}

# Generate tables for each method
for (method in METHODS) {
  for (n in c(10, 20)) {
    tbl <- create_top_gsea_table(mono_gsea, method, n)
    method_clean <- ifelse(method == "scdistill_pearson", "scdistill", method)
    filename <- sprintf("table_top%d_gsea_%s.html", n, method_clean)
    filepath <- file.path(FIGURES_DIR, filename)
    gtsave(tbl, filepath)
    message(sprintf("Saved: %s", filename))
  }
}

# ------------------------------------------------------------------------------
# Comparison table (side by side)
# ------------------------------------------------------------------------------
create_gsea_comparison_table <- function(data, n_top = 10) {

  get_top <- function(m) {
    data %>%
      filter(method == m) %>%
      arrange(`FDR q-val`) %>%
      head(n_top) %>%
      mutate(
        rank = row_number(),
        display = sprintf("%s (%.2f)", term_clean, NES),
        is_covid = is_covid
      ) %>%
      select(rank, display, NES, is_covid)
  }

  raw_top <- get_top("raw") %>% rename(raw_path = display, raw_nes = NES, raw_covid = is_covid)
  scd_top <- get_top("scdistill_pearson") %>% rename(scd_path = display, scd_nes = NES, scd_covid = is_covid)
  scvi_top <- get_top("scvi") %>% rename(scvi_path = display, scvi_nes = NES, scvi_covid = is_covid)

  combined <- raw_top %>%
    left_join(scd_top, by = "rank") %>%
    left_join(scvi_top, by = "rank")

  tbl <- combined %>%
    gt() %>%
    tab_header(
      title = md(sprintf("**Top %d GSEA Pathways Comparison**", n_top)),
      subtitle = "Monocyte: COVID vs Healthy | Pink = COVID-relevant pathway"
    ) %>%
    tab_spanner(label = "Raw (Pseudobulk)", columns = c(raw_path)) %>%
    tab_spanner(label = "scDistill", columns = c(scd_path)) %>%
    tab_spanner(label = "scVI", columns = c(scvi_path)) %>%
    cols_label(
      rank = "#",
      raw_path = "Pathway (NES)",
      scd_path = "Pathway (NES)",
      scvi_path = "Pathway (NES)"
    ) %>%
    cols_hide(columns = c(raw_nes, scd_nes, scvi_nes, raw_covid, scd_covid, scvi_covid)) %>%
    # Style COVID pathways
    tab_style(
      style = cell_fill(color = "#FFECEC"),
      locations = cells_body(columns = raw_path, rows = raw_covid == TRUE)
    ) %>%
    tab_style(
      style = cell_fill(color = "#FFECEC"),
      locations = cells_body(columns = scd_path, rows = scd_covid == TRUE)
    ) %>%
    tab_style(
      style = cell_fill(color = "#FFECEC"),
      locations = cells_body(columns = scvi_path, rows = scvi_covid == TRUE)
    ) %>%
    # Gray for non-COVID
    tab_style(
      style = cell_fill(color = "#F5F5F5"),
      locations = cells_body(columns = raw_path, rows = raw_covid == FALSE)
    ) %>%
    tab_style(
      style = cell_fill(color = "#F5F5F5"),
      locations = cells_body(columns = scd_path, rows = scd_covid == FALSE)
    ) %>%
    tab_style(
      style = cell_fill(color = "#F5F5F5"),
      locations = cells_body(columns = scvi_path, rows = scvi_covid == FALSE)
    ) %>%
    tab_options(
      table.font.size = px(10),
      heading.title.font.size = px(14)
    )

  return(tbl)
}

# Generate comparison tables
for (n in c(10, 20)) {
  tbl <- create_gsea_comparison_table(mono_gsea, n)
  filename <- sprintf("table_top%d_gsea_comparison.html", n)
  filepath <- file.path(FIGURES_DIR, filename)
  gtsave(tbl, filepath)
  message(sprintf("Saved: %s", filename))
}

# ------------------------------------------------------------------------------
# Summary statistics
# ------------------------------------------------------------------------------
message("\n=== Summary: COVID-relevant pathways in Top N ===")
for (n in c(10, 20)) {
  message(sprintf("\nTop %d (by FDR):", n))
  for (method in METHODS) {
    top_paths <- mono_gsea %>%
      filter(method == !!method) %>%
      arrange(`FDR q-val`) %>%
      head(n)

    n_covid <- sum(top_paths$is_covid)
    message(sprintf("  %s: %d/%d COVID-relevant (%.0f%%)",
                    METHOD_LABELS[method], n_covid, n, 100*n_covid/n))
  }
}

message("\nDone!")
