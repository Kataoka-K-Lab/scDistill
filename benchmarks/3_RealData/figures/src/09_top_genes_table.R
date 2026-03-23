# ==============================================================================
# 09_top_genes_table.R - Top DE genes table with COVID relevance
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))
library(gt)

message("Creating top genes tables...")

# ------------------------------------------------------------------------------
# COVID gene annotations with literature references
# ------------------------------------------------------------------------------
COVID_ANNOTATIONS <- list(
  # Interferon-stimulated genes
  "IFI27" = list(category = "ISG", desc = "Interferon alpha-inducible protein 27", ref = "Wilk et al. 2020 Nat Med"),
  "IFI44L" = list(category = "ISG", desc = "Interferon-induced protein 44-like", ref = "Hadjadj et al. 2020 Science"),
  "IFI44" = list(category = "ISG", desc = "Interferon-induced protein 44", ref = "Hadjadj et al. 2020 Science"),
  "IFIT1" = list(category = "ISG", desc = "Interferon-induced protein with tetratricopeptide repeats 1", ref = "Blanco-Melo et al. 2020 Cell"),
  "IFIT2" = list(category = "ISG", desc = "Interferon-induced protein with tetratricopeptide repeats 2", ref = "Blanco-Melo et al. 2020 Cell"),
  "IFIT3" = list(category = "ISG", desc = "Interferon-induced protein with tetratricopeptide repeats 3", ref = "Blanco-Melo et al. 2020 Cell"),
  "ISG15" = list(category = "ISG", desc = "Interferon-stimulated gene 15", ref = "Schulte-Schrepping et al. 2020 Cell"),
  "ISG20" = list(category = "ISG", desc = "Interferon-stimulated exonuclease gene 20", ref = "Lee et al. 2020 Sci Immunol"),
  "MX1" = list(category = "ISG", desc = "MX dynamin-like GTPase 1", ref = "Wilk et al. 2020 Nat Med"),
  "MX2" = list(category = "ISG", desc = "MX dynamin-like GTPase 2", ref = "Wilk et al. 2020 Nat Med"),
  "OAS1" = list(category = "ISG", desc = "2'-5'-oligoadenylate synthetase 1", ref = "Zhou et al. 2021 Nature"),
  "OAS2" = list(category = "ISG", desc = "2'-5'-oligoadenylate synthetase 2", ref = "Pairo-Castineira et al. 2021 Nature"),
  "OAS3" = list(category = "ISG", desc = "2'-5'-oligoadenylate synthetase 3", ref = "Pairo-Castineira et al. 2021 Nature"),
  "RSAD2" = list(category = "ISG", desc = "Radical S-adenosyl methionine domain containing 2 (Viperin)", ref = "Hadjadj et al. 2020 Science"),
  "SIGLEC1" = list(category = "ISG", desc = "Sialic acid binding Ig-like lectin 1 (CD169)", ref = "Bedin et al. 2021 iScience"),
  "EPSTI1" = list(category = "ISG", desc = "Epithelial stromal interaction 1", ref = "Arunachalam et al. 2020 Science"),
  "LY6E" = list(category = "ISG", desc = "Lymphocyte antigen 6E", ref = "Pfaender et al. 2020 Nat Microbiol"),
  "USP18" = list(category = "ISG", desc = "Ubiquitin specific peptidase 18", ref = "Hadjadj et al. 2020 Science"),
  # Inflammatory markers
  "S100A8" = list(category = "Inflammatory", desc = "S100 calcium binding protein A8 (Calgranulin A)", ref = "Silvin et al. 2020 Cell"),
  "S100A9" = list(category = "Inflammatory", desc = "S100 calcium binding protein A9 (Calgranulin B)", ref = "Silvin et al. 2020 Cell"),
  "S100A12" = list(category = "Inflammatory", desc = "S100 calcium binding protein A12", ref = "Silvin et al. 2020 Cell"),
  "IL1B" = list(category = "Cytokine", desc = "Interleukin 1 beta", ref = "Lucas et al. 2020 Nature"),
  "CXCL10" = list(category = "Cytokine", desc = "C-X-C motif chemokine ligand 10 (IP-10)", ref = "Huang et al. 2020 Lancet"),
  "CCL2" = list(category = "Cytokine", desc = "C-C motif chemokine ligand 2 (MCP-1)", ref = "Zhou et al. 2020 Lancet"),
  "CCL7" = list(category = "Cytokine", desc = "C-C motif chemokine ligand 7", ref = "Liao et al. 2020 Nat Med"),
  # Monocyte markers
  "CD14" = list(category = "Monocyte", desc = "CD14 molecule (LPS receptor)", ref = "Schulte-Schrepping et al. 2020 Cell"),
  "FCGR1A" = list(category = "Monocyte", desc = "Fc gamma receptor Ia (CD64)", ref = "Schulte-Schrepping et al. 2020 Cell"),
  "FCGR1B" = list(category = "Monocyte", desc = "Fc gamma receptor Ib", ref = "Schulte-Schrepping et al. 2020 Cell")
)

COVID_GENES <- names(COVID_ANNOTATIONS)

# ------------------------------------------------------------------------------
# Load and prepare data
# ------------------------------------------------------------------------------
all_de <- load_all_de()

# Focus on Monocyte
mono_de <- all_de %>%
  filter(celltype == "Monocyte") %>%
  mutate(abs_lfc = abs(lfc))

# ------------------------------------------------------------------------------
# Create top genes table for each method
# ------------------------------------------------------------------------------
create_top_genes_table <- function(data, method_name, n_top = 10) {

  top_genes <- data %>%
    filter(method == method_name) %>%
    arrange(desc(abs_lfc)) %>%
    head(n_top) %>%
    mutate(
      rank = row_number(),
      is_covid = gene %in% COVID_GENES,
      covid_category = ifelse(is_covid, sapply(gene, function(g) COVID_ANNOTATIONS[[g]]$category), NA),
      covid_desc = ifelse(is_covid, sapply(gene, function(g) COVID_ANNOTATIONS[[g]]$desc), NA),
      covid_ref = ifelse(is_covid, sapply(gene, function(g) COVID_ANNOTATIONS[[g]]$ref), NA),
      direction = ifelse(lfc > 0, "↑", "↓")
    ) %>%
    select(rank, gene, lfc, direction, is_covid, covid_category, covid_desc, covid_ref)

  # Create gt table
  tbl <- top_genes %>%
    gt() %>%
    tab_header(
      title = md(sprintf("**Top %d DE Genes by |LFC| - %s**", n_top, METHOD_LABELS[method_name])),
      subtitle = "Monocyte: COVID vs Healthy"
    ) %>%
    cols_label(
      rank = "Rank",
      gene = "Gene",
      lfc = "LFC",
      direction = "",
      is_covid = "COVID",
      covid_category = "Category",
      covid_desc = "Description",
      covid_ref = "Reference"
    ) %>%
    fmt_number(columns = lfc, decimals = 2) %>%
    # Color COVID genes
    tab_style(
      style = cell_fill(color = "#FFECEC"),
      locations = cells_body(rows = is_covid == TRUE)
    ) %>%
    # Gray background for non-COVID genes
    tab_style(
      style = cell_fill(color = "#F5F5F5"),
      locations = cells_body(rows = is_covid == FALSE)
    ) %>%
    # Bold gene names
    tab_style(
      style = cell_text(weight = "bold"),
      locations = cells_body(columns = gene)
    ) %>%
    # Color direction arrows
    tab_style(
      style = cell_text(color = "#E64B35"),
      locations = cells_body(columns = direction, rows = lfc > 0)
    ) %>%
    tab_style(
      style = cell_text(color = "#4DBBD5"),
      locations = cells_body(columns = direction, rows = lfc < 0)
    ) %>%
    # Hide is_covid column (used for styling only)
    cols_hide(columns = is_covid) %>%
    # Add footnote
    tab_footnote(
      footnote = "Pink background = COVID-related gene; Gray background = Not COVID-related",
      locations = cells_column_labels(columns = gene)
    ) %>%
    tab_options(
      table.font.size = px(12),
      heading.title.font.size = px(16),
      heading.subtitle.font.size = px(12)
    )

  return(tbl)
}

# ------------------------------------------------------------------------------
# Generate tables for each method
# ------------------------------------------------------------------------------
for (method in METHODS) {
  for (n in c(10, 20)) {
    tbl <- create_top_genes_table(mono_de, method, n)

    # Save as HTML (use clean method name for filename)
    method_clean <- ifelse(method == "scdistill_pearson", "scdistill", method)
    filename <- sprintf("table_top%d_genes_%s.html", n, method_clean)
    filepath <- file.path(FIGURES_DIR, filename)
    gtsave(tbl, filepath)
    message(sprintf("Saved: %s", filename))
  }
}

# ------------------------------------------------------------------------------
# Combined comparison table (side by side)
# ------------------------------------------------------------------------------
create_comparison_table <- function(data, n_top = 10) {

  # Get top genes for each method
  get_top <- function(m) {
    data %>%
      filter(method == m) %>%
      arrange(desc(abs_lfc)) %>%
      head(n_top) %>%
      mutate(
        rank = row_number(),
        is_covid = gene %in% COVID_GENES,
        display = sprintf("%s %s", gene, ifelse(lfc > 0, "↑", "↓"))
      ) %>%
      select(rank, display, lfc, is_covid)
  }

  raw_top <- get_top("raw") %>% rename(raw_gene = display, raw_lfc = lfc, raw_covid = is_covid)
  scd_top <- get_top("scdistill_pearson") %>% rename(scd_gene = display, scd_lfc = lfc, scd_covid = is_covid)
  scvi_top <- get_top("scvi") %>% rename(scvi_gene = display, scvi_lfc = lfc, scvi_covid = is_covid)

  combined <- raw_top %>%
    left_join(scd_top, by = "rank") %>%
    left_join(scvi_top, by = "rank")

  tbl <- combined %>%
    gt() %>%
    tab_header(
      title = md(sprintf("**Top %d DE Genes Comparison**", n_top)),
      subtitle = "Monocyte: COVID vs Healthy | Pink = COVID-related gene"
    ) %>%
    tab_spanner(label = "Raw (Pseudobulk)", columns = c(raw_gene, raw_lfc)) %>%
    tab_spanner(label = "scDistill", columns = c(scd_gene, scd_lfc)) %>%
    tab_spanner(label = "scVI", columns = c(scvi_gene, scvi_lfc)) %>%
    cols_label(
      rank = "#",
      raw_gene = "Gene",
      raw_lfc = "LFC",
      scd_gene = "Gene",
      scd_lfc = "LFC",
      scvi_gene = "Gene",
      scvi_lfc = "LFC"
    ) %>%
    cols_hide(columns = c(raw_covid, scd_covid, scvi_covid)) %>%
    fmt_number(columns = c(raw_lfc, scd_lfc, scvi_lfc), decimals = 2) %>%
    # Style COVID genes
    tab_style(
      style = cell_fill(color = "#FFECEC"),
      locations = cells_body(columns = c(raw_gene, raw_lfc), rows = raw_covid == TRUE)
    ) %>%
    tab_style(
      style = cell_fill(color = "#FFECEC"),
      locations = cells_body(columns = c(scd_gene, scd_lfc), rows = scd_covid == TRUE)
    ) %>%
    tab_style(
      style = cell_fill(color = "#FFECEC"),
      locations = cells_body(columns = c(scvi_gene, scvi_lfc), rows = scvi_covid == TRUE)
    ) %>%
    # Gray for non-COVID
    tab_style(
      style = cell_fill(color = "#F5F5F5"),
      locations = cells_body(columns = c(raw_gene, raw_lfc), rows = raw_covid == FALSE)
    ) %>%
    tab_style(
      style = cell_fill(color = "#F5F5F5"),
      locations = cells_body(columns = c(scd_gene, scd_lfc), rows = scd_covid == FALSE)
    ) %>%
    tab_style(
      style = cell_fill(color = "#F5F5F5"),
      locations = cells_body(columns = c(scvi_gene, scvi_lfc), rows = scvi_covid == FALSE)
    ) %>%
    tab_options(
      table.font.size = px(11),
      heading.title.font.size = px(16)
    )

  return(tbl)
}

# Generate comparison tables
for (n in c(10, 20)) {
  tbl <- create_comparison_table(mono_de, n)
  filename <- sprintf("table_top%d_comparison.html", n)
  filepath <- file.path(FIGURES_DIR, filename)
  gtsave(tbl, filepath)
  message(sprintf("Saved: %s", filename))
}

# ------------------------------------------------------------------------------
# Summary statistics
# ------------------------------------------------------------------------------
message("\n=== Summary: COVID genes in Top N ===")
for (n in c(10, 20)) {
  message(sprintf("\nTop %d:", n))
  for (method in METHODS) {
    top_genes <- mono_de %>%
      filter(method == !!method) %>%
      arrange(desc(abs_lfc)) %>%
      head(n) %>%
      pull(gene)

    n_covid <- sum(top_genes %in% COVID_GENES)
    message(sprintf("  %s: %d/%d COVID genes (%.0f%%)",
                    METHOD_LABELS[method], n_covid, n, 100*n_covid/n))
  }
}

message("\nDone!")
