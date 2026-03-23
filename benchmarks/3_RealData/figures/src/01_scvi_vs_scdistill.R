# ==============================================================================
# 01_scvi_vs_scdistill.R - scVI vs scDistill COVID gene comparison
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Creating scVI vs scDistill comparison...")

# ------------------------------------------------------------------------------
# COVID gene annotations
# ------------------------------------------------------------------------------
COVID_ANNOTATIONS <- tibble::tribble(
  ~gene, ~category, ~description,
  "IFI27", "ISG", "Type I IFN marker",
  "IFI44L", "ISG", "IFN-induced protein",
  "IFI44", "ISG", "IFN-induced protein",
  "IFIT1", "ISG", "IFN tetratricopeptide",
  "IFIT2", "ISG", "IFN tetratricopeptide",
  "IFIT3", "ISG", "IFN tetratricopeptide",
  "ISG15", "ISG", "IFN-stimulated gene",
  "ISG20", "ISG", "IFN exonuclease",
  "MX1", "ISG", "MX GTPase",
  "MX2", "ISG", "MX GTPase",
  "OAS1", "ISG", "COVID severity gene",
  "OAS2", "ISG", "Oligoadenylate synthetase",
  "OAS3", "ISG", "Oligoadenylate synthetase",
  "RSAD2", "ISG", "Viperin",
  "SIGLEC1", "ISG", "CD169",
  "EPSTI1", "ISG", "Epithelial stromal",
  "LY6E", "ISG", "Lymphocyte antigen",
  "USP18", "ISG", "Ubiquitin peptidase",
  "S100A8", "Inflammatory", "Calgranulin A",
  "S100A9", "Inflammatory", "Calgranulin B",
  "S100A12", "Inflammatory", "Calgranulin C",
  "IL1B", "Cytokine", "IL-1 beta",
  "CXCL10", "Cytokine", "IP-10",
  "CCL2", "Cytokine", "MCP-1",
  "CCL7", "Cytokine", "MCP-3",
  "CD14", "Monocyte", "LPS receptor",
  "FCGR1A", "Monocyte", "Fc receptor",
  "FCGR1B", "Monocyte", "Fc receptor"
)

# ------------------------------------------------------------------------------
# Load and process data
# ------------------------------------------------------------------------------
all_de <- load_all_de()

# Filter to scVI and scDistill only
compare_de <- all_de %>%
  filter(method %in% c("scdistill_pearson", "scvi")) %>%
  filter(gene %in% ALL_COVID_GENES)

# Create detection summary per gene and method
detection_summary <- compare_de %>%
  filter(is_de == TRUE) %>%
  group_by(gene, method, method_label) %>%
  summarize(
    celltypes_detected = paste(sort(unique(celltype_label)), collapse = ", "),
    n_celltypes = n_distinct(celltype),
    .groups = "drop"
  )

# Pivot to wide format
detection_wide <- detection_summary %>%
  select(gene, method_label, celltypes_detected) %>%
  pivot_wider(
    names_from = method_label,
    values_from = celltypes_detected,
    values_fill = "—"
  ) %>%
  left_join(COVID_ANNOTATIONS, by = "gene") %>%
  arrange(factor(category, levels = c("ISG", "Inflammatory", "Cytokine", "Monocyte")), gene) %>%
  mutate(
    # Comparison status
    status = case_when(
      scDistill != "—" & scVI != "—" ~ "Both",
      scDistill != "—" & scVI == "—" ~ "scDistill only",
      scDistill == "—" & scVI != "—" ~ "scVI only",
      TRUE ~ "Neither"
    )
  )

# ------------------------------------------------------------------------------
# Main comparison table
# ------------------------------------------------------------------------------
tbl <- detection_wide %>%
  select(gene, description, scDistill, scVI, status) %>%
  gt() %>%
  tab_header(
    title = md("**COVID-19 Signature Gene Detection**"),
    subtitle = md("scDistill vs scVI — Cell types where each gene was detected as DE")
  ) %>%
  cols_label(
    gene = "Gene",
    description = "Function",
    scDistill = "scDistill",
    scVI = "scVI",
    status = "Comparison"
  ) %>%
  # Color by status

  tab_style(
    style = cell_fill(color = "#E8F5E9"),
    locations = cells_body(rows = status == "Both")
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFEBEE"),
    locations = cells_body(rows = status == "scDistill only")
  ) %>%
  tab_style(
    style = cell_fill(color = "#E3F2FD"),
    locations = cells_body(rows = status == "scVI only")
  ) %>%
  tab_style(
    style = cell_fill(color = "#F5F5F5"),
    locations = cells_body(rows = status == "Neither")
  ) %>%
  # Bold gene names
  tab_style(
    style = cell_text(weight = "bold", size = px(14)),
    locations = cells_body(columns = gene)
  ) %>%
  # Larger font for cell type columns
  tab_style(
    style = cell_text(size = px(12)),
    locations = cells_body(columns = c(scDistill, scVI))
  ) %>%
  # Header styling
  tab_style(
    style = cell_text(weight = "bold", size = px(14)),
    locations = cells_column_labels()
  ) %>%
  # Add row groups by category
  tab_row_group(label = md("**Interferon-Stimulated Genes (ISG)**"),
                rows = detection_wide$category == "ISG") %>%
  tab_row_group(label = md("**Inflammatory Markers**"),
                rows = detection_wide$category == "Inflammatory") %>%
  tab_row_group(label = md("**Cytokines**"),
                rows = detection_wide$category == "Cytokine") %>%
  tab_row_group(label = md("**Monocyte Markers**"),
                rows = detection_wide$category == "Monocyte") %>%
  # Summary footer
  tab_source_note(
    source_note = md("**Legend**: Green = Both methods detect; Pink = scDistill only; Blue = scVI only; Gray = Neither")
  ) %>%
  tab_options(
    table.font.size = px(14),
    heading.title.font.size = px(18),
    heading.subtitle.font.size = px(14),
    row_group.font.size = px(14),
    row_group.font.weight = "bold",
    table.width = px(900)
  )

gtsave(tbl, file.path(FIGURES_DIR, "table01_scvi_vs_scdistill.html"))
message("Saved: table01_scvi_vs_scdistill.html")

# ------------------------------------------------------------------------------
# Summary counts
# ------------------------------------------------------------------------------
summary_counts <- detection_wide %>%
  group_by(status) %>%
  summarize(n = n(), genes = paste(gene, collapse = ", "), .groups = "drop")

summary_tbl <- summary_counts %>%
  gt() %>%
  tab_header(
    title = md("**Detection Summary**"),
    subtitle = "28 COVID signature genes"
  ) %>%
  cols_label(
    status = "Status",
    n = "Count",
    genes = "Genes"
  ) %>%
  tab_style(
    style = cell_fill(color = "#E8F5E9"),
    locations = cells_body(rows = status == "Both")
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFEBEE"),
    locations = cells_body(rows = status == "scDistill only")
  ) %>%
  tab_style(
    style = cell_fill(color = "#E3F2FD"),
    locations = cells_body(rows = status == "scVI only")
  ) %>%
  tab_options(
    table.font.size = px(13),
    heading.title.font.size = px(16)
  )

gtsave(summary_tbl, file.path(FIGURES_DIR, "table01b_detection_summary.html"))
message("Saved: table01b_detection_summary.html")

# Print summary
message("\n=== Detection Summary ===")
print(summary_counts %>% select(status, n))

message("\nDone!")
