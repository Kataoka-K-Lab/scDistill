# ==============================================================================
# 11_covid_gene_ranks.R - COVID gene ranking comparison table
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))
library(gt)

message("Creating COVID gene ranking table...")

# ------------------------------------------------------------------------------
# COVID gene annotations
# ------------------------------------------------------------------------------
COVID_ANNOTATIONS <- tibble::tribble(
  ~gene, ~category, ~description, ~reference,
  "IFI27", "ISG", "Type I IFN response marker", "Wilk et al. 2020 Nat Med",
  "IFI44L", "ISG", "IFN-induced protein 44-like", "Hadjadj et al. 2020 Science",
  "IFI44", "ISG", "IFN-induced protein 44", "Hadjadj et al. 2020 Science",
  "IFIT1", "ISG", "IFN-induced tetratricopeptide", "Blanco-Melo et al. 2020 Cell",
  "IFIT2", "ISG", "IFN-induced tetratricopeptide 2", "Blanco-Melo et al. 2020 Cell",
  "IFIT3", "ISG", "IFN-induced tetratricopeptide 3", "Blanco-Melo et al. 2020 Cell",
  "ISG15", "ISG", "IFN-stimulated gene 15", "Schulte-Schrepping et al. 2020 Cell",
  "ISG20", "ISG", "IFN-stimulated exonuclease", "Lee et al. 2020 Sci Immunol",
  "MX1", "ISG", "MX dynamin-like GTPase 1", "Wilk et al. 2020 Nat Med",
  "MX2", "ISG", "MX dynamin-like GTPase 2", "Wilk et al. 2020 Nat Med",
  "OAS1", "ISG", "OAS1 - COVID severity gene", "Zhou et al. 2021 Nature",
  "OAS2", "ISG", "2'-5'-oligoadenylate synthetase 2", "Pairo-Castineira et al. 2021 Nature",
  "OAS3", "ISG", "2'-5'-oligoadenylate synthetase 3", "Pairo-Castineira et al. 2021 Nature",
  "RSAD2", "ISG", "Viperin - antiviral protein", "Hadjadj et al. 2020 Science",
  "SIGLEC1", "ISG", "CD169 - monocyte activation", "Bedin et al. 2021 iScience",
  "EPSTI1", "ISG", "Epithelial stromal interaction 1", "Arunachalam et al. 2020 Science",
  "LY6E", "ISG", "Lymphocyte antigen 6E", "Pfaender et al. 2020 Nat Microbiol",
  "USP18", "ISG", "Ubiquitin specific peptidase 18", "Hadjadj et al. 2020 Science",
  "S100A8", "Inflammatory", "Calgranulin A - alarmin", "Silvin et al. 2020 Cell",
  "S100A9", "Inflammatory", "Calgranulin B - alarmin", "Silvin et al. 2020 Cell",
  "S100A12", "Inflammatory", "Calgranulin C", "Silvin et al. 2020 Cell",
  "IL1B", "Cytokine", "IL-1β - cytokine storm", "Lucas et al. 2020 Nature",
  "CXCL10", "Cytokine", "IP-10 - chemokine", "Huang et al. 2020 Lancet",
  "CCL2", "Cytokine", "MCP-1 - chemokine", "Zhou et al. 2020 Lancet",
  "CCL7", "Cytokine", "MCP-3 - chemokine", "Liao et al. 2020 Nat Med",
  "CD14", "Monocyte", "LPS receptor", "Schulte-Schrepping et al. 2020 Cell",
  "FCGR1A", "Monocyte", "Fc receptor CD64", "Schulte-Schrepping et al. 2020 Cell",
  "FCGR1B", "Monocyte", "Fc receptor Ib", "Schulte-Schrepping et al. 2020 Cell"
)

# ------------------------------------------------------------------------------
# Load data and calculate ranks
# ------------------------------------------------------------------------------
all_de <- load_all_de()

mono_de <- all_de %>%
  filter(celltype == "Monocyte", is_de == TRUE) %>%
  mutate(abs_lfc = abs(lfc))

# Calculate rank for each method
get_ranks <- function(method_name) {
  mono_de %>%
    filter(method == method_name) %>%
    arrange(desc(abs_lfc)) %>%
    mutate(rank = row_number()) %>%
    select(gene, rank, lfc)
}

raw_ranks <- get_ranks("raw") %>% rename(raw_rank = rank, raw_lfc = lfc)
scd_ranks <- get_ranks("scdistill_pearson") %>% rename(scd_rank = rank, scd_lfc = lfc)
scvi_ranks <- get_ranks("scvi") %>% rename(scvi_rank = rank, scvi_lfc = lfc)

# Combine with COVID annotations
covid_ranks <- COVID_ANNOTATIONS %>%
  left_join(raw_ranks, by = "gene") %>%
  left_join(scd_ranks, by = "gene") %>%
  left_join(scvi_ranks, by = "gene") %>%
  mutate(
    raw_detected = !is.na(raw_rank),
    scd_detected = !is.na(scd_rank),
    scvi_detected = !is.na(scvi_rank),
    detection_status = case_when(
      raw_detected & scd_detected & scvi_detected ~ "All 3",
      raw_detected & scd_detected ~ "Raw + scDistill",
      raw_detected & scvi_detected ~ "Raw + scVI",
      scd_detected & scvi_detected ~ "scDistill + scVI",
      raw_detected ~ "Raw only",
      scd_detected ~ "scDistill only",
      scvi_detected ~ "scVI only",
      TRUE ~ "Not detected"
    ),
    # Format ranks for display
    raw_display = ifelse(is.na(raw_rank), "—", as.character(raw_rank)),
    scd_display = ifelse(is.na(scd_rank), "—", as.character(scd_rank)),
    scvi_display = ifelse(is.na(scvi_rank), "—", as.character(scvi_rank))
  )

# ------------------------------------------------------------------------------
# Create table
# ------------------------------------------------------------------------------
tbl <- covid_ranks %>%
  select(gene, category, description, raw_display, scd_display, scvi_display, detection_status, reference) %>%
  gt() %>%
  tab_header(
    title = md("**COVID-19 Signature Genes: Detection Rank Comparison**"),
    subtitle = "Monocyte DE analysis - Rank by |LFC| (lower = stronger signal)"
  ) %>%
  cols_label(
    gene = "Gene",
    category = "Category",
    description = "Function",
    raw_display = "Raw",
    scd_display = "scDistill",
    scvi_display = "scVI",
    detection_status = "Detected by",
    reference = "Key Reference"
  ) %>%
  # Color by detection status
  tab_style(
    style = cell_fill(color = "#E8F5E9"),  # Green - all 3
    locations = cells_body(rows = detection_status == "All 3")
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFF3E0"),  # Orange - 2 methods
    locations = cells_body(rows = detection_status %in% c("Raw + scDistill", "Raw + scVI", "scDistill + scVI"))
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFEBEE"),  # Red - 1 method only
    locations = cells_body(rows = detection_status %in% c("Raw only", "scDistill only", "scVI only"))
  ) %>%
  tab_style(
    style = cell_fill(color = "#F5F5F5"),  # Gray - not detected
    locations = cells_body(rows = detection_status == "Not detected")
  ) %>%
  # Bold gene names
  tab_style(
    style = cell_text(weight = "bold"),
    locations = cells_body(columns = gene)
  ) %>%
  # Highlight top ranks
  tab_style(
    style = cell_text(weight = "bold", color = "#E64B35"),
    locations = cells_body(columns = raw_display, rows = raw_display %in% c("1", "2", "3", "4", "5"))
  ) %>%
  tab_style(
    style = cell_text(weight = "bold", color = "#E64B35"),
    locations = cells_body(columns = scd_display, rows = scd_display %in% c("1", "2", "3", "4", "5"))
  ) %>%
  tab_style(
    style = cell_text(weight = "bold", color = "#E64B35"),
    locations = cells_body(columns = scvi_display, rows = scvi_display %in% c("1", "2", "3", "4", "5"))
  ) %>%
  # Group by category
  tab_row_group(
    label = "Interferon-Stimulated Genes (ISG)",
    rows = category == "ISG"
  ) %>%
  tab_row_group(
    label = "Inflammatory Markers",
    rows = category == "Inflammatory"
  ) %>%
  tab_row_group(
    label = "Cytokines/Chemokines",
    rows = category == "Cytokine"
  ) %>%
  tab_row_group(
    label = "Monocyte Markers",
    rows = category == "Monocyte"
  ) %>%
  cols_hide(columns = category) %>%
  tab_footnote(
    footnote = "Green = detected by all 3 methods; Orange = detected by 2 methods; Pink = detected by 1 method; Gray = not detected",
    locations = cells_column_labels(columns = detection_status)
  ) %>%
  tab_source_note(
    source_note = md(sprintf(
      "**Summary**: Raw detected %d/%d, scDistill detected %d/%d, scVI detected %d/%d COVID genes",
      sum(covid_ranks$raw_detected), nrow(covid_ranks),
      sum(covid_ranks$scd_detected), nrow(covid_ranks),
      sum(covid_ranks$scvi_detected), nrow(covid_ranks)
    ))
  ) %>%
  tab_options(
    table.font.size = px(11),
    heading.title.font.size = px(16),
    row_group.font.weight = "bold"
  )

# Save
gtsave(tbl, file.path(FIGURES_DIR, "table_covid_gene_ranks.html"))
message("Saved: table_covid_gene_ranks.html")

# ------------------------------------------------------------------------------
# Summary statistics
# ------------------------------------------------------------------------------
message("\n=== Detection Summary ===")
message(sprintf("Raw: %d/28 COVID genes detected", sum(covid_ranks$raw_detected)))
message(sprintf("scDistill: %d/28 COVID genes detected", sum(covid_ranks$scd_detected)))
message(sprintf("scVI: %d/28 COVID genes detected", sum(covid_ranks$scvi_detected)))

message("\n=== Unique detections ===")
message(sprintf("scDistill only: %s",
                paste(covid_ranks$gene[covid_ranks$detection_status == "scDistill only"], collapse = ", ")))
message(sprintf("scVI only: %s",
                paste(covid_ranks$gene[covid_ranks$detection_status == "scVI only"], collapse = ", ")))

message("\nDone!")
