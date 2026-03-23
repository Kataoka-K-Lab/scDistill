# ==============================================================================
# 06_false_positive_table.R - False positive gene comparison table
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Creating false positive comparison table...")

# ------------------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------------------
fp_all <- read_csv(file.path(FIGURES_DIR, "data_fp_comparison_all.csv"), show_col_types = FALSE)
fp_ct <- read_csv(file.path(FIGURES_DIR, "data_fp_comparison_celltype.csv"), show_col_types = FALSE)
fp_no_b <- read_csv(file.path(FIGURES_DIR, "data_fp_comparison_no_b.csv"), show_col_types = FALSE)

# ------------------------------------------------------------------------------
# Table 1: Combined table (All cells + Excluding B cells)
# ------------------------------------------------------------------------------

# Prepare both datasets
fp_all_clean <- fp_all %>%
  mutate(
    method_label = METHOD_LABELS[method],
    method_label = factor(method_label, levels = METHOD_LABELS),
    scope = "All cell types"
  )

fp_no_b_clean <- fp_no_b %>%
  mutate(
    method_label = METHOD_LABELS[method],
    method_label = factor(method_label, levels = METHOD_LABELS),
    scope = "Excluding B cells"
  )

# Combine
fp_combined <- bind_rows(fp_all_clean, fp_no_b_clean) %>%
  arrange(scope, method_label) %>%
  select(
    scope,
    method_label,
    `Total DE`,
    Immunoglobulin,
    Mitochondrial,
    Ribosomal,
    `Heat shock`,
    HLA,
    `Total FP-like`,
    `FP %`
  )

tbl_fp <- fp_combined %>%
  gt(groupname_col = "scope") %>%
  tab_header(
    title = md("**Potential False Positive Genes in DE Results**"),
    subtitle = "IG genes in non-B cells are clear batch artifacts"
  ) %>%
  cols_label(
    method_label = "Method",
    `Total DE` = "Total DE",
    Immunoglobulin = "IG",
    Mitochondrial = "MT-",
    Ribosomal = "RPL/RPS",
    `Heat shock` = "HSP",
    HLA = "HLA",
    `Total FP-like` = "Total",
    `FP %` = "%"
  ) %>%
  tab_spanner(
    label = "Potential FP Categories",
    columns = c(Immunoglobulin, Mitochondrial, Ribosomal, `Heat shock`, HLA)
  ) %>%
  tab_spanner(
    label = "FP Summary",
    columns = c(`Total FP-like`, `FP %`)
  ) %>%
  # Style
  tab_style(
    style = cell_text(weight = "bold", size = px(14)),
    locations = cells_body(columns = method_label)
  ) %>%
  tab_style(
    style = cell_text(weight = "bold"),
    locations = cells_column_labels()
  ) %>%
  tab_style(
    style = cell_text(weight = "bold"),
    locations = cells_column_spanners()
  ) %>%
  tab_style(
    style = cell_text(weight = "bold"),
    locations = cells_row_groups()
  ) %>%
  # Highlight high FP%
  tab_style(
    style = cell_fill(color = "#FFEBEE"),
    locations = cells_body(columns = `FP %`, rows = `FP %` > 5)
  ) %>%
  tab_style(
    style = cell_fill(color = "#E8F5E9"),
    locations = cells_body(columns = `FP %`, rows = `FP %` <= 3)
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFF3E0"),
    locations = cells_body(columns = `FP %`, rows = `FP %` > 3 & `FP %` <= 5)
  ) %>%
  tab_source_note(
    source_note = md("**IG**: Immunoglobulin (IGLV/IGKV/IGHV); **MT-**: Mitochondrial; **RPL/RPS**: Ribosomal; **HSP**: Heat shock")
  ) %>%
  tab_source_note(
    source_note = md("Green: FP% <= 3%; Orange: 3-5%; Red: > 5%")
  ) %>%
  tab_options(
    table.font.size = px(14),
    heading.title.font.size = px(18),
    heading.subtitle.font.size = px(13),
    table.width = px(900),
    row_group.font.size = px(14)
  )

gtsave(tbl_fp, file.path(FIGURES_DIR, "table06_false_positives.html"))
message("Saved: table06_false_positives.html")

# ------------------------------------------------------------------------------
# Table 2: Per cell type breakdown
# ------------------------------------------------------------------------------
fp_ct_wide <- fp_ct %>%
  mutate(
    method_label = METHOD_LABELS[method],
    method_label = factor(method_label, levels = METHOD_LABELS),
    celltype_label = CELLTYPE_LABELS[celltype]
  ) %>%
  select(celltype_label, method_label, total_de, Immunoglobulin, `Total FP-like`, `FP %`) %>%
  arrange(celltype_label, method_label)

tbl_fp_ct <- fp_ct_wide %>%
  gt(groupname_col = "celltype_label") %>%
  tab_header(
    title = md("**Potential False Positives by Cell Type**"),
    subtitle = "Breakdown of FP-like genes per cell type"
  ) %>%
  cols_label(
    method_label = "Method",
    total_de = "DE Genes",
    Immunoglobulin = "IG Genes",
    `Total FP-like` = "Total FP",
    `FP %` = "FP %"
  ) %>%
  tab_style(
    style = cell_text(weight = "bold"),
    locations = cells_row_groups()
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFEBEE"),
    locations = cells_body(columns = `FP %`, rows = `FP %` > 10)
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFF3E0"),
    locations = cells_body(columns = `FP %`, rows = `FP %` > 5 & `FP %` <= 10)
  ) %>%
  tab_options(
    table.font.size = px(13),
    heading.title.font.size = px(16),
    row_group.font.size = px(14),
    row_group.font.weight = "bold"
  )

gtsave(tbl_fp_ct, file.path(FIGURES_DIR, "table06b_false_positives_celltype.html"))
message("Saved: table06b_false_positives_celltype.html")

message("\nDone!")
