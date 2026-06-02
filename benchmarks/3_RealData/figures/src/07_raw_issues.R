# ==============================================================================
# 07_raw_issues.R - Raw pseudobulk issues: batch effect analysis
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Creating Raw issues analysis...")

# ------------------------------------------------------------------------------
# Load COVID gene rank comparison
# ------------------------------------------------------------------------------
rank_data <- read_csv(file.path(FIGURES_DIR, "data_covid_rank_comparison.csv"),
                      show_col_types = FALSE)

# ------------------------------------------------------------------------------
# Table: COVID gene rank comparison (Raw vs scDistill)
# ------------------------------------------------------------------------------
tbl_rank <- rank_data %>%
  mutate(
    raw_de_label = ifelse(raw_de, "Yes", "No"),
    scd_de_label = ifelse(scd_de, "Yes", "No"),
    rank_change = case_when(
      rank_improvement > 100 ~ paste0("+", rank_improvement, " (improved)"),
      rank_improvement < -100 ~ paste0(rank_improvement, " (worse)"),
      TRUE ~ as.character(rank_improvement)
    )
  ) %>%
  select(gene, raw_lfc, scd_lfc, raw_rank, scd_rank, rank_improvement, raw_de_label, scd_de_label) %>%
  arrange(desc(rank_improvement)) %>%
  gt() %>%
  tab_header(
    title = md("**COVID Gene Ranking: Raw vs scDistill**"),
    subtitle = "Monocyte — Lower rank = stronger signal, higher priority"
  ) %>%
  cols_label(
    gene = "Gene",
    raw_lfc = "Raw LFC",
    scd_lfc = "scDistill LFC",
    raw_rank = "Raw Rank",
    scd_rank = "scDistill Rank",
    rank_improvement = "Improvement",
    raw_de_label = "Raw DE",
    scd_de_label = "scDistill DE"
  ) %>%
  fmt_number(columns = c(raw_lfc, scd_lfc), decimals = 2) %>%
  # Highlight OAS1 (missed by Raw)
  tab_style(
    style = cell_fill(color = "#FFEBEE"),
    locations = cells_body(rows = raw_de_label == "No")
  ) %>%
  tab_style(
    style = cell_text(weight = "bold"),
    locations = cells_body(rows = raw_de_label == "No")
  ) %>%
  # Highlight large improvements
  tab_style(
    style = cell_fill(color = "#E8F5E9"),
    locations = cells_body(columns = rank_improvement, rows = rank_improvement > 100)
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFF3E0"),
    locations = cells_body(columns = rank_improvement, rows = rank_improvement < -100)
  ) %>%
  tab_source_note(
    source_note = md("**Red row**: Gene missed by Raw but detected by scDistill")
  ) %>%
  tab_source_note(
    source_note = md("**Green**: Rank improved (signal stronger in scDistill); **Orange**: Rank worse")
  ) %>%
  tab_options(
    table.font.size = px(13),
    heading.title.font.size = px(18),
    table.width = px(900)
  )

gtsave(tbl_rank, file.path(FIGURES_DIR, "table07_raw_rank_issues.html"))
message("Saved: table07_raw_rank_issues.html")

# ------------------------------------------------------------------------------
# Summary statistics
# ------------------------------------------------------------------------------
message("\n=== Summary ===")
message(sprintf("COVID genes detected - Raw: %d/22, scDistill: %d/22",
                sum(rank_data$raw_de), sum(rank_data$scd_de)))
message(sprintf("Average rank - Raw: %.0f, scDistill: %.0f",
                mean(rank_data$raw_rank), mean(rank_data$scd_rank)))
message(sprintf("Average rank improvement: %.0f", mean(rank_data$rank_improvement)))

# Genes missed by Raw
missed <- rank_data %>% filter(!raw_de & scd_de)
if (nrow(missed) > 0) {
  message("\nGenes missed by Raw but detected by scDistill:")
  for (i in seq_len(nrow(missed))) {
    message(sprintf("  %s: Raw rank %d, scDistill rank %d",
                    missed$gene[i], missed$raw_rank[i], missed$scd_rank[i]))
  }
}

# ------------------------------------------------------------------------------
# Table: Study-wise LFC difference (batch effect evidence)
# ------------------------------------------------------------------------------
study_lfc <- read_csv(file.path(FIGURES_DIR, "data_study_lfc_diff.csv"),
                      show_col_types = FALSE)

tbl_study <- study_lfc %>%
  mutate(
    severity = case_when(
      lfc_diff > 1.0 ~ "***",
      lfc_diff > 0.5 ~ "**",
      lfc_diff > 0.3 ~ "*",
      TRUE ~ ""
    )
  ) %>%
  gt() %>%
  tab_header(
    title = md("**Batch Effect: Study-wise LFC Difference**"),
    subtitle = "COVID genes show different LFC in Wilk vs Stephenson (Raw data)"
  ) %>%
  cols_label(
    gene = "Gene",
    wilk_lfc = "Wilk LFC",
    stephenson_lfc = "Stephenson LFC",
    lfc_diff = "|Difference|",
    avg_lfc = "Average LFC",
    severity = ""
  ) %>%
  fmt_number(columns = c(wilk_lfc, stephenson_lfc, lfc_diff, avg_lfc), decimals = 2) %>%
  # Highlight large differences
  tab_style(
    style = cell_fill(color = "#FFEBEE"),
    locations = cells_body(columns = lfc_diff, rows = lfc_diff > 1.0)
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFF3E0"),
    locations = cells_body(columns = lfc_diff, rows = lfc_diff > 0.5 & lfc_diff <= 1.0)
  ) %>%
  tab_style(
    style = cell_text(weight = "bold"),
    locations = cells_body(rows = lfc_diff > 1.0)
  ) %>%
  tab_source_note(
    source_note = md("*** |Diff| > 1.0 (severe), ** |Diff| > 0.5 (moderate), * |Diff| > 0.3 (mild)")
  ) %>%
  tab_source_note(
    source_note = md("Large differences indicate batch effects that Raw pseudobulk cannot correct")
  ) %>%
  tab_options(
    table.font.size = px(13),
    heading.title.font.size = px(18),
    table.width = px(800)
  )

gtsave(tbl_study, file.path(FIGURES_DIR, "table07b_study_lfc_diff.html"))
message("Saved: table07b_study_lfc_diff.html")

# ------------------------------------------------------------------------------
# Table: Raw Pseudobulk False Positive Analysis
# ------------------------------------------------------------------------------
#
# Key evidence:
# 1. Raw DE detects 576 low-expression (<50) non-COVID genes as significant
# 2. Of these, 452 (78.5%) are NOT DE in scDistill
# 3. Meanwhile, ALL COVID genes (20/20) remain DE in scDistill
#
# Independent criteria for "likely false positive":
# - Low expression: Technical noise is high (statistical fact)
# - Not COVID-related: No biological relevance expected (literature-based)
#
# ------------------------------------------------------------------------------

evidence_data <- read_csv(file.path(FIGURES_DIR, "data_raw_issues_evidence.csv"),
                          show_col_types = FALSE)

# Table 1: Representative examples
tbl_evidence <- evidence_data %>%
  mutate(
    scd_de = case_when(
      is.na(scd_lfc) ~ "N/A",
      abs(scd_lfc) >= 0.5 ~ "Yes",
      TRUE ~ "No"
    )
  ) %>%
  select(gene, category, baseMean, lfc, lfcSE, relative_se, scd_lfc, scvi_lfc, scd_de, is_covid_related) %>%
  gt(groupname_col = "category") %>%
  tab_header(
    title = md("**Raw Pseudobulk Issues: Low-Expression Gene Analysis**"),
    subtitle = md("Genes significant in Raw DE (FDR < 0.05, |LFC| ≥ 0.5)")
  ) %>%
  cols_label(
    gene = "Gene",
    baseMean = "Expression",
    lfc = "Raw LFC",
    lfcSE = "SE",
    relative_se = "SE/|LFC|",
    scd_lfc = "scDistill LFC",
    scvi_lfc = "scVI LFC",
    scd_de = "scDistill DE?",
    is_covid_related = "COVID Gene?"
  ) %>%
  fmt_number(columns = c(lfc, lfcSE, relative_se, scd_lfc, scvi_lfc), decimals = 2) %>%
  fmt_number(columns = baseMean, decimals = 0) %>%
  # Highlight low expression
  tab_style(
    style = cell_fill(color = "#FFF3E0"),
    locations = cells_body(columns = baseMean, rows = baseMean < 50)
  ) %>%
  # Highlight "No" in scDistill DE
  tab_style(
    style = list(cell_fill(color = "#FFCDD2"), cell_text(weight = "bold")),
    locations = cells_body(columns = scd_de, rows = scd_de == "No")
  ) %>%
  # Highlight "Yes" in scDistill DE for COVID genes
  tab_style(
    style = list(cell_fill(color = "#C8E6C9")),
    locations = cells_body(columns = scd_de, rows = scd_de == "Yes")
  ) %>%
  # Bold row groups
  tab_style(
    style = cell_text(weight = "bold", size = px(13)),
    locations = cells_row_groups()
  ) %>%
  tab_spanner(
    label = "Raw DE Statistics",
    columns = c(lfc, lfcSE, relative_se)
  ) %>%
  tab_spanner(
    label = "Batch-Corrected LFC",
    columns = c(scd_lfc, scvi_lfc)
  ) %>%
  tab_source_note(
    source_note = md("**Low Expression group**: 576 genes with baseMean < 50 detected by Raw DE")
  ) %>%
  tab_source_note(
    source_note = md("Of these, **452 (78.5%) are NOT DE in scDistill** — likely false positives in Raw")
  ) %>%
  tab_source_note(
    source_note = md("**COVID genes: 20/20 (100%) remain DE in scDistill** — true biological signals preserved")
  ) %>%
  tab_options(
    table.font.size = px(11),
    heading.title.font.size = px(15),
    heading.subtitle.font.size = px(11),
    table.width = px(950),
    row_group.font.size = px(12)
  )

gtsave(tbl_evidence, file.path(FIGURES_DIR, "table_raw_false_positives.html"))
message("Saved: table_raw_false_positives.html")

message("\nDone!")
