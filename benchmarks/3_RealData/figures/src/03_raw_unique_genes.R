# ==============================================================================
# 03_raw_unique_genes.R - Raw-unique genes (potential false positives)
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Analyzing Raw-unique genes (potential false positives)...")

# ------------------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------------------
all_de <- load_all_de()
mono_de <- all_de %>% filter(celltype == "Monocyte")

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

# Raw-unique genes
only_raw <- setdiff(raw_genes, c(scd_genes, scvi_genes))

message(sprintf("Raw-unique genes: %d", length(only_raw)))
message(sprintf("COVID genes in Raw-unique: %d", sum(only_raw %in% ALL_COVID_GENES)))

# ------------------------------------------------------------------------------
# Get details for Raw-unique genes
# ------------------------------------------------------------------------------
raw_unique_details <- mono_de %>%
  filter(method == "raw", gene %in% only_raw) %>%
  arrange(desc(abs(lfc))) %>%
  select(gene, lfc, fdr) %>%
  mutate(
    is_covid = gene %in% ALL_COVID_GENES,
    lfc = round(lfc, 2),
    fdr = signif(fdr, 3)
  )

# ------------------------------------------------------------------------------
# Table: Top Raw-unique genes by |LFC|
# ------------------------------------------------------------------------------
top_raw_unique <- raw_unique_details %>%
  head(50) %>%
  gt() %>%
  tab_header(
    title = md("**Raw-Unique DE Genes (Top 50 by |LFC|)**"),
    subtitle = sprintf("Total: %d genes unique to Raw (not detected by scDistill or scVI)", length(only_raw))
  ) %>%
  cols_label(
    gene = "Gene",
    lfc = "Log2 FC",
    fdr = "FDR",
    is_covid = "COVID Gene?"
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFEBEE"),
    locations = cells_body(rows = is_covid == TRUE)
  ) %>%
  tab_style(
    style = cell_fill(color = "#F5F5F5"),
    locations = cells_body(rows = is_covid == FALSE)
  ) %>%
  tab_style(
    style = cell_text(color = "#E64B35"),
    locations = cells_body(columns = lfc, rows = lfc > 0)
  ) %>%
  tab_style(
    style = cell_text(color = "#4DBBD5"),
    locations = cells_body(columns = lfc, rows = lfc < 0)
  ) %>%
  tab_source_note(
    source_note = md("**Note**: These genes are detected as DE by Raw but NOT by scDistill or scVI. Gray background = potential false positives.")
  )

gtsave(top_raw_unique, file.path(FIGURES_DIR, "table03a_raw_unique_top50.html"))
message("Saved: table03a_raw_unique_top50.html")

# ------------------------------------------------------------------------------
# Full list as CSV for reference
# ------------------------------------------------------------------------------
write_csv(raw_unique_details, file.path(FIGURES_DIR, "table03_raw_unique_full.csv"))
message("Saved: table03_raw_unique_full.csv")

# ------------------------------------------------------------------------------
# Analysis: What are these genes?
# Known batch effect / technical artifact genes
# ------------------------------------------------------------------------------
# Common batch effect genes (ribosomal, mitochondrial, stress response)
BATCH_EFFECT_PATTERNS <- c(
  "^RPL", "^RPS",  # Ribosomal
  "^MT-",          # Mitochondrial
  "^MTRNR",        # Mitochondrial rRNA
  "^HB[AB]",       # Hemoglobin
  "^IGH", "^IGK", "^IGL",  # Immunoglobulin
  "^TRA", "^TRB", "^TRG", "^TRD"  # T cell receptor
)

# Classify Raw-unique genes
raw_unique_classified <- raw_unique_details %>%
  mutate(
    category = case_when(
      is_covid ~ "COVID Gene",
      grepl(paste(BATCH_EFFECT_PATTERNS, collapse = "|"), gene) ~ "Technical/Batch",
      TRUE ~ "Unknown"
    )
  )

# Summary
category_summary <- raw_unique_classified %>%
  group_by(category) %>%
  summarize(
    n = n(),
    pct = round(100 * n() / nrow(raw_unique_classified), 1),
    examples = paste(head(gene, 5), collapse = ", ")
  )

tbl_category <- category_summary %>%
  gt() %>%
  tab_header(
    title = md("**Classification of Raw-Unique Genes**"),
    subtitle = "Potential sources of false positives"
  ) %>%
  cols_label(
    category = "Category",
    n = "Count",
    pct = "%",
    examples = "Example Genes"
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFEBEE"),
    locations = cells_body(rows = category == "Technical/Batch")
  )

gtsave(tbl_category, file.path(FIGURES_DIR, "table03b_raw_unique_categories.html"))
message("Saved: table03b_raw_unique_categories.html")

# Print summary
message("\n=== Raw-Unique Gene Categories ===")
print(category_summary)

message("\nDone!")
