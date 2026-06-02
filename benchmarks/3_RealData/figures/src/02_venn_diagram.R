# ==============================================================================
# 02_venn_diagram.R - Venn diagram for Raw, scVI, scDistill
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))
library(ggVennDiagram)

message("Creating Venn diagrams...")

# ------------------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------------------
all_de <- load_all_de()

# Focus on Monocyte (most relevant for COVID)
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

# ------------------------------------------------------------------------------
# Venn diagram
# ------------------------------------------------------------------------------
gene_lists <- list(
  "Raw" = raw_genes,
  "scDistill" = scd_genes,
  "scVI" = scvi_genes
)

p_venn <- ggVennDiagram(gene_lists,
                        label = "count",
                        label_alpha = 0,
                        set_size = 5) +
  scale_fill_gradient(low = "white", high = "#E64B35", guide = "none") +
  scale_color_manual(values = c("Raw" = "#808080",
                                "scDistill" = "#E64B35",
                                "scVI" = "#4DBBD5")) +
  labs(title = "DE Gene Overlap (Monocyte)") +
  theme_void() +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    legend.position = "none"
  )

save_plot(p_venn, "fig02_venn_monocyte", width = 7, height = 6)

# ------------------------------------------------------------------------------
# Calculate region statistics
# ------------------------------------------------------------------------------
only_raw <- setdiff(raw_genes, c(scd_genes, scvi_genes))
only_scd <- setdiff(scd_genes, c(raw_genes, scvi_genes))
only_scvi <- setdiff(scvi_genes, c(raw_genes, scd_genes))
raw_scd <- setdiff(intersect(raw_genes, scd_genes), scvi_genes)
raw_scvi <- setdiff(intersect(raw_genes, scvi_genes), scd_genes)
scd_scvi <- setdiff(intersect(scd_genes, scvi_genes), raw_genes)
all_three <- Reduce(intersect, list(raw_genes, scd_genes, scvi_genes))

# Create summary table
region_stats <- tibble(
  Region = c("Raw only", "scDistill only", "scVI only",
             "Raw ∩ scDistill", "Raw ∩ scVI", "scDistill ∩ scVI",
             "All three"),
  `Gene Count` = c(length(only_raw), length(only_scd), length(only_scvi),
                   length(raw_scd), length(raw_scvi), length(scd_scvi),
                   length(all_three)),
  `COVID Genes` = c(
    sum(only_raw %in% ALL_COVID_GENES),
    sum(only_scd %in% ALL_COVID_GENES),
    sum(only_scvi %in% ALL_COVID_GENES),
    sum(raw_scd %in% ALL_COVID_GENES),
    sum(raw_scvi %in% ALL_COVID_GENES),
    sum(scd_scvi %in% ALL_COVID_GENES),
    sum(all_three %in% ALL_COVID_GENES)
  )
) %>%
  mutate(
    `COVID %` = round(100 * `COVID Genes` / `Gene Count`, 1),
    `COVID Gene List` = c(
      paste(intersect(only_raw, ALL_COVID_GENES), collapse = ", "),
      paste(intersect(only_scd, ALL_COVID_GENES), collapse = ", "),
      paste(intersect(only_scvi, ALL_COVID_GENES), collapse = ", "),
      paste(intersect(raw_scd, ALL_COVID_GENES), collapse = ", "),
      paste(intersect(raw_scvi, ALL_COVID_GENES), collapse = ", "),
      paste(intersect(scd_scvi, ALL_COVID_GENES), collapse = ", "),
      paste(intersect(all_three, ALL_COVID_GENES), collapse = ", ")
    )
  )

# Create gt table
tbl_regions <- region_stats %>%
  gt() %>%
  tab_header(
    title = md("**Venn Diagram Region Analysis**"),
    subtitle = "Monocyte DE genes"
  ) %>%
  tab_style(
    style = cell_fill(color = "#E8F5E9"),
    locations = cells_body(rows = Region == "All three")
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFF3E0"),
    locations = cells_body(rows = Region == "Raw ∩ scDistill")
  ) %>%
  tab_style(
    style = cell_fill(color = "#FFEBEE"),
    locations = cells_body(rows = Region == "Raw only")
  ) %>%
  tab_style(
    style = cell_text(weight = "bold"),
    locations = cells_body(columns = Region)
  ) %>%
  tab_footnote(
    footnote = "COVID genes: 28 known COVID-19 signature genes",
    locations = cells_column_labels(columns = `COVID Genes`)
  ) %>%
  tab_options(
    table.font.size = px(14),
    heading.title.font.size = px(18),
    heading.subtitle.font.size = px(14),
    table.width = px(900)
  )

gtsave(tbl_regions, file.path(FIGURES_DIR, "table02_venn_regions.html"))
message("Saved: table02_venn_regions.html")

# Print summary
message("\n=== Venn Region Summary ===")
print(region_stats %>% select(-`COVID Gene List`))

message("\nDone!")
