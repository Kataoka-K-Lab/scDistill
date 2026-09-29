#!/usr/bin/env Rscript
# ==============================================================================
# S05_gsea_extended.R - Supplementary Figure 5
# COVID-19 extended pathway enrichment analysis.
# Produces:
#   figS5_gsea_extended_nes      - Extended NES heatmap (literature-curated pathways)
#   figS5_covid_pathway_comparison - Method dot comparison on curated pathways
#   figS5_pathway_counts         - # significant pathways per method/celltype
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

OUTPUT_DIR <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

GSEA_DIR <- file.path(RESULTS_DIR, "gsea_results")

# ------------------------------------------------------------------------------
# Load GSEA results
# ------------------------------------------------------------------------------
message("Loading GSEA results...")

gsea_path <- file.path(GSEA_DIR, "gsea_combined.csv")
if (!file.exists(gsea_path)) {
  gsea_path <- file.path(GSEA_DIR, "gsea_covid_pathways.csv")
}
stopifnot(file.exists(gsea_path))

# scGen is intentionally excluded from the COVID GSEA comparison.
gsea <- read_csv(gsea_path, show_col_types = FALSE) %>%
  filter(!grepl("scgen", method, ignore.case = TRUE)) %>%
  mutate(
    method_label = case_when(
      grepl("scdistill", method) ~ "scDistill",
      method == "scvi" ~ "scVI",
      method == "scanvi" ~ "scANVI",
      method == "scdisinfact" ~ "scDisInFact",
      method == "raw" ~ "Raw",
      TRUE ~ method
    )
  )

message(sprintf("Loaded %d GSEA records", nrow(gsea)))

# Literature-curated COVID-relevant pathways
covid_pathways <- c(
  "Interferon Alpha Response",
  "Interferon Gamma Response",
  "Inflammatory Response",
  "TNF-alpha Signaling via NF-kB",
  "IL-6/JAK/STAT3 Signaling",
  "Complement",
  "Allograft Rejection",
  "Coagulation",
  "IL-2/STAT5 Signaling",
  "Oxidative Phosphorylation",
  "Reactive Oxygen Species Pathway",
  "Apoptosis",
  "P53 Pathway",
  "Hypoxia",
  "mTORC1 Signaling",
  "Unfolded Protein Response"
)

method_order <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")

base_theme <- theme_bw(base_size = BASE_SIZE) +
  theme(
    strip.background = element_rect(fill = "grey92", color = NA),
    strip.text = element_text(face = "bold", size = BASE_SIZE - 1),
    axis.text.x = element_text(angle = 45, hjust = 1, size = BASE_SIZE - 2, face = "bold"),
    axis.text.y = element_text(size = BASE_SIZE - 2),
    axis.title = element_text(size = BASE_SIZE - 1),
    panel.grid = element_blank(),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    plot.subtitle = element_text(size = BASE_SIZE - 2, hjust = 0.5, color = "grey30"),
    legend.title = element_text(face = "bold", size = BASE_SIZE - 1),
    legend.text = element_text(size = BASE_SIZE - 2),
    legend.position = "right"
  )

# ==============================================================================
# Panel 1: Extended NES heatmap on curated COVID pathways
# ==============================================================================
message("Creating extended NES heatmap...")

gsea_covid <- gsea %>%
  filter(Term %in% covid_pathways, method_label %in% method_order) %>%
  mutate(
    method_label = factor(method_label, levels = method_order),
    # Keep all 16 curated pathways as rows (missing ones render grey via na.value)
    Term = factor(Term, levels = rev(covid_pathways)),
    celltype_display = CELLTYPE_LABELS[celltype],
    celltype_display = factor(celltype_display, levels = CELLTYPE_LABELS)
  )

p_nes <- ggplot(gsea_covid,
       aes(x = method_label, y = Term, fill = NES)) +
  geom_tile(color = "white", linewidth = 0.6) +
  geom_text(aes(label = ifelse(!is.na(`FDR q-val`) & `FDR q-val` < 0.25, "*", "")),
            size = 7, fontface = "bold") +
  facet_wrap(~ celltype_display, nrow = 1, drop = FALSE) +
  scale_y_discrete(drop = FALSE) +
  scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B",
                       midpoint = 0, name = "NES",
                       limits = c(-3, 3), oob = scales::squish,
                       na.value = "grey92") +
  labs(
    title = "GSEA on COVID-19 MSigDB Hallmark gene sets (literature-curated subset)",
    subtitle = "Normalized enrichment scores (* = FDR < 0.25); grey = not enriched or not tested (no DE genes).",
    x = NULL, y = NULL
  ) +
  base_theme

ggsave(file.path(OUTPUT_DIR, "figS5_gsea_extended_nes.pdf"),
       p_nes, width = fig_dim("figS7a")$w, height = fig_dim("figS7a")$h)
ggsave(file.path(OUTPUT_DIR, "figS5_gsea_extended_nes.png"),
       p_nes, width = fig_dim("figS7a")$w, height = fig_dim("figS7a")$h, dpi = fig_dim("figS7a")$dpi)
message("Saved: figS5_gsea_extended_nes.pdf/png")

# NOTE: the method-level dot-summary panel was removed; every quantity in it is
# directly readable from the per-cell-type NES heatmap above (avoids redundancy).
# Remove its stale output if present.
for (ext in c("pdf", "png")) {
  fp <- file.path(OUTPUT_DIR, paste0("figS5_covid_pathway_comparison.", ext))
  if (file.exists(fp)) { file.remove(fp); message("Removed redundant: ", basename(fp)) }
}

# ==============================================================================
# Panel 2: Significant pathway counts per method
# ==============================================================================
message("Creating pathway count bar chart...")

# Ensure every method x celltype combination appears (zeros included)
pathway_counts <- gsea %>%
  filter(method_label %in% method_order, `FDR q-val` < 0.25) %>%
  group_by(method_label, celltype) %>%
  summarise(n_sig = n_distinct(Term), .groups = "drop")

all_combos <- expand_grid(
  method_label = method_order,
  celltype = names(CELLTYPE_LABELS)
)

pathway_counts <- all_combos %>%
  left_join(pathway_counts, by = c("method_label", "celltype")) %>%
  mutate(
    n_sig = replace_na(n_sig, 0L),
    method_label = factor(method_label, levels = method_order),
    celltype_display = CELLTYPE_LABELS[celltype],
    celltype_display = factor(celltype_display, levels = CELLTYPE_LABELS)
  )

p_counts <- ggplot(pathway_counts,
       aes(x = method_label, y = n_sig, fill = method_label)) +
  geom_bar(stat = "identity", width = 0.78) +
  geom_text(aes(label = n_sig), vjust = -0.4, size = 4.8, fontface = "bold") +
  facet_wrap(~ celltype_display, nrow = 1) +
  scale_fill_manual(values = METHOD_COLORS, guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.2))) +
  labs(
    title = "Significant COVID-19 Hallmark gene sets per method",
    subtitle = "FDR < 0.25, by cell type",
    x = NULL, y = "# Significant gene sets"
  ) +
  theme_bw(base_size = BASE_SIZE) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = BASE_SIZE - 2, face = "bold"),
    axis.text.y = element_text(size = BASE_SIZE - 2),
    axis.title = element_text(size = BASE_SIZE - 1),
    strip.background = element_rect(fill = "grey92", color = NA),
    strip.text = element_text(face = "bold", size = BASE_SIZE - 1),
    plot.title = element_text(face = "bold", size = BASE_SIZE + 1, hjust = 0.5),
    plot.subtitle = element_text(size = BASE_SIZE - 2, hjust = 0.5, color = "grey30"),
    panel.grid.minor = element_blank()
  )

ggsave(file.path(OUTPUT_DIR, "figS5_pathway_counts.pdf"),
       p_counts, width = fig_dim("figS7b")$w, height = fig_dim("figS7b")$h)
ggsave(file.path(OUTPUT_DIR, "figS5_pathway_counts.png"),
       p_counts, width = fig_dim("figS7b")$w, height = fig_dim("figS7b")$h, dpi = fig_dim("figS7b")$dpi)
message("Saved: figS5_pathway_counts.pdf/png")

message("\nSupplementary Figure 5 complete!")
