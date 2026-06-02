#!/usr/bin/env Rscript
# ==============================================================================
# S04_pathway_counts.R - Supplementary Figure 6D
# Number of significant aging pathways per method (GSEA, FDR < 0.25).
# ==============================================================================
# TODO: requires data/aging/pathway_counts.csv

source(here::here("benchmarks/4_Aging/figures/src/00_setup.R"))

counts <- load_pathway_counts() %>%
  mutate(
    method_label = factor(METHOD_LABELS[method],
                          levels = c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact"))
  )

p <- ggplot(counts, aes(x = method_label, y = n_sig_pathways, fill = method_label)) +
  geom_col(width = 0.7) +
  geom_text(aes(label = n_sig_pathways), vjust = -0.4, size = 5.2, fontface = "bold") +
  scale_fill_manual(values = METHOD_COLORS, guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.18))) +
  labs(
    title = "Significant aging pathways per method",
    subtitle = "GSEA on the GO Biological Process collection, FDR < 0.25",
    x = NULL, y = "# Significant pathways"
  ) +
  theme_aging()

save_panel(p, "figS6D_pathway_counts", width = 9, height = 6)
