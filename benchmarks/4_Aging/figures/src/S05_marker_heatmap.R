#!/usr/bin/env Rscript
# ==============================================================================
# S05_marker_heatmap.R - Supplementary Figure 6E
# Cross-study reproducibility heatmap of the 108 validated aging markers.
# ==============================================================================
# TODO: requires data/aging/de_per_study.csv (study, gene, log2fc, adj_p)
# and data/aging/meta_aging_markers.csv (gene list).

source(here::here("benchmarks/4_Aging/figures/src/00_setup.R"))

markers <- load_meta_markers() %>% pull(gene) %>% unique()
de <- load_de_per_study() %>% filter(gene %in% markers)

# Cluster genes by their cross-study log2fc patterns
mat <- de %>%
  select(gene, study, log2fc) %>%
  pivot_wider(names_from = study, values_from = log2fc, values_fill = NA) %>%
  column_to_rownames("gene")

gene_order <- rownames(mat)[hclust(dist(replace(mat, is.na(mat), 0)))$order]

plot_df <- de %>%
  mutate(
    gene = factor(gene, levels = gene_order),
    signif_mark = ifelse(!is.na(adj_p) & adj_p < 0.05, "*", "")
  )

p <- ggplot(plot_df, aes(x = study, y = gene, fill = log2fc)) +
  geom_tile(color = "white", linewidth = 0.4) +
  geom_text(aes(label = signif_mark), size = 4.5, fontface = "bold") +
  scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B",
                       midpoint = 0, limits = c(-2, 2), oob = scales::squish,
                       name = "log2 FC", na.value = "grey92") +
  labs(
    title = "Cross-study reproducibility of validated aging markers",
    subtitle = "* marks adj p < 0.05; grey = gene not tested in this study.",
    x = NULL, y = NULL
  ) +
  theme_aging() +
  theme(
    axis.text.x = element_text(angle = 30, hjust = 1, face = "bold"),
    axis.text.y = element_text(size = BASE_SIZE - 4),
    panel.grid = element_blank()
  )

save_panel(p, "figS6E_marker_heatmap", width = 11, height = 22)
