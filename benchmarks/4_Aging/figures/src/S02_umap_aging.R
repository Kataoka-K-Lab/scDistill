#!/usr/bin/env Rscript
# ==============================================================================
# S02_umap_aging.R - Supplementary Figure 6B
# UMAP comparison across 5 methods, colored by age group and by study.
# ==============================================================================
# TODO: requires data/aging/umap_methods.csv with columns
#   barcode, study, age_group, celltype, method, UMAP1, UMAP2

source(here::here("benchmarks/4_Aging/figures/src/00_setup.R"))

um <- load_umap_methods()
um <- um %>%
  mutate(
    method_label = factor(METHOD_LABELS[method],
                          levels = c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact"))
  )

set.seed(42)
um_plot <- um %>%
  group_by(method_label) %>%
  slice_sample(n = 10000L) %>%
  ungroup()

umap_theme <- theme_aging() +
  theme(
    axis.text = element_blank(),
    axis.ticks = element_blank(),
    axis.title = element_blank()
  )

p_age <- um_plot %>%
  ggplot(aes(x = UMAP1, y = UMAP2, color = age_group)) +
  geom_point(size = 0.2, alpha = 0.5) +
  scale_color_manual(values = AGE_COLORS) +
  facet_wrap(~ method_label, nrow = 1, scales = "free") +
  labs(title = "UMAP by age group", color = "Age") +
  guides(color = guide_legend(override.aes = list(size = 4, alpha = 1))) +
  umap_theme

p_study <- um_plot %>%
  ggplot(aes(x = UMAP1, y = UMAP2, color = study)) +
  geom_point(size = 0.2, alpha = 0.5) +
  facet_wrap(~ method_label, nrow = 1, scales = "free") +
  labs(title = "UMAP by study (batch effect)", color = "Study") +
  guides(color = guide_legend(override.aes = list(size = 4, alpha = 1))) +
  umap_theme

save_panel(p_age,  "figS6B_umap_age",   width = 18, height = 5)
save_panel(p_study, "figS6B_umap_study", width = 18, height = 5)
