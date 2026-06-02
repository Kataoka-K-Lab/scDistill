#!/usr/bin/env Rscript
# ==============================================================================
# S03_composition.R - Supplementary Figure 6C
# Per-study cell-type composition by age group.
# ==============================================================================
# TODO: requires data/aging/celltype_composition.csv

source(here::here("benchmarks/4_Aging/figures/src/00_setup.R"))

comp <- load_composition()
comp <- comp %>%
  mutate(age_group = factor(age_group, levels = c("young", "old")))

p <- ggplot(comp, aes(x = age_group, y = pct, fill = celltype)) +
  geom_col(width = 0.8) +
  facet_wrap(~ study, nrow = 1) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1),
                     expand = expansion(mult = c(0, 0.05))) +
  labs(
    title = "Cell-type composition by study and age group",
    x = NULL, y = "Fraction of cells", fill = "Cell type"
  ) +
  theme_aging() +
  theme(legend.position = "right")

save_panel(p, "figS6C_composition", width = 16, height = 6)
