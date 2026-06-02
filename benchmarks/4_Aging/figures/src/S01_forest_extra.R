#!/usr/bin/env Rscript
# ==============================================================================
# S01_forest_extra.R - Supplementary Figure 6A
# Forest plots for the validated aging markers not shown in main Fig 5b.
# ==============================================================================
# TODO: This script is a TEMPLATE. It requires data/aging/forest_extra.csv
# (see ../INSTRUCTIONS.md). Replace the stop() call below with the actual
# loader once the data is in place.

source(here::here("benchmarks/4_Aging/figures/src/00_setup.R"))

forest <- load_forest_extra()  # gene, study, log2fc, ci_low, ci_high, adj_p, significant

# Order markers by number of supporting studies, then by mean |log2fc|
ranking <- forest %>%
  group_by(gene) %>%
  summarise(
    n_sig = sum(significant, na.rm = TRUE),
    mean_abs_lfc = mean(abs(log2fc), na.rm = TRUE),
    .groups = "drop"
  ) %>%
  arrange(desc(n_sig), desc(mean_abs_lfc))

forest <- forest %>%
  mutate(
    gene = factor(gene, levels = rev(ranking$gene)),
    sig_label = factor(ifelse(significant, "FDR<0.05", "n.s."),
                       levels = c("FDR<0.05", "n.s."))
  )

p <- ggplot(forest, aes(x = log2fc, y = study, color = sig_label)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey60") +
  geom_errorbarh(aes(xmin = ci_low, xmax = ci_high), height = 0.25, linewidth = 0.9) +
  geom_point(size = 3) +
  facet_wrap(~ gene, ncol = 4) +
  scale_color_manual(values = c("FDR<0.05" = "#D73027", "n.s." = "grey60")) +
  labs(
    title = "Validated aging markers beyond main Fig 5b",
    subtitle = "Per-study log2 fold change with 95% CI; red dots are significant (adj p < 0.05).",
    x = "log2 fold change (old / young)", y = NULL, color = NULL
  ) +
  theme_aging()

save_panel(p, "figS6A_forest_extra", width = 18, height = 12)
