#!/usr/bin/env Rscript
# ==============================================================================
# S06_topk_aging.R - Supplementary Figure 6F
# Per-method recovery of validated aging markers at top-K ranks.
# ==============================================================================
# TODO: requires data/aging/de_per_study.csv aggregated to method-level ranks
# OR a precomputed data/aging/topk_recovery.csv with columns
#   method, k, recovery_at_k

source(here::here("benchmarks/4_Aging/figures/src/00_setup.R"))

topk_path <- file.path(DATA_DIR, "topk_recovery.csv")
if (!file.exists(topk_path)) {
  stop("Missing ", topk_path,
       "; build it from the per-method DE results before running this script.")
}

topk <- read_csv(topk_path, show_col_types = FALSE) %>%
  mutate(
    method_label = factor(METHOD_LABELS[method],
                          levels = c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact"))
  )

p <- ggplot(topk, aes(x = k, y = recovery_at_k * 100, color = method_label)) +
  geom_line(linewidth = 1.4) +
  geom_point(size = 3.5) +
  scale_color_manual(values = METHOD_COLORS, name = NULL) +
  scale_x_continuous(breaks = c(50, 100, 200, 500, 1000)) +
  scale_y_continuous(limits = c(0, 100)) +
  labs(
    title = "Aging marker recovery at top-K ranked genes",
    subtitle = "Threshold-free evaluation against the 108 validated aging markers.",
    x = "K (number of top-ranked genes)",
    y = "Recovery (%)"
  ) +
  theme_aging()

save_panel(p, "figS6F_topk_aging", width = 11, height = 6)
