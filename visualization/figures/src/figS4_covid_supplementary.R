#!/usr/bin/env Rscript
# ==============================================================================
# Figure S4: COVID supplementary - individual panels
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

OUTPUT_DIR <- here::here("visualization/figures/supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

save_fig <- function(p, name, w, h) {
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".pdf")), p, width = w, height = h)
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".png")), p, width = w, height = h, dpi = 600)
  message("Saved: ", name)
}

DETECTION_DIR <- file.path(RESULTS_DIR, "covid_gene_detection")
method_order <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")

# ==============================================================================
# S4a: COVID gene signal strength
# ==============================================================================
message("Fig S4a: Gene signal strength...")

gene_ranks <- read_csv(file.path(DETECTION_DIR, "gene_ranks.csv"), show_col_types = FALSE)

gene_ranks <- gene_ranks %>%
  mutate(method_label = factor(method_label, levels = method_order),
         celltype = factor(celltype, levels = CELLTYPES))

rank_sig <- gene_ranks %>%
  filter(!is.na(fdr)) %>%
  mutate(
    neg_log10_fdr = -log10(pmax(fdr, 1e-300)),
    celltype_display = CELLTYPE_LABELS[as.character(celltype)],
    celltype_display = factor(celltype_display, levels = CELLTYPE_LABELS)
  )

p_ranks <- rank_sig %>%
  ggplot(aes(x = method_label, y = neg_log10_fdr, color = method_label)) +
  geom_jitter(width = 0.15, height = 0, alpha = 0.6, size = 2) +
  stat_summary(fun = median, geom = "crossbar",
               width = 0.5, linewidth = 0.6, color = "black") +
  scale_color_manual(values = METHOD_COLORS, guide = "none") +
  facet_wrap(~celltype_display, nrow = 1, scales = "free_y") +
  labs(title = "COVID Gene Signal Strength",
       subtitle = "Higher = more significant (crossbar = median)",
       x = NULL, y = expression(-log[10](FDR))) +
  theme_bw(base_size = 13) +
  theme(axis.text.x = element_text(angle = 30, hjust = 1, size = 10),
        strip.text = element_text(size = 11, face = "bold"),
        strip.background = element_rect(fill = "grey95", color = NA),
        plot.title = element_text(face = "bold", hjust = 0.5, size = 14),
        plot.subtitle = element_text(hjust = 0.5, size = 10))

save_fig(p_ranks, "figS4a_gene_signal_strength", 12, 4.5)

# ==============================================================================
# S4b: Top-K recovery (average)
# ==============================================================================
message("Fig S4b: Top-K recovery...")

topk <- read_csv(file.path(DETECTION_DIR, "topk_enrichment.csv"), show_col_types = FALSE) %>%
  mutate(method_label = factor(method_label, levels = method_order))

topk_avg <- topk %>%
  group_by(method_label, k) %>%
  summarise(recovery_mean = mean(recovery_at_k, na.rm = TRUE),
            recovery_se = sd(recovery_at_k, na.rm = TRUE) / sqrt(n()),
            .groups = "drop")

p_topk <- ggplot(topk_avg, aes(x = k, y = recovery_mean, color = method_label)) +
  geom_line(linewidth = 1) +
  geom_point(size = 3) +
  geom_ribbon(aes(ymin = recovery_mean - recovery_se,
                  ymax = recovery_mean + recovery_se, fill = method_label),
              alpha = 0.15, color = NA) +
  scale_color_manual(values = METHOD_COLORS, name = "Method") +
  scale_fill_manual(values = METHOD_COLORS, guide = "none") +
  scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
  labs(title = "Top-K COVID Gene Recovery",
       subtitle = "Average across cell types",
       x = "K (top genes)", y = "Recovery (%)") +
  theme_bw(base_size = 14) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 14),
        plot.subtitle = element_text(hjust = 0.5, size = 10),
        legend.position = "bottom",
        axis.text = element_text(size = 12))

save_fig(p_topk, "figS4b_topk_recovery", 7, 5)

# ==============================================================================
# S4c: Recall vs FP tradeoff
# ==============================================================================
message("Fig S4c: Recall vs FP...")

detection <- read_csv(file.path(DETECTION_DIR, "detection_summary.csv"), show_col_types = FALSE)

recall_avg <- detection %>%
  filter(celltype == "Average") %>%
  mutate(method_label = factor(method_label, levels = method_order))

fp_path_5 <- file.path(RESULTS_DIR, "null_deg_5methods", "null_deg_by_celltype.csv")
fp_path_2 <- here::here("benchmarks/3_RealData/figures/data/pvalue_summary_all.csv")

if (file.exists(fp_path_5)) {
  fp_data <- read_csv(fp_path_5, show_col_types = FALSE) %>%
    group_by(method) %>%
    summarise(fp_rate = mean(pct_fp, na.rm = TRUE) / 100, .groups = "drop") %>%
    mutate(method_label = case_when(
      method == "Raw" ~ "Raw", method == "scDistill" ~ "scDistill",
      method == "raw" ~ "Raw", method == "scdistill_pearson" ~ "scDistill",
      method == "scvi" ~ "scVI", method == "scanvi" ~ "scANVI",
      method == "scdisinfact" ~ "scDisInFact",
      TRUE ~ method
    ))
} else if (file.exists(fp_path_2)) {
  fp_data <- read_csv(fp_path_2, show_col_types = FALSE) %>%
    transmute(method_label = method, fp_rate = pct_fp / 100)
} else {
  fp_data <- tibble(method_label = character(), fp_rate = numeric())
}

if (nrow(fp_data) > 0 && nrow(recall_avg) > 0) {
  tradeoff <- recall_avg %>%
    select(method_label, recall) %>%
    left_join(fp_data %>% select(method_label, fp_rate), by = "method_label") %>%
    filter(!is.na(fp_rate))

  if (nrow(tradeoff) > 0) {
    p_tradeoff <- ggplot(tradeoff, aes(x = fp_rate * 100, y = recall * 100,
                                        color = method_label, label = method_label)) +
      geom_point(size = 5) +
      ggrepel::geom_text_repel(size = 5, fontface = "bold", max.overlaps = 20) +
      scale_color_manual(values = METHOD_COLORS, guide = "none") +
      labs(title = "Recall vs False Positive Rate",
           x = "False Positive Rate (%)", y = "COVID Gene Recall (%)") +
      theme_bw(base_size = 14) +
      theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 14),
            axis.text = element_text(size = 12))

    save_fig(p_tradeoff, "figS4c_recall_vs_fp", 6, 5)
  }
}

message("Done: Fig S4")
