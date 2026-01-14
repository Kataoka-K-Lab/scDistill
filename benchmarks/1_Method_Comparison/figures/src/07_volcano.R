# ==============================================================================
# 07_volcano.R - Volcano plots per method/scenario
# X: LFC, Y: -log10(confidence), true positive DE genes highlighted in red
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

message("Creating volcano plots...")

# Load DE data with ground truth
de_data <- load_all_de_with_gt()

# Define confidence thresholds for each method
# scDistill: proba_de (0-1, higher = more confident)
# scVI/scANVI: bayes_factor (log scale, higher = more confident)
# scDisInFact: gene_score (higher = more condition-associated)

# Transform confidence to comparable scale and identify overlaps
de_data_volcano <- de_data %>%
  filter(!is.na(lfc_mean), !is.na(confidence)) %>%
  mutate(
    # Transform confidence to interpretable scale
    # For scDistill/scDistill_fastmnn: -log10(fdr), already transformed in load_all_de_with_gt
    # For scVI/scANVI: bayes_factor (log scale, higher = more confident)
    # For scDisInFact: gene_score (higher = more condition-associated)
    neg_log_conf = case_when(
      method %in% c("scdistill", "scdistill_fastmnn") ~ pmin(confidence, 50),  # -log10(fdr), cap at 50
      method %in% c("scvi", "scanvi") ~ pmin(confidence, 20),  # bayes_factor, cap at 20
      method == "scdisinfact" ~ confidence / max(confidence, na.rm = TRUE),  # normalize to 0-1
      TRUE ~ NA_real_
    ),
    # Classify genes
    is_tp = gt_is_de & is_de,  # True positive (overlap)
    is_fp = !gt_is_de & is_de,  # False positive
    is_fn = gt_is_de & !is_de,  # False negative
    is_tn = !gt_is_de & !is_de, # True negative
    gene_class = case_when(
      is_tp ~ "True Positive",
      is_fp ~ "False Positive",
      is_fn ~ "False Negative",
      TRUE ~ "True Negative"
    ),
    gene_class = factor(gene_class, levels = c("True Positive", "False Positive", "False Negative", "True Negative"))
  )

# Color palette for gene classes
class_colors <- c(
  "True Positive" = "#E41A1C",   # Red
  "False Positive" = "#FF7F00",  # Orange
  "False Negative" = "#377EB8",  # Blue
  "True Negative" = "grey70"     # Grey
)

# Create volcano plots for each scenario
for (scenario in SCENARIOS) {
  message(sprintf("Creating volcano for scenario %d...", scenario))

  scenario_data <- de_data_volcano %>%
    filter(scenario == !!scenario)

  if (nrow(scenario_data) == 0) {
    next
  }

  # Create volcano plot
  p <- ggplot(scenario_data, aes(x = lfc_mean, y = neg_log_conf, color = gene_class)) +
    geom_point(data = . %>% filter(gene_class == "True Negative"), size = 0.5, alpha = 0.3) +
    geom_point(data = . %>% filter(gene_class == "False Negative"), size = 1, alpha = 0.6) +
    geom_point(data = . %>% filter(gene_class == "False Positive"), size = 1, alpha = 0.6) +
    geom_point(data = . %>% filter(gene_class == "True Positive"), size = 1.5, alpha = 0.8) +
    geom_vline(xintercept = 0, linetype = "dashed", color = "grey50") +
    facet_wrap(~ method_label, ncol = 2, scales = "free_y") +
    scale_color_manual(values = class_colors) +
    labs(
      title = sprintf("Volcano Plots - %s", SCENARIO_NAMES[as.character(scenario)]),
      x = "log2 Fold Change",
      y = "Confidence Score",
      color = "Classification"
    ) +
    theme_benchmark() +
    theme(
      legend.position = "bottom",
      strip.text = element_text(face = "bold")
    ) +
    guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))

  save_plot(p, sprintf("fig07_volcano_scenario%d", scenario), width = 10, height = 10)
}

# Create summary showing TP/FP/FN counts
summary_data <- de_data_volcano %>%
  group_by(scenario, scenario_name, method, method_label) %>%
  summarize(
    TP = sum(is_tp, na.rm = TRUE),
    FP = sum(is_fp, na.rm = TRUE),
    FN = sum(is_fn, na.rm = TRUE),
    TN = sum(is_tn, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  pivot_longer(
    cols = c(TP, FP, FN, TN),
    names_to = "class",
    values_to = "count"
  ) %>%
  mutate(class = factor(class, levels = c("TP", "FP", "FN", "TN")))

class_colors_short <- c(
  "TP" = "#E41A1C",
  "FP" = "#FF7F00",
  "FN" = "#377EB8",
  "TN" = "grey70"
)

p_summary <- ggplot(summary_data %>% filter(class != "TN"),
                    aes(x = method_label, y = count, fill = class)) +
  geom_bar(stat = "identity", position = "stack") +
  facet_wrap(~ scenario_name, ncol = 3) +
  scale_fill_manual(values = class_colors_short) +
  labs(
    title = "DE Gene Classification Summary",
    x = NULL,
    y = "Number of Genes",
    fill = "Class"
  ) +
  theme_benchmark() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "bottom"
  )

save_plot(p_summary, "fig07b_de_classification_summary", width = 14, height = 10)

message("Done!")
