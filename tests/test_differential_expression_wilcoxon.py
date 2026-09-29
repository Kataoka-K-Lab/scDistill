import importlib
import unittest

import numpy as np
import torch.nn as nn
from scipy.stats import mannwhitneyu

from scdistill.de import PseudobulkConfig, differential_expression

de_module = importlib.import_module("scdistill.de.differential_expression")


class DifferentialExpressionWilcoxonTests(unittest.TestCase):
    def test_wilcoxon_uses_direct_corrected_sample_means(self):
        # Three independent sample profiles per group, with two cells per sample.
        corrected = np.array([
            [1.0, 4.0], [1.0, 4.0],
            [2.0, 4.0], [2.0, 4.0],
            [3.0, 4.0], [3.0, 4.0],
            [0.0, 4.0], [0.0, 4.0],
            [1.0, 4.0], [1.0, 4.0],
            [2.0, 4.0], [2.0, 4.0],
        ])
        original = de_module._get_corrected_expression
        de_module._get_corrected_expression = lambda **kwargs: corrected.copy()
        try:
            samples = np.repeat(np.array(["a", "b", "c", "d", "e", "f"]), 2)
            result = differential_expression(
                idx1=np.arange(6),
                idx2=np.arange(6, 12),
                gene_names=np.array(["gene_a", "gene_b"]),
                encoder=nn.Identity(),
                decoder=nn.Identity(),
                X_input=np.zeros_like(corrected),
                sample_labels=samples,
                how=PseudobulkConfig(method="wilcoxon", min_cells_per_sample=2),
            ).set_index("gene")
        finally:
            de_module._get_corrected_expression = original

        expected_p = mannwhitneyu(
            np.array([1.0, 2.0, 3.0]),
            np.array([0.0, 1.0, 2.0]),
            alternative="two-sided",
            method="asymptotic",
            use_continuity=True,
        ).pvalue
        self.assertAlmostEqual(result.loc["gene_a", "lfc"], 1.0)
        self.assertAlmostEqual(result.loc["gene_b", "lfc"], 0.0)
        self.assertAlmostEqual(result.loc["gene_a", "pval"], expected_p)
        self.assertAlmostEqual(result.loc["gene_b", "pval"], 1.0)

    def test_deseq2_test_option_is_removed(self):
        with self.assertRaisesRegex(ValueError, "Unsupported DE method 'deseq2'"):
            PseudobulkConfig(method="deseq2")

    def test_unknown_test_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "use method='wilcoxon'"):
            PseudobulkConfig(method="ttest")


if __name__ == "__main__":
    unittest.main()
