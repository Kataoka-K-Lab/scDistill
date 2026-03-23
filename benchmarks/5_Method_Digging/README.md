# 5_Method_Digging: scVI vs scDistill 情報保持の分析

## 概要

このディレクトリは、scVIとscDistillがどのように情報を保持/損失するかを調査するための分析を含みます。

## 主要な発見

### 1. scVIのDE検出が低い理由

**結論**: scVIの`differential_expression()`関数のF1スコアが低いのは、`proba_de`が効果サイズ（|LFC|）と強く相関しているため。

| 指標 | 値 |
|------|-----|
| |LFC|とproba_deの相関 | r = 0.837 |
| proba_de >= 0.9でのRecall | 16.2% |
| proba_de >= 0.5でのRecall | 87.5% |

#### 効果サイズ別のRecall（proba_de >= 0.9）

| |LFC| 範囲 | 遺伝子数 | 平均proba_de | Recall@0.9 |
|------------|--------|--------------|------------|
| 0-0.5 | 118 | 0.527 | 0.0% |
| 0.5-1.0 | 166 | 0.771 | 12.7% |
| 1.0-1.5 | 101 | 0.862 | 32.7% |
| 1.5-2.0 | 14 | 0.943 | 78.6% |

### 2. 公平な比較での性能

同じDE検出方法（Wilcoxon test）を使用した場合:

| 手法 | Recall | F1 |
|------|--------|-----|
| Raw | 0.688 | 0.815 |
| scVI (normalized expression) | 0.708 | 0.829 |
| scDistill (corrected expression) | 0.807 | 0.893 |

### 3. 効果サイズ増幅

Cohen's dで測定した効果サイズ:

| 手法 | Cohen's d | vs Raw |
|------|-----------|--------|
| Raw | 0.458 | 1.0x |
| scVI | 1.318 | 2.9x |
| scDistill | 2.674 | 5.8x |

scDistillはscVIの約2倍の効果サイズ増幅を実現。

## 技術的考察

### scVIの設計思想

scVIの`differential_expression(mode="change")`は:
- Bayesian frameworkに基づく
- 保守的なFDR制御を重視
- 効果サイズが小さい遺伝子は`proba_de`が低くなる設計

### scDistillの優位性

1. **効果サイズ増幅**: バッチ効果除去後、生物学的シグナルがより強調される
2. **既存手法との互換性**: Wilcoxon/DESeq2などの確立された手法を使用可能
3. **解釈性**: corrected expressionが直接得られる

## データファイル

| ファイル | 内容 |
|----------|------|
| `latent_scvi.csv` | scVI潜在表現 (10次元) |
| `latent_scdistill.csv` | scDistill student潜在表現 (50次元) |
| `de_comparison.csv` | DE検出比較 |
| `lfc_comparison.csv` | LFC推定比較 |
| `effect_size_comparison.csv` | Cohen's d比較 |
| `wilcoxon_comparison.csv` | Wilcoxonテストでの公平比較 |
| `proba_de_threshold_analysis.csv` | proba_de閾値分析 |
| `proba_de_analysis_summary.csv` | 分析サマリー |

## 分析スクリプト

```bash
# データ準備
uv run python benchmarks/5_Method_Digging/src/01_prepare_data.py

# proba_de分析
uv run python benchmarks/5_Method_Digging/src/02_analyze_proba_de.py
```
