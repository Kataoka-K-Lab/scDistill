# scDistill

シングルセルRNA-seqバッチ補正のための2段階知識蒸留フレームワーク

## 概要

scDistillは、教師手法（例：Harmony）からニューラルネットワークへ知識を蒸留することでバッチ補正を学習します。主な革新点は以下の3つです。

1. **2段階学習** — エンコーダとデコーダの目的関数を明確に分離
2. **知識蒸留** — 確立された手法からバッチ不変表現を学習
3. **条件付きデコーダ** — 適切な発現再構成のためのバッチ認識デコーディング

## アーキテクチャ

```
Phase 1 (Encoder)  X → log2(CPM+1) → Encoder → Z      Loss = MSE(Z, Z*)
Phase 2 (Decoder)  Z → Decoder(Z, batch) → (μ, θ)    Loss = NB_NLL(X, μ, θ)
```

- `X` — 生カウント行列（N細胞 × G遺伝子）
- `Z*` — 教師のバッチ補正済み潜在表現（Harmonyから取得）
- `Z` — 学生エンコーダの出力（バッチ補正済み）
- `μ, θ` — 負の二項分布パラメータ（平均、分散）

## 理論的基盤

### バッチ効果の問題

シングルセルデータは生物学的シグナルと技術的バッチ効果の両方を含みます。

```
X_observed = f(biological_signal) + g(batch_effect) + noise
```

目標は、バッチアーティファクトを除去しながら生物学的差異を保持したバッチ補正発現を得ることです。

### なぜ知識蒸留が機能するか

#### 1. 教師がバッチ不変ターゲットを生成

HarmonyはPCA空間でソフトk-meansクラスタリングを用いてバッチを整列させます。

```
Z* = Harmony(PCA(X), batch_labels)
```

得られるZ*は**バッチ不変性**を満たします。

```
P(Z* | batch = b₁) ≈ P(Z* | batch = b₂)  すべてのバッチb₁, b₂に対して
```

#### 2. エンコーダがマッピングを学習

エンコーダはZ*を再現するように訓練されます。

```
L_encoder = ||Encoder(X) - Z*||²
```

収束後、エンコーダは暗黙的にバッチ効果を除去することを学習します。

```
Encoder(X) ≈ Z*  →  エンコーダはバッチ情報を除去
```

**重要な洞察** — Z*への距離を最小化することで、エンコーダはバッチ固有の情報をエンコードできなくなります（Z*にはバッチ情報が含まれていないため）。

#### 3. 再構成損失が生物学的情報を保持する理由

デコーダは**負の二項尤度**で訓練されます。

```
L_decoder = -log P(X | μ, θ)  ただし (μ, θ) = Decoder(Z, batch)
```

負の二項分布はscRNA-seqカウントデータに最適です。

- 過分散（分散 > 平均）を捉える
- ゼロ過剰を自然に処理
- 対数変換なしでカウントデータを直接モデル化

**定理**（非形式的） — DecoderがP(X | Z, batch)を最大化するならば、Decoderは遺伝子レベルの生物学的変動を保持しなければなりません。

**証明スケッチ**

- Zは生物学的情報のみを含む（エンコーダによりバッチが除去済み）
- Xは生物学的情報とバッチ情報の両方を含む
- ZからXの尤度を最大化するには、DecoderはZの生物学的シグナルを捉える必要がある
- バッチ埋め込みはバッチ固有のスケーリングを提供するが、バッチ情報をZにエンコードしない
- Xの生物学的変動は完全にZから由来しなければならない

### なぜPCAベースの蒸留が優れているか

一般的な誤解として、PCAを通すと情報が失われるというものがあります。実際には、これは情報損失ではなく**意図的なノイズ除去とシグナル精製**です。

#### 1. Z*は「全体」ではなく「核」 — Decoderによる多様体再構成

Z*は低次元（例：50D）であっても、Decoderの重みパラメータ（数百万パラメータ）は50座標から20,000遺伝子を再構成するために必要な**遺伝子間共発現ネットワーク**を学習し保持します。

**補完メカニズム**

- PCA（Z*）は「細胞状態の主座標」を捉える
- Decoderはその座標に基づいて生物学的ルール（多様体）を適用する
- 「細胞がこの状態なら、遺伝子A, B, Cはこのレベルで発現するはず」

**Z*は種であり、Decoderがそれを完全な発現プロファイルに成長させる** — Z*に明示的に含まれない情報は失われるのではなく、学習された生物学的多様体を通じて再構成されます。

#### 2. PCAはボトルネックではなく最適フィルター

**分散-重要性のミスマッチ問題**

標準的なPCAは高発現遺伝子（高分散）に支配されますが、生物学的に重要なDE遺伝子は低発現の場合があります。**Pearson残差PCA**はこれを解決します。

```python
# Pearson残差は平均-分散関係を正規化
# 低発現だが生物学的に意味のある変動が保持される
model = Distiller(adata, batch_key="batch", pca_method="pearson_residuals")
```

**小さな摂動の捕捉**

条件A→Bの摂動が小さい場合でも、適切に重み付けされたPCA（またはHarmonyの反復的精緻化）はこれらの摂動を上位PC軸で捕捉します。

**結論** — PCAは**高性能ノイズキャンセリングフィルター**として機能し、技術的ノイズ（ポアソンノイズなど）を除去しながら、ロバストなDE検出に必要なシグナルのみを抽出します。

#### 3. 情報ボトルネックがノイズへの過学習を防ぐ

scVIや類似のエンドツーエンド手法は、高次元空間の技術的ノイズに過学習する可能性があります。scDistillのPCAボトルネックはモデルを**生物学的多様体**に集中させます。

```
scVI:      X (20,000D) → Encoder → Z (50D) → Decoder → X̂
           ↑ Xのノイズを記憶できる

scDistill: X → PCA → Z* (50D, ノイズ除去済み) → Encoder → Z → Decoder → X̂
           ↑ ノイズは既にフィルタリング済み
```

これがscDistillがより高いDE F1スコアを達成する理由を説明しています — エンドツーエンド手法でDE検出精度を低下させる「ノイズへの過学習」の罠を回避します。

### 条件付きデコーダとバッチ埋め込み

デコーダはZとバッチ埋め込みの両方を入力として受け取ります。

```
X̂ = Decoder(Z, Embedding(batch))
```

この設計が重要な理由は以下の3点です。

1. **再構成のためのバッチ情報** — Xにはバッチ効果が含まれるため、デコーダは細胞がどのバッチから来たかを知る必要がある

2. **明確な分離** — 生物学的シグナルはZを通り、バッチ効果は埋め込みを通る

3. **推論の柔軟性** — 推論時に、元のバッチにデコードして忠実な再構成を得るか、参照バッチにデコードしてバッチ補正発現を得ることができる

### 数学的定式化

X ∈ ℤ₊^(N×G)をカウント行列、B ∈ {1,...,K}^Nをバッチラベルとします。

**Phase 1 — エンコーダ訓練**
```
min_θ  Σᵢ ||E_θ(xᵢ) - z*ᵢ||²

ただし z*ᵢ = Harmony(PCA(X), B)ᵢ
```

**Phase 2 — デコーダ訓練**（エンコーダ固定）
```
min_φ  Σᵢ -log P_NB(xᵢ | μᵢ, θᵢ)

ただし (μᵢ, θᵢ) = D_φ(E_θ(xᵢ), e_bᵢ)
       e_b = BatchEmbedding(b) ∈ ℝ^d

P_NB(x | μ, θ) = Γ(x+θ)/(Γ(θ)x!) · (θ/(θ+μ))^θ · (μ/(θ+μ))^x
```

**バッチ補正発現**
```
X_corrected = μ = D_φ(E_θ(X), e_ref)

ただし e_ref は参照バッチの埋め込み
```

### scVIとの比較

scVIとscDistillは両方とも負の二項デコーダを持つVAE様アーキテクチャを使用しますが、バッチ補正の達成方法が根本的に異なります。

| 観点 | scVI | scDistill |
|------|------|-----------|
| **バッチ補正メカニズム** | 敵対的/潜在空間正則化 | Harmonyからの知識蒸留 |
| **訓練** | エンドツーエンド同時最適化 | 2段階（エンコーダ → デコーダ） |
| **Zのバッチ情報** | 損失項で明示的に除去 | エンコードされない（教師ターゲットがバッチフリー） |
| **理論的保証** | 最適化バランスに依存 | Z*は証明可能的にバッチ不変 |

**scDistillがDE解析でscVIを上回る理由**

1. **よりクリーンなバッチ除去** — Harmonyの反復アルゴリズムは、モード崩壊や不完全な除去に悩まされる可能性がある敵対的訓練よりも強いバッチ不変性保証を提供します。

2. **生物学的シグナルの保持** — scVIの同時最適化はバッチ除去と再構成のバランスを取る必要があります。scDistillはこれらの目的を分離し、デコーダが純粋に再構成に集中できるようにします。

3. **安定性** — 2段階訓練は、エンコーダ・デコーダ・識別器の同時訓練における最適化の困難さを回避します。

**scVIが好まれる場合**

- データタイプに適した教師手法が存在しない場合
- エンドツーエンドの微分可能性が必要な場合
- Harmonyが遅くなる非常に大きなデータセットの場合

### なぜサイクル一貫性を使わないのか

代替の定式化として以下が考えられます。

```
誤り: ||E(D(Z*, batch)) - Z*||²
```

この**サイクル一貫性損失**には以下の問題があります。

1. **劣決定** — Z*は低次元（50D）、Xは高次元（15,000+遺伝子）
2. **アンカーなし** — デコーダはZ*にエンコードバックできる任意のX'を出力可能
3. **シグナル損失** — 差次的発現情報が制約されない

再構成損失は出力を実際の発現プロファイルにアンカーします。

## インストール

```bash
pip install scdistill
# または
uv add scdistill
```

## クイックスタート

```python
import scanpy as sc
from scdistill import Distiller
from scdistill.teachers import HarmonyTeacher

# データ読み込み
adata = sc.read_h5ad("data.h5ad")

# Harmony教師で初期化
teacher = HarmonyTeacher(theta=2.0)
model = Distiller(
    adata,
    batch_key="batch",
    teacher=teacher,
    n_latent=50,
    use_batch_conditioning=True,
)

# 訓練（2段階）
model.train(
    n_epochs_encoder=100,
    n_epochs_decoder=100,
    lr=1e-3,
)

# バッチ補正表現を取得
Z_student = model.latent.student
Z_teacher = model.latent.teacher
X_corrected = model.corrected_expression()

# 差次的発現解析
from scdistill.de import PseudobulkConfig

de_results = model.differential_expression(
    groupby="condition",
    group1="treatment",
    group2="control",
    sample_key="sample",
    how=PseudobulkConfig(method="deseq2"),
)
```

## 主な機能

### 2段階訓練

明確な分離により、各コンポーネントが単一の目的を持ちます。

- エンコーダはバッチ不変表現を学習
- デコーダは忠実な再構成を学習

### 教師の柔軟性

```python
from scdistill.teachers import HarmonyTeacher

teacher = HarmonyTeacher(
    theta=2.0,
    max_iter=10,
)
```

### 条件付きデコーダ

適切な再構成のためのバッチ認識デコーディング

```python
model = Distiller(
    adata,
    batch_key="batch",
    use_batch_conditioning=True,
    n_batch_embedding=10,
)
```

### PCA手法オプション

```python
# 標準的な log2(CPM+1) → PCA（デフォルト）
model = Distiller(adata, batch_key="batch", pca_method="standard")

# スパースカウントデータ用のPearson残差
model = Distiller(adata, batch_key="batch", pca_method="pearson_residuals")
```

### 差次的発現解析

複数のDE手法をサポート

```python
from scdistill.de import PseudobulkConfig, BayesianConfig

# DESeq2によるPseudobulk（推奨）
de_results = model.differential_expression(
    groupby="condition",
    group1="treatment",
    group2="control",
    sample_key="sample",
    how=PseudobulkConfig(method="deseq2"),
)

# MCドロップアウトによるベイジアン
de_results = model.differential_expression(
    groupby="condition",
    group1="treatment",
    group2="control",
    how=BayesianConfig(n_samples=100),
)
```

## APIリファレンス

### Distiller

バッチ補正のメインクラス

#### コンストラクタパラメータ

| パラメータ | 型 | デフォルト | 説明 |
|-----------|------|---------|-------------|
| `adata` | AnnData | 必須 | カウントを含む発現データ |
| `batch_key` | str | 必須 | バッチラベルを含むobs列 |
| `teacher` | BaseTeacher | HarmonyTeacher() | 蒸留用の教師手法 |
| `n_latent` | int | 50 | 潜在次元 |
| `n_hidden` | int | 128 | 隠れ層サイズ |
| `n_layers` | int | 2 | 隠れ層数 |
| `dropout` | float | 0.1 | ドロップアウト率 |
| `pca_method` | str | "standard" | "standard"または"pearson_residuals" |
| `use_batch_conditioning` | bool | True | 条件付きデコーダを有効化 |
| `n_batch_embedding` | int | 10 | バッチ埋め込み次元 |

#### プロパティとメソッド

| プロパティ/メソッド | 説明 |
|-----------------|-------------|
| `train(n_epochs_encoder, n_epochs_decoder, ...)` | 2段階訓練を実行 |
| `latent.student` | 生徒エンコーダのバッチ補正済み潜在Z |
| `latent.teacher` | 教師のZ*（Harmony補正済みPCA） |
| `gene_names` | 訓練データの遺伝子名 |
| `corrected_expression(target_batch)` | バッチ補正発現を取得 |
| `differential_expression(...)` | DE解析を実行 |
| `save(path)` / `load(path)` | モデルの永続化 |

## ベンチマーク結果

6シナリオ（様々なバッチ効果とDE遺伝子）のシミュレーションデータでの結果

| 指標 | scDistill | scVI | Raw |
|--------|-----------|------|-----|
| DE F1スコア | **0.92** | 0.45 | 0.78 |
| LFC相関 | **0.98** | 0.85 | 0.95 |
| バッチ混合（iLISI） | 0.89 | **0.92** | 0.50 |
| 生物学的保存（NMI） | **1.00** | 0.98 | 1.00 |

## ライセンス

MIT License

## 引用

研究でscDistillを使用する場合は、以下を引用してください。

```bibtex
@software{scdistill,
  title = {scDistill: Knowledge Distillation for Single-Cell Batch Correction},
  author = {Yuya Sato},
  year = {2025},
}
```
