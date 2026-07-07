# Comparative Report: PCA vs. t-SNE for Dimensionality Reduction

## 1. Objective

This report compares Principal Component Analysis (PCA) and t-Distributed Stochastic
Neighbor Embedding (t-SNE) as dimensionality reduction techniques on the `sklearn` **digits**
dataset (1,797 samples, 64 features/pixels, 10 classes — a compact analogue of MNIST). We
evaluate both techniques on three axes: **execution time**, **visualization quality**, and
**downstream classifier accuracy**.

All numbers below are produced by `scripts/run_full_analysis.py` and reproduced in
`notebooks/dimensionality_reduction.ipynb`; raw figures are saved under `assets/plots/`.

## 2. Method Summary

| | PCA | t-SNE |
|---|---|---|
| Type | Linear projection | Non-linear, probabilistic embedding |
| Objective | Maximize variance along orthogonal axes | Preserve local neighborhood structure (minimize KL divergence between high-D and low-D similarity distributions) |
| Deterministic | Yes (up to sign) | No (stochastic optimization; sensitive to `random_state`, init) |
| Generalizes to new data | Yes, via `.transform()` | No — must be refit on the full dataset including any new points |
| Key hyperparameters | Number of components | Perplexity, learning rate, number of iterations |
| Computational cost | Closed-form (eigendecomposition / SVD) — very fast | Iterative gradient descent over pairwise similarities — much slower, especially as `n_samples` grows |

## 3. Execution Time

| Technique | Configuration | Fit Time |
|---|---|---|
| PCA | 2 components | ~2.8 ms |
| PCA | 40 components (95% variance) | ~2.8 ms |
| t-SNE | perplexity=5 | ~8.5 s |
| t-SNE | perplexity=30 | ~10.9 s |
| t-SNE | perplexity=50 | ~12.6 s |

PCA's fit time is essentially independent of how many components are retained (it's dominated
by a single eigendecomposition of the 64x64 covariance matrix), while t-SNE's cost grows with
perplexity and dataset size — **t-SNE was roughly 3,000-4,500x slower than PCA** on this
dataset of fewer than 2,000 samples. This gap widens substantially on larger datasets (e.g.
full MNIST at 70,000 samples), where standard t-SNE can become impractical without
approximations (Barnes-Hut, FFT-accelerated variants) or GPU acceleration.

## 4. Visualization Quality

- **PCA (2D)** captures only ~21.6% of total variance in 2 dimensions. The resulting scatter
  plot (`assets/plots/pca_2d_scatter.png`) shows some coarse grouping — a few digit classes
  (e.g., 0, 4, 6) separate reasonably well — but most classes overlap substantially, because a
  linear 2D projection cannot fully capture the non-linear manifold structure of digit images.
- **t-SNE (2D)** produces visibly tighter, better-separated clusters per class
  (`assets/plots/tsne_2d_scatter.png`), even with the same number of output dimensions. This
  is expected, since t-SNE directly optimizes for preserving local neighborhoods rather than
  global variance.
- **Perplexity sensitivity** (`assets/plots/tsne_perplexity_comparison.png`): low perplexity
  (5) fragments some classes into scattered sub-clusters (overly local view); high perplexity
  (50) starts blending distinct classes together (overly global view). Perplexity=30 gave the
  best visual balance for this dataset size, consistent with the commonly cited effective
  range of 5-50.
- **Side-by-side** (`assets/plots/pca_vs_tsne_side_by_side.png`) makes the difference obvious
  at a glance: t-SNE's clusters are visually compact and well-separated where PCA's are diffuse
  and overlapping.

**Conclusion:** for pure visualization / exploratory analysis, t-SNE is the clearly stronger
choice on this dataset.

## 5. Downstream Classifier Performance

A `LogisticRegression` classifier was trained on four feature representations (75/25
stratified train/test split, standardized inputs):

| Representation | Dimensions | Test Accuracy | Train Time |
|---|---|---|---|
| Raw (standardized) | 64 | **97.8%** | ~28.5 ms |
| PCA (2D) | 2 | 52.9% | ~33.6 ms |
| PCA (95% variance) | 40 | **96.0%** | ~24.1 ms |
| t-SNE (2D) | 2 | 90.2% | ~1.09 s |

Key observations:

- **PCA at ~40 dimensions recovers almost all of the raw model's accuracy** (96.0% vs. 97.8%)
  while cutting dimensionality by 37.5%, at essentially no extra training cost — a strong,
  practical trade-off for production preprocessing pipelines.
- **PCA at 2 dimensions is far too lossy for classification** (52.9%), despite being useful
  enough for a rough visual. This illustrates that a representation good enough to *look at*
  is not automatically good enough to *model* — 2D is simply too aggressive a reduction from
  64 features for a linear classifier to separate 10 classes well.
- **t-SNE at 2 dimensions outperforms PCA at 2 dimensions for classification** (90.2% vs.
  52.9%), because its embedding is explicitly optimized to keep same-class points close
  together — a property that happens to help a downstream classifier too, even though that
  wasn't t-SNE's stated objective.
- **Important caveat on t-SNE + classifiers:** t-SNE has no `.transform()` method for new,
  unseen data. The "t-SNE (2D)" classifier result above was produced by splitting the
  *already-fitted* embedding into train/test — a common but explicitly **non-production-valid**
  pattern, since in a real deployment you cannot cheaply embed a genuinely new sample without
  refitting t-SNE on the entire dataset (old + new points) from scratch. This makes t-SNE
  structurally unsuitable as a preprocessing step for models that need to score new data
  points at inference time, regardless of its accuracy in this offline experiment.

## 6. When to Use Which

**Use PCA when:**
- You need a reusable transformation that generalizes to new/unseen data (e.g., as a
  preprocessing step before a production model).
- Speed and determinism matter (large datasets, repeated fits, real-time pipelines).
- You want an interpretable, linear notion of "most important directions of variance" (e.g.
  for compression, noise reduction, or feature engineering).

**Use t-SNE when:**
- The goal is human-facing visualization / exploratory data analysis of high-dimensional data
  (e.g., understanding cluster structure, sanity-checking embeddings from another model).
- Dataset size is small-to-moderate (t-SNE scales poorly; consider UMAP or Barnes-Hut t-SNE
  for larger datasets).
- You don't need to embed new data points after the fact, or you're willing to refit on the
  full (old + new) dataset each time.

**In practice**, the two are often complementary rather than competing: many pipelines use PCA
first (e.g., reduce 784 MNIST pixels to 50 components) both to denoise the data and to speed up
t-SNE, then apply t-SNE on the PCA output purely for a final 2D visualization layer.

## 7. Limitations of This Analysis

- Digits (64 features, 1,797 samples) is a much smaller and lower-dimensional dataset than
  full MNIST (784 features, 70,000 samples). Execution-time gaps between PCA and t-SNE, in
  particular, would be far larger on MNIST-scale data.
- A single classifier (`LogisticRegression`, default regularization) was used for all
  representations; results could shift somewhat with a different classifier family (e.g., a
  non-linear model like a random forest or SVM with an RBF kernel might close some of the gap
  between raw features and PCA(2D)/t-SNE(2D)).
- t-SNE results depend on `random_state` and initialization; while `init="pca"` was used here
  for more stable, reproducible embeddings, different random seeds can still shift exact
  cluster positions (though not the qualitative separation quality) run-to-run.
