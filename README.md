# Dimensionality Reduction Techniques: PCA vs. t-SNE

A comparative study of **Principal Component Analysis (PCA)** and **t-Distributed Stochastic
Neighbor Embedding (t-SNE)** on a high-dimensional handwritten-digit dataset — implemented from
first principles, benchmarked for speed, visualized, and evaluated on downstream classification
accuracy.

## Project Setup

### Requirements

- Python 3.10+
- See [`requirements.txt`](requirements.txt) for exact package versions.

### Installation

```bash
git clone <this-repo-url>
cd dimensionality-reduction-techniques
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Running the analysis

```bash
# Standalone scripts
python src/pca_reduction.py
python src/tsne_visualization.py --perplexity 30

# Full end-to-end analysis (regenerates all plots + docs/metrics_summary.json)
python scripts/run_full_analysis.py

# Interactive notebook (recommended — includes narrative + all visuals)
jupyter notebook notebooks/dimensionality_reduction.ipynb
```

## Dataset

**[`sklearn.datasets.load_digits`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)**
— 1,797 samples of 8x8 grayscale handwritten digit images (10 classes, 0-9), flattened to
64-dimensional feature vectors. This dataset was chosen over full MNIST as a faster,
self-contained (no download required) stand-in that is still genuinely high-dimensional and
multi-class, keeping the t-SNE hyperparameter sweep and full analysis runnable in well under a
minute.

## Key Findings

| Metric | PCA (2D) | PCA (40D, 95% var.) | t-SNE (2D) |
|---|---|---|---|
| Fit time | ~2.8 ms | ~2.8 ms | ~10.9 s (perplexity=30) |
| Variance captured | 21.6% | 95.0% | N/A (non-linear, not variance-based) |
| Downstream classifier accuracy | 52.9% | **96.0%** | 90.2% |
| Generalizes to new data? | Yes | Yes | **No** |

- **PCA is ~3,000-4,500x faster to fit than t-SNE** on this dataset, and — unlike t-SNE — can
  be reused via `.transform()` on new, unseen data, making it the practical choice for
  production preprocessing pipelines.
- **A ~40-component PCA representation (95% variance) recovers nearly all of the raw
  64-feature model's accuracy** (96.0% vs. 97.8%) at less than half the dimensionality.
- **t-SNE produces dramatically better 2D visual cluster separation** than PCA at the same
  dimensionality, making it the stronger choice for exploratory visualization, though its
  results don't generalize to new data points without a full refit.

Full analysis, methodology, and discussion: **[`docs/comparative_report.md`](docs/comparative_report.md)**.

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── dimensionality_reduction.ipynb   # Full narrative analysis with embedded outputs
├── docs/
│   ├── comparative_report.md            # PCA vs. t-SNE write-up
│   └── metrics_summary.json             # Machine-readable metrics backing the report
├── src/
│   ├── pca_reduction.py                 # From-scratch PCA (standardize → covariance → eigen-decomposition → project)
│   └── tsne_visualization.py            # scikit-learn t-SNE + scatter plot generation (CLI)
├── scripts/
│   ├── run_full_analysis.py             # Regenerates every plot + metrics_summary.json
│   └── build_notebook.py                # Builds/rebuilds the notebook programmatically
└── assets/
    └── plots/                           # All generated PNG visualizations
```

## Implementation Notes

- **PCA** (`src/pca_reduction.py`) is implemented manually — standardizing the data, computing
  the covariance matrix, eigen-decomposing it with `numpy.linalg.eigh`, sorting components by
  explained variance, and projecting onto the top-k — rather than simply calling
  `sklearn.decomposition.PCA`. This implementation is validated against scikit-learn's PCA in
  the notebook (matching explained variance) before scikit-learn's (faster, SVD-based) version
  is used for the larger visualization/benchmarking runs.
- **t-SNE** (`src/tsne_visualization.py`) uses `sklearn.manifold.TSNE` with a perplexity sweep
  (5 / 30 / 50) to show the visual effect of this key hyperparameter, and `init="pca"` for more
  stable, reproducible embeddings.
- The optimal number of PCA components is chosen automatically as the smallest `k` whose
  cumulative explained variance reaches a 95% threshold (`choose_n_components` in
  `src/pca_reduction.py`).

## License

This project was created as part of an internship training task and is provided as-is for
educational purposes.
