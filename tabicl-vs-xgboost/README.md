# TabICLv2 vs XGBoost

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vedang14/ai-that-works/blob/main/tabicl-vs-xgboost/tabicl_vs_xgboost.ipynb)

**TabICLv2** (Inria, ICML 2026) is a foundation model for tables. It never trains on your data: your training rows go in as context, and it predicts in one forward pass, with no training and no tuning. Per its README, it outperforms heavily tuned XGBoost, CatBoost or LightGBM on ~80% of TabArena datasets.

The notebook covers:
1. **A quick head-to-head** on a public credit-risk dataset.
2. **A fair fight** against XGBoost tuned with a 50-config random search.
3. **Regression**, on a 3,000-row slice of California housing.
4. **Your own CSV.**

My run (one split per dataset, so not a benchmark):

| Credit risk (credit-g) | AUC |
|---|---|
| TabICLv2, no training, no tuning | **0.816** |
| XGBoost, tuned | 0.796 |
| XGBoost, defaults | 0.758 |

**Where it fits:** roughly 300 to 100,000 rows and up to ~100 features. **Where it doesn't (yet):** it ignores column names and free text, millions of rows are still hard, and distribution shift is future work.

It runs on CPU. For bigger tables, use a GPU (in Colab: *Runtime → Change runtime type → GPU*). On a Mac, the notebook sets two OpenMP variables first, because XGBoost and PyTorch in one process can otherwise crash.

- Paper: [arxiv.org/abs/2602.11139](https://arxiv.org/abs/2602.11139)
- Library: [github.com/soda-inria/tabicl](https://github.com/soda-inria/tabicl) (BSD-3)
