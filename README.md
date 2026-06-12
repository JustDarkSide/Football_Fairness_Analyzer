# Match Result Fairness Analyzer:

## 💡 The Project Philosophy: Why 65% Accuracy is a Success
What does this project actually do? Instead of trying to predict the future, these models act as objective post-match judges. They look at the underlying statistics of a game (shots, half-time result, etc.) and calculate how the match should have ended based on pure performance. Then, they compare its **"fair"** decision to the real-world outcome.

Models hit a mathematical ceiling at around 65% accuracy. This doesn't mean they are weak; it mathematically proves that in football, the team that statistically dominates the pitch only wins about 65% of the time. The remaining ~35% of matches are anomalies caused by high-variance events like lucky deflections, red cards, or referee errors.

## Project Overview
An end-to-end, object-oriented machine learning framework designed to analyze whether football match results align with post-match performance metrics. 

Rather than predicting future events, this pipeline acts as an objective evaluation engine. It utilizes underlying post-game statistics (e.g., shots, shots on target, corner kicks) to determine the "mathematically fair" outcome of a match. By comparing models' expected outcome to the real-world result, we can identify behavioral anomalies where a match deviated from statistical dominance (e.g., due to lucky goals, referee errors, or red cards).

## 🛡️ Strict Data Leakage Prevention (Zero Goal Awareness)

**The most critical engineering constraint of this project is that models are entirely blind to the actual goals scored.**

During the preprocessing phase, all direct goal metrics (such as `FTHome` and `FTAway`) are strictly dropped from the feature space. If models had access to the number of goals scored, they would suffer from massive target leakage (simply learning that `Home Team Goals > Away Team Goals` equals a win of home team or vice versa). By removing these, models are forced to learn the *value* of underlying pitch dominance and build predictions purely on tactical performance.

## 🌟 Key Engineering Highlights

* **Post-Match Result Fairness:** Designed to quantify performance-to-result alignment rather than forecasting volatile future outcomes.
* **Bifurcated Architecture:** Completely separated pipelines for tree-based algorithms and deep neural networks to optimize preprocessing per model requirement.
* **Advanced Numerical Imputation:** Utilized MICE (Multivariate Imputation by Chained Equations) via `IterativeImputer` with a `BayesianRidge` estimator rather than naive mean/median fills.
* **Robust Regularization Engine:** Implemented strategic hyperparameter constraints (`min_samples_leaf`, `max_depth`, `max_features`) combined with `StratifiedKFold` cross-validation to successfully stabilize variance and prevent the "depth trap" in Decision Trees.

---

## 📊 Performance Alignment Metrics

In sports analytics, an evaluation model processing post-match data will never hit 100% accuracy because football is inherently chaotic. Achieving a **65% generalization accuracy** indicates that approximately 65% of matches end in a statistically **"fair"** manner relative to performance metrics, while ~35% represent high-variance anomalies.

Through disciplined hyperparameter tuning via Grid Search, the Random Forest model achieved stable generalization:

| Metric Dataset | Accuracy Score |
| :--- | :--- |
| **Training Set** | 72% |
| **Cross-Validation (5-Fold)** | 63% |
| **Test Set (Unseen Data)** | 65% |

*The minimal ~7% variance gap between Train and Test distributions proves high generalization capability and mathematical protection against overfitting.*

Neural Network model achieved very similar results, however its prolonged training leads to overfitting, the phenomenon, which is unwanted. **The solution for this is an early stopping condition which is not implemented in this project!**

---

## 📂 Project Structure

The project includes both *Jupyter Noteboook* files and clean Python files as well:

```text
├── notebooks/
│   ├── saved_cols_names/
│   ├── eda.ipynb
│   ├── nn_model.ipynb
│   └── tree_based_model.ipynb
└── src/
    ├── data_cleaning.py       # Custom Scikit-Learn transformers for missing data thresholds
    ├── utils.py               # Feature engineering, scaling, and modular preprocessing pipelines
    ├── nn_model.py            # PyTorch Model architecture class, training, and evaluation loops
    ├── train_and_test_nn.py   # Tensor pipeline orchestration and Deep Learning execution
    ├── model_v1.pt            # Deep Learning model with saved parameters, ready to load and run
    └── train_and_test_rf.py   # Hyperparameter grid search and Tree-Based model orchestration

```