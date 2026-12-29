# Breakfast Cereal Clustering — Unsupervised Machine Learning Project

## 1. Project Overview
This project applies **Unsupervised Machine Learning (Clustering)** to discover natural nutritional segments among **74 breakfast cereals** in `cereal.csv`. Every step — from data auditing  and Exploratory Data Analysis (EDA) to preprocessing, optimal cluster selection, algorithm comparison, PCA visualization, and statistical cluster interpretation — is implemented and executed inside a single, beginner-friendly Jupyter Notebook (`Clustering_Academic_Project.ipynb`).

> **Note:** No separate project description file was present in the project directory alongside `cereal.csv`, so the project was designed around the dataset's actual nutritional features and standard academic clustering requirements.

---

## 2. Problem Statement
Grocery retailers, nutritionists, and health-conscious consumers often want to group food products by **actual nutritional similarity** rather than brand names or marketing labels. Given five nutritional attributes (`Calories`, `Protein (g)`, `Fat`, `Sugars`, and `Vitamins and Minerals`) with **no predefined target labels**, how can we objectively segment breakfast cereals into meaningful, interpretable groups?

---

## 3. Objectives
- Perform a thorough data quality audit and EDA (including hidden sentinel values, duplicates, distributions, outliers, and correlations).
- Apply domain-aware preprocessing (tier-median imputation, feature selection, and standardization).
- Determine the optimal number of clusters *k* objectively using the **Elbow Method**, **Silhouette Score**, **Calinski-Harabasz Score**, and **Davies-Bouldin Index**.
- Implement, tune, and compare **K-Means**, **Hierarchical (Agglomerative) Clustering**, and **DBSCAN**.
- Evaluate all models carefully using internal unsupervised metrics while transparently reporting DBSCAN noise points.
- Visualize cluster separation using **2D PCA**, cluster size charts, and standardized feature profile heatmaps.
- Interpret every cluster using real computed statistics (mean, median, counts, manufacturers, and representative cereals).

---

## 4. Dataset Description
- **File:** `cereal.csv`
- **Rows:** 74 breakfast cereals
- **Columns:** 7 (2 categorical, 5 numerical)
- **Exact Duplicate Rows / Names:** 0 / 0
- **Missing (`NaN`) Values:** 0 (however, 1 hidden invalid sentinel value was found: `Quaker_Oatmeal` had `Sugars = -1`)

| Column | Type | Role in Project | Notes |
| :--- | :--- | :--- | :--- |
| `Cereal Name` | Categorical (unique) | Labeling / Interpretation | 74 unique names (excluded from clustering) |
| `Manufacturer` | Categorical | Post-hoc profiling | 7 brands; excluded from Euclidean distances |
| `Calories` | Numerical (int) | Clustering feature | Range: 50–160 kcal |
| `Protein (g)` | Numerical (int) | Clustering feature | Range: 1–6 g |
| `Fat` | Numerical (int) | Clustering feature | Range: 0–5 g |
| `Sugars` | Numerical (int) | Clustering feature | Range: 0–15 g after imputing `-1` sentinel |
| `Vitamins and Minerals` | Numerical (int) | Clustering feature | Discrete tiers: 0% (8), 25% (60), 100% (6) |

---

## 5. Technologies Used
- **Python 3.14**
- **NumPy** & **Pandas** — data manipulation and statistical analysis
- **Matplotlib** & **Seaborn** — visualizations and statistical plots
- **Scikit-learn** — `StandardScaler`, `KMeans`, `AgglomerativeClustering`, `DBSCAN`, `PCA`, `NearestNeighbors`, and internal evaluation metrics
- **SciPy** — Ward linkage dendrogram (`scipy.cluster.hierarchy`)
- **Jupyter Notebook** (`nbconvert`, `ipykernel`)

---

## 6. Clustering Algorithms Implemented
1. **K-Means Clustering (`k = 6`, `n_init = 20`, `random_state = 42`)** — Centroid-based partitioning minimizing within-cluster sum of squares (Inertia / WCSS).
2. **Hierarchical / Agglomerative Clustering (`k = 6`, `linkage = 'ward'`)** — Deterministic bottom-up merging visualized with a full cereal-labeled dendrogram.
3. **DBSCAN (`eps = 1.3`, `min_samples = 4`)** — Density-based clustering tuned via a k-distance graph and parameter grid search; explicitly labels unusual cereals as noise (`-1`).

---

## 7. Project Workflow
1. Project Introduction & Problem Definition
2. Library Imports & Reproducibility Setup
3. Dataset Loading & Structure Inspection
4. Exploratory Data Analysis (data quality, distributions, boxplots, correlation heatmap, pairplot)
5. Data Preprocessing (sentinel imputation, duplicate verification, outlier analysis, feature selection, `StandardScaler`)
6. Optimal Cluster Selection (Elbow Method, Silhouette, Calinski-Harabasz, Davies-Bouldin)
7. Algorithm Implementation & Tuning (K-Means, Hierarchical + Dendrogram, DBSCAN + k-distance plot)
8. Clustering Evaluation & Metric Comparison
9. Cluster Visualization (2D PCA, Scree Plot, Loadings, Centroids, Size Charts, Profile Heatmaps)
10. Data-Driven Cluster Interpretation (Mean/Median Tables & Representative Cereals)
11. Final Model Comparison & Recommendation
12. Conclusion, Limitations & Future Scope

---

## 8. Data Preprocessing Techniques
- **Sentinel Value Imputation:** Replaced `Sugars = -1` for `Quaker_Oatmeal` with `NaN` and imputed using the median `Sugars` of its `Vitamins and Minerals` tier (`0%`), which is **`0.0 g`** (compared to the overall valid median of `6.0 g` skewed by sweetened cereals).
- **Duplicate Check:** Confirmed **0** exact duplicate rows and **0** duplicate cereal names.
- **Outlier Handling:** Used the IQR rule to flag extreme values and intentionally **retained** them because they represent genuine product varieties (e.g., puffed cereals, heavily fortified cereals, high-protein/bran cereals).
- **Feature Selection:** Kept the 5 numerical nutritional features and excluded `Cereal Name` (ID) and `Manufacturer` (to prevent brand bias in distance calculations).
- **Feature Scaling:** Applied **`StandardScaler`** (mean = 0, std = 1) so high-range features (`Calories`, `Vitamins and Minerals`) do not dominate low-range features (`Protein (g)`, `Fat`).

---

## 9. Evaluation Metrics
Because clustering has no ground-truth labels, multiple **internal validation metrics** are evaluated together:
- **Silhouette Score** *(higher is better, range [-1, 1])* — Cohesion vs. separation.
- **Davies-Bouldin Index** *(lower is better)* — Average similarity between each cluster and its closest neighbor.
- **Calinski-Harabasz Score** *(higher is better)* — Between-cluster variance vs. within-cluster variance.
- **Inertia / WCSS** *(lower is better)* — Compactness around centroids (K-Means only).

> For **DBSCAN**, metrics are computed strictly on **non-noise points (`label != -1`)** and must always be interpreted alongside the percentage of excluded noise points (**16.2%**).

---

## 10. Actual Clustering Results

### Optimal `k` Selection (K-Means, `k = 2..10`)
- **k = 6** achieved the best **Silhouette Score (0.3404)**, highest **Calinski-Harabasz Score (31.86)**, and a strong **Davies-Bouldin Index (0.9707)** right where the Elbow curve begins to flatten.

### Algorithm Comparison Table

| Algorithm | Clusters | Noise Points | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Score | Inertia (WCSS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **K-Means (`k = 6`)** | 6 | 0 (0.0%) | **0.3404** | **0.9707** | **31.86** | 110.69 |
| **Hierarchical Ward (`k = 6`)** | 6 | 0 (0.0%) | 0.2928 | 1.0462 | 25.34 | N/A |
| **DBSCAN (`eps = 1.3, ms = 4`)** | 2 | 12 (16.2%) | 0.4510\* | 0.6690\* | 16.74\* | N/A |

*\*DBSCAN metrics are calculated on the 62 non-noise points only; excluding 12 unusual cereals (16.2%) inflates Silhouette and lowers Davies-Bouldin.*

### K-Means (`k = 6`) Nutritional Cluster Profiles

| Cluster | Segment Description | Count (%) | Avg Calories | Avg Protein (g) | Avg Fat (g) | Avg Sugars (g) | Avg Vitamins (%) | Example Cereals |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cluster 0** | Classic Light, Low-Fat Everyday | 22 (29.7%) | 100.0 | 2.41 | 0.32 | 3.4 | 21.6% | *Corn Flakes, Crispix, Bran Chex, Bran Flakes* |
| **Cluster 1** | Calorie-Dense, Higher-Fat Nut & Oat | 12 (16.2%) | 121.7 | 2.67 | 2.50 | 8.2 | 22.9% | *100% Natural Bran, Almond Delight, Basic 4, Great Grains Pecan* |
| **Cluster 2** | High-Sugar Sweetened | 22 (29.7%) | 111.8 | 1.73 | 0.82 | 11.8 | 25.0% | *Apple Jacks, Cocoa Puffs, Froot Loops, Frosted Flakes* |
| **Cluster 3** | High-Protein, Low-Sugar | 8 (10.8%) | 95.0 | 4.62 | 1.25 | 3.8 | 21.9% | *Cheerios, Special K, Quaker Oatmeal, Life, All-Bran* |
| **Cluster 4** | Heavily Fortified (100% Vitamins) | 6 (8.1%) | 116.7 | 2.67 | 0.83 | 6.3 | 100.0% | *Total Corn Flakes, Total Raisin Bran, Product 19, Just Right* |
| **Cluster 5** | Ultra-Light, Zero-Fat, Zero-Sugar | 4 (5.4%) | 57.5 | 2.25 | 0.00 | 0.0 | 6.2% | *Puffed Rice, Puffed Wheat, Shredded Wheat, All-Bran w/ Extra Fiber* |

### PCA Variance Explained (2D Visualization)
- **PC1:** 38.74%
- **PC2:** 24.41%
- **Cumulative (PC1 + PC2):** **63.15%** *(PC1–PC3 capture 83.42%)*

---

## 11. Key Findings
- **K-Means (`k = 6`)** is the best overall model for segmenting the full cereal catalog: it outperforms Hierarchical Ward clustering across all internal metrics on all 74 cereals and creates 6 crisp, actionable nutritional segments.
- **Hidden data quality issue caught:** `Quaker_Oatmeal` contained `Sugars = -1`, which would have distorted distributions and scaling if not detected via negative-value checking.
- **DBSCAN as an outlier detector:** DBSCAN isolated **12 nutritionally distinctive cereals** (e.g., `Cheerios`, `Special_K`, `Mueslix_Crispy_Blend`, `100%_Natural_Bran`, `Puffed_Rice`, `Total_Raisin_Bran`, `Quaker_Oatmeal`) as noise, showing why it is ideal for anomaly detection even though it is less useful than K-Means for full-catalog grouping.

---

## 12. Installation Instructions
Clone or download the project folder, then install the required Python packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter nbconvert
```

---

## 13. How to Run the Notebook
From the project root directory:

```bash
jupyter notebook Clustering_Academic_Project.ipynb
```

Or execute it non-interactively from the terminal:

```bash
jupyter nbconvert --to notebook --execute --inplace Clustering_Academic_Project.ipynb
```

---

## 14. Repository Structure
```text
Clustering Academic Project/
├── cereal.csv                           # Original input dataset (74 rows, 7 columns)
├── Clustering_Academic_Project.ipynb    # Complete, executed ML clustering notebook
└── README.md                            # Project documentation and verified results
```

---

## 15. Future Improvements
- Incorporate additional nutritional features (fiber, sodium, complex carbohydrates, potassium, consumer ratings).
- Test additional clustering techniques such as **Gaussian Mixture Models (GMM)**, **K-Medoids**, and **HDBSCAN**.
- Add **3D PCA** (`83.42%` variance), **t-SNE**, or **UMAP** visualizations for deeper neighborhood inspection.
- Build an interactive web dashboard (e.g., Streamlit + Plotly) for exploring cereals by nutritional cluster.
