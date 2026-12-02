# ML Capstone Project — Course AIN3101

A complete Machine Learning pipeline covering **Exploratory Data Analysis (EDA)**, **Preprocessing**, **Regression**, **Classification**, and **Clustering** across two real-world datasets:

1. **Cerebral Stroke Prediction** (Medical / Imbalanced Healthcare Data)
2. **Telco Customer Churn Prediction** (Business / Subscription Retention Data)

---

## Datasets & Sources

| Dataset | Rows × Cols | Source | Local Raw File | Clean File |
| :--- | :---: | :--- | :--- | :--- |
| **Cerebral Stroke Prediction** | 43,400 × 12 | [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/44RCPZ) / [Kaggle](https://www.kaggle.com/datasets/shashwatwork/cerebral-stroke-predictionimbalaced-dataset) | `data/Cerebral_Stroke_Dataset.csv` | `data/stroke_clean.csv` |
| **IBM Telco Customer Churn** | 7,043 × 21 | [IBM GitHub Repo](https://github.com/IBM/telco-customer-churn-on-icp4d) | `data/Telco-Customer-Churn.csv` | `data/churn_clean.csv` |

---

## Project Structure

```text
ML-Capstone-Project/
├── data/
│   ├── Cerebral_Stroke_Dataset.csv
│   ├── stroke_clean.csv
│   ├── Telco-Customer-Churn.csv
│   └── churn_clean.csv
├── notebooks/
│   ├── Stroke_Prediction_Real.ipynb
│   └── Telco_Churn_Prediction.ipynb
├── results/
│   ├── stroke_*.png
│   └── churn_*.png
├── README.md
└── project_report.pdf
```

---

## How to Run

1. Install the required libraries:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```
2. Open Jupyter from the `ML-Capstone-Project/` root directory:
   ```bash
   jupyter notebook
   ```
3. Run `notebooks/Stroke_Prediction_Real.ipynb` and `notebooks/Telco_Churn_Prediction.ipynb`.
   The notebooks move to the project root automatically, read the CSVs from `data/`, and save plots to `results/`.

### Run on Google Colab

Open directly from this repository (no upload needed — the notebook reads the CSV from GitHub when it is not found locally):

- **Stroke Prediction:** [Open in Colab](https://colab.research.google.com/github/mdiaad03-cloud/ML-Project/blob/main/notebooks/Stroke_Prediction_Real.ipynb)
- **Telco Customer Churn:** [Open in Colab](https://colab.research.google.com/github/mdiaad03-cloud/ML-Project/blob/main/notebooks/Telco_Churn_Prediction.ipynb)

Then choose **Runtime → Run all**.

---

## Results Summary

### 1. Cerebral Stroke Prediction
- **Regression (`age`):** Linear Regression — MSE = `174.36`, RMSE = `13.20` years, R² = `0.6521`
- **Classification (`stroke`):** Best model by Recall = **Balanced Logistic Regression** (Accuracy = `0.7444`, Precision = `0.0545`, **Recall = `0.8025`**, F1 = `0.1020`)
- **Clustering (`K-Means`):** Optimal `K = 3`, Silhouette Score = `0.2233`

### 2. Telco Customer Churn Prediction
- **Regression (`tenure`):** Linear Regression — MSE = `83.64`, RMSE = `9.15` months, R² = `0.8672`
- **Classification (`Churn`):** Best model by Recall & F1 = **Decision Tree (Balanced)** (Accuracy = `0.7381`, Precision = `0.5041`, **Recall = `0.8182`**, **F1 = `0.6239`**)
- **Clustering (`K-Means`):** Optimal `K = 4`, Silhouette Score = `0.2374`

---

## Full Report

See the full academic report in [project_report.pdf](project_report.pdf).
