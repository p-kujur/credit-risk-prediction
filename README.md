# Credit Risk Anomaly Detection System

**Unsupervised Outlier Detection on Credit Risk Data using Isolation Forest**

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)

---

 Project Overview:

This project builds an **anomaly detection system** to identify unusual or potentially high-risk loan applicants from a credit risk dataset. 

We use **Isolation Forest** — one of the most effective unsupervised algorithms for outlier detection in tabular data — because it works well with high-dimensional financial data and doesn't require labeled anomalies for training.

The model is evaluated against the actual `loan_status` (default/non-default) to see how well purely unsupervised anomaly scores align with known credit defaults. This is useful in real-world scenarios where labeled fraud/default data is scarce or imbalanced.

---

 Key Highlights:

- **Algorithm**: Isolation Forest (200 estimators, contamination=0.22)
- **Preprocessing**: Median imputation for missing values + One-Hot Encoding + Standard Scaling
- **Evaluation**: Confusion Matrix, Classification Report, ROC-AUC (treating anomalies as proxy for default risk)
- **Output**: Top 10 most anomalous applicants with their profiles

---

Dataset:

**Source**: [Kaggle Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) by Lao Tse

**Size**: ~32,000+ loan records

**Features used**:
- Numerical: `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length`
- Categorical (encoded): `person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file`

**Target for evaluation**: `loan_status` (0 = Non-default, 1 = Default)

---

## 🛠 Tech Stack

- Python 3
- pandas, numpy
- scikit-learn (IsolationForest, Pipeline, StandardScaler, metrics)
- matplotlib, seaborn
- Jupyter Notebook
- joblib (for model persistence)

---

How to Run This Project:

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/credit-risk-anomaly-detection.git
cd credit-risk-anomaly-detection
```

### 2. Download the dataset
1. Go to: https://www.kaggle.com/datasets/laotse/credit-risk-dataset
2. Download `credit_risk_dataset.csv`
3. Place the CSV file in the **root folder** of this project (same directory as the `.ipynb` file)

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Open and execute the notebook

**Recommended**: Use VS Code with Jupyter extension or JupyterLab for best experience.

```bash
jupyter notebook anomaly_detection_isolation_forest.ipynb
```
 Step Before Running:
- Open the notebook
- Make sure `credit_risk_dataset.csv` is in the same folder
- Run all cells (Kernel → Restart & Run All)

After running successfully, **save the notebook** (this embeds the outputs so they render beautifully on GitHub).

---

 Project Structure:-

```
credit-risk-anomaly-detection/
├── anomaly_detection_isolation_forest.ipynb   # Main notebook (run it to see outputs)
├── README.md                                   # This file
├── requirements.txt                            # Python dependencies
└── .gitignore                                  # Excludes data files & cache
```

---

 Expected Output:

- Number of anomalies detected (controlled by contamination parameter)
- Confusion matrix comparing anomaly flags vs actual defaults
- Classification metrics + ROC-AUC score
- Table of Top 10 most anomalous loan applicants

---



**Note**: This is an educational/experimental project. In a real lending system, anomaly detection would be one signal among many used by credit risk teams for manual review.
"# credit-risk-prediction" 
