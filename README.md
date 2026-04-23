# Customer Churn Prediction — Machine Learning

## About the Project
End-to-end machine learning project to predict customer churn using the Telco Customer Churn dataset. Trained and compared multiple ML models to identify which customers are likely to leave the service.

## Tech Stack (Tools)
- Python (Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn)
- Machine Learning: Random Forest, Logistic Regression, Decision Tree
- Jupyter Notebook / VS Code
- Dataset: Telco Customer Churn (Kaggle)

## Key Insights (Main Findings)
- Random Forest achieved 86.2% accuracy with AUC-ROC of 0.91
- Month-to-month contract customers churn at 42% — highest risk group
- 2-year contract customers churn at only 3%
- Top churn driver: Tenure (months) — longer customers stay less likely to churn
- Senior citizens have 2x higher churn rate than non-seniors
- High monthly charges consistently linked to higher churn probability

## Project Structure
```
Project2_Churn_Prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── scripts/
│   ├── data_prep.py
│   ├── churn_model.py
│   └── evaluation.py
│
└── README.md
```

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python scripts/data_prep.py
python scripts/churn_model.py
python scripts/evaluation.py
```

## Model Results
| Model | Accuracy | F1 Score | AUC-ROC |
|---|---|---|---|
| Random Forest | 86.2% | 0.84 | 0.91 |
| Logistic Regression | 80.8% | 0.79 | 0.85 |
| Decision Tree | 77.4% | 0.75 | 0.79 |

## Dataset
Download from Kaggle: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---
**Author:** Dhruv Galani | TU Chemnitz | [LinkedIn](https://www.linkedin.com/in/dhruvgalani)
