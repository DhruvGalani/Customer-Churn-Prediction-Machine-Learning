# Customer Churn Prediction

Predicts how likely a telecom customer is to leave, explains why, and works out whether a retention offer is worth its cost.

**Live demo:** ADD_YOUR_STREAMLIT_LINK · **API docs:** ADD_YOUR_RENDER_LINK/docs

![App screenshot](docs/screenshot.png)

## Results

Measured on 1,409 test customers that were not used for training.

| Cut-off | Accuracy | Precision | Recall |
|---|---|---|---|
| 50% (default) | 79.6% | 63.6% | 54.5% |
| 27.8% (break-even for the example offer) | 74.7% | 51.6% | 76.5% |

- ROC-AUC on the test set: **0.84**
- Always guessing "stays" already gives 73.5% accuracy, so accuracy alone is misleading here.
- With the example assumptions ($50 offer, 30% save rate, $600 customer value), targeting by risk gives a net benefit of $23,780 on the test customers. Contacting everyone loses $3,130.

| Model | ROC-AUC (5-fold CV on training data) |
|---|---|
| Logistic Regression (used) | 0.845 ± 0.012 |
| Random Forest | 0.846 ± 0.009 |
| Gradient Boosting | 0.847 ± 0.011 |

The three models are practically tied, so the project uses the simplest one to explain.

## What the data shows

- Month-to-month customers churn at 43%, two-year customers at 3%.
- Senior citizens churn at 42%, other customers at 24%.

## How it works

| Path | Purpose |
|---|---|
| `churn/data.py` | Loading and cleaning |
| `churn/model.py` | Prediction, SHAP values, break-even logic |
| `train.py` | Model comparison, training, evaluation |
| `app.py` | Streamlit app |
| `api.py` | FastAPI service, packaged with `Dockerfile` |
| `tests/` | Tests for data, model, API and app, run by GitHub Actions |

For a linear model, the SHAP value of a column is `coef * (value - mean)`. The app computes this directly, and a test checks it against the `shap` library.

## Run it

Needs Python 3.13.

```bash
pip install -r requirements-dev.txt
python train.py
pytest
streamlit run app.py
uvicorn api:app --reload
```

## Limits

- The dataset is a fictional sample with no dates, so the model is not tested on future customers.
- The offer cost, save rate and customer value are example assumptions.
- SHAP values describe patterns in the data, not causes.

**Data:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
**Author:** Dhruv Galani, TU Chemnitz
