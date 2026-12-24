"""REST API for churn predictions. Run: uvicorn api:app --reload, then open /docs"""
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from churn.model import explain, predict

YesNo = Literal["Yes", "No"]


class Customer(BaseModel):
    tenure: int = Field(3, ge=0, le=100, description="Months as a customer")
    MonthlyCharges: float = Field(85.0, ge=0, le=500)
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"] = "Electronic check"
    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: YesNo = "No"
    Partner: YesNo = "No"
    Dependents: YesNo = "No"
    PhoneService: YesNo = "Yes"
    MultipleLines: YesNo = "No"
    OnlineSecurity: YesNo = "No"
    OnlineBackup: YesNo = "No"
    DeviceProtection: YesNo = "No"
    TechSupport: YesNo = "No"
    StreamingTV: YesNo = "No"
    StreamingMovies: YesNo = "No"
    PaperlessBilling: YesNo = "Yes"


class Prediction(BaseModel):
    churn_probability: float
    top_factors: dict[str, float] = Field(description="Largest SHAP values, in log-odds")


app = FastAPI(title="Customer Churn API", version="1.0.0")


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_churn(customer: Customer) -> Prediction:
    row = pd.DataFrame([customer.model_dump()])
    return Prediction(churn_probability=round(float(predict(row)[0]), 4),
                      top_factors=explain(row).head(5).round(3).to_dict())
