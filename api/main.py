from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import sys

sys.path.append("..")

from src.feature_engineering import FeatureEngineering

app = FastAPI(
    title="Credit Approval Prediction API",
    description="API para predecir la aprobación de créditos",
    version="1.0.0"
)


# Cargar modelo
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "credit_approval_pipeline.pkl"
)

model = joblib.load(MODEL_PATH)


class CreditApplication(BaseModel):

    no_of_dependents: int

    education: str

    self_employed: str

    income_annum: float

    loan_amount: float

    loan_term: int

    cibil_score: int

    residential_assets_value: float

    commercial_assets_value: float

    luxury_assets_value: float

    bank_asset_value: float


@app.get("/")
def root():

    return {
        "message": "Credit Approval Prediction API",
        "status": "online"
    }


@app.post("/predict")
def predict(
    application: CreditApplication
):

    # Convertir request a DataFrame

    data = pd.DataFrame(
        [application.model_dump()]
    )

    # Realizar predicción

    prediction = model.predict(data)[0]

    # Probabilidad

    probability = model.predict_proba(data)[0][1]

    # Convertir resultado

    if prediction == 1:

        status = "Approved"

    else:

        status = "Rejected"


    return {

        "prediction": int(prediction),

        "loan_status": status,

        "approval_probability": round(
            float(probability),
            4
        )

    }