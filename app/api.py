from app.prediction_log import log_prediction
import pickle

import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Car Price API")

# load once, when the server starts
with open("models/preprocessor.pkl", "rb") as f:
    preprocessor = pickle.load(f)
model = tf.keras.models.load_model("models/model.keras")


class Car(BaseModel):
    year: float
    manufacturer: str
    model: str
    condition: str
    cylinders: str
    fuel: str
    odometer: float
    title_status: str
    transmission: str
    drive: str
    type: str
    paint_color: str
    state: str
    seller_type: str
    image_count: int
    delivery_available: int
    odometer_broken: int
    odometer_rolled_over: int


@app.get("/")
def home():
    return {"status": "running"}


@app.post("/predict")
def predict(car: Car):
    row = pd.DataFrame([car.model_dump()])   # one-row table

    # TODO 1: transform row with the preprocessor, as float32
    X_transformed = preprocessor.transform(row).astype(np.float32)
    # TODO 2: predict, and take the single number: ...[0][0]
    raw_pred = float(model.predict(X_transformed, verbose=0)[0][0])
    # TODO 3: return {"predicted_price": ...} using float() and round(..., 2)
    predicted_price = max(0.0, raw_pred)
    log_prediction(car.model_dump(), round(predicted_price, 2))
    return {"predicted_price":round(predicted_price,2)}
    
    