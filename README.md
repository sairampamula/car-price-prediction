# Car Price Prediction

An end-to-end MLOps project that predicts used car prices with an Artificial Neural Network (ANN).

**Live demo:** https://car-price-prediction-mlops-f9dsxf2r9gkzkhpdwrxxev.streamlit.app/

## Features
- Modular scripts for data cleaning, preprocessing, training and evaluation
- Experiment tracking with MLflow
- Data versioning with DVC
- Unit tests with pytest, run automatically by GitHub Actions
- Prediction API built with FastAPI
- Web interface built with Streamlit
- API and interface run together with Docker Compose
- Prediction logging and input drift checks using PSI (FastAPI setup)

## Architecture
Data → Cleaning → Preprocessing → ANN model → FastAPI → Streamlit

## Model
- 3 hidden layers of 64 neurons with ReLU activation
- Adam optimizer, mean absolute error loss, early stopping
- 18 input features, such as year, manufacturer, model, odometer and condition
- About 209,000 rows after cleaning, split 80/20 into training and test sets

## Results
| Metric (test set) | Value |
|---|---|
| Mean absolute error | $4,018 |
| R² | 0.76 |

## Project structure
```
app/         FastAPI service and Streamlit interface
src/         data, preprocessing, training and evaluation scripts
tests/       unit tests
notebooks/   original experiments
data/        dataset pointer tracked by DVC
.github/     CI workflow
```

## Setup
Requires Python 3.11.

```bash
git clone https://github.com/sairampamula/car-price-prediction.git
cd car-price-prediction
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Dataset
Source: [Used Cars Dataset (Craigslist) on Kaggle](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data)

I prepared `vehicles_clean.csv` (295,451 rows, 22 columns) from this dataset.
From the 41 columns in `vehicles.csv`, I selected 22 and saved them as
`vehicles_clean.csv`. The empty `size` column, along with `lat` and `long`,
is dropped in `src/data.py`.
It contains:

- **Car details:** year, manufacturer, model, condition, cylinders, fuel,
  odometer, title_status, transmission, drive, size, type, paint_color
- **Location:** state, lat, long
- **Listing details:** seller_type, image_count, delivery_available,
  odometer_broken, odometer_rolled_over
- **Target:** price

The file is not stored in this repository. To run the project, place it at
`data/raw/vehicles_clean.csv`.

## Usage
Create the `models` folder, then train and evaluate:

```bash
mkdir models
python src/train.py
python src/evaluate.py
```

Run with Docker:

```bash
docker compose up --build
```

- Web app: http://localhost:8501
- API docs: http://localhost:8000/docs

To view experiments:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Tests
```bash
pytest
```

## Future improvements
- Reduce large prediction errors
- Store the DVC data in cloud storage
- Deploy the app online
- Add monitoring for data drift