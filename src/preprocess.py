import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, OneHotEncoder, OrdinalEncoder, TargetEncoder
)

from data import load_data, clean_data, split_data

num_cols = ["year", "odometer", "image_count"]
ohe_cols = ["manufacturer", "cylinders", "fuel", "title_status",
            "transmission", "drive", "paint_color", "seller_type"]
unknown_cols = ["model", "type"]   # fill missing with "unknown"
ord_cols = ["condition"]
target_cols = ["state"]

def build_preprocessor():
    num_pipeline = Pipeline([
        ("imputer",SimpleImputer(strategy='median')),
        ("scaler",StandardScaler())
    ])
    ohe_pipeline = Pipeline([
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("ohe",OneHotEncoder(max_categories=100,handle_unknown='ignore',sparse_output=False,dtype=np.float32))
    ])
    unknown_pipeline = Pipeline([
        ("imputer",SimpleImputer(strategy="constant", fill_value="unknown")),
        ("ohe",OneHotEncoder(max_categories=100,handle_unknown='ignore',sparse_output=False,dtype=np.float32))
    ])
    ord_pipeline = Pipeline([
        ("imputer",SimpleImputer(strategy='most_frequent')),
        ("ord",OrdinalEncoder(categories=[['salvage', 'fair', 'good', 'excellent', 'like new', 'new']],
                handle_unknown='use_encoded_value',
                unknown_value=-1))
    ])
    target_pipeline = Pipeline([
        ("target", TargetEncoder(target_type='continuous', random_state=42)),
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler())
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num',num_pipeline,num_cols),
            ('ohe',ohe_pipeline,ohe_cols),
            ('unknown',unknown_pipeline,unknown_cols),
            ('ord',ord_pipeline,ord_cols),
            ('target',target_pipeline,target_cols)
        ],
        remainder='passthrough'
    )
    return preprocessor

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split_data(clean_data(load_data()))

    preprocessor = build_preprocessor()
    X_train_p = preprocessor.fit_transform(X_train, y_train).astype(np.float32)
    X_test_p = preprocessor.transform(X_test).astype(np.float32)

    print(X_train_p.shape, X_test_p.shape)
    print(np.isnan(X_train_p).sum(), np.isnan(X_test_p).sum())
