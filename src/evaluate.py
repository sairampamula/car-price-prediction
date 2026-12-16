import json
import pickle
import numpy as np
import tensorflow as tf

from data import load_data, clean_data, split_data
from sklearn.metrics import root_mean_squared_error,mean_absolute_error,r2_score
def main():
    X_train,X_test,y_train,y_test = split_data(clean_data(load_data()))

    # 2. load the preprocessor
    with open("models/preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)

    # 3. load the model
    model = tf.keras.models.load_model("models/model.keras")

    X_test_p = preprocessor.transform(X_test).astype(np.float32)
    y_pred = model.predict(X_test_p).ravel()
    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(root_mean_squared_error(y_test,y_pred)),
        "r2":float(r2_score(y_test,y_pred))
    }
    print(metrics)
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()