import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout

from data import load_data, clean_data, split_data
from preprocess import build_preprocessor
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import mlflow
from sklearn.metrics import mean_absolute_error

PARAMS = {
    "n_layers":3,
    "neurons": 64,
    "activation": 'relu',
    "initializer": 'he_uniform',
    "dropout":0.0013547006708465592,
    "learning_rate": 0.006455805248765578,
    "batch_size": 128,
    "epochs": 50,
}


def build_model(n_features):
    model = Sequential()
    model.add(Input(shape=(n_features,)))
    for _ in range(PARAMS['n_layers']):
        model.add(Dense(PARAMS["neurons"],
                        activation=PARAMS["activation"],
                        kernel_initializer=PARAMS['initializer']))
        if PARAMS['dropout'] > 0:
            model.add(Dropout(PARAMS['dropout']))
    model.add(Dense(1,activation='linear'))
    optimizer = Adam(learning_rate=PARAMS['learning_rate'])
    model.compile(
        optimizer=optimizer,
        loss = 'mae',
        metrics=['mae']
    )
    return model

def main():
    tf.keras.utils.set_random_seed(42)

    #Get the data
    X_train,X_test,y_train,y_test = split_data(clean_data(load_data()))

    #Turn into numers
    preprocessor = build_preprocessor()
    X_train_p = preprocessor.fit_transform(X_train,y_train).astype(np.float32)
    X_test_p = preprocessor.transform(X_test).astype(np.float32)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("car-price-prediction")
    mlflow.tensorflow.autolog(log_models=False)
    with mlflow.start_run():
        mlflow.log_params(PARAMS)
        model = build_model(X_train_p.shape[1])

        # stop when validation loss stops improving
        early_stop = EarlyStopping(monitor='val_loss',patience=7,restore_best_weights=True)

        #Train
        model.fit(X_train_p,y_train.to_numpy(),
                validation_split=0.2,
                epochs=PARAMS['epochs'],
                batch_size = PARAMS['batch_size'],
                callbacks=[early_stop]
                )
        with open("models/preprocessor.pkl", "wb") as f:
            pickle.dump(preprocessor, f)     # which object turned the data into numbers?

        model.save("models/model.keras")   # which object did you train?
        print("Saved preprocessor and model")

                # test score
        y_pred = model.predict(X_test_p).ravel()      # which data? the processed test set
        test_mae = mean_absolute_error(y_test,y_pred)
        mlflow.log_metric("test_mae", float(test_mae))

        # saved files
        mlflow.log_artifact("models/model.keras")
        mlflow.log_artifact("models/preprocessor.pkl")                  # path of the preprocessor file

if __name__ == "__main__":
    main()