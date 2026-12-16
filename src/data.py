import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH ="data/raw/vehicles_clean.csv"

def load_data(path=DATA_PATH):
    df = pd.read_csv(path,low_memory=False)
    return df

def clean_data(df):
    df = df.drop_duplicates()
    df = df.drop(columns=['lat','long','size'])
    df = df.dropna(subset=['year'])
    df['price'] = df['price'].astype(float)
    df = df[(df['price'] >= 500) & (df['price'] <= 250000)]
    df = df[(df['odometer'] <= 500000) | (df['odometer'].isna())]
    return df

def split_data(df):
    X = df.drop('price',axis=1)
    y = df['price']
    X_train,X_test,y_train,y_test = train_test_split(X,y,
                                                     test_size = 0.2,
                                                     random_state=42
                                                     )
    
    return X_train,X_test,y_train,y_test

if __name__ == "__main__":
    df = clean_data(load_data())
    X_train, X_test, y_train, y_test = split_data(df)
    
