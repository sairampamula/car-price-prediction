import numpy as np
import pandas as pd

from data import clean_data


def make_df(prices, odometers):
    n = len(prices)
    return pd.DataFrame({
        "price": prices,
        "year": [2015] * n,
        "odometer": odometers,
        "size": [None] * n,
        "lat": [0.0] * n,
        "long": [0.0] * n,
    })


def test_price_limits():
    df = make_df([499, 500, 250000, 250001], [1000, 2000, 3000, 4000])
    result = clean_data(df)
    assert result["price"].tolist() == [500, 250000]

def test_missing_odometer_is_kept():
    df = make_df([1000, 2000, 3000], [20000, np.nan, 900000])
    result = clean_data(df)
    # 20000 and the missing value stay, 900000 is removed
    assert len(result) == 2
    assert result["odometer"].isna().sum() == 1


def test_unused_columns_are_dropped():
    df = make_df([1000], [20000])
    result = clean_data(df)
    for column in ["size", "lat", "long"]:
        assert column not in result.columns