import numpy as np
import pandas as pd

from data import load_data, clean_data, split_data

NUM_COLS = ["year", "odometer"]
CAT_COLS = ["manufacturer", "condition", "fuel", "transmission"]


def psi(expected, actual):
    """Population Stability Index between two sets of proportions."""
    expected = np.clip(expected, 0.0001, None)
    actual = np.clip(actual, 0.0001, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(ref, new):
    edges = np.unique(ref.quantile(np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    return psi(np.histogram(ref, edges)[0] / len(ref),
               np.histogram(new, edges)[0] / len(new))


def category_psi(ref, new):
    ref_share = ref.value_counts(normalize=True)
    new_share = new.value_counts(normalize=True)
    names = ref_share.index.union(new_share.index)
    return psi(ref_share.reindex(names, fill_value=0).to_numpy(),
               new_share.reindex(names, fill_value=0).to_numpy())


def main():
    X_train = split_data(clean_data(load_data()))[0]
    logs = pd.read_csv("logs/predictions.csv")
    print(f"Predictions logged: {len(logs)}")
    if len(logs) < 100:
        print("Fewer than 100 rows, so treat these scores as unreliable.")

    results = []
    for col in NUM_COLS + CAT_COLS:
        score_fn = numeric_psi if col in NUM_COLS else category_psi
        score = score_fn(X_train[col].dropna(), logs[col].dropna())
        status = "OK" if score < 0.1 else "WATCH" if score < 0.25 else "DRIFT"
        print(f"{col:15s} PSI={score:.3f}  {status}")
        results.append({"feature": col, "psi": round(score, 3),
                        "status": status, "rows": len(logs)})

    pd.DataFrame(results).to_csv("logs/drift_report.csv", index=False)


if __name__ == "__main__":
    main()