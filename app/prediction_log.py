import csv
import os
from datetime import datetime, timezone

LOG_PATH = "logs/predictions.csv"


def log_prediction(features, price):
    os.makedirs("logs", exist_ok=True)
    row = {"time": datetime.now(timezone.utc).isoformat(),
           **features, "predicted_price": price}
    is_new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if is_new:
            writer.writeheader()
        writer.writerow(row)