"""Train a simple house-price model and predict a price from area."""
from pathlib import Path
import argparse

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "house_prices.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area", type=float, default=1500, help="Area in square feet (default: 1500)")
    args = parser.parse_args()

    data = pd.read_csv(DATA_PATH)
    print("First 10 rows:")
    print(data.head(10).to_string(index=False))

    features = data[["area_sqft"]]
    target = data["price"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    print(f"\nTest R^2 score: {r2_score(y_test, predictions):.3f}")
    print(f"Test mean absolute error: {mean_absolute_error(y_test, predictions):,.2f}")
    price = model.predict(pd.DataFrame({"area_sqft": [args.area]}))[0]
    print(f"\nEstimated price for {args.area:,.0f} sq ft: {price:,.2f}")


if __name__ == "__main__":
    main()
