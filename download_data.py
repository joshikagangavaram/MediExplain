"""Download and inspect the UCI Heart Disease dataset (repository ID 45)."""
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


def main() -> None:
    dataset = fetch_ucirepo(id=45)
    features = dataset.data.features
    targets = dataset.data.targets
    if features is None or targets is None:
        raise RuntimeError("UCI returned no feature or target data.")

    data = pd.concat(
        [features.reset_index(drop=True), targets.reset_index(drop=True)], axis=1
    )
    output_path = Path(__file__).resolve().parent / "data" / "heart_disease.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)

    print(f"Saved dataset to: {output_path}")
    print(f"Dimensions: {data.shape[0]} rows x {data.shape[1]} columns")
    print("Columns:")
    print(list(data.columns))
    print("First five records:")
    print(data.head())


if __name__ == "__main__":
    main()
