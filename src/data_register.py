"""Step 1 - Data registration.

Validates that the dataset in data/ has the expected columns, types and value ranges,
then prints a summary. Exits with a non-zero code on failure so the CI pipeline stops.
"""
import sys

import pandas as pd

from config import EXPECTED_COLUMNS, RAW_DATA


def validate(df: pd.DataFrame) -> list:
    """Return a list of validation errors (empty list = dataset is valid)."""
    errors = []
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing:
        errors.append(f"Missing expected columns: {missing}")
    if extra:
        errors.append(f"Unexpected columns: {extra}")
    if df.empty:
        errors.append("Dataset is empty")
    if not missing:
        non_numeric = [c for c in EXPECTED_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
        if non_numeric:
            errors.append(f"Non-numeric columns: {non_numeric}")
        labels = set(df["Engine Condition"].dropna().unique())
        if not labels <= {0, 1}:
            errors.append(f"Target must be binary 0/1, found {sorted(labels)}")
        negatives = [c for c in EXPECTED_COLUMNS if (df[c] < 0).any()]
        if negatives:
            errors.append(f"Negative sensor values in: {negatives}")
    return errors


def main() -> None:
    if not RAW_DATA.exists():
        sys.exit(f"[register] Dataset not found: {RAW_DATA}")
    df = pd.read_csv(RAW_DATA)

    print("=" * 60)
    print(f"[register] Dataset : {RAW_DATA.name}")
    print(f"[register] Shape   : {df.shape[0]} rows x {df.shape[1]} columns")
    print("=" * 60)

    errors = validate(df)
    if errors:
        for e in errors:
            print(f"[register] FAIL: {e}")
        sys.exit(1)

    print("[register] Columns and dtypes:")
    print(df.dtypes.to_string())
    print(f"\n[register] Missing values : {int(df.isna().sum().sum())}")
    print(f"[register] Duplicate rows : {int(df.duplicated().sum())}")
    print("\n[register] Target distribution (Engine Condition):")
    print(df["Engine Condition"].value_counts().rename({0: "0 = normal", 1: "1 = faulty"}).to_string())
    print("\n[register] Summary statistics:")
    print(df.describe().T.round(3).to_string())
    print("\n[register] PASS - dataset registered and validated.")


if __name__ == "__main__":
    main()
