"""Step 2 - Data preparation.

Loads the dataset from the repository data folder, cleans it, removes unnecessary
columns, and writes a stratified train/test split to data/prepared/.
In GitHub Actions the prepared folder is uploaded as a workflow artifact.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (EXPECTED_COLUMNS, FEATURES, MAX_PLAUSIBLE_COOLANT_TEMP, PREPARED_DIR,
                    RANDOM_STATE, RAW_DATA, TARGET, TEST_FILE, TEST_SIZE, TRAIN_FILE)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    # 1. Standardise column names; keep only the 6 sensor features + target (drops anything else)
    df = df.rename(columns=EXPECTED_COLUMNS)[FEATURES + [TARGET]]
    # 2. Remove rows with missing values and exact duplicates (none expected, kept as safeguards)
    df = df.dropna().drop_duplicates()
    # 3. Remove physically implausible sensor spikes
    spikes = df["coolant_temp"] > MAX_PLAUSIBLE_COOLANT_TEMP
    df = df[~spikes]
    # 4. Statistical (IQR) outliers are KEPT: extreme readings can be genuine failure signals,
    #    and the tree-based models used here are robust to them.
    df[TARGET] = df[TARGET].astype(int)
    print(f"[prep] Rows in: {n0} | sensor spikes removed: {int(spikes.sum())} | rows out: {len(df)}")
    return df.reset_index(drop=True)


def main() -> None:
    df = clean(pd.read_csv(RAW_DATA))
    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET],
                                   random_state=RANDOM_STATE)
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_FILE, index=False)
    test.to_csv(TEST_FILE, index=False)
    print(f"[prep] Train: {train.shape} | faulty share {train[TARGET].mean():.3f}")
    print(f"[prep] Test : {test.shape} | faulty share {test[TARGET].mean():.3f}")
    print(f"[prep] Saved to {PREPARED_DIR}")


if __name__ == "__main__":
    main()
