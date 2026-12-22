"""Application-time features and customer-level partitions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
RAW = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
       "DAYS_BIRTH", "DAYS_EMPLOYED", "CNT_CHILDREN", "CNT_FAM_MEMBERS",
       "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
       "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE"]
RATIOS = {"CREDIT_INCOME": ("AMT_CREDIT", "AMT_INCOME_TOTAL"),
          "ANNUITY_INCOME": ("AMT_ANNUITY", "AMT_INCOME_TOTAL"),
          "CREDIT_GOODS": ("AMT_CREDIT", "AMT_GOODS_PRICE")}
HISTORY = ["BUREAU_COUNT", "BUREAU_MEAN_DAYS", "PREVIOUS_COUNT",
           "PREVIOUS_MEAN_APPLICATION", "INSTALLMENT_COUNT", "INSTALLMENT_MEAN_DELAY"]

def load_applications(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=lambda c: c in RAW + ["SK_ID_CURR", "TARGET", "CODE_GENDER"])
    required = set(RAW + ["SK_ID_CURR", "TARGET", "CODE_GENDER"])
    if required - set(frame.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(frame.columns))}")
    if frame.SK_ID_CURR.isna().any() or frame.SK_ID_CURR.duplicated().any():
        raise ValueError("Customer IDs must be non-null and unique")
    if not frame.TARGET.isin([0, 1]).all():
        raise ValueError("TARGET must be binary")
    return frame

def features(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.reindex(columns=RAW + HISTORY).copy()
    for col in RAW[:8] + HISTORY:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    # Home Credit uses a large positive sentinel for unknown employment duration.
    x.loc[x.DAYS_EMPLOYED > 0, "DAYS_EMPLOYED"] = np.nan
    x.loc[x.DAYS_BIRTH >= 0, "DAYS_BIRTH"] = np.nan
    for name, (num, den) in RATIOS.items():
        x[name] = x[num] / x[den].where(x[den] > 0)
    for col in RAW[8:]:
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    # Age, gender and family status are reserved for auditing or excluded.
    x = x.drop(columns=["DAYS_BIRTH", "NAME_FAMILY_STATUS"])
    for col in x.select_dtypes(include=np.number):
        x[col] = x[col].replace([np.inf, -np.inf], np.nan)
    return x

def add_history(frame, directory):
    """Aggregate only events recorded before the current application (relative days < 0)."""
    directory = Path(directory)
    result = frame.copy()
    specs = [
        ("bureau.csv", ["SK_ID_CURR", "DAYS_CREDIT"], "DAYS_CREDIT",
         {"BUREAU_COUNT": ("DAYS_CREDIT", "count"), "BUREAU_MEAN_DAYS": ("DAYS_CREDIT", "mean")}),
        ("previous_application.csv", ["SK_ID_CURR", "DAYS_DECISION", "AMT_APPLICATION"], "DAYS_DECISION",
         {"PREVIOUS_COUNT": ("DAYS_DECISION", "count"), "PREVIOUS_MEAN_APPLICATION": ("AMT_APPLICATION", "mean")})
    ]
    for filename, cols, day, aggregations in specs:
        path = directory / filename
        if not path.is_file():
            continue
        part = pd.read_csv(path, usecols=cols)
        part = part.loc[part[day] < 0]
        grouped = part.groupby("SK_ID_CURR").agg(**aggregations)
        result = result.join(grouped, on="SK_ID_CURR", validate="one_to_one")
    path = directory / "installments_payments.csv"
    if path.is_file():
        sums = []
        for chunk in pd.read_csv(path, usecols=["SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT"], chunksize=200000):
            chunk = chunk.loc[(chunk.DAYS_INSTALMENT < 0) & (chunk.DAYS_ENTRY_PAYMENT < 0)].copy()
            chunk["delay"] = (chunk.DAYS_ENTRY_PAYMENT - chunk.DAYS_INSTALMENT).clip(lower=0)
            sums.append(chunk.groupby("SK_ID_CURR").delay.agg(["sum", "count"]))
        if sums:
            grouped = pd.concat(sums).groupby(level=0).sum()
            grouped["INSTALLMENT_MEAN_DELAY"] = grouped["sum"] / grouped["count"]
            grouped = grouped.rename(columns={"count": "INSTALLMENT_COUNT"})
            result = result.join(grouped[HISTORY[-2:]], on="SK_ID_CURR", validate="one_to_one")
    return result

def split_ids(frame: pd.DataFrame):
    # Unique IDs ensure each customer occurs in exactly one partition.
    if frame.SK_ID_CURR.duplicated().any():
        raise ValueError("Duplicate customer IDs")
    train, test = train_test_split(frame, test_size=.2, stratify=frame.TARGET, random_state=SEED)
    train, valid = train_test_split(train, test_size=.25, stratify=train.TARGET, random_state=SEED)
    return train, valid, test
