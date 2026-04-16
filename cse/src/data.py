"""Data loading and feature preparation for CSE-CIC-IDS2018 port-443 flows."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cse.src.config import (
    ATTACK_CAT,
    BENIGN_LABEL,
    DATA_DIR,
    ID_COLUMNS,
    LABEL_COLUMN,
    METADATA_COLUMNS,
    PORT_FILTER,
    TARGET,
    TEST_SOURCE_FILES,
)


def _load_and_filter_csv(csv_path):
    """Load a single CICFlowMeter CSV and return only port-443 rows."""
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    # Drop extra ID columns present in some files (e.g. Tuesday)
    df = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns], errors="ignore")

    # Drop embedded header rows where the label field literally says "Label"
    df = df[df[LABEL_COLUMN].astype(str).str.strip() != LABEL_COLUMN]

    # Clean labels
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip()

    # Coerce Dst Port to numeric (some files have mixed types)
    df["Dst Port"] = pd.to_numeric(df["Dst Port"], errors="coerce")
    df = df.dropna(subset=["Dst Port"])
    df["Dst Port"] = df["Dst Port"].astype(int)

    # Filter to the configured HTTPS/TLS-like port proxy.
    port_df = df[df["Dst Port"] == PORT_FILTER].copy()
    port_df["source_file"] = csv_path.name
    return port_df


def _print_split_summary(frame, split_name):
    """Print split composition by source file and label."""
    print(f"\n{split_name} split source-file composition:")
    split_summary = (
        frame.groupby(["source_file", ATTACK_CAT], dropna=False)
        .size()
        .rename("samples")
        .reset_index()
        .sort_values(["source_file", ATTACK_CAT])
    )
    print(split_summary.to_string(index=False))


def build_source_split_summary(train, test):
    """Create a reusable source-file split summary dataframe."""
    summary_frames = []
    for split_name, frame in (("train", train), ("test", test)):
        summary_frames.append(
            frame.groupby(["source_file", ATTACK_CAT], dropna=False)
            .size()
            .rename("samples")
            .reset_index()
            .assign(split=split_name)
        )

    return (
        pd.concat(summary_frames, ignore_index=True)
        .loc[:, ["split", "source_file", ATTACK_CAT, "samples"]]
        .sort_values(["split", "source_file", ATTACK_CAT])
        .reset_index(drop=True)
    )


def _split_data_by_source_file(data):
    """Build a day-based holdout split using disjoint source files."""
    available_files = set(data["source_file"].unique())
    missing_files = sorted(set(TEST_SOURCE_FILES) - available_files)
    if missing_files:
        raise ValueError(
            "Configured test source files were not found in the loaded dataset: "
            + ", ".join(missing_files)
        )

    test_mask = data["source_file"].isin(TEST_SOURCE_FILES)
    train = data.loc[~test_mask].copy().reset_index(drop=True)
    test = data.loc[test_mask].copy().reset_index(drop=True)

    if train.empty or test.empty:
        raise ValueError("Day-based split produced an empty training or test set.")
    if train[TARGET].nunique() < 2:
        raise ValueError("Training split must contain both benign and malicious rows.")
    if test[TARGET].nunique() < 2:
        raise ValueError("Test split must contain both benign and malicious rows.")

    print("\nUsing day-based holdout split by source file.")
    print(f"  Test source files: {', '.join(TEST_SOURCE_FILES)}")
    _print_split_summary(train, "Training")
    _print_split_summary(test, "Testing")

    return train, test


def load_data():
    """Load all CSE-CIC-IDS2018 CSVs, filter to port 443, clean, and split."""
    print("=" * 80)
    print("LOADING CSE-CIC-IDS2018 DATA (PORT-443 HOLDOUT EVALUATION)")
    print("=" * 80)

    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")

    port_frames = []
    for csv_path in csv_files:
        print(f"\n  Loading {csv_path.name}...")
        port_df = _load_and_filter_csv(csv_path)
        n_port = len(port_df)
        print(f"    Port-{PORT_FILTER} flows: {n_port}")
        if n_port > 0:
            label_dist = port_df[LABEL_COLUMN].value_counts().to_dict()
            print(f"    Labels: {label_dist}")
            port_frames.append(port_df)
        del port_df

    data = pd.concat(port_frames, ignore_index=True)
    print(f"\n  Total port-{PORT_FILTER} flows loaded: {len(data)}")

    # Create binary label and attack category
    data[ATTACK_CAT] = data[LABEL_COLUMN].copy()
    data[TARGET] = (data[LABEL_COLUMN] != BENIGN_LABEL).astype(int)

    # Drop metadata columns (Dst Port is constant after filtering, Protocol
    # is constant for these captures, Timestamp is not a feature)
    columns_to_drop = METADATA_COLUMNS + [LABEL_COLUMN]
    data = data.drop(columns=[c for c in columns_to_drop if c in data.columns])

    # Coerce all remaining feature columns to numeric (mixed types from concat)
    non_label_cols = [c for c in data.columns if c not in (TARGET, ATTACK_CAT, "source_file")]
    for col in non_label_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Replace infinities with NaN (Flow Byts/s and Flow Pkts/s can be inf)
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    data[numeric_cols] = data[numeric_cols].replace([np.inf, -np.inf], np.nan)

    # Drop rows with negative flow duration
    if "Flow Duration" in data.columns:
        bad_duration = data["Flow Duration"] < 0
        if bad_duration.any():
            n_bad = int(bad_duration.sum())
            print(f"  Dropping {n_bad} rows with negative duration")
            data = data[~bad_duration]

    print(f"\n  Final dataset: {len(data)} port-{PORT_FILTER} flows")
    print(f"  Label distribution:")
    print(f"    Benign:    {(data[TARGET] == 0).sum()}")
    print(f"    Malicious: {(data[TARGET] == 1).sum()}")

    train, test = _split_data_by_source_file(data)

    print(f"\n  Training set: {train.shape}")
    print(f"  Testing set:  {test.shape}")
    print("\nLabel distribution (training):")
    print(train[TARGET].value_counts())
    print("\nAttack categories (training):")
    print(train[ATTACK_CAT].value_counts())

    return train, test


def build_preprocessor():
    """Build a numeric preprocessing pipeline (impute median + standard-scale)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def prepare_features(train, test):
    """Split labels/features and create a reusable preprocessing definition."""
    print("\n" + "=" * 80)
    print("FEATURE PREPARATION")
    print("=" * 80)

    y_train = train[TARGET].copy()
    y_test = test[TARGET].copy()
    attack_cat_test = test[ATTACK_CAT].copy()

    columns_to_drop = [TARGET, ATTACK_CAT]
    X_train = train.drop(columns=columns_to_drop, errors="ignore").copy()
    X_test = test.drop(columns=columns_to_drop, errors="ignore").copy()

    # Keep only numeric columns
    X_train = X_train.select_dtypes(include=[np.number])
    X_test = X_test[X_train.columns]

    # Drop zero-variance features (computed on training data)
    train_std = X_train.std()
    zero_var_cols = train_std[train_std == 0].index.tolist()
    if zero_var_cols:
        print(f"\nDropping {len(zero_var_cols)} zero-variance columns: {zero_var_cols}")
        X_train = X_train.drop(columns=zero_var_cols)
        X_test = X_test.drop(columns=zero_var_cols)

    preprocessor = build_preprocessor()

    feature_names = list(X_train.columns)
    print(f"\nNumeric features: {len(feature_names)}")
    print(f"Categorical features: 0 (all CICFlowMeter features are numeric)")

    feature_metadata = {
        "numeric_features": feature_names,
        "categorical_features": [],
        "raw_feature_names": feature_names,
    }

    return X_train, X_test, y_train, y_test, attack_cat_test, preprocessor, feature_metadata
