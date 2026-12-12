
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.model_selection import (
    train_test_split, GroupShuffleSplit
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, average_precision_score, roc_auc_score
)

MIN_ROWS = 30
MAX_MODEL_ROWS = 200000
TARGET_RECALL = 0.90


def _prepare_data(data, sensor_columns, label_column=None,
                  id_column=None, timestamp_column=None):

    if not isinstance(data, pd.DataFrame):
        raise ValueError("Upload a pandas DataFrame.")

    if data.empty or len(data) < MIN_ROWS:
        raise ValueError(f"At least {MIN_ROWS} rows are required.")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names are not allowed.")

    excluded = {
        c for c in [label_column, id_column, timestamp_column]
        if c is not None
    }

    if sensor_columns is None:
        sensor_columns = [
            c for c in data.select_dtypes(include=np.number).columns
            if c not in excluded
        ]

    sensor_columns = list(sensor_columns)

    if not sensor_columns:
        raise ValueError("Select at least one numeric sensor column.")

    if len(sensor_columns) != len(set(sensor_columns)):
        raise ValueError("Duplicate sensor selections are not allowed.")

    missing = [c for c in sensor_columns if c not in data.columns]
    if missing:
        raise ValueError(f"Selected columns not found: {missing}")

    if any(c in excluded for c in sensor_columns):
        raise ValueError("ID, timestamp and target columns cannot be sensors.")

    X = data[sensor_columns].copy()

    for col in sensor_columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)

    all_missing = X.columns[X.isna().all()].tolist()
    if all_missing:
        raise ValueError(
            f"These sensor columns contain no valid numbers: {all_missing}"
        )

    too_missing = [
        c for c in X.columns if X[c].isna().mean() > 0.40
    ]
    X = X.drop(columns=too_missing)

    constant = [
        c for c in X.columns
        if X[c].nunique(dropna=True) <= 1
    ]
    X = X.drop(columns=constant)

    if X.shape[1] == 0:
        raise ValueError("No usable sensor columns remain after cleaning.")

    metadata = data.copy()
    metadata["_source_row"] = np.arange(len(data))

    return X, metadata, constant, too_missing


def _positive_class(values):
    unique = list(pd.unique(values))

    if len(unique) != 2:
        raise ValueError(
            "Failure prediction requires exactly two target classes."
        )

    for value in unique:
        if str(value).strip().lower() in {
            "1", "true", "yes", "failure", "failed", "fault", "pos"
        }:
            return value

    if set(unique) == {0, 1}:
        return 1

    return pd.Series(values).value_counts().idxmin()


def _make_split(X, y, metadata, id_column, timestamp_column):
    indices = np.arange(len(X))

    if id_column is not None:
        groups = metadata[id_column].astype(str).to_numpy()

        if len(np.unique(groups)) < 5:
            raise ValueError(
                "At least 5 distinct machine IDs are required for "
                "machine-independent evaluation."
            )

        splitter = GroupShuffleSplit(
            n_splits=50, test_size=0.20, random_state=42
        )

        for train_idx, test_idx in splitter.split(X, y, groups):
            if (
                len(np.unique(y[train_idx])) == 2
                and len(np.unique(y[test_idx])) == 2
            ):
                return train_idx, test_idx, "Machine-group holdout"

        raise ValueError(
            "Could not create a machine-independent split containing "
            "both classes."
        )

    if timestamp_column is not None:
        timestamps = pd.to_datetime(
            metadata[timestamp_column], errors="coerce", utc=True
        )

        if timestamps.isna().any():
            raise ValueError(
                "The timestamp column contains invalid or missing timestamps."
            )

        order = np.argsort(timestamps.to_numpy())
        split_at = int(len(order) * 0.80)
        train_idx, test_idx = order[:split_at], order[split_at:]

        if (
            len(np.unique(y[train_idx])) != 2
            or len(np.unique(y[test_idx])) != 2
        ):
            raise ValueError(
                "Chronological split needs both classes in both periods."
            )

        return train_idx, test_idx, "Chronological holdout"

    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=42, stratify=y
    )
    return train_idx, test_idx, "Stratified random holdout"


def _make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=42
        ))
    ])


def _select_threshold(y_true, probabilities):
    """
    Select threshold on validation data only.
    Prefer maximum precision while maintaining at least 90% recall.
    """

    candidates = np.unique(
        np.quantile(probabilities, np.linspace(0, 1, 501))
    )
    candidates = np.unique(
        np.concatenate(([0.0], candidates, [1.0]))
    )

    valid = []

    for threshold in candidates:
        pred = (probabilities >= threshold).astype(int)

        recall = recall_score(
            y_true, pred, zero_division=0
        )
        precision = precision_score(
            y_true, pred, zero_division=0
        )
        f1 = f1_score(y_true, pred, zero_division=0)

        if recall >= TARGET_RECALL:
            valid.append((precision, f1, threshold, recall))

    if valid:
        best = max(valid, key=lambda x: (x[0], x[1]))
        strategy = "Maximum precision with recall >= 90%"
    else:
        best = max(
            (
                f1_score(
                    y_true,
                    (probabilities >= t).astype(int),
                    zero_division=0
                ),
                t,
                recall_score(
                    y_true,
                    (probabilities >= t).astype(int),
                    zero_division=0
                )
            )
            for t in candidates
        )
        strategy = "Maximum validation F1 (90% recall not achievable)"

        return float(best[1]), strategy, float(best[2])

    return float(best[2]), strategy, float(best[3])


def analyze_custom_industrial(
    data,
    sensor_columns=None,
    label_column=None,
    id_column=None,
    timestamp_column=None
):

    X, metadata, constant_columns, missing_columns = _prepare_data(
        data, sensor_columns, label_column, id_column, timestamp_column
    )

    if len(X) > MAX_MODEL_ROWS:
        raise ValueError(
            f"Maximum supported dataset size is {MAX_MODEL_ROWS:,} rows."
        )

    # Unlabelled data: anomaly detection only.
    if label_column is None:
        anomaly_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", IsolationForest(
                n_estimators=200,
                contamination="auto",
                random_state=42,
                n_jobs=-1
            ))
        ])

        labels = anomaly_pipeline.fit_predict(X)
        scores = anomaly_pipeline.decision_function(X)

        results = pd.DataFrame({
            "Source_Row": metadata["_source_row"],
            "Anomaly_Status": np.where(
                labels == -1, "Anomaly", "Normal"
            ),
            "Anomaly_Score": np.round(-scores, 6)
        })

        if id_column:
            results["Machine_ID"] = metadata[id_column].values
        if timestamp_column:
            results["Timestamp"] = (
                metadata[timestamp_column].astype(str).values
            )

        anomaly_count = int((labels == -1).sum())

        return {
            "data_source": "Custom Industrial Dataset",
            "mode": "Unlabelled anomaly detection",
            "prediction_type": "Anomaly detection only",
            "total_records": int(len(X)),
            "sensor_columns_used": list(X.columns),
            "constant_columns_removed": constant_columns,
            "high_missing_columns_removed": missing_columns,
            "anomalies_detected": anomaly_count,
            "normal_records": int(len(X) - anomaly_count),
            "important_note": (
                "Anomaly scores are not failure probabilities. "
                "Without failure labels, accuracy cannot be measured."
            ),
            "prediction_preview": results.head(1000).to_dict(orient="records"),
            "prediction_results": results.to_dict(orient="records")
        }

    if label_column not in metadata.columns:
        raise ValueError(f"Target column '{label_column}' was not found.")

    valid = metadata[label_column].notna().to_numpy()
    X = X.loc[valid].reset_index(drop=True)
    metadata = metadata.loc[valid].reset_index(drop=True)

    if len(X) < MIN_ROWS:
        raise ValueError("Not enough records after removing missing targets.")

    positive = _positive_class(metadata[label_column].to_numpy())
    y = (metadata[label_column].to_numpy() == positive).astype(int)

    counts = np.bincount(y, minlength=2)

    if counts.min() < 10:
        raise ValueError(
            "At least 10 records from each class are required."
        )

    train_idx, test_idx, split_method = _make_split(
        X, y, metadata, id_column, timestamp_column
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    # Create a validation split only from the training records.
    if id_column is not None:
        train_groups = metadata.iloc[train_idx][
            id_column
        ].astype(str).to_numpy()

        splitter = GroupShuffleSplit(
            n_splits=30, test_size=0.20, random_state=123
        )

        validation_split = None

        for fit_local, val_local in splitter.split(
            X_train, y_train, train_groups
        ):
            if (
                len(np.unique(y_train[fit_local])) == 2
                and len(np.unique(y_train[val_local])) == 2
            ):
                validation_split = (fit_local, val_local)
                break

        if validation_split is None:
            raise ValueError(
                "Cannot create machine-independent training validation. "
                "More labelled machines are required."
            )

        fit_local, val_local = validation_split

    elif timestamp_column is not None:
        train_times = pd.to_datetime(
            metadata.iloc[train_idx][timestamp_column],
            errors="coerce", utc=True
        )
        order = np.argsort(train_times.to_numpy())
        cut = int(len(order) * 0.80)
        fit_local, val_local = order[:cut], order[cut:]

        if (
            len(np.unique(y_train[fit_local])) != 2
            or len(np.unique(y_train[val_local])) != 2
        ):
            raise ValueError(
                "Training validation period needs both target classes."
            )

    else:
        fit_local, val_local = train_test_split(
            np.arange(len(X_train)),
            test_size=0.20,
            random_state=123,
            stratify=y_train
        )

    # Train on training-fit records; select threshold on validation records.
    model = _make_model()
    model.fit(X_train.iloc[fit_local], y_train[fit_local])

    validation_probabilities = model.predict_proba(
        X_train.iloc[val_local]
    )[:, 1]

    threshold, threshold_strategy, validation_recall = (
        _select_threshold(
            y_train[val_local], validation_probabilities
        )
    )

    # Refit on all training records after threshold selection.
    final_model = _make_model()
    final_model.fit(X_train, y_train)

    # The test set is used only once for final evaluation.
    probabilities = final_model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(
            y_test, predictions, zero_division=0
        )), 4),
        "recall": round(float(recall_score(
            y_test, predictions, zero_division=0
        )), 4),
        "f1_score": round(float(f1_score(
            y_test, predictions, zero_division=0
        )), 4),
        "confusion_matrix": cm.tolist(),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "pr_auc": round(float(average_precision_score(
            y_test, probabilities
        )), 4),
        "roc_auc": round(float(roc_auc_score(
            y_test, probabilities
        )), 4)
    }

    result = pd.DataFrame({
        "Source_Row": metadata.iloc[test_idx]["_source_row"].to_numpy(),
        "Actual_Failure": y_test,
        "Predicted_Failure": predictions,
        "Failure_Probability": np.round(probabilities, 6)
    })

    if id_column:
        result["Machine_ID"] = (
            metadata.iloc[test_idx][id_column].values
        )
    if timestamp_column:
        result["Timestamp"] = (
            metadata.iloc[test_idx][timestamp_column].astype(str).values
        )

    return {
        "data_source": "Custom Industrial Dataset",
        "mode": "Supervised failure prediction",
        "prediction_type": "Binary failure prediction",
        "total_records": int(len(X)),
        "training_records": int(len(train_idx)),
        "testing_records": int(len(test_idx)),
        "split_method": split_method,
        "positive_class": str(positive),
        "sensor_columns_used": list(X.columns),
        "constant_columns_removed": constant_columns,
            "high_missing_columns_removed": missing_columns,
        "threshold": round(threshold, 6),
        "threshold_strategy": threshold_strategy,
        "validation_recall": round(validation_recall, 4),
        "metrics": metrics,
        "prediction_preview": result.head(1000).to_dict(orient="records"),
        "prediction_results": result.to_dict(orient="records"),
        "important_note": (
            "Threshold was selected using training validation data. "
            "Final metrics use untouched held-out test data. "
            "Performance on a different factory or machine is not guaranteed."
        )
    }
