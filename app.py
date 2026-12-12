import sys
import json
from pathlib import Path

import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.unified_pipeline import generate_machine_health_report
from src.engine_health import SENSOR_COLUMNS as NASA_SENSOR_COLUMNS
from src.predict_failure import SENSOR_COLUMNS as AI4I_SENSOR_COLUMNS


def map_csv_columns(data, required_columns, key_prefix):
    """Let users map their CSV headers to the model's expected input names."""
    if data.empty:
        st.error("Uploaded CSV is empty.")
        return None

    if len(data.columns) < len(required_columns):
        st.error(
            f"This CSV has {len(data.columns)} columns, but "
            f"{len(required_columns)} input columns are required."
        )
        return None

    mapping = {}

    with st.expander("Map uploaded CSV columns to model inputs", expanded=True):
        st.caption(
            "Select the uploaded column that represents each required model input. "
            "Match the measurement meaning and units, not just the column name."
        )

        columns = list(data.columns)

        for target in required_columns:
            default_index = columns.index(target) if target in columns else 0

            mapping[target] = st.selectbox(
                f"CSV column for: {target}",
                options=columns,
                index=default_index,
                key=f"{key_prefix}_{target}"
            )

    if len(set(mapping.values())) != len(mapping):
        st.error("Each model input must be mapped to a different CSV column.")
        return None

    return mapping


st.set_page_config(
    page_title="Predictive Maintenance Intelligence",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Predictive Maintenance & Root-Cause Intelligence")
st.markdown(
    "An AI-powered platform for remaining useful life estimation, "
    "engine health monitoring, machine failure prediction and sensor analysis."
)

st.info(
    "This application supports three separate workflows: NASA C-MAPSS, "
    "AI4I 2020 and Custom Industrial Dataset analysis. NASA and AI4I "
    "use their own trained benchmark models. The custom workflow accepts "
    "industrial CSV files with numeric sensor columns. Predictions depend "
    "on compatible measurements, data quality and the selected analysis mode."
)

if "cmapss_analysis" not in st.session_state:
    st.session_state.cmapss_analysis = None

if "ai4i_analysis" not in st.session_state:
    st.session_state.ai4i_analysis = None

if "custom_analysis" not in st.session_state:
    st.session_state.custom_analysis = None

tab_nasa, tab_ai4i, tab_custom, tab_report = st.tabs([
    "🚀 NASA C-MAPSS",
    "⚙️ AI4I 2020",
    "🏭 Custom Industrial Data",
    "📊 Unified Report"
])

# --------------------------------------------------
# NASA C-MAPSS
# --------------------------------------------------

with tab_nasa:
    st.header("NASA C-MAPSS Engine Health Analysis")

    st.write(
        "Upload a CSV containing exactly 30 consecutive sensor readings "
        "for one engine. The CSV column names can differ if you map them "
        "to the required model inputs below."
    )

    st.caption("Required model sensor inputs:")
    st.code(", ".join(NASA_SENSOR_COLUMNS))

    st.warning(
        "Use 30 consecutive readings from the same engine, in chronological "
        "order. Sensor values must use units and definitions compatible with "
        "the NASA model's training data."
    )

    nasa_file = st.file_uploader(
        "Upload NASA-compatible engine sensor CSV",
        type=["csv"],
        key="nasa_upload"
    )

    if nasa_file is not None:
        try:
            nasa_data = pd.read_csv(nasa_file)

            st.write("Uploaded data preview")
            st.dataframe(nasa_data.head(), use_container_width=True)

            if len(nasa_data) != 30:
                st.error(
                    f"Exactly 30 readings are required. "
                    f"Your file contains {len(nasa_data)} rows."
                )
            else:
                mapping = map_csv_columns(
                    nasa_data,
                    NASA_SENSOR_COLUMNS,
                    "nasa"
                )

                if mapping is not None:
                    sensor_data = nasa_data[
                        [mapping[col] for col in NASA_SENSOR_COLUMNS]
                    ].copy()
                    sensor_data.columns = NASA_SENSOR_COLUMNS

                    for col in NASA_SENSOR_COLUMNS:
                        sensor_data[col] = pd.to_numeric(
                            sensor_data[col], errors="coerce"
                        )

                    if sensor_data.isnull().any().any():
                        st.error(
                            "The selected sensor columns contain missing or "
                            "non-numeric values. Correct the CSV and upload it again."
                        )
                    else:
                        st.success("CSV mapping and data validation passed.")

                        if st.button(
                            "Analyze Engine Health",
                            key="analyze_nasa",
                            type="primary"
                        ):
                            try:
                                report = generate_machine_health_report(
                                    cmapss_data=sensor_data
                                )

                                analysis = report["analyses"]["engine_health"]
                                st.session_state.cmapss_analysis = analysis
                                st.success("NASA analysis completed!")

                            except Exception as e:
                                st.error(f"NASA analysis failed: {e}")

        except Exception as e:
            st.error(f"Could not read CSV: {e}")

    nasa_result = st.session_state.cmapss_analysis

    if nasa_result is not None:
        results = nasa_result["results"]

        st.divider()
        st.subheader("Engine Health Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Remaining Useful Life",
            f"{results['Predicted_RUL']:.2f} cycles"
        )

        col2.metric(
            "Anomaly Status",
            results["Anomaly_Status"]
        )

        col3.metric(
            "Engine Health",
            results["Health_Status"]
        )

        st.write("Anomaly Score:", results["Anomaly_Score"])

        st.subheader("Top Influential Sensors")

        top_sensors = pd.DataFrame(
            results["Top_Influential_Sensors"]
        )

        st.dataframe(top_sensors, use_container_width=True)

        if not top_sensors.empty:
            st.bar_chart(
                top_sensors.set_index("Sensor")[["Importance"]]
            )

        st.caption(
            "Sensor importance represents model influence, "
            "not proven physical causation."
        )


# --------------------------------------------------
# AI4I 2020
# --------------------------------------------------

with tab_ai4i:
    st.header("AI4I 2020 Machine Failure Prediction")

    st.write(
        "Upload machine operating data to predict failure probability "
        "and possible failure types. CSV headers can differ if you map "
        "each column to the required model input."
    )

    required_ai4i_columns = ["Type"] + AI4I_SENSOR_COLUMNS

    st.caption("Required model inputs:")
    st.code(", ".join(required_ai4i_columns))

    st.warning(
        "This model was trained on AI4I 2020 feature definitions. "
        "Use compatible measurements and units. Mapping a different column "
        "name does not make an unrelated sensor measurement compatible."
    )

    ai4i_file = st.file_uploader(
        "Upload AI4I-compatible machine CSV",
        type=["csv"],
        key="ai4i_upload"
    )

    if ai4i_file is not None:
        try:
            ai4i_data = pd.read_csv(ai4i_file)

            st.write("Uploaded data preview")
            st.dataframe(ai4i_data.head(), use_container_width=True)

            if ai4i_data.empty:
                st.error("Uploaded CSV is empty.")
            else:
                mapping = map_csv_columns(
                    ai4i_data,
                    required_ai4i_columns,
                    "ai4i"
                )

                if mapping is not None:
                    machine_data = ai4i_data[
                        [mapping[col] for col in required_ai4i_columns]
                    ].copy()
                    machine_data.columns = required_ai4i_columns

                    for col in AI4I_SENSOR_COLUMNS:
                        machine_data[col] = pd.to_numeric(
                            machine_data[col], errors="coerce"
                        )

                    machine_data["Type"] = (
                        machine_data["Type"]
                        .astype(str)
                        .str.strip()
                        .str.upper()
                    )

                    invalid_type = ~machine_data["Type"].isin(["H", "L", "M"])
                    if invalid_type.any():
                        st.error(
                            "Machine Type must contain only H, L or M. "
                            "Check the selected Type column."
                        )
                    elif machine_data[AI4I_SENSOR_COLUMNS].isnull().any().any():
                        st.error(
                            "The selected sensor columns contain missing or "
                            "non-numeric values. Correct the CSV and upload it again."
                        )
                    else:
                        st.success(
                            f"CSV mapping and validation passed: "
                            f"{len(machine_data)} machine records."
                        )

                        if st.button(
                            "Predict Machine Failures",
                            key="analyze_ai4i",
                            type="primary"
                        ):
                            try:
                                report = generate_machine_health_report(
                                    ai4i_data=machine_data
                                )

                                analysis = report["analyses"]["failure_prediction"]
                                st.session_state.ai4i_analysis = analysis
                                st.success("AI4I analysis completed!")

                            except Exception as e:
                                st.error(f"AI4I prediction failed: {e}")

        except Exception as e:
            st.error(f"Could not read CSV: {e}")

    ai4i_result = st.session_state.ai4i_analysis

    if ai4i_result is not None:
        predictions = pd.DataFrame(
            ai4i_result["failure_results"]
        )

        st.divider()
        st.subheader("Machine Failure Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", ai4i_result["total_records"])
        col2.metric("Predicted Failures", ai4i_result["predicted_failures"])
        col3.metric("Predicted Normal", ai4i_result["predicted_normal"])

        st.subheader("Failure Predictions")
        st.dataframe(predictions, use_container_width=True)

        st.subheader("Failure Probability Distribution")
        st.bar_chart(predictions["Failure_Probability"])

        csv_output = predictions.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download AI4I Prediction CSV",
            data=csv_output,
            file_name="ai4i_failure_predictions.csv",
            mime="text/csv"
        )



# --------------------------------------------------
# CUSTOM INDUSTRIAL DATASET
# --------------------------------------------------

with tab_custom:
    st.header("Custom Industrial Dataset Analysis")

    st.write(
        "Upload your own industrial machine sensor CSV. "
        "Choose the sensor columns and optionally provide a failure "
        "label, machine ID or timestamp."
    )

    st.info(
        "With a labelled dataset, the application trains and evaluates "
        "a failure prediction model using a held-out test split. "
        "Without labels, it performs anomaly detection only."
    )

    st.warning(
        "Anomaly scores are not failure probabilities. "
        "Without actual failure labels, predictive accuracy cannot be measured. "
        "Sensor values must be meaningful numeric measurements."
    )

    custom_file = st.file_uploader(
        "Upload industrial machine CSV",
        type=["csv"],
        key="custom_industrial_upload"
    )

    if custom_file is not None:
        try:
            custom_data = pd.read_csv(custom_file)

            st.subheader("Uploaded Dataset")
            st.write(
                f"Rows: {len(custom_data):,} | "
                f"Columns: {len(custom_data.columns)}"
            )
            st.dataframe(
                custom_data.head(),
                use_container_width=True
            )

            if custom_data.empty:
                st.error("Uploaded CSV is empty.")

            elif custom_data.columns.duplicated().any():
                st.error("Duplicate column names are not allowed.")

            else:
                columns = list(custom_data.columns)

                st.subheader("Configure Dataset Columns")

                label_column = st.selectbox(
                    "Failure label / target column (optional)",
                    options=[None] + columns,
                    format_func=lambda x: (
                        "No target - anomaly detection"
                        if x is None else str(x)
                    ),
                    key="custom_label_column"
                )

                id_column = st.selectbox(
                    "Machine ID column (optional)",
                    options=[None] + columns,
                    format_func=lambda x: (
                        "Not available" if x is None else str(x)
                    ),
                    key="custom_id_column"
                )

                timestamp_column = st.selectbox(
                    "Timestamp column (optional)",
                    options=[None] + columns,
                    format_func=lambda x: (
                        "Not available" if x is None else str(x)
                    ),
                    key="custom_timestamp_column"
                )

                excluded = {
                    c for c in [
                        label_column,
                        id_column,
                        timestamp_column
                    ]
                    if c is not None
                }

                numeric_candidates = [
                    c for c in custom_data.select_dtypes(
                        include="number"
                    ).columns
                    if c not in excluded
                ]

                sensor_columns = st.multiselect(
                    "Select numeric sensor columns",
                    options=numeric_candidates,
                    default=numeric_candidates,
                    key="custom_sensor_columns"
                )

                if len(custom_data) > 200000:
                    st.warning(
                        "This custom pipeline supports up to 200,000 "
                        "model rows. Aggregate large time-series datasets "
                        "before analysis."
                    )

                st.caption(
                    "ID, timestamp and target columns are excluded "
                    "from sensor inputs."
                )

                if st.button(
                    "Analyze Custom Industrial Dataset",
                    key="analyze_custom",
                    type="primary"
                ):
                    if not sensor_columns:
                        st.error(
                            "Select at least one numeric sensor column."
                        )

                    elif len(custom_data) > 200000:
                        st.error(
                            "Dataset exceeds the current 200,000-row limit."
                        )

                    else:
                        try:
                            report = generate_machine_health_report(
                                custom_data=custom_data,
                                custom_sensor_columns=sensor_columns,
                                custom_label_column=label_column,
                                custom_id_column=id_column,
                                custom_timestamp_column=timestamp_column
                            )

                            st.session_state.custom_analysis = (
                                report["analyses"]["custom_industrial"]
                            )

                            st.success(
                                "Custom industrial analysis completed!"
                            )

                        except Exception as e:
                            st.error(
                                f"Custom dataset analysis failed: {e}"
                            )

        except Exception as e:
            st.error(f"Could not read CSV: {e}")

    # Display the saved custom analysis
    custom_result = st.session_state.custom_analysis

    if custom_result is not None:
        st.divider()
        st.subheader("Custom Industrial Analysis Results")

        st.write("Analysis mode:", custom_result["mode"])
        st.metric(
            "Total Records",
            custom_result["total_records"]
        )

        st.write(
            "Sensors used:",
            ", ".join(custom_result["sensor_columns_used"])
        )

        if custom_result["constant_columns_removed"]:
            st.write(
                "Constant columns removed:",
                ", ".join(custom_result["constant_columns_removed"])
            )

        if custom_result["mode"] == "Unlabelled anomaly detection":

            col1, col2 = st.columns(2)

            col1.metric(
                "Anomalies Detected",
                custom_result["anomalies_detected"]
            )

            col2.metric(
                "Normal Records",
                custom_result["normal_records"]
            )

            st.info(custom_result["important_note"])

        else:
            st.subheader("Held-out Test Performance")

            metrics = custom_result["metrics"]

            col1, col2, col3 = st.columns(3)

            col1.metric("Accuracy", metrics["accuracy"])
            col2.metric("Precision", metrics["precision"])
            col3.metric("Recall", metrics["recall"])

            col4, col5 = st.columns(2)

            col4.metric("F1 Score", metrics["f1_score"])
            col5.metric("PR-AUC", metrics["pr_auc"])

            st.write(
                "ROC-AUC:",
                metrics["roc_auc"]
            )

            st.write(
                "Evaluation method:",
                custom_result["split_method"]
            )

            st.write(
                "Training records:",
                custom_result["training_records"]
            )

            st.write(
                "Testing records:",
                custom_result["testing_records"]
            )

            st.subheader("Confusion Matrix")

            confusion = pd.DataFrame(
                metrics["confusion_matrix"],
                index=["Actual Normal", "Actual Failure"],
                columns=["Predicted Normal", "Predicted Failure"]
            )

            st.dataframe(confusion, use_container_width=True)

            st.info(custom_result["important_note"])

        st.subheader("Prediction Results")

        custom_predictions = pd.DataFrame(
            custom_result.get(
                "prediction_results",
                custom_result["prediction_preview"]
            )
        )

        st.dataframe(
            custom_predictions.head(1000),
            use_container_width=True
        )

        if len(custom_predictions) > 1000:
            st.caption(
                f"Showing first 1,000 of {len(custom_predictions):,} "
                "predictions. Download includes all records."
            )

        custom_csv = custom_predictions.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Custom Prediction CSV",
            data=custom_csv,
            file_name="custom_industrial_predictions.csv",
            mime="text/csv",
            key="download_custom_predictions"
        )


# --------------------------------------------------
# UNIFIED REPORT
# --------------------------------------------------

with tab_report:
    st.header("Unified Machine Health Report")

    st.write(
        "View and download the results from the analyses "
        "you have completed in this session."
    )

    analyses = {}

    if st.session_state.cmapss_analysis is not None:
        analyses["engine_health"] = st.session_state.cmapss_analysis

    if st.session_state.ai4i_analysis is not None:
        analyses["failure_prediction"] = st.session_state.ai4i_analysis

    if st.session_state.custom_analysis is not None:
        custom_summary = {
            key: value
            for key, value in st.session_state.custom_analysis.items()
            if key != "prediction_results"
        }
        analyses["custom_industrial"] = custom_summary

    if not analyses:
        st.info(
            "Run at least one dataset analysis to generate a report."
        )
    else:
        unified_report = {
            "project": (
                "Predictive Maintenance and Root-Cause Intelligence"
            ),
            "analyses": analyses
        }

        st.json(unified_report)

        report_json = json.dumps(
            unified_report,
            indent=4,
            default=str
        )

        st.download_button(
            "Download Unified JSON Report",
            data=report_json,
            file_name="machine_health_report.json",
            mime="application/json"
        )

st.divider()

st.caption(
    "Predictive Maintenance & Root-Cause Intelligence | "
    "NASA C-MAPSS + AI4I 2020 + Custom Industrial Dataset"
)
