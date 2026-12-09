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
    "This application supports two separate benchmark pipelines: "
    "NASA C-MAPSS and AI4I 2020. Their predictions are not measurements "
    "from the same physical machine. Uploaded CSV files may use different "
    "column names, but their measurements and units must match the selected model."
)

if "cmapss_analysis" not in st.session_state:
    st.session_state.cmapss_analysis = None

if "ai4i_analysis" not in st.session_state:
    st.session_state.ai4i_analysis = None

tab_nasa, tab_ai4i, tab_report = st.tabs([
    "🚀 NASA C-MAPSS",
    "⚙️ AI4I 2020",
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
    "NASA C-MAPSS + AI4I 2020"
)
