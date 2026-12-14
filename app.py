from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st

from model_core import (
    FEATURE_HELP,
    ModelBundle,
    load_bundle,
    predict_bundle,
    save_bundle,
    shap_explanation,
    train_all,)

BASE = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)
DEFAULT_MODEL = ARTIFACT_DIR / "model_bundle.joblib"
DEMO_DATA = BASE / "data" / "demo_multidisease.csv"

st.set_page_config(page_title="AI Clinical Decision Support", page_icon="🩺", layout="wide")

st.markdown(
    """
    <style>
    .main .block-container {max-width: 1250px; padding-top: 1.6rem;}
    .hero {padding: 1.4rem 1.6rem; border: 1px solid rgba(128,128,128,.25); border-radius: 18px; margin-bottom: 1rem;}
    .small {font-size: .9rem; opacity: .8;}
    .warning {padding: .9rem 1rem; border-radius: 12px; background: rgba(255,193,7,.12); border: 1px solid rgba(255,193,7,.3);}
    </style>
    """,
    unsafe_allow_html=True,
)


def load_demo() -> pd.DataFrame:
    return pd.read_csv(DEMO_DATA)


def infer_widget(col: str, series: pd.Series, bundle: ModelBundle | None = None):
    help_text = FEATURE_HELP.get(col.lower(), "Enter a value consistent with the training dataset.")
    if col in (bundle.numeric_columns if bundle else []) or pd.api.types.is_numeric_dtype(series):
        s = pd.to_numeric(series, errors="coerce")
        valid = s.dropna()
        default = float(valid.median()) if not valid.empty else 0.0
        step = 1.0
        if valid.empty or (float(valid.max()) - float(valid.min()) < 1):
            step = 0.01
        # Do not hard-limit clinical input to the training range; warn that extrapolation is possible.
        return st.number_input(col.replace("_", " ").title(), value=default, step=step, help=help_text)

    values = sorted(series.dropna().astype(str).unique().tolist())
    if not values:
        return st.text_input(col.replace("_", " ").title(), help=help_text)
    return st.selectbox(col.replace("_", " ").title(), values, help=help_text)


def metric_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for name, m in metrics.items():
        if "error" in m:
            rows.append({"Model": name, "Accuracy": np.nan, "Precision": np.nan, "Recall": np.nan, "F1": np.nan})
        else:
            rows.append({
                "Model": name,
                "Accuracy": round(m["accuracy"], 4),
                "Precision": round(m["precision"], 4),
                "Recall": round(m["recall"], 4),
                "F1": round(m["f1"], 4),
            })
    return pd.DataFrame(rows).set_index("Model")


st.markdown(
    """
    <div class='hero'>
      <h1>🩺 Hybrid AI Clinical Decision Support</h1>
      <div class='small'>Multi-disease prediction • Classical ML • Quantum kernel model • Explainable AI (SHAP)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning("Research prototype only. It is not a medical diagnosis tool and must not be used to make real patient-care decisions.")

if "df" not in st.session_state:
    st.session_state.df = load_demo()
if "bundle" not in st.session_state:
    if DEFAULT_MODEL.exists():
        try:
            st.session_state.bundle = load_bundle(DEFAULT_MODEL)
        except Exception:
            st.session_state.bundle = None
    else:
        st.session_state.bundle = None

with st.sidebar:
    st.header("Project Controls")
    uploaded = st.file_uploader("Upload your labelled CSV", type=["csv"], help="Your CSV should contain one target/disease column and patient features.")
    if uploaded is not None:
        try:
            st.session_state.df = pd.read_csv(uploaded)
            st.success(f"Loaded {uploaded.name}")
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")

    df = st.session_state.df
    target_guess = "disease" if "disease" in df.columns else df.columns[-1]
    target = st.selectbox("Target / disease column", df.columns.tolist(), index=df.columns.tolist().index(target_guess))
    quantum = st.checkbox("Enable quantum model", value=True, help="Uses a small 4-qubit simulator with a quantum kernel SVM. It is intended for research comparison and may be slower on larger datasets.")

    train_clicked = st.button("Train / Retrain Models", type="primary", use_container_width=True)
    if train_clicked:
        with st.spinner("Training classical models and the optional quantum model..."):
            try:
                bundle = train_all(df, target=target, enable_quantum=quantum)
                st.session_state.bundle = bundle
                save_bundle(bundle, DEFAULT_MODEL)
                st.success("Models trained and saved.")
            except Exception as exc:
                st.error(str(exc))

    st.caption("Demo data is synthetic and is included only to show the application flow.")
    if st.button("Reset to demo dataset", use_container_width=True):
        st.session_state.df = load_demo()
        st.session_state.bundle = None
        st.rerun()

bundle: ModelBundle | None = st.session_state.get("bundle")
df = st.session_state.df

if bundle is None:
    st.info("Start with the demo dataset or upload your own labelled CSV, then click **Train / Retrain Models**.")
    st.subheader("How the application works")
    st.mermaid_chart("""
    flowchart LR
      A[Patient Data] --> B[Preprocessing]
      B --> C[Logistic Regression]
      B --> D[Random Forest]
      B --> E[XGBoost]
      B --> F[Quantum Kernel SVM]
      C --> G[Voting Classifier]
      D --> G
      E --> G
      G --> H[Disease + Confidence]
      E --> I[SHAP Explanation]
      H --> J[Doctor Decision Support]
      I --> J
      F --> J
    """)
    st.stop()


tab1, tab2, tab3, tab4 = st.tabs(["🔎 Predict", "📊 Performance", "🧠 Explainability", "ℹ️ Project"])

with tab1:
    st.subheader("Patient assessment")
    st.caption(f"Model trained on {bundle.training_rows} training rows and tested on {bundle.test_rows} rows. Target: **{bundle.target}**")

    row_values = {}
    with st.form("patient_form"):
        cols = st.columns(2)
        for i, col in enumerate(bundle.feature_columns):
            with cols[i % 2]:
                row_values[col] = infer_widget(col, df[col], bundle)
        submitted = st.form_submit_button("Predict disease risk", type="primary", use_container_width=True)

    if submitted:
        row_df = pd.DataFrame([row_values])
        try:
            result = predict_bundle(bundle, row_df)
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted disease", result["prediction"])
            c2.metric("Model confidence", f"{result['confidence']*100:.1f}%")
            c3.metric("Confidence band", result["band"])

            st.subheader("Disease probabilities")
            prob_df = pd.DataFrame({"Disease": list(result["probabilities"].keys()), "Probability": list(result["probabilities"].values())})
            prob_df["Probability"] = prob_df["Probability"].map(lambda x: round(x * 100, 2))
            st.dataframe(prob_df.sort_values("Probability", ascending=False), use_container_width=True, hide_index=True)

            if result["quantum"]:
                st.subheader("Quantum-model comparison")
                if "error" in result["quantum"]:
                    st.caption(f"Quantum prediction unavailable: {result['quantum']['error']}")
                else:
                    q1, q2 = st.columns(2)
                    q1.metric("Quantum prediction", result["quantum"]["prediction"])
                    q2.metric("Quantum confidence", f"{result['quantum']['confidence']*100:.1f}%")
                    if result["quantum"]["prediction"] != result["prediction"]:
                        st.warning("The classical and quantum models disagree. This is useful for research comparison; it does not mean either model is clinically correct.")

            st.session_state.last_row = row_df
            st.session_state.last_result = result
            st.success("Prediction generated.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

with tab2:
    st.subheader("Model performance on the held-out test set")
    mdf = metric_table(bundle.metrics)
    st.dataframe(mdf.style.format("{:.3f}"), use_container_width=True)
    st.caption("Metrics come from the dataset supplied for training. They are not clinical guarantees.")

    plot_df = mdf.reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score").dropna()
    st.bar_chart(plot_df.pivot(index="Model", columns="Metric", values="Score"))

    st.subheader("Confusion matrix")
    selected_model = st.selectbox("Select model", list(bundle.metrics.keys()))
    matrix = bundle.metrics[selected_model].get("confusion_matrix")
    if matrix:
        labels = bundle.label_encoder.classes_.tolist()
        cm_df = pd.DataFrame(matrix, index=labels, columns=labels)
        st.dataframe(cm_df, use_container_width=True)

with tab3:
    st.subheader("Why did the model make this prediction?")
    last_row = st.session_state.get("last_row")
    if last_row is None:
        st.info("Make a prediction first, then open this tab to view SHAP feature contributions.")
    else:
        try:
            exp_df = shap_explanation(bundle, last_row)
            exp_df["direction"] = np.where(exp_df["shap_value"] >= 0, "Supports prediction", "Pushes against prediction")
            st.dataframe(exp_df[["feature", "shap_value", "direction"]], use_container_width=True, hide_index=True)
            st.caption("SHAP explains the XGBoost component for the predicted class; the final prediction comes from the voting ensemble.")
        except Exception as exc:
            st.error(f"Could not calculate SHAP explanation: {exc}")

with tab4:
    st.subheader("Major-project architecture")
    st.markdown("""
    **Input → Preprocessing → Parallel ML models → Ensemble → Explainability → Decision support**

    **Classical models:** Logistic Regression, Random Forest, XGBoost  \
    **Hybrid ensemble:** Soft Voting Classifier  \
    **Quantum component:** 4-qubit quantum-kernel SVM running on a simulator  \
    **Explainability:** SHAP for the XGBoost component  \
    **UI:** Streamlit
    """)
    st.subheader("Expected CSV structure")
    st.code("age,gender,blood_pressure,oxygen_level,fever,cough,chest_pain,shortness_of_breath,disease\n58,Male,150,95,No,No,Yes,Yes,Heart Disease\n32,Female,118,98,Yes,Yes,No,No,Flu")
    st.info("For your final report, replace the synthetic demo CSV with a real, properly licensed and clinically appropriate dataset. Do not claim medical validity from the demo data.")

    meta = {
        "target": bundle.target,
        "features": bundle.feature_columns,
        "classes": bundle.label_encoder.classes_.tolist(),
        "quantum_enabled": bundle.quantum_enabled,
        "quantum_training_rows": bundle.quantum_rows,
    }
    st.download_button("Download model configuration", json.dumps(meta, indent=2), file_name="model_config.json", mime="application/json")
