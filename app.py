"""Logistic Regression prediction studio (Streamlit)."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============ EDIT THIS SECTION ============
APP_TITLE = "Logistic Regression Studio"
APP_TAGLINE = "Enter the values, get a prediction, and see how confident the model is."
MODEL_FILE = ""             # e.g. "model.pkl"; leave empty to auto-detect
SCALER_FILE = "scaler.pkl"  # used only if this file exists

# Paste your own links. Empty ones stay hidden.
LINKS = {
    "GitHub Repository": "",
    "LinkedIn": "",
    "Portfolio": "",
    "Dataset": "",
}

# Friendly names for the predicted classes, e.g. {0: "Not Purchased", 1: "Purchased"}
CLASS_NAMES = {}

# Optional: customise inputs. Keys must match your column names. Examples:
#   "Age": {"min": 18.0, "max": 90.0, "default": 30.0},
#   "Gender": {"options": {"Female": 0, "Male": 1}},
FEATURE_CONFIG = {}
# ===========================================

BASE = Path(__file__).parent

st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")

st.markdown("""
<style>
.hero {padding: 2rem 2.2rem; border-radius: 20px; margin-bottom: 1.4rem;
       background: linear-gradient(120deg, #0f766e, #4338ca); color: white;}
.hero h1 {color: white; margin: 0; padding: 0; font-size: 2.2rem;}
.hero p {margin: .5rem 0 0; opacity: .9;}
.result {padding: 1.5rem; border-radius: 18px; text-align: center; margin: 1rem 0;
         border: 1px solid rgba(20,184,166,.5); background: rgba(20,184,166,.12);}
.result h2 {margin: 0; padding: 0;}
.stButton > button, .stDownloadButton > button {border-radius: 12px;}
</style>
""", unsafe_allow_html=True)


def find_model():
    if MODEL_FILE:
        return BASE / MODEL_FILE
    files = [p for ext in ("*.pkl", "*.joblib", "*.sav") for p in BASE.glob(ext)]
    files = [p for p in files if "scaler" not in p.stem.lower() and "encoder" not in p.stem.lower()]
    return sorted(files)[0] if files else None


@st.cache_resource
def load(path):
    return joblib.load(path)


model_path = find_model()
if model_path is None or not model_path.exists():
    st.error("No model file found. Put your .pkl or .joblib file in the same folder as app.py.")
    st.stop()

model = load(str(model_path))
scaler_path = BASE / SCALER_FILE
# A Pipeline already contains its own scaling.
scaler = load(str(scaler_path)) if scaler_path.exists() and not hasattr(model, "steps") else None

names = getattr(model, "feature_names_in_", None)
if names is None and scaler is not None:
    names = getattr(scaler, "feature_names_in_", None)
if names is None:
    names = [f"Feature {i + 1}" for i in range(model.n_features_in_)]
features = [str(n) for n in names]
classes = list(model.classes_)


def label(c):
    return str(CLASS_NAMES.get(c, f"Class {c}"))


def prepare(df):
    X = df[features].astype(float)
    if scaler is not None:
        values = scaler.transform(X if hasattr(scaler, "feature_names_in_") else X.to_numpy())
        X = pd.DataFrame(values, columns=features, index=df.index)
    return X if hasattr(model, "feature_names_in_") else X.to_numpy()


with st.sidebar:
    st.header("Links")
    shown = {k: v for k, v in LINKS.items() if v}
    for text, url in shown.items():
        st.link_button(text, url, width="stretch")
    if not shown:
        st.caption("Add your links in the LINKS section of app.py.")
    st.divider()
    st.header("Model")
    st.write(f"**Type:** {type(model).__name__}")
    st.write(f"**File:** {model_path.name}")
    st.write(f"**Features:** {len(features)}")
    st.write(f"**Classes:** {', '.join(label(c) for c in classes)}")

st.markdown(f'<div class="hero"><h1>{APP_TITLE}</h1><p>{APP_TAGLINE}</p></div>',
            unsafe_allow_html=True)

st.session_state.setdefault("history", [])
tab_one, tab_batch, tab_insight, tab_history = st.tabs(
    ["Predict", "Batch CSV", "Insights", "History"])

with tab_one:
    values = {}
    columns = st.columns(3)
    for i, name in enumerate(features):
        cfg = FEATURE_CONFIG.get(name, {})
        shared = st.query_params.get(name)  # pre-fill from a shared link
        with columns[i % 3]:
            if "options" in cfg:
                options = list(cfg["options"])
                index = options.index(shared) if shared in options else 0
                choice = st.selectbox(name, options, index=index)
                values[name] = (cfg["options"][choice], choice)
            else:
                low, high = cfg.get("min"), cfg.get("max")
                try:
                    start = float(shared if shared is not None else cfg.get("default", low or 0.0))
                except ValueError:
                    start = 0.0
                if low is not None:
                    start = max(start, float(low))
                if high is not None:
                    start = min(start, float(high))
                number = st.number_input(
                    name, value=start,
                    min_value=None if low is None else float(low),
                    max_value=None if high is None else float(high))
                values[name] = (number, number)

    if st.button("Predict", type="primary", width="stretch"):
        row = pd.DataFrame([{k: v[0] for k, v in values.items()}])
        X = prepare(row)
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        confidence = float(proba[classes.index(pred)])

        st.markdown(f'<div class="result"><h2>{label(pred)}</h2>'
                    f'<p>Confidence: {confidence:.1%}</p></div>', unsafe_allow_html=True)
        for c, p in zip(classes, proba):
            st.progress(float(p), text=f"{label(c)}: {p:.1%}")

        st.session_state.history.append({
            "Time (IST)": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%H:%M:%S"),
            **{k: v[1] for k, v in values.items()},
            "Prediction": label(pred),
            "Confidence": f"{confidence:.1%}",
        })

        query = urlencode({k: v[1] for k, v in values.items()})
        base_url = (getattr(st.context, "url", "") or "").split("?")[0]
        st.caption("Shareable link with these inputs (use the copy icon):")
        st.code(f"{base_url}?{query}", language=None)

with tab_batch:
    st.write("Upload a CSV with these columns to predict many rows at once.")
    st.caption("Use numbers only (encoded values for categories).")
    st.download_button("Download CSV template",
                       pd.DataFrame(columns=features).to_csv(index=False),
                       "template.csv", "text/csv")
    upload = st.file_uploader("Upload CSV", type="csv")
    if upload:
        try:
            data = pd.read_csv(upload)
            X = prepare(data)
            preds = model.predict(X)
            data["Prediction"] = [label(c) for c in preds]
            data["Confidence"] = model.predict_proba(X).max(axis=1).round(4)
            st.dataframe(data, width="stretch")
            st.bar_chart(data["Prediction"].value_counts())
            st.download_button("Download results", data.to_csv(index=False),
                               "predictions.csv", "text/csv")
        except KeyError:
            st.error(f"Your CSV needs these columns: {', '.join(features)}")
        except Exception as error:
            st.error(f"Could not process the file: {error}")

with tab_insight:
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    coef = getattr(estimator, "coef_", None)
    if coef is None or coef.shape[1] != len(features):
        st.info("Feature weights are not available for this model.")
    else:
        row = 0
        if coef.shape[0] > 1:
            row = classes.index(st.selectbox("Class", classes, format_func=label))
        st.subheader("Feature weights")
        st.bar_chart(pd.DataFrame({"Weight": np.round(coef[row], 4)}, index=features))
        st.caption("Positive weights push towards the class, negative weights push away. "
                   "Sizes are only comparable when the features were scaled.")

with tab_history:
    if st.session_state.history:
        history = pd.DataFrame(st.session_state.history)
        st.dataframe(history, width="stretch")
        st.download_button("Download history", history.to_csv(index=False),
                           "history.csv", "text/csv")
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("Your predictions from this session will appear here.")