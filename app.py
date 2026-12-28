import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gc
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

torch.set_num_threads(1)

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Bengali Aspect Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

RESULTS = Path("results")

MODEL_NAMES = {
    "lr": "Logistic Regression",
    "svm": "Support Vector Machine",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "bert": "BERT",
    "roberta": "RoBERTa",
    "muril": "MuRIL",
    "mbert": "Multilingual BERT",
    "banglabert": "BanglaBERT",
    "xlmr": "XLM-RoBERTa"
}

CLASSICAL = ["lr", "svm", "rf", "xgb"]

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

# =====================================
# AVAILABLE MODELS
# =====================================

available = [
    name for name in MODEL_NAMES
    if (RESULTS / name / "metrics.json").exists()
]

# =====================================
# LABEL NORMALIZATION
# =====================================

def normalize_label(label):

    label = str(label).strip().lower()

    mapping = {
        "0": "Negative",
        "1": "Neutral",
        "2": "Positive",
        "label_0": "Negative",
        "label_1": "Neutral",
        "label_2": "Positive",
        "negative": "Negative",
        "neutral": "Neutral",
        "positive": "Positive"
    }

    return mapping.get(label, label.title())


# =====================================
# MODEL LOADING
# =====================================

def load_transformer(name):

    model_path = RESULTS / name / "model"

    tokenizer = AutoTokenizer.from_pretrained(
    str(model_path),
    local_files_only=True,
    fix_mistral_regex=False
)

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        local_files_only=True
    )

    model.to("cpu")
    model.eval()

    return tokenizer, model


def load_classical(name):

    folder = RESULTS / name

    preferred = [
        folder / "model.joblib",
        folder / "model.pkl",
        folder / "pipeline.joblib",
        folder / "pipeline.pkl"
    ]

    for path in preferred:

        if path.is_file():
            return joblib.load(path)

    raise FileNotFoundError(
        f"Saved classical model not found: {folder}"
    )


# =====================================
# TRANSFORMER PREDICTION
# =====================================

def predict_transformer(tokenizer, model, text, aspect):

    inputs = tokenizer(
        text,
        text_pair=aspect,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=-1
        )

    index = prediction.item()

    label = model.config.id2label.get(
        index,
        f"LABEL_{index}"
    )

    return (
        normalize_label(label),
        confidence.item()
    )


# =====================================
# CLASSICAL MODEL PREDICTION
# =====================================

def predict_classical(model, text, aspect):

    combined = text + " [SEP] " + aspect

    prediction = model.predict([combined])[0]

    confidence = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(
            [combined]
        )[0]

        confidence = float(max(probabilities))

    return normalize_label(prediction), confidence


# =====================================
# LOAD METRICS
# =====================================

def load_metrics():

    rows = []

    for name in available:

        path = RESULTS / name / "metrics.json"

        with open(path, encoding="utf-8") as file:
            data = json.load(file)

        rows.append({
            "Model": MODEL_NAMES[name],
            "Accuracy": data["accuracy"],
            "Precision": data["macro_precision"],
            "Recall": data["macro_recall"],
            "Macro F1": data["macro_f1"],
            "Weighted F1": data["weighted_f1"],
            "Training Time (min)":
                data["training_seconds"] / 60
        })

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values(
        "Macro F1",
        ascending=False
    ).reset_index(drop=True)


metrics = load_metrics()

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("Project Information")

st.sidebar.markdown("""
### Aspect Oriented Sentiment Analysis in Bengali

**Dataset:** BABSA

**Sentiment Classes:**
- Positive
- Negative
- Neutral

**Approach:**
- Classical Machine Learning
- Transformer-based Deep Learning
""")

st.sidebar.metric(
    "Available Models",
    len(available)
)

if not metrics.empty:

    st.sidebar.metric(
        "Best Model",
        metrics.iloc[0]["Model"]
    )

    st.sidebar.metric(
        "Best Accuracy",
        f"{metrics.iloc[0]['Accuracy']:.2%}"
    )

    st.sidebar.metric(
        "Best Macro F1",
        f"{metrics.iloc[0]['Macro F1']:.2%}"
    )

# =====================================
# MAIN PAGE
# =====================================

st.title("Bengali Aspect-Based Sentiment Analysis")

st.caption(
    "Comparative analysis of classical machine "
    "learning and transformer-based models"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Sentiment Prediction",
    "Model Comparison",
    "Confusion Matrix",
    "Performance Graphs"
])

# =====================================
# TAB 1: PREDICTION
# =====================================

with tab1:

    st.header("Aspect-Based Sentiment Prediction")

    text = st.text_area(
        "Enter Bengali Review",
        placeholder="গল্প খুব সুন্দর কিন্তু অভিনয় ভালো নয়।",
        height=150
    )

    aspect_input = st.text_input(
        "Enter Aspects (comma separated)",
        placeholder="গল্প, অভিনয়"
    )

    selected_models = st.multiselect(
        "Select Models",
        options=available,
        default=(
            ["banglabert"]
            if "banglabert" in available
            else available[:1]
        ),
        format_func=lambda x: MODEL_NAMES[x]
    )

    if st.button(
        "Predict Sentiment",
        type="primary"
    ):

        aspects = [
            a.strip()
            for a in aspect_input.replace("，", ",").split(",")
            if a.strip()
        ]

        if not text.strip():

            st.warning("Please enter a Bengali review.")

        elif not aspects:

            st.warning("Please enter at least one aspect.")

        elif not selected_models:

            st.warning("Please select at least one model.")

        else:

            prediction_rows = []

            progress = st.progress(0)

            for i, name in enumerate(selected_models):

                model = None
                tokenizer = None

                try:

                    with st.spinner(
                        f"Running {MODEL_NAMES[name]}..."
                    ):

                        if name in CLASSICAL:

                            model = load_classical(name)

                            for aspect in aspects:

                                label, confidence = (
                                    predict_classical(
                                        model,
                                        text,
                                        aspect
                                    )
                                )

                                prediction_rows.append({
                                    "Aspect": aspect,
                                    "Model": MODEL_NAMES[name],
                                    "Sentiment": label,
                                    "Confidence": (
                                        f"{confidence:.2%}"
                                        if confidence is not None
                                        else "N/A"
                                    )
                                })

                        else:

                            tokenizer, model = (
                                load_transformer(name)
                            )

                            for aspect in aspects:

                                label, confidence = (
                                    predict_transformer(
                                        tokenizer,
                                        model,
                                        text,
                                        aspect
                                    )
                                )

                                prediction_rows.append({
                                    "Aspect": aspect,
                                    "Model": MODEL_NAMES[name],
                                    "Sentiment": label,
                                    "Confidence":
                                        f"{confidence:.2%}"
                                })

                except Exception as error:

                    st.error(
                        f"{MODEL_NAMES[name]}: {error}"
                    )

                finally:

                    del model
                    del tokenizer

                    gc.collect()

                progress.progress(
                    (i + 1) / len(selected_models)
                )

            if prediction_rows:

                st.session_state["predictions"] = (
                    pd.DataFrame(prediction_rows)
                )

            else:

                st.session_state.pop(
                    "predictions",
                    None
                )

    if "predictions" in st.session_state:

        prediction_df = st.session_state["predictions"]

        st.subheader("Prediction Results")

        def sentiment_color(value):

            colors = {
                "Positive": "#15803d",
                "Negative": "#dc2626",
                "Neutral": "#a16207"
            }

            return (
                f"color: {colors.get(value, '#888888')};"
                "font-weight: bold;"
            )

        st.dataframe(
            prediction_df.style.map(
                sentiment_color,
                subset=["Sentiment"]
            ),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download Prediction Results",
            data=prediction_df.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="sentiment_predictions.csv",
            mime="text/csv"
        )

# =====================================
# TAB 2: MODEL COMPARISON
# =====================================

with tab2:

    st.header("Model Performance Comparison")

    if not metrics.empty:

        best = metrics.iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Best Model",
            best["Model"]
        )

        c2.metric(
            "Accuracy",
            f"{best['Accuracy']:.2%}"
        )

        c3.metric(
            "Macro F1",
            f"{best['Macro F1']:.2%}"
        )

        c4.metric(
            "Total Models",
            len(metrics)
        )

        st.dataframe(
            metrics.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "Macro F1": "{:.2%}",
                "Weighted F1": "{:.2%}",
                "Training Time (min)": "{:.2f}"
            }),
            width="stretch",
            hide_index=True
        )

        st.bar_chart(
            metrics.set_index("Model")[
                ["Accuracy", "Macro F1"]
            ]
        )

        st.download_button(
            "Download Model Comparison",
            data=metrics.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

    else:

        st.warning("No evaluation results found.")

# =====================================
# TAB 3: CONFUSION MATRIX
# =====================================

with tab3:

    st.header("Confusion Matrix")

    if available:

        selected = st.selectbox(
            "Select Model for Confusion Matrix",
            options=available,
            index=(
                available.index("banglabert")
                if "banglabert" in available
                else 0
            ),
            format_func=lambda x: MODEL_NAMES[x]
        )

        image_path = (
            RESULTS / "graphs" /
            f"{selected}_confusion_matrix.png"
        )

        if image_path.exists():

            st.image(
                str(image_path),
                caption=MODEL_NAMES[selected]
            )

        else:

            st.warning("Confusion matrix not found.")

# =====================================
# TAB 4: PERFORMANCE GRAPHS
# =====================================

with tab4:

    st.header("Performance Visualization")

    graphs = {
        "Overall Model Comparison":
            "model_comparison.png",

        "Accuracy Comparison":
            "accuracy_comparison.png",

        "Macro F1-score Comparison":
            "f1_comparison.png",

        "Training Time Comparison":
            "training_time_comparison.png"
    }

    for title, filename in graphs.items():

        st.subheader(title)

        path = RESULTS / "graphs" / filename

        if path.exists():

            st.image(
                str(path),
                width="stretch"
            )

        else:

            st.warning(f"{filename} not found.")

        st.divider()

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "Aspect Oriented Sentiment Analysis in Bengali "
    "| BABSA Dataset | Research Project"
)