
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import pickle
import json
import re
import textwrap
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from tensorflow.keras.preprocessing.sequence import pad_sequences


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ReviewSense AI | Sentiment Intelligence",
    page_icon="⭐",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "reviewsense_model.keras"
TOKENIZER_PATH = BASE_DIR / "artifacts" / "tokenizer.pkl"

CONFIG_PATH = BASE_DIR / "artifacts" / "config.json"
CLASS_MAPPING_PATH = BASE_DIR / "artifacts" / "class_mapping.json"
EVALUATION_PATH = BASE_DIR / "artifacts" / "evaluation_results.json"
DATASET_PATH = BASE_DIR / "artifacts" / "dataset_summary.json"


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            circle at 10% 0%,
            rgba(91, 33, 182, 0.13),
            transparent 30%
        ),
        #080d1a;
    color: #f8fafc;
}

.block-container {
    padding-top: 5rem !important;
    padding-bottom: 3rem !important;
    max-width: 1450px;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stAppViewBlockContainer"] {
    overflow: visible !important;
}

[data-testid="stSidebar"] {
    background: #0c1425;
    border-right: 1px solid #1e293b;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #f8fafc;
    margin-bottom: 5px;
}

.gradient-text {
    background: linear-gradient(
        90deg,
        #a78bfa,
        #6366f1,
        #38bdf8
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-heading {
    font-size: 21px;
    font-weight: 700;
    color: #f1f5f9;
    margin-top: 20px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(
        145deg,
        #131f35,
        #101827
    );
    border: 1px solid #263650;
    padding: 20px;
    border-radius: 16px;
    min-height: 125px;
}

.metric-label {
    color: #94a3b8;
    font-size: 13px;
    font-weight: 500;
}

.metric-value {
    color: #f8fafc;
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-description {
    color: #64748b;
    font-size: 12px;
    margin-top: 5px;
}

.info-card {
    background: #111c30;
    border: 1px solid #263650;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
}

.result-card {
    background: linear-gradient(
        135deg,
        rgba(99,102,241,0.18),
        rgba(139,92,246,0.08)
    );
    border: 1px solid rgba(139,92,246,0.35);
    border-radius: 18px;
    padding: 25px;
    text-align: center;
}

.result-rating {
    font-size: 45px;
    font-weight: 800;
    color: #c4b5fd;
}

.result-label {
    font-size: 14px;
    color: #94a3b8;
}

div[data-testid="stMetric"] {
    background: #111c30;
    border: 1px solid #263650;
    padding: 15px;
    border-radius: 13px;
}

.stButton > button {
    background: linear-gradient(
        90deg,
        #6366f1,
        #8b5cf6
    );
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    min-height: 43px;
}

.stButton > button:hover {
    border: 1px solid #a78bfa;
    color: white;
}

.stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid #6366f1;
    background: #17213a;
    color: #c4b5fd;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263650;
    border-radius: 12px;
}

textarea, input {
    border-radius: 10px !important;
}

hr {
    border-color: #263650;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding-top: 35px;
    padding-bottom: 10px;
}

[data-testid="stTextArea"] textarea {
    background: #151D32 !important;
    color: #F1F5F9 !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    padding: 16px !important;
    font-size: 15px !important;
    caret-color: #A78BFA !important;
    transition: all 0.25s ease !important;
}

[data-testid="stTextArea"] textarea:focus {
    border: 1px solid #818CF8 !important;
    box-shadow: 0 0 0 3px rgba(129, 140, 248, 0.16) !important;
    background: #171F38 !important;
}

[data-testid="stTextArea"] textarea::placeholder {
    color: #64748B !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# HTML RENDER HELPER
# =========================================================

def render_html(content):
    st.html(textwrap.dedent(content).strip())


# =========================================================
# LOAD JSON
# =========================================================

@st.cache_data
def load_json(path):

    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except Exception:
        return {}


# =========================================================
# LOAD MODEL AND TOKENIZER
# =========================================================

@st.cache_resource
def load_assets():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer file not found: {TOKENIZER_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(TOKENIZER_PATH, "rb") as file:
        tokenizer = pickle.load(file)

    config = load_json(CONFIG_PATH)
    class_mapping = load_json(CLASS_MAPPING_PATH)

    max_length = int(
        config.get("MAX_LENGTH", 150)
    )

    max_words = int(
        config.get("MAX_WORDS", 20000)
    )

    return (
        model,
        tokenizer,
        config,
        class_mapping,
        max_length,
        max_words
    )


# =========================================================
# ASSET INITIALIZATION
# =========================================================

try:

    (
        model,
        tokenizer,
        config,
        class_mapping,
        MAX_LENGTH,
        MAX_WORDS
    ) = load_assets()

except Exception as error:

    st.error(f"Unable to load model assets: {error}")

    st.info(
        "Check your models and artifacts folders."
    )

    st.stop()


evaluation_results = load_json(EVALUATION_PATH)
dataset_summary = load_json(DATASET_PATH)


# =========================================================
# TEXT PREPROCESSING
# =========================================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"<.*?>",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z0-9\s']",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# RATING CATEGORY
# =========================================================

def rating_category(rating):

    if rating >= 4:
        return "Positive"

    elif rating == 3:
        return "Neutral"

    return "Negative"


def rating_emoji(rating):

    if rating >= 4:
        return "😊"

    elif rating == 3:
        return "😐"

    return "😞"


# =========================================================
# SINGLE REVIEW PREDICTION
# =========================================================

def predict_rating(review):

    cleaned = clean_text(review)

    sequence = tokenizer.texts_to_sequences(
        [cleaned]
    )

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    probabilities = model.predict(
        padded,
        verbose=0
    )[0]

    predicted_class = int(
        np.argmax(probabilities)
    )

    rating = int(
        class_mapping.get(
            str(predicted_class),
            predicted_class + 1
        )
    )

    confidence = float(
        probabilities[predicted_class] * 100
    )

    return rating, confidence, probabilities


# =========================================================
# BATCH PREDICTION
# =========================================================

def predict_batch(reviews, batch_size=128):

    cleaned_reviews = [
        clean_text(review)
        for review in reviews
    ]

    sequences = tokenizer.texts_to_sequences(
        cleaned_reviews
    )

    padded = pad_sequences(
        sequences,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    probabilities = model.predict(
        padded,
        batch_size=batch_size,
        verbose=0
    )

    predicted_classes = np.argmax(
        probabilities,
        axis=1
    )

    ratings = [
        int(
            class_mapping.get(
                str(int(index)),
                int(index) + 1
            )
        )
        for index in predicted_classes
    ]

    confidences = [
        float(probabilities[i][predicted_classes[i]] * 100)
        for i in range(len(predicted_classes))
    ]

    return ratings, confidences, probabilities


# =========================================================
# EXPLAINABLE AI - WORD OCCLUSION
# =========================================================

def explain_review(review, max_words=40):

    cleaned = clean_text(review)

    words = cleaned.split()

    if not words:
        return None, None, None

    original_rating, original_confidence, original_probs = (
        predict_rating(review)
    )

    target_class = original_rating - 1

    original_probability = float(
        original_probs[target_class]
    )

    analyzed_words = words[:max_words]

    remaining_tail = words[max_words:]

    perturbed_reviews = []

    for i in range(len(analyzed_words)):

        modified_words = (
            analyzed_words[:i]
            + analyzed_words[i + 1:]
            + remaining_tail
        )

        perturbed_reviews.append(
            " ".join(modified_words)
        )

    if perturbed_reviews:

        _, _, perturbed_probs = predict_batch(
            perturbed_reviews,
            batch_size=32
        )

    else:

        perturbed_probs = np.empty(
            (0, 5)
        )

    importance_scores = []

    for i, word in enumerate(analyzed_words):

        occluded_probability = float(
            perturbed_probs[i][target_class]
        )

        influence = (
            original_probability
            - occluded_probability
        ) * 100

        if influence > 0.05:
            effect = "Supports prediction"

        elif influence < -0.05:
            effect = "Opposes prediction"

        else:
            effect = "Minimal impact"

        importance_scores.append({

            "Word": word,

            "Influence": round(
                influence,
                4
            ),

            "Effect": effect

        })

    importance_df = pd.DataFrame(
        importance_scores
    )

    importance_df = importance_df.sort_values(
        "Influence",
        key=lambda x: x.abs(),
        ascending=False
    ).reset_index(drop=True)

    return (
        original_rating,
        original_confidence,
        importance_df
    )


# =========================================================
# CHART THEME
# =========================================================

def apply_chart_theme(fig, height=400):

    fig.update_layout(

        template="plotly_dark",

        paper_bgcolor="rgba(0,0,0,0)",

        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(
            family="Inter",
            color="#cbd5e1"
        ),

        height=height,

        margin=dict(
            l=20,
            r=20,
            t=35,
            b=20
        ),

        legend=dict(
            bgcolor="rgba(0,0,0,0)"
        )

    )

    return fig


# =========================================================
# METRIC CARD
# =========================================================

def metric_card(label, value, description=""):

    render_html(f"""
    <div class="metric-card">

        <div class="metric-label">
            {label}
        </div>

        <div class="metric-value">
            {value}
        </div>

        <div class="metric-description">
            {description}
        </div>

    </div>
    """)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    render_html("""
    <div style="padding:12px 0 25px 0;">

        <div style="
            font-size:25px;
            font-weight:800;
            color:#a78bfa;
        ">
            ⭐ ReviewSense AI
        </div>

        <div style="
            color:#64748b;
            font-size:12px;
            margin-top:5px;
        ">
            Neural Sentiment Intelligence
        </div>

    </div>
    """)

    st.markdown("### Navigation")

    page = st.radio(

        "Select Page",

        [
            "Review Analyzer",
            "Batch Review Analyzer",
            "Prediction History",
            "Model Performance",
            "Dataset Explorer",
            "Explainable AI",
            "About Model"
        ],

        label_visibility="collapsed"

    )

    st.markdown("---")

    st.caption("MODEL INFORMATION")

    st.markdown(
        "**Architecture:** SimpleRNN"
    )

    st.markdown(
        "**Classes:** 5 Star Ratings"
    )

    st.markdown(
        f"**Sequence Length:** {MAX_LENGTH}"
    )

    st.markdown(
        f"**Vocabulary:** {MAX_WORDS:,}"
    )

    st.markdown("---")

    st.caption(
        "ReviewSense AI | Deep Learning Project"
    )


# =========================================================
# MAIN HEADER
# =========================================================

render_html("""
<div class="main-title">
    ReviewSense <span class="gradient-text">AI</span>
</div>

<div class="subtitle">
    Intelligent customer review analysis powered by
    Recurrent Neural Networks.
</div>
""")


# =========================================================
# PAGE 1: REVIEW ANALYZER
# =========================================================

if page == "Review Analyzer":

    st.markdown(
        '<div class="section-heading">Customer Review Analyzer</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter a customer review to predict its star rating "
        "and understand the model's confidence."
    )

    review = st.text_area(

        "Customer Review",

        placeholder=(
            "Example: The product quality is excellent. "
            "I really love this purchase!"
        ),

        height=160,

        key="single_review"

    )

    col1, col2 = st.columns([1, 4])

    with col1:

        analyze = st.button(
            "Analyze Review",
            use_container_width=True
        )

    if analyze:

        if not review.strip():

            st.warning(
                "Please enter a customer review."
            )

        else:

            with st.spinner(
                "Analyzing customer review..."
            ):

                rating, confidence, probabilities = (
                    predict_rating(review)
                )

            st.session_state.prediction_history = (
                st.session_state.get(
                    "prediction_history",
                    []
                )
            )

            st.session_state.prediction_history.append({

                "Review": review,

                "Predicted Rating": rating,

                "Category": rating_category(rating),

                "Confidence": round(confidence, 2)

            })

            st.markdown("---")

            st.markdown(
                "### Prediction Results"
            )

            c1, c2, c3 = st.columns(3)

            with c1:

                render_html(f"""
                <div class="result-card">

                    <div class="result-rating">
                        {rating} / 5
                    </div>

                    <div class="result-label">
                        Predicted Star Rating
                    </div>

                </div>
                """)

            with c2:

                metric_card(
                    "Sentiment Category",
                    rating_category(rating),
                    rating_emoji(rating)
                )

            with c3:

                metric_card(
                    "Prediction Confidence",
                    f"{confidence:.2f}%",
                    "Model probability for predicted class"
                )

            st.markdown(
                "### Rating Probability Distribution"
            )

            probability_df = pd.DataFrame({

                "Rating": [
                    "1 Star",
                    "2 Stars",
                    "3 Stars",
                    "4 Stars",
                    "5 Stars"
                ],

                "Probability": probabilities * 100

            })

            fig = px.bar(

                probability_df,

                x="Rating",

                y="Probability",

                color="Probability",

                color_continuous_scale="Purples",

                text=probability_df["Probability"].map(
                    lambda x: f"{x:.2f}%"
                )

            )

            fig.update_traces(
                textposition="outside"
            )

            fig.update_layout(
                yaxis_title="Probability (%)",
                xaxis_title="Rating"
            )

            st.plotly_chart(
                apply_chart_theme(fig),
                use_container_width=True
            )


# =========================================================
# PAGE 2: BATCH REVIEW ANALYZER
# =========================================================

elif page == "Batch Review Analyzer":

    st.markdown(
        '<div class="section-heading">Batch Review Intelligence</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a CSV file containing customer reviews "
        "to analyze multiple reviews simultaneously."
    )

    uploaded_file = st.file_uploader(

        "Upload Review CSV",

        type=["csv"]

    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(
                uploaded_file
            )

            st.success(
                f"Dataset loaded: {len(batch_df):,} records"
            )

            st.dataframe(
                batch_df.head(),
                use_container_width=True
            )

            text_columns = batch_df.select_dtypes(
                include=["object", "string"]
            ).columns.tolist()

            if not text_columns:

                st.error(
                    "No text columns found in CSV."
                )

            else:

                review_column = st.selectbox(

                    "Select Review Column",

                    text_columns

                )

                if st.button(
                    "Analyze All Reviews",
                    use_container_width=True
                ):

                    reviews = (
                        batch_df[review_column]
                        .fillna("")
                        .astype(str)
                        .tolist()
                    )

                    with st.spinner(
                        "Analyzing all customer reviews..."
                    ):

                        ratings, confidences, probabilities = (
                            predict_batch(reviews)
                        )

                    results = batch_df.copy()

                    results["Predicted Rating"] = ratings

                    results["Sentiment"] = [
                        rating_category(x)
                        for x in ratings
                    ]

                    results["Confidence"] = confidences

                    for i in range(5):

                        results[
                            f"{i+1}_Star_Probability"
                        ] = probabilities[:, i] * 100

                    st.session_state.batch_results = results

        except Exception as error:

            st.error(
                f"Unable to process CSV: {error}"
            )

    if "batch_results" in st.session_state:

        results = st.session_state.batch_results

        st.markdown("---")

        st.markdown(
            "### Batch Analysis Results"
        )

        total = len(results)

        avg_confidence = results[
            "Confidence"
        ].mean()

        positive = (
            results["Sentiment"] == "Positive"
        ).sum()

        neutral = (
            results["Sentiment"] == "Neutral"
        ).sum()

        negative = (
            results["Sentiment"] == "Negative"
        ).sum()

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Total Reviews",
                f"{total:,}"
            )

        with c2:
            metric_card(
                "Positive Reviews",
                f"{positive:,}"
            )

        with c3:
            metric_card(
                "Negative Reviews",
                f"{negative:,}"
            )

        with c4:
            metric_card(
                "Average Confidence",
                f"{avg_confidence:.2f}%"
            )

        st.markdown(
            "### Rating Distribution"
        )

        rating_counts = (
            results["Predicted Rating"]
            .value_counts()
            .sort_index()
        )

        rating_chart = pd.DataFrame({

            "Rating": [
                f"{i} Star"
                for i in rating_counts.index
            ],

            "Reviews": rating_counts.values

        })

        fig = px.bar(

            rating_chart,

            x="Rating",

            y="Reviews",

            color="Reviews",

            color_continuous_scale="Purples"

        )

        st.plotly_chart(
            apply_chart_theme(fig),
            use_container_width=True
        )

        st.markdown(
            "### Sentiment Distribution"
        )

        sentiment_counts = (
            results["Sentiment"]
            .value_counts()
            .reset_index()
        )

        sentiment_counts.columns = [
            "Sentiment",
            "Count"
        ]

        fig = px.pie(

            sentiment_counts,

            names="Sentiment",

            values="Count",

            hole=0.55

        )

        st.plotly_chart(
            apply_chart_theme(fig),
            use_container_width=True
        )

        st.markdown(
            "### Detailed Prediction Results"
        )

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(

            "Download Batch Results",

            data=csv_data,

            file_name="reviewsense_batch_results.csv",

            mime="text/csv",

            use_container_width=True

        )


# =========================================================
# PAGE 3: PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    st.markdown(
        '<div class="section-heading">Prediction History</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Review previously analyzed predictions "
        "from your current application session."
    )

    history = st.session_state.get(
        "prediction_history",
        []
    )

    if history:

        history_df = pd.DataFrame(history)

        c1, c2 = st.columns(2)

        with c1:

            metric_card(
                "Total Predictions",
                len(history_df)
            )

        with c2:

            metric_card(
                "Average Confidence",
                f"{history_df['Confidence'].mean():.2f}%"
            )

        st.markdown(
            "### Prediction Records"
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(

            "Download Prediction History",

            data=history_df.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="reviewsense_prediction_history.csv",

            mime="text/csv"

        )

        if st.button(
            "Clear Prediction History"
        ):

            st.session_state.prediction_history = []

            st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Analyze a review to create your first record."
        )


# =========================================================
# PAGE 4: MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.markdown(
        '<div class="section-heading">Model Performance Dashboard</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Evaluation metrics from the trained SimpleRNN model."
    )

    if not evaluation_results:

        st.warning(
            "Evaluation results file is missing or empty."
        )

    else:

        metric_keys = [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "mae",
            "exact_accuracy",
            "within_one_star_accuracy"
        ]

        metric_labels = {

            "accuracy": "Accuracy",

            "precision": "Precision",

            "recall": "Recall",

            "f1_score": "F1 Score",

            "mae": "Mean Absolute Error",

            "exact_accuracy": "Exact Accuracy",

            "within_one_star_accuracy": "Within One Star"

        }

        available_metrics = [

            key for key in metric_keys

            if key in evaluation_results

        ]

        columns = st.columns(
            min(4, max(1, len(available_metrics)))
        )

        for i, key in enumerate(available_metrics):

            value = evaluation_results[key]

            if isinstance(value, (int, float)):

                if key == "mae":

                    display_value = f"{value:.4f}"

                elif value <= 1 and key != "mae":

                    display_value = f"{value * 100:.2f}%"

                else:

                    display_value = f"{value:.2f}"

            else:

                display_value = str(value)

            with columns[i % len(columns)]:

                metric_card(
                    metric_labels[key],
                    display_value
                )

        st.markdown("---")

        confusion_matrix = evaluation_results.get(
            "confusion_matrix"
        )

        if confusion_matrix is not None:

            st.markdown(
                "### Confusion Matrix"
            )

            cm = np.array(
                confusion_matrix
            )

            fig = px.imshow(

                cm,

                text_auto=True,

                labels=dict(
                    x="Predicted Rating",
                    y="Actual Rating",
                    color="Samples"
                ),

                x=[
                    "1 Star",
                    "2 Stars",
                    "3 Stars",
                    "4 Stars",
                    "5 Stars"
                ],

                y=[
                    "1 Star",
                    "2 Stars",
                    "3 Stars",
                    "4 Stars",
                    "5 Stars"
                ],

                color_continuous_scale="Purples"

            )

            st.plotly_chart(
                apply_chart_theme(fig, 500),
                use_container_width=True
            )

        report = evaluation_results.get(
            "classification_report"
        )

        if report is not None:

            st.markdown(
                "### Classification Report"
            )

            if isinstance(report, dict):

                report_df = pd.DataFrame(
                    report
                ).transpose()

                st.dataframe(
                    report_df,
                    use_container_width=True
                )

            else:

                st.code(
                    str(report)
                )


# =========================================================
# PAGE 5: DATASET EXPLORER
# =========================================================

elif page == "Dataset Explorer":

    st.markdown(
        '<div class="section-heading">Dataset Explorer</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore dataset statistics and distribution "
        "information from the training dataset."
    )

    if not dataset_summary:

        st.warning(
            "Dataset summary file is missing or empty."
        )

    else:

        st.markdown(
            "### Dataset Information"
        )

        def find_value(data, possible_keys):

            for key in possible_keys:

                if key in data:
                    return data[key]

            return None

        total_reviews = find_value(
            dataset_summary,
            [
                "total_reviews",
                "total_samples",
                "total_records",
                "num_samples",
                "dataset_size"
            ]
        )

        avg_length = find_value(
            dataset_summary,
            [
                "average_review_length",
                "avg_review_length",
                "mean_review_length"
            ]
        )

        unique_words = find_value(
            dataset_summary,
            [
                "vocabulary_size",
                "unique_words",
                "unique_tokens"
            ]
        )

        c1, c2, c3 = st.columns(3)

        with c1:

            metric_card(
                "Total Reviews",
                str(total_reviews)
                if total_reviews is not None
                else "N/A"
            )

        with c2:

            metric_card(
                "Average Review Length",
                str(avg_length)
                if avg_length is not None
                else "N/A"
            )

        with c3:

            metric_card(
                "Vocabulary Size",
                str(unique_words)
                if unique_words is not None
                else "N/A"
            )

        st.markdown("---")

        st.markdown(
            "### Rating Distribution"
        )

        distribution = find_value(
            dataset_summary,
            [
                "rating_distribution",
                "class_distribution",
                "label_distribution",
                "ratings"
            ]
        )

        if isinstance(distribution, dict):

            distribution_df = pd.DataFrame({

                "Rating": list(
                    distribution.keys()
                ),

                "Reviews": list(
                    distribution.values()
                )

            })

            distribution_df["Reviews"] = pd.to_numeric(
                distribution_df["Reviews"],
                errors="coerce"
            )

            distribution_df = distribution_df.dropna()

            if not distribution_df.empty:

                c1, c2 = st.columns(2)

                with c1:

                    fig = px.bar(

                        distribution_df,

                        x="Rating",

                        y="Reviews",

                        color="Reviews",

                        color_continuous_scale="Purples"

                    )

                    st.plotly_chart(
                        apply_chart_theme(fig),
                        use_container_width=True
                    )

                with c2:

                    fig = px.pie(

                        distribution_df,

                        names="Rating",

                        values="Reviews",

                        hole=0.55

                    )

                    st.plotly_chart(
                        apply_chart_theme(fig),
                        use_container_width=True
                    )

        elif isinstance(distribution, list):

            distribution_df = pd.DataFrame(
                distribution
            )

            st.dataframe(
                distribution_df,
                use_container_width=True
            )

        else:

            st.info(
                "Rating distribution data was not found "
                "in the dataset summary."
            )

        st.markdown("---")

        st.markdown(
            "### Raw Dataset Summary"
        )

        st.json(
            dataset_summary
        )


# =========================================================
# PAGE 6: EXPLAINABLE AI
# =========================================================

elif page == "Explainable AI":

    st.markdown(
        '<div class="section-heading">Explainable AI</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Understand how individual words influence "
        "the SimpleRNN model's predicted star rating."
    )

    render_html("""
    <div class="info-card">

        <div style="
            color:#c4b5fd;
            font-weight:700;
            font-size:17px;
        ">
            Perturbation-Based Word Occlusion
        </div>

        <p style="
            color:#94a3b8;
            font-size:13px;
            margin-top:10px;
        ">
            Each word is individually removed from the review.
            The model is evaluated again to measure how its
            predicted-class probability changes.
        </p>

    </div>
    """)

    explain_input = st.text_area(

        "Enter Customer Review",

        placeholder=(
            "Example: The product is amazing, "
            "excellent quality and very fast delivery."
        ),

        height=150,

        key="explain_review_input"

    )

    max_words = st.slider(

        "Maximum number of words to analyze",

        min_value=10,

        max_value=60,

        value=40,

        step=5

    )

    if st.button(
        "Generate Explanation",
        use_container_width=True
    ):

        if not explain_input.strip():

            st.warning(
                "Please enter a review first."
            )

        else:

            with st.spinner(
                "Calculating word-level influence..."
            ):

                rating, confidence, importance_df = (
                    explain_review(
                        explain_input,
                        max_words=max_words
                    )
                )

            if importance_df is not None:

                st.session_state.explanation_result = {

                    "review": explain_input,

                    "rating": rating,

                    "confidence": confidence,

                    "importance": importance_df,

                    "max_words": max_words

                }

                st.success(
                    "Word-level explanation generated successfully!"
                )

    if "explanation_result" in st.session_state:

        result = st.session_state.explanation_result

        rating = result["rating"]

        confidence = result["confidence"]

        importance_df = result["importance"]

        st.markdown("---")

        st.markdown(
            "### Prediction Overview"
        )

        c1, c2, c3 = st.columns(3)

        with c1:

            metric_card(
                "Predicted Rating",
                f"{rating} / 5 ⭐"
            )

        with c2:

            metric_card(
                "Sentiment Category",
                rating_category(rating)
            )

        with c3:

            metric_card(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

        st.markdown(
            "### Word Influence Visualization"
        )

        st.caption(
            "Positive influence: removing the word reduced "
            "the probability of the original predicted class. "
            "Negative influence: removing the word increased it."
        )

        if importance_df.empty:

            st.info(
                "No words were available for explanation."
            )

        else:

            chart_df = importance_df.head(20).copy()

            chart_df["Influence Type"] = chart_df[
                "Effect"
            ]

            fig = px.bar(

                chart_df.sort_values(
                    "Influence"
                ),

                x="Influence",

                y="Word",

                orientation="h",

                color="Influence Type",

                color_discrete_map={

                    "Supports prediction": "#8b5cf6",

                    "Opposes prediction": "#ef4444",

                    "Minimal impact": "#64748b"

                },

                labels={

                    "Influence":
                    "Change in predicted-class probability (percentage points)",

                    "Word": "Review Word"

                }

            )

            fig.add_vline(

                x=0,

                line_dash="dash",

                line_color="#94a3b8"

            )

            fig.update_layout(

                yaxis=dict(
                    categoryorder="total ascending"
                ),

                legend_title_text="Influence"

            )

            st.plotly_chart(

                apply_chart_theme(
                    fig,
                    550
                ),

                use_container_width=True

            )

            st.markdown(
                "### Supporting Words"
            )

            supporting = importance_df[
                importance_df["Influence"] > 0.05
            ].head(10)

            if supporting.empty:

                st.info(
                    "No strongly supporting words identified."
                )

            else:

                st.dataframe(

                    supporting,

                    use_container_width=True,

                    hide_index=True

                )

            st.markdown(
                "### Opposing Words"
            )

            opposing = importance_df[
                importance_df["Influence"] < -0.05
            ].head(10)

            if opposing.empty:

                st.info(
                    "No strongly opposing words identified."
                )

            else:

                st.dataframe(

                    opposing,

                    use_container_width=True,

                    hide_index=True

                )

            st.markdown(
                "### Complete Word Analysis"
            )

            st.dataframe(

                importance_df,

                use_container_width=True,

                hide_index=True

            )

            st.download_button(

                "Download Explanation Report",

                data=importance_df.to_csv(
                    index=False
                ).encode("utf-8"),

                file_name="reviewsense_word_explanation.csv",

                mime="text/csv",

                use_container_width=True

            )

            if len(
                clean_text(result["review"]).split()
            ) > result["max_words"]:

                st.warning(
                    f"Only the first {result['max_words']} "
                    "words were analyzed. Remaining words were "
                    "kept in the review during perturbation."
                )

            st.markdown("---")

            render_html("""
            <div class="info-card">

                <div style="
                    color:#c4b5fd;
                    font-weight:700;
                ">
                    Understanding the Explanation
                </div>

                <p style="
                    color:#94a3b8;
                    font-size:13px;
                    margin-top:10px;
                ">
                    Influence scores represent changes in the
                    original predicted-class probability when
                    individual words are removed.
                </p>

                <p style="
                    color:#94a3b8;
                    font-size:13px;
                ">
                    This is a perturbation-based approximation.
                    Word interactions and sentence context can
                    affect the results. The scores do not
                    establish causality or intrinsic sentiment.
                </p>

            </div>
            """)


# =========================================================
# PAGE 7: ABOUT MODEL
# =========================================================

elif page == "About Model":

    st.markdown(
        '<div class="section-heading">About ReviewSense AI</div>',
        unsafe_allow_html=True
    )

    st.write(
        "ReviewSense AI is a five-class customer review "
        "rating prediction system powered by a SimpleRNN "
        "deep learning architecture."
    )

    st.markdown(
        "### Model Architecture"
    )

    architecture = [

        ("Input Layer", "Customer review text"),

        ("Embedding Layer", "20,000 vocabulary | 64 dimensions"),

        ("SimpleRNN", "64 units | tanh activation"),

        ("Dropout", "0.3 dropout rate"),

        ("Dense Layer", "32 units | ReLU activation"),

        ("Output Layer", "5 units | Softmax activation")

    ]

    for index, (layer, description) in enumerate(
        architecture
    ):

        render_html(f"""
        <div class="info-card">

            <div style="
                color:#a78bfa;
                font-weight:700;
                font-size:15px;
            ">
                {index + 1}. {layer}
            </div>

            <div style="
                color:#94a3b8;
                font-size:13px;
                margin-top:5px;
            ">
                {description}
            </div>

        </div>
        """)

    st.markdown(
        "### Model Configuration"
    )

    config_df = pd.DataFrame({

        "Parameter": [
            "Architecture",
            "Maximum Vocabulary",
            "Sequence Length",
            "Embedding Dimension",
            "RNN Units",
            "Dropout",
            "Output Classes"
        ],

        "Value": [
            "SimpleRNN",
            str(MAX_WORDS),
            str(MAX_LENGTH),
            "64",
            "64",
            "0.3",
            "5"
        ]

    })

    st.dataframe(
        config_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        "### Technology Stack"
    )

    technologies = [

        "Python",

        "TensorFlow / Keras",

        "SimpleRNN",

        "Streamlit",

        "Pandas",

        "NumPy",

        "Plotly",

        "Scikit-learn"

    ]

    tech_columns = st.columns(4)

    for i, technology in enumerate(
        technologies
    ):

        with tech_columns[i % 4]:

            st.markdown(
                f"""
                <div class="info-card"
                     style="text-align:center;">
                    <span style="
                        color:#c4b5fd;
                        font-weight:600;
                    ">
                        {technology}
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("---")

    st.markdown(
        "### Project Overview"
    )

    st.write(
        """
        ReviewSense AI transforms unstructured customer
        reviews into structured five-star rating predictions.

        The application supports individual review analysis,
        batch inference, prediction history, model evaluation,
        dataset exploration and perturbation-based
        explainability.
        """
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

render_html("""
<div class="footer">

    ReviewSense AI

    <br>

    Powered by SimpleRNN Deep Learning Architecture

    <br>

    Customer Review Intelligence Platform

</div>
""")
