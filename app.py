import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "sentimental_model_2.pkl"

@st.cache_resource
def load_artifacts():
    artifacts = joblib.load(MODEL_PATH)
    if not isinstance(artifacts, dict) or "Model" not in artifacts or "Vectorizer" not in artifacts:
        raise ValueError("The pickle file must contain 'Model' and 'Vectorizer' entries.")
    return artifacts["Model"], artifacts["Vectorizer"]

def predict_reviews(reviews, classifier, vectorizer):
    cleaned = [str(review) if pd.notna(review) else "" for review in reviews]
    features = vectorizer.transform(cleaned)
    predictions = classifier.predict(features)
    probabilities = classifier.predict_proba(features)
    classes = list(classifier.classes_)
    results = []
    for review, prediction, probability_row in zip(cleaned, predictions, probabilities):
        scores = {str(label): float(score) for label, score in zip(classes, probability_row)}
        results.append({
            "review": review,
            "sentiment": str(prediction),
            "confidence": max(scores.values()) if scores else None,
            "positive_probability": scores.get("positive"),
            "negative_probability": scores.get("negative"),
        })
    return results

st.markdown("""
<style>
    .main {background: linear-gradient(180deg, rgba(95, 115, 255, 0.06), transparent 340px);}
    .hero {padding: 1.3rem 1.5rem; border: 1px solid rgba(128,128,128,.22);
           border-radius: 18px; background: rgba(128,128,128,.06); margin-bottom: 1rem;}
    .hero h1 {margin: 0 0 .35rem 0; font-size: 2.15rem;}
    .muted {color: rgba(128,128,128,.95);}
    div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.22);
        border-radius: 14px; padding: 12px 14px; background: rgba(128,128,128,.05);}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>💬 Sentiment Analyzer</h1>
  <div class="muted">Understand the tone behind a review using your trained machine-learning model.</div>
</div>
""", unsafe_allow_html=True)

try:
    classifier, vectorizer = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.info("Make sure sentimental_model_2.pkl is in the same folder as app.py.")
    st.stop()

with st.sidebar:
    st.header("About this model")
    st.write("**Algorithm:** Logistic Regression")
    st.write("**Text features:** TF-IDF")
    st.write("**Vocabulary limit:** 5,000 features")
    st.write("**Labels:** Positive / Negative")
    st.divider()
    st.caption("Predictions are model estimates, not guarantees of how a person feels.")

tab_single, tab_batch = st.tabs(["✍️ Single review", "📁 Batch analysis"])

with tab_single:
    st.subheader("Analyze a review")
    st.write("Enter a sentence, product review, comment, or feedback below.")

    examples = {
        "Choose a sample…": "",
        "Positive example": "I absolutely love this product. The quality is excellent and it works perfectly.",
        "Negative example": "Very disappointing experience. The product stopped working after two days.",
        "Mixed wording": "The delivery was quick, but the overall quality was not what I expected.",
    }
    selected = st.selectbox("Try a sample review", list(examples.keys()))
    initial = examples[selected]
    review = st.text_area(
        "Your review",
        value=initial,
        height=150,
        placeholder="Type or paste your review here…",
        help="The model uses the text as entered and applies its saved TF-IDF preprocessing.",
    )

    if st.button("Analyze sentiment", type="primary", use_container_width=True):
        if not review.strip():
            st.warning("Please enter a review before analyzing.")
        else:
            result = predict_reviews([review], classifier, vectorizer)[0]
            positive = result["positive_probability"]
            negative = result["negative_probability"]

            st.divider()
            st.subheader("Analysis result")
            col1, col2 = st.columns(2)
            with col1:
                if result["sentiment"].lower() == "positive":
                    st.success("😊 Positive sentiment")
                else:
                    st.error("☹️ Negative sentiment")
                st.metric("Model confidence", f"{result['confidence'] * 100:.1f}%")
            with col2:
                chart_data = pd.DataFrame(
                    {"Probability": [positive, negative]},
                    index=["Positive", "Negative"]
                )
                st.write("**Class probabilities**")
                st.bar_chart(chart_data, horizontal=True, x="Probability", height=180)

            st.caption("Confidence is the model's estimated probability for its selected class; it is not a measure of factual accuracy.")

with tab_batch:
    st.subheader("Analyze multiple reviews")
    st.write("Upload a CSV file with a column containing review text.")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            st.write("Preview")
            st.dataframe(data.head(8), use_container_width=True)

            text_columns = data.select_dtypes(include=["object", "string"]).columns.tolist()
            if not text_columns:
                st.error("No text columns were found in this CSV.")
            else:
                chosen_column = st.selectbox("Select the review column", text_columns)
                if st.button("Analyze all reviews", type="primary"):
                    with st.spinner("Analyzing reviews…"):
                        output = predict_reviews(data[chosen_column].tolist(), classifier, vectorizer)
                    result_df = pd.DataFrame(output)
                    st.success(f"Completed analysis for {len(result_df):,} reviews.")
                    positive_count = int((result_df["sentiment"].str.lower() == "positive").sum())
                    negative_count = len(result_df) - positive_count
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total reviews", f"{len(result_df):,}")
                    m2.metric("Positive", f"{positive_count:,}")
                    m3.metric("Negative", f"{negative_count:,}")
                    st.dataframe(result_df, use_container_width=True, hide_index=True)
                    csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download predictions (CSV)",
                        data=csv_bytes,
                        file_name="sentiment_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
        except Exception as exc:
            st.error(f"Unable to process this CSV: {exc}")

st.divider()
st.caption("Built with Streamlit • Uses the supplied sentimental_model_2.pkl artifact")
