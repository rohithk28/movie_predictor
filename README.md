# Sentiment Analyzer — Streamlit

A Streamlit application using the supplied `sentimental_model_2.pkl`.

## Model contents
The pickle contains a dictionary with:
- `Model`: trained Logistic Regression classifier
- `Vectorizer`: fitted TF-IDF vectorizer

The app uses these saved artifacts directly; it does not retrain the model.

## Run locally

1. Install Python 3.10 or 3.11 (recommended for this dependency set).
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually http://localhost:8501).

## CSV batch format
Upload a CSV with at least one text column, for example:

```csv
review
"The product is excellent."
"I did not like the service."
```

Choose the review column in the app, run analysis, and download the results.

## Important
Only load pickle files from sources you trust. Pickle deserialization can execute code.
The model was serialized with scikit-learn 1.6.1, so the requirements pin that version
to reduce compatibility issues.
