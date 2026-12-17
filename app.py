import re
import math
import ipaddress
import joblib
import pandas as pd
import streamlit as st

from collections import Counter
from urllib.parse import urlparse

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# =====================================================
# CONFIGURATION
# =====================================================

CSV_PATH = (
    r"D:\Aniket_DevHub\02_Projects\05_AI_ML\url_guard\PhiUSIIL_Phishing_URL_Dataset.csv"
)

URL_COLUMN = "URL"
LABEL_COLUMN = "label"

MODEL_PATH = "url_guard_model.pkl"

# Assumed label mapping: verify against your dataset!
LEGITIMATE_LABEL = 0
PHISHING_LABEL = 1


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(page_title="URL Guard", page_icon="🛡️", layout="centered")


# =====================================================
# FEATURE EXTRACTION
# =====================================================

SUSPICIOUS_WORDS = [
    "login",
    "verify",
    "account",
    "update",
    "secure",
    "banking",
    "signin",
    "password",
    "confirm",
    "wallet",
    "paypal",
    "free",
    "bonus",
    "gift",
    "suspended",
    "recover",
]


def extract_features(url):

    url = str(url).strip()

    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "http://" + url

    parsed = urlparse(url)

    hostname = parsed.hostname or ""
    domain = hostname.lower()

    path = parsed.path
    query = parsed.query

    full_url = url.lower()

    # Remove www for domain analysis
    clean_domain = domain[4:] if domain.startswith("www.") else domain

    parts = clean_domain.split(".")

    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    # Character statistics
    digits = sum(c.isdigit() for c in url)
    letters = sum(c.isalpha() for c in url)

    special_chars = sum(not c.isalnum() for c in url)

    total_chars = max(len(url), 1)

    # Entropy
    probabilities = [count / total_chars for count in Counter(url).values()]

    entropy = -sum(p * math.log2(p) for p in probabilities)

    # Suspicious keywords
    suspicious_count = sum(word in full_url for word in SUSPICIOUS_WORDS)

    # URL features
    features = {
        "URLLength": len(url),
        "DomainLength": len(domain),
        "NoOfDots": url.count("."),
        "NoOfHyphens": url.count("-"),
        "NoOfUnderscores": url.count("_"),
        "NoOfSlashes": url.count("/"),
        "NoOfQuestionMarks": url.count("?"),
        "NoOfEqualSigns": url.count("="),
        "NoOfAtSigns": url.count("@"),
        "NoOfAmpersands": url.count("&"),
        "NoOfDigits": digits,
        "NoOfLetters": letters,
        "DigitRatio": digits / total_chars,
        "LetterRatio": letters / total_chars,
        "SpecialCharRatio": special_chars / total_chars,
        "HasHTTPS": int(parsed.scheme == "https"),
        "HasIP": has_ip,
        "NoOfSubdomains": max(len(parts) - 2, 0),
        "PathLength": len(path),
        "QueryLength": len(query),
        "HasFragment": int(bool(parsed.fragment)),
        "SuspiciousWordCount": suspicious_count,
        "HasShortener": int(
            any(
                shortener in domain
                for shortener in ["bit.ly", "tinyurl.com", "t.co", "is.gd", "cutt.ly"]
            )
        ),
        "HasDoubleSlashInPath": int("//" in path),
        "HasPunycode": int("xn--" in domain),
        "Entropy": entropy,
        "HasPort": int(parsed.port is not None),
    }

    return features


# =====================================================
# MODEL TRAINING
# =====================================================


@st.cache_resource
def train_model():

    df = pd.read_csv(CSV_PATH)

    df.columns = df.columns.str.strip()

    if URL_COLUMN not in df.columns:
        raise ValueError(f"URL column '{URL_COLUMN}' not found.")

    if LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Label column '{LABEL_COLUMN}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    df = df.dropna(subset=[URL_COLUMN, LABEL_COLUMN])

    df = df.drop_duplicates(subset=[URL_COLUMN])

    # Generate consistent features from raw URLs
    X = pd.DataFrame([extract_features(url) for url in df[URL_COLUMN]])

    y = df[LABEL_COLUMN]

    if y.nunique() < 2:
        raise ValueError("Your dataset must contain at least two classes.")

    # Training and testing split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Random Forest
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=20,
                    n_jobs=-1,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    # Evaluation
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(y_test, predictions, zero_division=0)

    matrix = confusion_matrix(y_test, predictions)

    # Save model
    joblib.dump(
        {
            "model": model,
            "features": X.columns.tolist(),
            "classes": model.classes_.tolist(),
        },
        MODEL_PATH,
    )

    return model, accuracy, report, matrix, len(df)


# =====================================================
# LOAD MODEL
# =====================================================

st.title("🛡️ URL Guard")

st.caption("Machine Learning Based Phishing URL Detection System")

try:

    with st.spinner("Loading and training URL Guard..."):

        model, accuracy, report, matrix, total_records = train_model()

    st.success("Model trained and loaded successfully!")

except Exception as error:

    st.error(f"Error: {error}")

    st.stop()


# =====================================================
# MODEL INFORMATION
# =====================================================

st.subheader("Model Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Training Dataset", f"{total_records:,} URLs")

with col2:
    st.metric("Test Accuracy", f"{accuracy * 100:.2f}%")

with st.expander("View Model Evaluation"):

    st.text("Classification Report")
    st.code(report)

    st.text("Confusion Matrix")
    st.write(matrix)


# =====================================================
# URL INPUT
# =====================================================

st.divider()

st.subheader("🔍 Check a Website")

url_input = st.text_input("Enter URL", placeholder="https://example.com")

if st.button("Analyze URL", type="primary", use_container_width=True):

    if not url_input.strip():

        st.warning("Please enter a URL first.")

    else:

        try:

            # Extract features from entered URL
            features = extract_features(url_input)

            input_df = pd.DataFrame([features])

            # Predict
            prediction = model.predict(input_df)[0]

            probabilities = model.predict_proba(input_df)[0]

            class_probabilities = dict(zip(model.classes_, probabilities))

            phishing_probability = class_probabilities.get(PHISHING_LABEL, 0)

            legitimate_probability = class_probabilities.get(LEGITIMATE_LABEL, 0)

            st.divider()

            st.subheader("Analysis Result")

            st.write("**Submitted URL:**")
            st.code(url_input)

            # Display prediction
            if prediction == PHISHING_LABEL:

                st.error("⚠️ POTENTIAL PHISHING URL DETECTED")

                st.write("The model classified this URL as phishing.")

            elif prediction == LEGITIMATE_LABEL:

                st.success("🛡️ LIKELY LEGITIMATE URL")

                st.write(
                    "The model classified this URL as legitimate. "
                    "This does not guarantee that it is safe."
                )

            else:

                st.warning(f"Model predicted an unknown class: {prediction}")

            # Probabilities
            st.subheader("Prediction Probabilities")

            st.write(f"Legitimate: {legitimate_probability * 100:.2f}%")

            st.progress(float(legitimate_probability))

            st.write(f"Phishing: {phishing_probability * 100:.2f}%")

            st.progress(float(phishing_probability))

            # Feature details
            with st.expander("View Extracted URL Features"):

                st.dataframe(
                    input_df.T.rename(columns={0: "Value"}), use_container_width=True
                )

        except Exception as error:

            st.error(f"Analysis failed: {error}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption("URL Guard | Random Forest Machine Learning Model")

st.caption(
    "Educational prototype. Never enter passwords or "
    "sensitive information on a suspicious website. "
    "A legitimate prediction is not a safety guarantee."
)
