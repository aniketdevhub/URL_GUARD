# 🛡️ URL Guard – Phishing URL Detection

URL Guard is a Machine Learning-based phishing URL detection application that analyzes website URLs and classifies them as potentially legitimate or phishing.

## Features
- Manual URL input and analysis.
- Phishing URL classification.
- Random Forest Classifier.
- Prediction probability display.
- Automated URL feature extraction.
- Streamlit web interface.

## Technology Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest Classifier
- Streamlit
- Joblib

## Machine Learning Workflow
1. Dataset preprocessing.
2. URL feature extraction.
3. Training and testing.
4. Random Forest classification.
5. Model evaluation.
6. Website deployment.

## Installation

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd URL_Guard
pip install -r requirements.txt
streamlit run app.py
```

## Model
The trained Random Forest model is stored in `url_guard_model.pkl`.

## Disclaimer
URL Guard is an educational machine learning project. Its predictions are not a guarantee of website safety.