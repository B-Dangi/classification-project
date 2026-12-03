# Classification App

Machine Learning Classification Application deployed using Streamlit Community Cloud.

## Overview

## Overview

This project is an interactive **Diabetes Risk Predictor** web application built with Python and deployed on **Streamlit Community Cloud**. It uses a pre-trained machine learning classification model (`classification_model.joblib`) to assess diabetes risk based on user-supplied health and demographic metrics.

### Key Features
* **Interactive Prediction Interface:** Collects user health inputs through an intuitive Streamlit UI and returns real-time classification results.
* **Pre-trained ML Pipeline:** Loads a serialized Scikit-Learn model (`classification_model.joblib`) for fast, low-latency inference without retraining.
* **Cloud & Local Ready:** Configured with `requirements.txt` for seamless deployment on Streamlit Community Cloud or local execution.

### Model & Dataset Details
* **Dataset:** [Insert dataset name, e.g., Pima Indians Diabetes Dataset / CDC Diabetes Health Indicators]
* **Algorithm:** [Insert model type, e.g., Random Forest / Logistic Regression]
* **Input Features:** [List the key input fields from `classification_app.py`, e.g., Glucose, BMI, Age, Blood Pressure, etc.]


## Run locally
```bash
pip install -r requirements.txt
streamlit run classification_app.py
```
