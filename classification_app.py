import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Classification App", layout="centered")

st.title("Classification App")
st.caption("Machine Learning Classification Application deployed using Streamlit Community Cloud.")

MODEL_PATH = "classification_model.joblib"  # Update to your .joblib filename in the GitHub repo


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


try:
    loaded = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"Model file `{MODEL_PATH}` was not found. Update `MODEL_PATH` to match your file in GitHub.")
    st.stop()
except Exception as exc:
    st.error(f"Error loading `{MODEL_PATH}`: {exc}")
    st.stop()

if isinstance(loaded, dict):
    model = loaded.get("model", loaded)
    feature_names = loaded.get("features")
    class_names = loaded.get("classes")
else:
    model = loaded
    feature_names = getattr(model, "feature_names_in_", None)
    class_names = getattr(model, "classes_", None)

st.subheader("Input Features")

if feature_names is not None and len(feature_names) > 0:
    features = list(feature_names)
else:
    n_features = st.number_input("Number of features", min_value=1, max_value=200, value=4, step=1)
    features = [f"feature_{i + 1}" for i in range(int(n_features))]

user_inputs = {}
for feat in features:
    user_inputs[feat] = st.number_input(label=str(feat), value=0.0, format="%.4f")

if st.button("Predict"):
    X_input = pd.DataFrame([user_inputs])
    try:
        pred = model.predict(X_input)[0]
        if class_names is not None and len(class_names) > 0:
            try:
                idx = int(pred)
                if 0 <= idx < len(class_names) and not isinstance(pred, str):
                    pred = class_names[idx]
            except (ValueError, TypeError):
                pass
        st.success(f"Predicted Class: **{pred}**")

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_input)[0]
            labels = (
                list(class_names)
                if class_names is not None and len(class_names) == len(probs)
                else [f"Class {i}" for i in range(len(probs))]
            )
            prob_df = pd.DataFrame({"Class": labels, "Probability": np.round(probs, 4)})
            st.dataframe(prob_df, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
