
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Custom CSS Styling
st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

h1 {
    color: #17365D;
    text-align: center;
    font-weight: bold;
}

h2, h3 {
    color: #24527A;
}

.stButton > button {
    background-color: #17365D;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #24527A;
    color: white;
}

div[data-testid="stForm"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dce3ed;
}

</style>
""", unsafe_allow_html=True)

# Page configuration
st.set_page_config(
    page_title="Multiple Disease Prediction",
    page_icon="🏥",
    layout="wide"
)

# Main heading
st.title("🏥 Multiple Disease Prediction System")

st.markdown("""
### Machine Learning Based Health Prediction

Select a disease category and machine learning algorithm
to explore the model's prediction.
""")

st.info(
    "Educational machine-learning demonstration only. "
    "Predictions are not medical diagnoses."
)
# Disease selection
st.subheader("Select Disease")

disease = st.selectbox(
    "Choose a disease:",
    ["Heart Disease", "Diabetes", "Breast Cancer"]
)

st.write("Selected Disease:", disease)
# Algorithm selection
st.subheader("Select Machine Learning Algorithm")

algorithm = st.selectbox(
    "Choose an algorithm:",
    [
        "Logistic Regression",
        "Random Forest",
        "SVM",
        "XGBoost"
    ]
)

st.write("Selected Algorithm:", algorithm)

# Model folder mapping
model_folders = {
    "Heart Disease": "heart_models",
    "Diabetes": "diabetes_models",
    "Breast Cancer": "breast_models"
}

# Algorithm file mapping
model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "SVM": "svm.pkl",
    "XGBoost": "xgboost.pkl"
}

# Build model path
model_path = os.path.join(
    "models",
    model_folders[disease],
    model_files[algorithm]
)

# Load selected model
@st.cache_resource
def load_model(path):
    return joblib.load(path)

if os.path.exists(model_path):
    try:
        model = load_model(model_path)
        st.success("Selected model loaded successfully!")
        st.write("Model:", algorithm)
        st.write("Disease:", disease)

    except Exception as e:
        st.error("Unable to load model. Check the error:")
        st.code(str(e))
else:
    st.error(f"Model file not found: {model_path}")


# Heart Disease Input Form
# Prediction helper function
def make_prediction(model, input_data):
    prediction = model.predict(input_data)[0]

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]

    return prediction, probabilities


if disease == "Heart Disease":

    st.subheader("Heart Disease - Enter Dataset Features")

    with st.form("heart_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", 1, 120, 45)
            sex = st.selectbox("Sex", [0, 1])
            cp = st.selectbox("Chest Pain Type", [1, 2, 3, 4])
            trestbps = st.number_input("Resting Blood Pressure", 50, 250, 120)
            chol = st.number_input("Cholesterol", 50, 600, 200)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
            restecg = st.selectbox("Resting ECG", [0, 1, 2])

        with col2:
            thalach = st.number_input("Maximum Heart Rate", 50, 250, 150)
            exang = st.selectbox("Exercise Induced Angina", [0, 1])
            oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
            slope = st.selectbox("Slope", [1, 2, 3])
            ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3])
            thal = st.selectbox("Thal", [3, 6, 7])

        submit_heart = st.form_submit_button("Submit Heart Data")

        if disease == "Heart Disease" and submit_heart:
            st.success("Heart Disease input data captured successfully!")

# Diabetes Input Form
if disease == "Diabetes":

    st.subheader("Diabetes - Enter Dataset Features")

    with st.form("diabetes_form"):

        col1, col2 = st.columns(2)

        with col1:
            pregnancies = st.number_input(
                "Pregnancies", 0, 20, 1
            )
            glucose = st.number_input(
                "Glucose", 0, 250, 120
            )
            blood_pressure = st.number_input(
                "Blood Pressure", 0, 150, 70
            )
            skin_thickness = st.number_input(
                "Skin Thickness", 0, 100, 20
            )

        with col2:
            insulin = st.number_input(
                "Insulin", 0, 900, 80
            )
            bmi = st.number_input(
                "BMI", 0.0, 80.0, 25.0
            )
            diabetes_pedigree = st.number_input(
                "Diabetes Pedigree Function",
                0.0, 3.0, 0.5
            )
            age_diabetes = st.number_input(
                "Age", 1, 120, 30
            )

        submit_diabetes = st.form_submit_button(
            "Submit Diabetes Data"
        )

if disease == "Diabetes" and submit_diabetes:

    diabetes_input = pd.DataFrame([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree,
        age_diabetes
    ]], columns=[
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ])

    try:
        prediction, probabilities = make_prediction(
            model, diabetes_input
        )

        st.subheader("Diabetes Model Output")

        st.write(f"Predicted class: {prediction}")

        if probabilities is not None:
            st.write("Model class probabilities:")
            st.write({
                str(cls): f"{prob * 100:.2f}%"
                for cls, prob in zip(
                    model.classes_, probabilities
                )
            })

    except Exception as e:
        st.error(f"Prediction error: {e}")

        

# Breast Cancer Input Form
if disease == "Breast Cancer":

    st.subheader("Breast Cancer - Enter Dataset Features")

    feature_names = [
        "radius_mean", "texture_mean", "perimeter_mean",
        "area_mean", "smoothness_mean", "compactness_mean",
        "concavity_mean", "concave_points_mean", "symmetry_mean",
        "fractal_dimension_mean", "radius_se", "texture_se",
        "perimeter_se", "area_se", "smoothness_se",
        "compactness_se", "concavity_se", "concave_points_se",
        "symmetry_se", "fractal_dimension_se", "radius_worst",
        "texture_worst", "perimeter_worst", "area_worst",
        "smoothness_worst", "compactness_worst",
        "concavity_worst", "concave_points_worst",
        "symmetry_worst", "fractal_dimension_worst"
    ]

    with st.form("breast_form"):

        breast_values = {}

        columns = st.columns(3)

        for i, feature in enumerate(feature_names):
            with columns[i % 3]:
                breast_values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=0.0,
                    value=0.0,
                    format="%.4f",
                    key=f"breast_{feature}"
                )

        submit_breast = st.form_submit_button(
            "Submit Breast Cancer Data"
        )

        
if disease == "Breast Cancer" and submit_breast:

    breast_input = pd.DataFrame(
        [[breast_values[name] for name in feature_names]],
        columns=[str(i) for i in range(2, 32)]
    )

    try:
        prediction, probabilities = make_prediction(
            model, breast_input
        )

        st.subheader("Breast Cancer Model Output")

        if prediction == 1:
            st.warning("Model predicted class: 1 (Malignant)")
        else:
            st.success("Model predicted class: 0 (Benign)")

        if probabilities is not None:
            st.write("Model class probabilities:")
            st.write({
                str(cls): f"{prob * 100:.2f}%"
                for cls, prob in zip(
                    model.classes_, probabilities
                )
            })

    except Exception as e:
        st.error(f"Prediction error: {e}")


if disease == "Heart Disease" and submit_heart:
    st.success("Heart Disease input data captured successfully!")

if disease == "Heart Disease" and submit_heart:
    heart_input = pd.DataFrame([[
        age, sex, cp, trestbps, chol, fbs,
        restecg, thalach, exang, oldpeak,
        slope, ca, thal
    ]], columns=[
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal"
    ])

    try:
        prediction, probabilities = make_prediction(
            model, heart_input
        )

        st.subheader("Heart Disease Model Output")

        if prediction == 1:
            st.warning("Model predicted class: 1")
        else:
            st.success("Model predicted class: 0")

        if probabilities is not None:
            st.write("Model class probabilities:")
            st.write({
                str(cls): f"{prob * 100:.2f}%"
                for cls, prob in zip(
                    model.classes_, probabilities
                )
            })

    except Exception as e:
        st.error(f"Prediction error: {e}")
st.divider()
st.header("📊 Model Performance Comparison")

performance_data = {
    "Heart Disease": {
        "Model": [
            "Logistic Regression", "Random Forest",
            "SVM", "XGBoost"
        ],
        "Accuracy": [86.89, 91.80, 86.89, 88.52],
        "Precision": [81.25, 87.10, 81.25, 81.82],
        "Recall": [92.86, 96.43, 92.86, 96.43],
        "F1-Score": [86.67, 91.53, 86.67, 88.52],
        "ROC-AUC": [95.13, 95.45, 94.37, 95.45]
    },

    "Diabetes": {
        "Model": [
            "Logistic Regression", "Random Forest",
            "SVM", "XGBoost"
        ],
        "Accuracy": [70.78, 75.97, 72.73, 75.32],
        "Precision": [60.00, 64.41, 59.09, 65.38],
        "Recall": [50.00, 70.37, 72.22, 62.96],
        "F1-Score": [54.55, 67.26, 65.00, 64.15],
        "ROC-AUC": [81.30, 82.57, 81.39, 83.15]
    },

    "Breast Cancer": {
        "Model": [
            "Logistic Regression", "Random Forest",
            "SVM", "XGBoost"
        ],
        "Accuracy": [96.49, 96.49, 98.25, 96.49],
        "Precision": [97.50, 100.00, 97.62, 100.00],
        "Recall": [92.86, 90.48, 97.62, 90.48],
        "F1-Score": [95.12, 95.00, 97.62, 95.00],
        "ROC-AUC": [99.60, 99.60, 99.54, 99.64]
    }
}

comparison_df = pd.DataFrame(
    performance_data[disease]
)

st.subheader(f"{disease} - Algorithm Comparison")

st.dataframe(
    comparison_df.style.format({
        "Accuracy": "{:.2f}%",
        "Precision": "{:.2f}%",
        "Recall": "{:.2f}%",
        "F1-Score": "{:.2f}%",
        "ROC-AUC": "{:.2f}%"
    }),
    width="stretch",
    hide_index=True
)

st.subheader("Accuracy Comparison")

st.bar_chart(
    comparison_df.set_index("Model")[["Accuracy"]]
)

st.caption(
    "Performance values are from the previously evaluated "
    "test sets. They are not guarantees of real-world accuracy."
)

# =====================================
# SHAP FEATURE IMPORTANCE
# =====================================

st.divider()
st.header("🔍 Explainable AI - SHAP Analysis")

st.write(
    "The following charts show the most influential "
    "features in the Random Forest models, based on "
    "mean absolute SHAP importance."
)

shap_data = {

    "Heart Disease": {
        "thal": 0.109167,
        "ca": 0.096684,
        "cp": 0.081196,
        "oldpeak": 0.057021,
        "thalach": 0.044043,
        "exang": 0.042019,
        "sex": 0.037345,
        "slope": 0.033961,
        "age": 0.030131,
        "chol": 0.020413
    },

    "Diabetes": {
        "Glucose": 0.143601,
        "BMI": 0.080223,
        "Age": 0.066481,
        "DiabetesPedigreeFunction": 0.042087,
        "Insulin": 0.039720,
        "Pregnancies": 0.028374,
        "SkinThickness": 0.021039,
        "BloodPressure": 0.016095
    },

    "Breast Cancer": {
        "perimeter_worst": 0.070526,
        "area_worst": 0.066116,
        "concave_points_worst": 0.060655,
        "concave_points_mean": 0.053724,
        "radius_worst": 0.039822,
        "concavity_worst": 0.026994,
        "concavity_mean": 0.026359,
        "radius_mean": 0.023967,
        "perimeter_mean": 0.022994,
        "area_mean": 0.020921
    }
}

selected_shap = pd.DataFrame(
    list(shap_data[disease].items()),
    columns=["Feature", "SHAP Importance"]
)

selected_shap = selected_shap.sort_values(
    by="SHAP Importance",
    ascending=False
)

st.subheader(f"{disease} - Top SHAP Features")

st.bar_chart(
    selected_shap.set_index("Feature"),
    horizontal=True
)

st.dataframe(
    selected_shap,
    width="stretch",
    hide_index=True
)

st.caption(
    "SHAP importance describes model behaviour. "
    "It does not establish medical causes or clinical importance."
)

# Footer
st.divider()

st.markdown("""
<div style="text-align:center; color:gray;">

**Multiple Disease Prediction System**

Developed using Python, Machine Learning and Streamlit.

Educational project — predictions are not medical diagnoses.

</div>
""", unsafe_allow_html=True)
