# Multiple Disease Prediction System

An advanced machine learning project developed as part of the **CodeAlpha Internship**. This application demonstrates the use of multiple machine learning algorithms to predict three different diseases and compare model performance.

## Diseases Covered

- Heart Disease
- Diabetes
- Breast Cancer

## Machine Learning Algorithms

Four algorithms are implemented and compared for each disease:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

## Key Features

- Multiple disease prediction through an interactive interface
- Comparison of four machine learning algorithms
- Model accuracy and performance metrics
- Accuracy comparison visualizations
- SHAP-based feature importance analysis
- Interactive Streamlit application

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Matplotlib and Seaborn
- SHAP
- Joblib

## Project Structure

```text
Multiple-Disease-Prediction/
│
├── app.py
├── preprocessing.py
├── requirements.txt
├── README.md
├── datasets/
└── models/
    ├── breast_models/
    ├── diabetes_models/
    └── heart_models/
```

Each disease folder contains four trained machine learning models.

## Installation and Execution

**1. Clone the repository**

```bash
git clone https://github.com/thecoding-swetha/CodeAlpha-Multiple-Disease-Prediction.git
```

**2. Navigate to the project directory**

```bash
cd CodeAlpha-Multiple-Disease-Prediction
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

## Disclaimer

This project is developed strictly for educational and research purposes. It is not a clinically validated medical diagnostic tool and must not be used for actual medical diagnosis or treatment decisions. Predictions are based on the datasets and models used in this project.
