"""
Simple Streamlit demo: predict diabetes risk from the 21 health indicators.

Run:   streamlit run app.py

It uses the SAME scaler and the SAME trained models that were evaluated in the notebooks:
  Data/processed/feature_preprocessor.joblib   (StandardScaler fitted on the training set)
  models/paper_mlp_300.keras                   (paper's MLP, 3 x 300, tanh)
  models/baseline_model.keras                  (baseline, 1 x 32, ReLU)
"""
import os
import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras

HERE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Diabetes Risk Demo", page_icon="🩺")
st.title("🩺 Diabetes risk predictor")
st.warning("Student deep-learning project - NOT medical advice.")


@st.cache_resource
def load_everything():
    scaler = joblib.load(os.path.join(HERE, "Data", "processed", "feature_preprocessor.joblib"))
    models = {
        "Paper MLP (3 x 300, tanh)": keras.models.load_model(os.path.join(HERE, "models", "paper_mlp_300.keras")),
        "Baseline (1 x 32, ReLU)": keras.models.load_model(os.path.join(HERE, "models", "baseline_model.keras")),
    }
    return scaler, models


scaler, models = load_everything()
model_name = st.selectbox("Model", list(models.keys()))

yes_no = {"No": 0, "Yes": 1}
st.subheader("Answer the 21 questions")

col1, col2 = st.columns(2)
with col1:
    HighBP = yes_no[st.selectbox("High blood pressure?", ["No", "Yes"])]
    HighChol = yes_no[st.selectbox("High cholesterol?", ["No", "Yes"])]
    CholCheck = yes_no[st.selectbox("Cholesterol check in last 5 years?", ["Yes", "No"])]
    BMI = st.number_input("BMI", min_value=12.0, max_value=98.0, value=27.0)
    Smoker = yes_no[st.selectbox("Smoked at least 100 cigarettes in life?", ["No", "Yes"])]
    Stroke = yes_no[st.selectbox("Ever had a stroke?", ["No", "Yes"])]
    HeartDiseaseorAttack = yes_no[st.selectbox("Heart disease or heart attack?", ["No", "Yes"])]
    PhysActivity = yes_no[st.selectbox("Physical activity in past 30 days?", ["Yes", "No"])]
    Fruits = yes_no[st.selectbox("Eat fruit daily?", ["Yes", "No"])]
    Veggies = yes_no[st.selectbox("Eat vegetables daily?", ["Yes", "No"])]
    HvyAlcoholConsump = yes_no[st.selectbox("Heavy alcohol consumption?", ["No", "Yes"])]
with col2:
    AnyHealthcare = yes_no[st.selectbox("Any health-care coverage?", ["Yes", "No"])]
    NoDocbcCost = yes_no[st.selectbox("Could not see a doctor because of cost?", ["No", "Yes"])]
    GenHlth = st.slider("General health (1 = excellent ... 5 = poor)", 1, 5, 3)
    MentHlth = st.slider("Bad mental-health days (last 30)", 0, 30, 0)
    PhysHlth = st.slider("Bad physical-health days (last 30)", 0, 30, 0)
    DiffWalk = yes_no[st.selectbox("Difficulty walking / climbing stairs?", ["No", "Yes"])]
    Sex = {"Female": 0, "Male": 1}[st.selectbox("Sex", ["Female", "Male"])]
    Age = st.slider("Age group (1 = 18-24, 2 = 25-29, ... 13 = 80+)", 1, 13, 7)
    Education = st.slider("Education level (1 = none ... 6 = college graduate)", 1, 6, 4)
    Income = st.slider("Income level (1 = lowest ... 8 = highest)", 1, 8, 5)

if st.button("Predict"):
    answers = {
        "HighBP": HighBP, "HighChol": HighChol, "CholCheck": CholCheck, "BMI": BMI,
        "Smoker": Smoker, "Stroke": Stroke, "HeartDiseaseorAttack": HeartDiseaseorAttack,
        "PhysActivity": PhysActivity, "Fruits": Fruits, "Veggies": Veggies,
        "HvyAlcoholConsump": HvyAlcoholConsump, "AnyHealthcare": AnyHealthcare,
        "NoDocbcCost": NoDocbcCost, "GenHlth": GenHlth, "MentHlth": MentHlth,
        "PhysHlth": PhysHlth, "DiffWalk": DiffWalk, "Sex": Sex, "Age": Age,
        "Education": Education, "Income": Income,
    }
    row = pd.DataFrame([answers])                       # same column order as training
    row_scaled = scaler.transform(row)                  # same scaler as training
    prob = float(models[model_name].predict(row_scaled, verbose=0)[0][0])

    st.metric("Predicted probability of diabetes / pre-diabetes", f"{prob * 100:.1f} %")
    st.progress(min(max(prob, 0.0), 1.0))
    if prob >= 0.5:
        st.error("Higher risk (probability >= 50%). Please talk to a doctor.")
    else:
        st.success("Lower risk (probability < 50%).")
    st.caption("The dataset is the balanced CDC BRFSS 2015 file (50% diabetic), "
               "so the probability is not the real-world risk.")
