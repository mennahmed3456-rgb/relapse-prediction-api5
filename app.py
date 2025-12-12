import streamlit as st
import joblib
import numpy as np

# تحميل الموديل
model = joblib.load("final_relapse_model.pkl")

def score_to_class(score):
    if score < 0.25:
        return "Stable"
    elif score < 0.55:
        return "At_Risk"
    else:
        return "Relapsed"

# واجهة Streamlit
st.title("Relapse Prediction")

Academic_Performance_Decline = st.number_input("Academic Performance Decline", 0, 1)
Social_Isolation = st.number_input("Social Isolation", 0, 1)
Financial_Issues = st.number_input("Financial Issues", 0, 1)
Physical_Mental_Health_Problems = st.number_input("Physical/Mental Health Problems", 0, 1)
Legal_Consequences = st.number_input("Legal Consequences", 0, 1)
Relationship_Strain = st.number_input("Relationship Strain", 0, 1)
Risk_Taking_Behavior = st.number_input("Risk Taking Behavior", 0, 1)
Withdrawal_Symptoms = st.number_input("Withdrawal Symptoms", 0, 1)
Denial_and_Resistance_to_Treatment = st.number_input("Denial/Resistance to Treatment", 0, 1)

if st.button("Predict"):
    features = np.array([
        Academic_Performance_Decline,
        Social_Isolation,
        Financial_Issues,
        Physical_Mental_Health_Problems,
        Legal_Consequences,
        Relationship_Strain,
        Risk_Taking_Behavior,
        Withdrawal_Symptoms,
        Denial_and_Resistance_to_Treatment
    ]).reshape(1, -1)

    score = float(model.predict(features)[0])
    category = score_to_class(score)

    st.success(f"Risk Score: {round(score,4)}")
    st.info(f"Risk Category: {category}")
