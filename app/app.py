import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained model
model = joblib.load(r"C:\Users\91810\Desktop\Projects\Fraud_Detection_Project\models\fraud_model.pkl")

# Title
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Fraud Detection System")

st.markdown(
    "Machine Learning based system to detect fraudulent financial transactions"
)

st.divider()
# Side bar

st.sidebar.header("About")

st.sidebar.write(
    '''
    This application predicts whether a transaction
    is fraudulent or legitimate using a trained
    Random Forest Machine Learning model.
    '''
)

st.sidebar.write("Model: Random Forest")

st.sidebar.write("Dataset: Financial Fraud Detection")

# Input fields
col1, col2 = st.columns(2)

with col1:

    step = st.number_input("Step", min_value=0)

    amount = st.number_input(
        "Amount",
        min_value=0.0
    )

    oldbalanceOrg = st.number_input(
        "Old Balance Origin",
        min_value=0.0
    )

    oldbalanceDest = st.number_input(
        "Old Balance Destination",
        min_value=0.0
    )

with col2:

    type_value = st.selectbox(
        "Transaction Type",
        ['CASH_IN', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER']
    )

    newbalanceOrig = st.number_input(
        "New Balance Origin",
        min_value=0.0
    )

    newbalanceDest = st.number_input(
        "New Balance Destination",
        min_value=0.0
    )

    isFlaggedFraud = st.selectbox(
        "Flagged Fraud",
        [0, 1]
    )

# Transaction type encoding
transaction_mapping = {
    'CASH_IN': 0,
    'CASH_OUT': 1,
    'DEBIT': 2,
    'PAYMENT': 3,
    'TRANSFER': 4
}

type_encoded = transaction_mapping[type_value]

# Prediction button
if st.button("Predict Fraud"):

    input_data = pd.DataFrame([[

        step,
        type_encoded,
        amount,
        oldbalanceOrg,
        newbalanceOrig,
        oldbalanceDest,
        newbalanceDest,
        isFlaggedFraud,
        np.log1p(amount)

    ]], columns=[

        'step',
        'type',
        'amount',
        'oldbalanceOrg',
        'newbalanceOrig',
        'oldbalanceDest',
        'newbalanceDest',
        'isFlaggedFraud',
        'log_amount'
    ])

    prediction_proba = model.predict_proba(input_data)

    fraud_probability = prediction_proba[0][1]

    threshold = 0.30

    st.subheader("Prediction Result")

    if fraud_probability >= threshold:

        st.error("⚠ Fraudulent Transaction Detected")

    else:

        st.success("✅ Legitimate Transaction")

    st.metric(
        "Fraud Probability",
        f"{fraud_probability * 100:.2f}%"
    )