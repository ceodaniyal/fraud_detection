import streamlit as st
import pandas as pd
import joblib

# Load trained model
with open('fraud_model.pkl', 'rb') as file:
    model = joblib.load(file)

# Load label encoder
with open('encoder.pkl', 'rb') as file:
    le = joblib.load(file)

# Page configuration
st.set_page_config(
    page_title='Fraud Detection System',
    page_icon='💳',
    layout='centered'
)

# Title
st.title('💳 Financial Transaction Fraud Prediction System')

st.markdown("""
Enter transaction details below to predict whether the transaction is:

- ✅ Genuine
- ⚠️ Fraudulent
""")

st.divider()

# =========================
# USER INPUTS
# =========================

step = st.number_input(
    'Step (Time Step / Hour)',
    min_value=1,
    value=1
)

transaction_type = st.selectbox(
    'Transaction Type',
    le.classes_
)

amount = st.number_input(
    'Transaction Amount',
    min_value=0.0,
    value=1000.0
)

sender_balance_before = st.number_input(
    'Sender Balance Before Transaction',
    min_value=0.0,
    value=5000.0
)

sender_balance_after = st.number_input(
    'Sender Balance After Transaction',
    min_value=0.0,
    value=4000.0
)

receiver_balance_before = st.number_input(
    'Receiver Balance Before Transaction',
    min_value=0.0,
    value=2000.0
)

receiver_balance_after = st.number_input(
    'Receiver Balance After Transaction',
    min_value=0.0,
    value=3000.0
)

# =========================
# ENCODE CATEGORICAL VALUE
# =========================

transaction_type_encoded = le.transform([transaction_type])[0]

# =========================
# CREATE INPUT DATAFRAME
# =========================

input_data = pd.DataFrame({
    'step': [step],
    'transaction_type': [transaction_type_encoded],
    'amount': [amount],
    'sender_balance_before': [sender_balance_before],
    'sender_balance_after': [sender_balance_after],
    'receiver_balance_before': [receiver_balance_before],
    'receiver_balance_after': [receiver_balance_after]
})

# =========================
# PREDICTION
# =========================

if st.button('Predict Fraud'):

    prediction = model.predict(input_data)[0]

    prediction_probability = model.predict_proba(input_data)[0][1]

    st.subheader('Prediction Result')

    if prediction == 1:
        st.error('⚠️ Fraudulent Transaction Detected!')
    else:
        st.success('✅ Genuine Transaction')

    st.write(f'Fraud Probability: {prediction_probability:.2%}')

    # Show input dataframe
    st.subheader('Input Data')
    st.dataframe(input_data)