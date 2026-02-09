import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Insurance Claim Prediction", layout="centered")

st.title("📊 Insurance Claim Prediction")
st.write("Logistic Regression Model using Claimants Data")

# Load data
@st.cache_data
def load_data():
    return pd.read_csv("claimants.csv")

df = load_data()

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Target selection
target_col = df.columns[-1]

X = df.drop(columns=[target_col])
y = df[target_col]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
st.subheader("📈 Model Performance")
st.write(f"**Accuracy:** {accuracy_score(y_test, y_pred):.2f}")

st.subheader("Confusion Matrix")
st.write(confusion_matrix(y_test, y_pred))

st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

# Prediction section
st.subheader("🔮 Make a Prediction")

user_input = []
for col in X.columns:
    val = st.number_input(f"Enter {col}", value=float(X[col].mean()))
    user_input.append(val)

if st.button("Predict"):
    prediction = model.predict([user_input])[0]
    st.success(f"Prediction Result: {prediction}")
